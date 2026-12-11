"""T55: lineage-learned stepping-stone axes for emergent computation in 1D cellular automata.

The task is the density classification task (DCT): a binary cellular automaton of radius 3 on a
ring must turn every initial configuration into all ones if ones are the majority, and into all
zeros otherwise. What is searched is the rule table (128 bits). Four arms get the same number of
cell updates:

  ga      Mitchell-Crutchfield-Das style genetic algorithm (elitist, crossover, 2-bit mutation)
  rs      random search over rules with uniformly distributed lambda (no use of experience)
  qd_pca  MAP-Elites in a 2-D descriptor space learned without supervision (PCA of the
          rules' own space-time behaviour on probe configurations; AURORA-like ablation)
  qd_ll   MAP-Elites in a 2-D descriptor space learned from the search's own lineage: axis 1 is
          the direction of behaviour that predicts how much a parent's offspring improve on it
          (ridge regression on the lineage records), axis 2 the main remaining direction of
          behavioural variation

Usage:
  python t55.py run ARM SEED [OUTDIR]   one search, checkpoints at 1000/2000/4000/6000 evaluations
  python t55.py refs [OUTDIR]           GKL and local-majority reference rules on the test sets
  python t55.py summary                 gates and tables from raw/
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'

N_TRAIN, T_TRAIN = 79, 158          # training lattice and steps (T = 2N)
M_FIT = 96                          # fitness configurations, fixed per seed (density uniform)
M_VAL = 1024                        # validation configurations, fixed per seed (density uniform)
TOP = 10                            # candidates per arm passed to validation
PROBE_K = [12, 24, 32, 37, 42, 47, 55, 67]   # ones in the 8 probe configurations (of 79 cells)
PROBE_T = [8, 16, 32, 64, 158]      # steps at which a probe's state is recorded
BLOCKS = 6                          # spatial blocks of a recorded state
POP, ELITE, BATCH = 100, 20, 80
GRID = 12                           # MAP-Elites grid per axis
REFIT = 10                          # batches between descriptor refits
MIN_LINEAGE = 200                   # lineage records needed before axis 1 is learned
PCA_DIM, RIDGE = 16, 1.0
B = 6000                            # evaluations of an arm without probes
CHECKS = [1000, 2000, 4000, 6000]
ARMS = ['ga', 'rs', 'qd_pca', 'qd_ll']
SEEDS = list(range(5501, 5511))
TEST149 = dict(N=149, T=298, M=5000, seed=7149)
TEST599 = dict(N=599, T=1198, M=1000, seed=7599)
BOOT_SEED, BOOT_N = 5519, 10000


def dump(p, x):
    p.write_text(json.dumps(x, sort_keys=True, indent=1, allow_nan=False) + '\n')


# ---- the automaton -------------------------------------------------------------------------------
def step(tables, X):
    """One synchronous update of R rules on M configurations each: X (R, M, N) uint8."""
    R, M, N = X.shape
    Xp = np.concatenate([X[..., -3:], X, X[..., :3]], axis=2)
    idx = np.zeros((R, M, N), dtype=np.uint8)
    for k in range(7):                       # neighbourhood x[i-3] ... x[i+3], x[i-3] most significant
        idx = (idx << 1) | Xp[..., k:k + N]
    return np.take_along_axis(tables, idx.reshape(R, M * N), axis=1).reshape(R, M, N)


def configs(rng, M, N, dens='uniform'):
    """M configurations of N cells and their majority bits. 'uniform': the number of ones is
    uniform on 0..N; 'binomial': every cell is one with probability 1/2."""
    if dens == 'uniform':
        k = rng.integers(0, N + 1, M)
        X = np.zeros((M, N), dtype=np.uint8)
        for i in range(M):
            X[i, rng.permutation(N)[:k[i]]] = 1
    else:
        X = (rng.random((M, N)) < .5).astype(np.uint8)
    return X, (X.sum(1) * 2 > N).astype(np.uint8)


def correct(Xfinal, maj):
    """(R, M) bool: the final configuration is uniform and equals the majority bit."""
    N = Xfinal.shape[2]
    s = Xfinal.sum(2)
    return np.where(maj[None, :] == 1, s == N, s == 0)


def evaluate(tables, fit, probes=None):
    """Fitness of every rule on the fitness configurations, and (if probes are given) its
    behaviour vector: the block densities of every probe configuration at the PROBE_T steps."""
    R = len(tables)
    Xf, maj = fit
    X = np.broadcast_to(Xf, (R,) + Xf.shape).copy()
    if probes is not None:
        X = np.concatenate([X, np.broadcast_to(probes, (R,) + probes.shape)], axis=1)
    rec = []
    cuts = np.array_split(np.arange(N_TRAIN), BLOCKS)
    for t in range(1, T_TRAIN + 1):
        X = step(tables, X)
        if probes is not None and t in PROBE_T:
            P = X[:, Xf.shape[0]:, :].astype(float)
            rec.append(np.stack([P[..., c].mean(2) for c in cuts], axis=2))   # (R, probes, BLOCKS)
    f = correct(X[:, :Xf.shape[0], :], maj).mean(1)
    if probes is None:
        return f, None
    beh = np.stack(rec, axis=2).reshape(R, -1)      # (R, probes * len(PROBE_T) * BLOCKS)
    return f, beh


def accuracy(table, N, T, M, seed, chunk=1000):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 55]))
    X, maj = configs(rng, M, N, 'binomial')
    ok = 0
    for a in range(0, M, chunk):
        Y = X[None, a:a + chunk].copy()
        for _ in range(T):
            Y = step(table[None], Y)
        ok += int(correct(Y, maj[a:a + chunk])[0].sum())
    return ok / M


# ---- variation -----------------------------------------------------------------------------------
def random_rules(rng, n):
    lam = rng.random(n)
    return (rng.random((n, 128)) < lam[:, None]).astype(np.uint8)


def offspring(rng, A, Bp):
    """Single-point crossover of two parents and exactly two mutated bits per child."""
    n = len(A)
    cut = rng.integers(1, 128, n)
    mask = np.arange(128)[None, :] < cut[:, None]
    C = np.where(mask, A, Bp).astype(np.uint8)
    for i in range(n):
        j = rng.choice(128, 2, replace=False)
        C[i, j] ^= 1
    return C


# ---- descriptors ---------------------------------------------------------------------------------
class Descriptor:
    """A 2-D map of behaviour vectors, refitted from what the search has seen."""

    def __init__(self, mode):
        self.mode = mode
        self.learned_axis = False

    def fit(self, beh, lin_parent=None, lin_gain=None):
        mu = beh.mean(0)
        Z = beh - mu
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        d = min(PCA_DIM, len(S))
        sd = S[:d] / np.sqrt(max(len(beh) - 1, 1))
        sd = np.where(sd > 1e-9, sd, 1.0)
        self.mu, self.V, self.sd = mu, Vt[:d].T, sd
        axes = np.zeros((d, 2))
        axes[0, 0], axes[1 if d > 1 else 0, 1] = 1.0, 1.0
        self.learned_axis = False
        if self.mode == 'qd_ll' and lin_parent is not None and len(lin_gain) >= MIN_LINEAGE:
            P = self.coords(lin_parent)
            Xd = np.hstack([P, np.ones((len(P), 1))])
            reg = RIDGE * np.eye(d + 1)
            reg[d, d] = 0.0
            w = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ np.asarray(lin_gain))[:d]
            if np.linalg.norm(w) > 1e-12:
                a1 = w / np.linalg.norm(w)
                e = np.zeros(d)
                e[0] = 1.0
                a2 = e - (e @ a1) * a1
                if np.linalg.norm(a2) < 1e-9:
                    e = np.zeros(d)
                    e[1] = 1.0
                    a2 = e - (e @ a1) * a1
                axes = np.stack([a1, a2 / np.linalg.norm(a2)], axis=1)
                self.learned_axis = True
        self.axes = axes
        z = self.coords(beh) @ axes
        self.lo = np.percentile(z, 1, axis=0)
        self.hi = np.percentile(z, 99, axis=0)
        self.hi = np.where(self.hi - self.lo > 1e-9, self.hi, self.lo + 1e-9)

    def coords(self, beh):
        return ((beh - self.mu) @ self.V) / self.sd

    def cells(self, beh):
        z = self.coords(beh) @ self.axes
        c = np.floor((z - self.lo) / (self.hi - self.lo) * GRID).astype(int)
        c = np.clip(c, 0, GRID - 1)
        return c[:, 0] * GRID + c[:, 1]


# ---- one search ----------------------------------------------------------------------------------
def seed_data(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 5500]))
    fit = configs(rng, M_FIT, N_TRAIN, 'uniform')
    val = configs(rng, M_VAL, N_TRAIN, 'uniform')
    probes = np.zeros((len(PROBE_K), N_TRAIN), dtype=np.uint8)
    for i, k in enumerate(PROBE_K):
        probes[i, rng.permutation(N_TRAIN)[:k]] = 1
    return fit, val, probes


def search(arm, seed):
    fit, val, probes = seed_data(seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, ARMS.index(arm), 55]))
    qd = arm.startswith('qd')
    cost = M_FIT + (len(PROBE_K) if qd else 0)                 # configurations run per evaluation
    budget_cfg = B * M_FIT                                      # equal cell updates for every arm
    rules, fits, behs = [], [], []
    lin_p, lin_g = [], []
    used = 0
    checks, out = list(CHECKS), {}
    desc = Descriptor(arm) if qd else None
    archive = {}
    refits, learned = 0, 0

    def add(T, f, b):
        nonlocal used
        for i in range(len(T)):
            rules.append(T[i]); fits.append(float(f[i]))
            if b is not None:
                behs.append(b[i])
        used += len(T) * cost

    def rebuild():
        nonlocal refits, learned
        Bh = np.array(behs)
        if arm == 'qd_ll' and len(lin_g) >= MIN_LINEAGE:
            desc.fit(Bh, np.array(lin_p), np.array(lin_g))
        else:
            desc.fit(Bh)
        refits += 1
        learned += int(desc.learned_axis)
        archive.clear()
        cl = desc.cells(Bh)
        for i, c in enumerate(cl):
            if c not in archive or fits[i] > fits[archive[c]]:
                archive[c] = i

    def checkpoint(limit):
        order = sorted(range(len(fits)), key=lambda i: (-fits[i], i))
        seen, top = set(), []
        for i in order:
            key = rules[i].tobytes()
            if key not in seen:
                seen.add(key); top.append(i)
            if len(top) == TOP:
                break
        vf, _ = evaluate(np.array([rules[i] for i in top]), val)
        best = max(range(len(top)), key=lambda j: (vf[j], fits[top[j]], -top[j]))
        r = rules[top[best]]
        out[str(limit)] = dict(
            evaluations=len(fits), configurations_run=int(used), train_fit=fits[top[best]],
            val_acc=float(vf[best]), rule=''.join(map(str, r.tolist())),
            archive_cells=len(archive) if qd else None, refits=refits if qd else None,
            learned_refits=learned if qd else None,
            top_train=[fits[i] for i in top], top_val=[float(x) for x in vf])

    def left_evals():
        return (budget_cfg - used) // cost

    # initial population (every arm)
    n0 = min(POP, left_evals())
    T0 = random_rules(rng, n0)
    f0, b0 = evaluate(T0, fit, probes if qd else None)
    add(T0, f0, b0)
    if qd:
        rebuild()
    batch = 0
    while left_evals() > 0:
        n = int(min(BATCH, left_evals()))
        # stop exactly at the next checkpoint (in configurations of the no-probe arms)
        nxt = next((c for c in checks if c * M_FIT > used), None)
        if nxt is not None:
            n = int(min(n, max(1, (nxt * M_FIT - used + cost - 1) // cost)))
        if arm == 'rs':
            C = random_rules(rng, n); pa = pb = None
        elif arm == 'ga':
            order = sorted(range(len(fits)), key=lambda i: (-fits[i], i))
            elite = []
            seen = set()
            for i in order:
                k = rules[i].tobytes()
                if k not in seen:
                    seen.add(k); elite.append(i)
                if len(elite) == ELITE:
                    break
            pa = np.array(elite)[rng.integers(0, len(elite), n)]
            pb = np.array(elite)[rng.integers(0, len(elite), n)]
            C = offspring(rng, np.array([rules[i] for i in pa]), np.array([rules[i] for i in pb]))
        else:
            occ = np.array(sorted(archive.values()))
            pa = occ[rng.integers(0, len(occ), n)]
            pb = occ[rng.integers(0, len(occ), n)]
            C = offspring(rng, np.array([rules[i] for i in pa]), np.array([rules[i] for i in pb]))
        f, b = evaluate(C, fit, probes if qd else None)
        start = len(fits)
        add(C, f, b)
        if qd:
            for i in range(n):
                gain = float(f[i]) - .5 * (fits[pa[i]] + fits[pb[i]])
                lin_p.append(.5 * (behs[pa[i]] + behs[pb[i]]))
                lin_g.append(gain)
            cl = desc.cells(np.array(behs[start:]))
            for i, c in enumerate(cl):
                j = start + i
                if c not in archive or fits[j] > fits[archive[c]]:
                    archive[c] = j
            batch += 1
            if batch % REFIT == 0:
                rebuild()
        while checks and used >= checks[0] * M_FIT:
            checkpoint(checks.pop(0))
    while checks:
        checkpoint(checks.pop(0))
    return dict(arm=arm, seed=seed, checkpoints=out, numpy=np.__version__,
                budget_configurations=int(budget_cfg), cost_per_evaluation=cost)


def table_from(f):
    t = np.zeros(128, dtype=np.uint8)
    for idx in range(128):
        nb = [(idx >> (6 - k)) & 1 for k in range(7)]     # nb[0] = x[i-3] ... nb[6] = x[i+3]
        t[idx] = f(nb)
    return t


GKL = table_from(lambda n: int(n[3] + n[2] + n[0] >= 2) if n[3] == 0 else int(n[3] + n[4] + n[6] >= 2))
LOCAL_MAJORITY = table_from(lambda n: int(sum(n) >= 4))


def test_rule(bits):
    t = np.array([int(c) for c in bits], dtype=np.uint8)
    return dict(p149=accuracy(t, **TEST149), p599=accuracy(t, **TEST599))


def boot(d):
    rng = np.random.default_rng(BOOT_SEED)
    d = np.array(d)
    return np.quantile(rng.choice(d, (BOOT_N, len(d))).mean(1), [.025, .975]).tolist()


def summary():
    runs = {(a, s): json.loads((RAW / f'run_{a}_{s}.json').read_text()) for a in ARMS for s in SEEDS}
    refs = json.loads((RAW / 'refs.json').read_text())
    tab = {}
    for c in map(str, CHECKS):
        tab[c] = {a: [runs[(a, s)]['test'][c]['p149'] for s in SEEDS] for a in ARMS}
    fin = str(CHECKS[-1])
    p599 = {a: [runs[(a, s)]['test'][fin]['p599'] for s in SEEDS] for a in ARMS}
    mean = {c: {a: float(np.mean(v)) for a, v in tab[c].items()} for c in tab}
    d_ga = [x - y for x, y in zip(tab[fin]['qd_ll'], tab[fin]['ga'])]
    d_pca = [x - y for x, y in zip(tab[fin]['qd_ll'], tab[fin]['qd_pca'])]
    ci_ga, ci_pca = boot(d_ga), boot(d_pca)
    wins_ga = sum(x >= y for x, y in zip(tab[fin]['qd_ll'], tab[fin]['ga']))
    G1 = bool(np.mean(d_ga) >= .02 and ci_ga[0] > 0 and wins_ga >= 7)
    G2 = bool(np.mean(d_pca) >= .01 and ci_pca[0] > 0)
    scaling = {c: float(np.mean([x - y for x, y in zip(tab[c]['qd_ll'], tab[c]['ga'])])) for c in tab}
    learned = [runs[('qd_ll', s)]['checkpoints'][fin]['learned_refits'] for s in SEEDS]
    refits = [runs[('qd_ll', s)]['checkpoints'][fin]['refits'] for s in SEEDS]
    out = dict(
        mean_p149=mean, mean_p599={a: float(np.mean(v)) for a, v in p599.items()},
        per_seed_p149=tab, per_seed_p599=p599,
        qd_ll_minus_ga=dict(mean=float(np.mean(d_ga)), ci=ci_ga, wins=wins_ga),
        qd_ll_minus_qd_pca=dict(mean=float(np.mean(d_pca)), ci=ci_pca,
                                wins=sum(x >= y for x, y in zip(tab[fin]['qd_ll'], tab[fin]['qd_pca']))),
        scaling_qd_ll_minus_ga=scaling,
        gates=dict(G1_beats_ga=G1, G2_beats_unsupervised_axes=G2, passed=bool(G1 and G2)),
        references=refs,
        qd_ll_learned_refits=learned, qd_ll_refits=refits,
        mean_val_acc={a: float(np.mean([runs[(a, s)]['checkpoints'][fin]['val_acc'] for s in SEEDS])) for a in ARMS},
        mean_train_fit={a: float(np.mean([runs[(a, s)]['checkpoints'][fin]['train_fit'] for s in SEEDS])) for a in ARMS},
        archive_cells={a: [runs[(a, s)]['checkpoints'][fin]['archive_cells'] for s in SEEDS] for a in ARMS if a.startswith('qd')},
        configurations_run={a: [runs[(a, s)]['checkpoints'][fin]['configurations_run'] for s in SEEDS] for a in ARMS})
    dump(RAW / 'summary.json', out)
    print(json.dumps(out['gates']), json.dumps(mean[fin]), json.dumps(out['qd_ll_minus_ga']))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'run':
        arm, seed = sys.argv[2], int(sys.argv[3])
        d = Path(sys.argv[4]) if len(sys.argv) > 4 else RAW
        d.mkdir(exist_ok=True)
        res = search(arm, seed)
        res['test'] = {}
        for c, cp in res['checkpoints'].items():
            if c == str(CHECKS[-1]):
                res['test'][c] = test_rule(cp['rule'])
            else:
                t = np.array([int(x) for x in cp['rule']], dtype=np.uint8)
                res['test'][c] = dict(p149=accuracy(t, **TEST149))
        dump(d / f'run_{arm}_{seed}.json', res)
        print(arm, seed, 'done')
    elif mode == 'refs':
        d = Path(sys.argv[2]) if len(sys.argv) > 2 else RAW
        d.mkdir(exist_ok=True)
        dump(d / 'refs.json', {'gkl': test_rule(''.join(map(str, GKL.tolist()))),
                               'local_majority': test_rule(''.join(map(str, LOCAL_MAJORITY.tolist())))})
        print('refs done')
    elif mode == 'summary':
        summary()
    else:
        sys.exit('unknown mode')
