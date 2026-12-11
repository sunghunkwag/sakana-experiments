"""T54: selection-signal ladder and gate ceiling on the unchanged T53 fixture.

Usage: python t54.py {oracle|dev|audit|replay|bridge} [outdir]
  oracle  expected true loss of every recipe per phase (65,536 disjoint worlds each)
  dev     dev-fixed recipe and T53 headroom rule per menu (seeds 1227-1229)
  audit   8 cells (4 selection signals x 2 menus) x 24 audit seeds (1231-1254)
  replay  seed 1231, every cell, into outdir (byte comparison in reproduce.sh)
  bridge  p1 x m13 on T53's audit seeds 1221-1226, written in T53's raw format
"""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'
T53_RAW = HERE.parent / 'sakana_t53_calibration_choice' / 'raw'

R13 = ['skip'] + [i + j for i, j in itertools.product('NSRC', 'dbg')]
R16 = R13 + ['Ad', 'Ab', 'Ag']
MENUS = {'m13': R13, 'm16': R16}
SIGNALS = ['p1', 'p8', 'p8u', 'orc']
DEPLOYABLE = ['p1', 'p8', 'p8u']
CELLS = [f'{g}_{m}' for m in MENUS for g in SIGNALS]
ARMS = ['carry', 'formula', 'wipe', 'random']
COMPARATORS = ['wipe', 'formula', 'random', 'fixed']
CONTROLS = ['Nd', 'Sd', 'Rd', 'Cd', 'skip', 'anchor', 'unadjusted',
            'faithful_sign', 'faithful_cue', 'oracle']
T53_KEYS = R13 + ['anchor', 'unadjusted', 'faithful_sign', 'faithful_cue', 'oracle']
DEV_SEEDS = list(range(1227, 1230))
AUDIT_SEEDS = list(range(1231, 1255))
T53_SEEDS = list(range(1221, 1227))
BLIND = list(range(1, 8))
EXTRA_SUPPORT = list(range(8, 15))
ORACLE_BASE, ORACLE_N, ORACLE_I = 880000, 65536, 99
BOOT_SEED, BOOT_N = 5419, 10000
MIN_WINS = 20  # of 24 audit seeds; T53's 5/6 rule scaled


def dump(p, x):
    p.write_text(json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + '\n')


def world(s, g, i):
    # T53's generator, copied verbatim. Additions after T53's last draw only:
    # an unbiased proxy from the same noise draw, and anchor-source recipes A*.
    a = np.random.default_rng(np.random.SeedSequence([s, g, i, 53])); stage = g // 6
    y = a.choice([-1, 1]) * a.uniform(.5, 1.5)
    sign = 1 if stage == 0 else -1 if stage == 1 else a.choice([-1, 1])
    bias = a.choice([-1, 1]) * a.uniform(.72, 1.17) if sign == 1 else a.uniform(-.16, .16)
    mode = (sign < 0) != (a.random() < [.08, .08, .17, .29][stage])
    x = sign * y + bias + a.normal(0, .22); an = y + a.normal(0, .64)
    repeat = sign * y + bias + a.normal(0, .22)
    e0, e1 = a.normal(0, .16, 2)
    n = bias + e0; z = sign + bias + e1
    hc = a.random() < (.78 if stage == 3 else 0)
    # Identical latent data; alter only the calibration channel.
    n_obs = -bias + e0 if hc else n
    z_obs = -sign - bias + e1 if hc else z

    def signed(e): return 1 if e >= 0 else -1

    def after(v): return signed(v) * x
    vals = {'N': x - n_obs, 'S': after(z_obs), 'R': (x + repeat) / 2}
    vals['C'] = vals['S' if mode else 'N']
    est = {k + c: (v if c == 'd' else .5 * (v + an) if c == 'b' else an if abs(v - an) > 1 else v)
           for k, v in vals.items() for c in 'dbg'}
    est.update(skip=0., anchor=an, unadjusted=x, faithful_sign=after(z),
               faithful_cue=after(z) if mode else x - n, oracle=sign * (x - bias))
    noise = a.normal(0, .34)
    q = y + noise + (.30 * (x - y) if stage == 3 else 0)  # T53 proxy, biased late
    qu = y + noise                                       # same draw, bias removed
    est.update(Ad=an, Ab=an, Ag=an)
    return ({k: float((v - y) ** 2) for k, v in est.items()},
            {k: float((v - q) ** 2) for k, v in est.items()},
            {k: float((v - qu) ** 2) for k, v in est.items()}, int(hc))


def adj(p, menu):
    if p == 'skip':
        return [k for k in menu if k[1:] == 'd']
    return ['skip'] + [k for k in menu[1:] if sum(a != b for a, b in zip(k, p)) == 1]


def worlds(s, support=True):
    idx = [0] + BLIND + (EXTRA_SUPPORT if support else [])
    return [{i: world(s, g, i) for i in idx} for g in range(24)]


def blind_avg(W):
    out = []
    for wg in W:
        ds = [wg[i] for i in BLIND]
        out.append({k: float(np.mean([w[0][k] for w in ds])) for k in ds[0][0]})
    return out


def score(sig, g, W, table, menu):
    if sig == 'p1':
        return W[g][0][1]
    if sig == 'orc':
        return table[str(g // 6)]
    col = 1 if sig == 'p8' else 2
    sup = [W[g][i] for i in [0] + EXTRA_SUPPORT]
    return {k: float(np.mean([w[col][k] for w in sup])) for k in menu}


def run(s, sig, menu_name, W, avg, table, t53fmt=False):
    menu = MENUS[menu_name]
    rng = np.random.default_rng(np.random.SeedSequence([s, 537]))
    par = dict.fromkeys(ARMS, 'Cb'); credit = dict.fromkeys(menu, 0.)
    out = []
    for g in range(24):
        q = score(sig, g, W, table, menu); av = avg[g]
        rr = list(rng.permutation(menu)); j = dict(zip(menu, rng.uniform(-.08, .08, len(menu))))
        picks = {}
        for k in ARMS:
            p = par[k]; ls = adj(p, menu)
            c = max(ls, key=lambda z: credit[z] + j[z]) if k == 'carry' else next(z for z in rr if z in ls)
            cand = rr[:3] if k == 'random' else [p, c, next(z for z in rr if z != p and z != c)]
            best = min(cand, key=q.get)
            if k in ('carry', 'formula'):
                par[k] = best
            if k == 'carry':
                for z in cand:
                    credit[z] = .73 * credit[z] + .27 * (q['Cb'] - q[z])
            picks[k] = [p, cand, best, sum(av[z] >= av[p] for z in cand if z != p)]
            if not t53fmt:
                picks[k].append([float(q[z]) for z in cand])
        out.append(picks)
    return out


def oracle(out):
    keys = sorted(world(ORACLE_BASE, 0, ORACLE_I)[0])
    mean, se, se_diff_late = {}, {}, {}
    for st in range(4):
        arr = np.array([[w[k] for k in keys] for w in
                        (world(ORACLE_BASE + jj, 6 * st, ORACLE_I)[0] for jj in range(ORACLE_N))])
        mean[str(st)] = {k: float(v) for k, v in zip(keys, arr.mean(0))}
        se[str(st)] = {k: float(v) for k, v in zip(keys, arr.std(0, ddof=1) / np.sqrt(ORACLE_N))}
        if st == 3:
            for a_i, a_k in enumerate(keys):
                d = arr - arr[:, [a_i]]
                se_diff_late[a_k] = {k: float(v) for k, v in zip(keys, d.std(0, ddof=1) / np.sqrt(ORACLE_N))}
    dump(out / 'oracle.json', dict(n_per_phase=ORACLE_N, seeds=[ORACLE_BASE, ORACLE_BASE + ORACLE_N - 1],
                                   world_index=ORACLE_I, mean=mean, se=se, se_diff_late=se_diff_late))
    print(json.dumps({st: {k: round(mean[st][k], 4) for k in R16} for st in mean}))


def dev(out):
    rows = {s: blind_avg(worlds(s, support=False)) for s in DEV_SEEDS}
    z = [x for s in DEV_SEEDS for x in rows[s]]
    res = {}
    for m, menu in MENUS.items():
        f = min(menu, key=lambda k: np.mean([x[k] for x in z]))
        h = 1 - np.mean([min(x[k] for k in menu) for x in z]) / np.mean([x[f] for x in z])
        res[m] = dict(fixed=f, headroom=float(h))
    dump(out / 'dev.json', dict(menus=res, seeds=DEV_SEEDS, blind=rows))
    print(json.dumps(res))


def seed_record(s, table):
    W = worlds(s); avg = blind_avg(W)
    pick = {f'{g}_{m}': run(s, g, m, W, avg, table) for m in MENUS for g in SIGNALS}
    return dict(loss=avg, mismatch=[sum(W[g][i][3] for i in BLIND) for g in range(24)], pick=pick)


def phase(recs, cell, ph, f, pbest):
    z = [(r['loss'][g], r['pick'][cell][g]) for r in recs for g in range(ph * 6, ph * 6 + 6)]
    d = {k: float(np.mean([L[P[k][2]] for L, P in z])) for k in ARMS}
    d.update({k: float(np.mean([L[k] for L, _ in z])) for k in CONTROLS})
    d['fixed'] = float(np.mean([L[f] for L, _ in z]))
    d['phase_best'] = float(np.mean([L[pbest[ph]] for L, _ in z]))
    return d


def boot(delta):
    rng = np.random.default_rng(BOOT_SEED)
    return np.quantile(rng.choice(np.array(delta), (BOOT_N, len(delta))).mean(1), [.025, .975]).tolist()


def cell_summary(recs, cell, f, pbest):
    phases = [phase(recs, cell, i, f, pbest) for i in range(4)]
    per = [phase([r], cell, 3, f, pbest) for r in recs]
    rel = {k: 1 - phases[3]['carry'] / phases[3][k] for k in COMPARATORS + ['anchor', 'phase_best']}
    growth = rel['wipe'] - (1 - phases[0]['carry'] / phases[0]['wipe'])
    wins = {k: sum(x['carry'] < x[k] for x in per) for k in COMPARATORS + ['anchor']}
    joint = sum(all(x['carry'] < x[k] for k in COMPARATORS) for x in per)
    ci = {k: boot([x[k] - x['carry'] for x in per]) for k in ['wipe', 'formula']}
    test = {k: bool(rel[k] >= .05 and wins[k] >= MIN_WINS and ci[k][0] > 0) for k in ['wipe', 'formula']}
    late_picks = Counter(str(r['pick'][cell][g]['carry'][2]) for r in recs for g in range(18, 24))
    return dict(
        phases=phases, late_rel=rel, growth=growth, wins=wins, joint=joint, ci_abs=ci,
        signal_test=test['wipe'], credit_test=test['formula'],
        meta_gate=bool(joint >= MIN_WINS and min(rel[k] for k in COMPARATORS) >= .05 and growth >= .03),
        late_carry_picks=dict(sorted(late_picks.items())),
        edited=sum(r['pick'][cell][g]['carry'][0] != r['pick'][cell][g]['carry'][2] for r in recs for g in range(24)),
        failed=sum(r['pick'][cell][g]['carry'][3] for r in recs for g in range(24)))


def summarize(recs, table, devr):
    late = table['3']
    out = dict(cells={}, dev=devr)
    ceil = {}
    for m, menu in MENUS.items():
        f = devr[m]['fixed']
        pbest = [min(menu, key=lambda k, st=st: table[str(st)][k]) for st in range(4)]
        b = pbest[3]
        ceil[m] = dict(fixed=f, late_best=b, late_fixed=late[f], late_min=late[b],
                       ceiling=1 - late[b] / late[f], phase_best=pbest)
        for g in SIGNALS:
            out['cells'][f'{g}_{m}'] = cell_summary(recs, f'{g}_{m}', f, pbest)
    c = out['cells']
    G2 = c['orc_m13']['signal_test']
    G3 = c['p8u_m13']['signal_test'] and not c['p1_m13']['signal_test']
    if not G2:
        label = 'mechanism-bound'
    elif c['p1_m13']['signal_test']:
        label = 'power-bound'
    elif c['p8u_m13']['signal_test']:
        label = 'signal-bound (noise suffices)' if c['p8_m13']['signal_test'] else 'signal-bound (late proxy bias binds)'
    else:
        label = 'signal-bound beyond eight unbiased support worlds'
    out['ceiling'] = ceil
    out['gates'] = dict(
        G1_ceiling=bool(ceil['m13']['ceiling'] < .05 and ceil['m16']['ceiling'] >= .05),
        G2_positive_control=bool(G2), G3_ladder=bool(G3), G4_credit=bool(c['orc_m13']['credit_test']),
        classification=label,
        promotion_primary_p8u_m16=bool(c['p8u_m16']['meta_gate']),
        promotion_deployable_cells=[k for k in CELLS if k.split('_')[0] in DEPLOYABLE and c[k]['meta_gate']])
    n = len(recs)
    out['counts'] = dict(
        audit_seeds=n, blind_worlds=n * 24 * len(BLIND), late_blind_worlds=n * 6 * len(BLIND),
        support_worlds_p1=n * 24, support_worlds_p8_p8u=n * 24 * (1 + len(EXTRA_SUPPORT)),
        support_worlds_orc=0,
        candidate_scores_per_cell=n * 24 * len(ARMS) * 3,
        late_unfaithful_blind=sum(sum(r['mismatch'][18:]) for r in recs),
        oracle_worlds=4 * ORACLE_N)
    out['numpy'] = np.__version__
    return out


if __name__ == '__main__':
    m = sys.argv[1]; d = Path(sys.argv[2]) if len(sys.argv) > 2 else RAW; d.mkdir(exist_ok=True)
    if m == 'oracle':
        oracle(d)
    elif m == 'dev':
        dev(d)
    elif m == 'bridge':
        for s in T53_SEEDS:
            W = worlds(s, support=False); avg = blind_avg(W)
            picks = run(s, 'p1', 'm13', W, avg, None, t53fmt=True)
            rows = [dict(loss={k: avg[g][k] for k in T53_KEYS}, pick=picks[g],
                         mismatch=sum(W[g][i][3] for i in BLIND)) for g in range(24)]
            dump(d / f'{s}.json', rows)
            same = (d / f'{s}.json').read_bytes() == (T53_RAW / f'{s}.json').read_bytes()
            print(s, 'identical to T53 raw' if same else 'DIFFERS from T53 raw')
    elif m in ('audit', 'replay'):
        table = json.loads((RAW / 'oracle.json').read_text())['mean']
        devr = json.loads((RAW / 'dev.json').read_text())['menus']
        assert all(devr[k]['headroom'] >= .05 for k in MENUS), 'dev headroom rule failed; audit not opened'
        recs = []
        for s in ([AUDIT_SEEDS[0]] if m == 'replay' else AUDIT_SEEDS):
            r = seed_record(s, table); recs.append(r); dump(d / f'{s}.json', r)
        if m == 'audit':
            out = summarize(recs, table, devr); dump(d / 'summary.json', out)
            print(json.dumps(out['gates'])); print(json.dumps(out['ceiling']))
    else:
        sys.exit('unknown mode')
