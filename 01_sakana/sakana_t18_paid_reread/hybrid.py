"""Adapter using upstream Sakana AI components, not a reimplementation."""
import hashlib
import importlib
import sys
import types
from pathlib import Path
from contextlib import contextmanager
import torch
from torch import nn

EXPECTED = {
    'cmm': {'models/cells/cmm.py':'19acfff8399bf545793b3a074100a7b71cf68e09',
            'models/cells/ctm.py':'3d3294d7189df1dfe6fddd929e5b3232c373892d',
            'models/cells/base.py':'4b4ab0792c441d076328ba7e89f2ad9e68eabbc0',
            'models/cells/utils.py':'4d6d7b7bd00c4fe66794989f61322b326b46117e'},
    'plastic': {'models/cells/ctm.py':'53618d4ed050fad7f37e0c418ea6b4c61b461f6a',
                'models/cells/base.py':'a749d41b9b3f2ca55198e6b6bc8f7abc89d080d0'},
}

def blob_sha(path):
    b = path.read_bytes()
    return hashlib.sha1(f'blob {len(b)}\0'.encode() + b).hexdigest()

def verify(root, kind):
    for path, expected in EXPECTED[kind].items():
        actual = blob_sha(root / path)
        if actual != expected:
            raise RuntimeError(f'Upstream source changed: {kind}/{path}: {actual}; expected {expected}. Review before running.')

@contextmanager
def isolated_models(root):
    """Only use this during single-threaded initialization; both projects use `models`."""
    old = {k:v for k,v in sys.modules.items() if k == 'models' or k.startswith('models.')}
    for k in old: del sys.modules[k]
    try:
        for name, folder in [('models', root/'models'), ('models.cells', root/'models'/'cells')]:
            m = types.ModuleType(name)
            m.__path__ = [str(folder)]
            m.__package__ = name
            sys.modules[name] = m
        yield
    finally:
        for k in list(sys.modules):
            if k == 'models' or k.startswith('models.'): del sys.modules[k]
        sys.modules.update(old)

def load_upstream(cmm_root, plastic_root):
    cmm_root, plastic_root = Path(cmm_root).resolve(), Path(plastic_root).resolve()
    verify(cmm_root, 'cmm'); verify(plastic_root, 'plastic')
    with isolated_models(cmm_root):
        memory = importlib.import_module('models.cells.cmm').MemoryUpdater
    with isolated_models(plastic_root):
        plastic = importlib.import_module('models.cells.ctm').ContinuousThoughtMachineCell
    return memory, plastic

def make_hybrid(memory_cls, plastic_cls):
    class Hybrid(plastic_cls):
        def __init__(self, d_input, d_model, memory_length, slots=4, heads=2,
                     use_ltm=True, use_plastic=True, dropout=0.0):
            # Keep full synchronization state in every arm; only plastic feedback differs.
            super().__init__(d_input, d_model, memory_length, dropout, plastic=True)
            self.memory_updater = memory_cls(d_model, num_ltm_tokens=slots,
                num_stm_tokens=memory_length, num_layers=1, num_heads=heads, dropout=dropout)
            self.start_ltm = nn.Parameter(torch.randn(slots, d_model)*0.01)
            self.use_ltm, self.use_plastic = use_ltm, use_plastic
            # Official CMM ablation: retain STM attention but exclude LTM tokens.
            self.memory_updater.exclude_ltm_tokens = not use_ltm

        def initialize_state(self):
            return (*super().initialize_state(), self.start_ltm.unsqueeze(0))

        def forward(self, input, state):
            B = input.shape[0]
            z, trace, alpha, beta, sync, ltm = self._expand_state(state, B)
            pre = self.synapses(torch.cat((input, self.dropout(z)), dim=-1),
                weights_plastic=sync.reshape(B,self.d_model,self.d_model) if self.use_plastic else None)
            trace = torch.cat((trace[:,:,1:],pre.unsqueeze(-1)), dim=-1)
            # CMM returns transformed STM for NLMs but carries the raw trace forward.
            stm_out, ltm = self.memory_updater(trace.transpose(1,2), ltm)
            z = self.nlms(stm_out.transpose(1,2))
            sync, alpha, beta = self.synchronizer(z, alpha, beta)
            return sync[:,:self.d_model], (z,trace,alpha,beta,sync,ltm)
    return Hybrid
