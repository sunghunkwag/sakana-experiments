# Descriptive extra control: export the latest generation's rule even for wipe.
from t21 import fixture,train
from pathlib import Path
from statistics import mean
import json
rs=[json.loads(x.read_text()) for x in sorted(Path('raw').glob('*.json'))]
v=[train(r['trace'][-1]['wipe']['rule'],fixture(r['seed'],100,9))[1] for r in rs]
print(json.dumps({'last_exported_wipe_rule':v,'mean':mean(v)}))
