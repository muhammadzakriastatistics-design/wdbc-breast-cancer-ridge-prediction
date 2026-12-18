"""Stage B: bootstrap optimism correction (Box 2 of Efthimiou et al. 2024), B = 1000.
Every development step (scaling, tuning of the penalty) is repeated in every bootstrap sample."""
import time, json, warnings
import numpy as np
warnings.filterwarnings('ignore')
from common import *

B = 1000
MODELS = ['unpenalised', 'ridge', 'lasso', 'enet']
X, y = load_data()
res = {}
t0 = time.time()
for m in MODELS:
    Xm = columns_for(m, X)
    full = make_model(m).fit(Xm, y)
    app = perf(y, full.predict_proba(Xm)[:, 1])
    rng = np.random.default_rng(2024)
    opt = {k: [] for k in ('auroc', 'brier', 'slope', 'intercept', 'auprc')}
    for b in range(B):
        idx = rng.integers(0, len(y), len(y))
        mb = make_model(m).fit(Xm[idx], y[idx])
        pb = perf(y[idx], mb.predict_proba(Xm[idx])[:, 1])
        po = perf(y, mb.predict_proba(Xm)[:, 1])
        for k in opt:
            opt[k].append(pb[k] - po[k])
        if (b + 1) % 100 == 0:
            print(m, b + 1, round(time.time() - t0), 's', flush=True)
    res[m] = dict(apparent=app,
                  optimism={k: float(np.mean(v)) for k, v in opt.items()},
                  optimism_sd={k: float(np.std(v)) for k, v in opt.items()},
                  corrected={k: float(app[k] - np.mean(v)) for k, v in opt.items()})
    np.savez('boot_optimism_%s.npz' % m, **{k: np.array(v) for k, v in opt.items()})
    json.dump(res, open('bootstrap_results.json', 'w'), indent=1)
print('ALL DONE', flush=True)
