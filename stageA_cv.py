"""Stage A: repeated nested 10-fold cross-validation (all preprocessing + tuning inside folds)."""
import sys, time, json, warnings
import numpy as np
warnings.filterwarnings('ignore')
from common import *

R = 3
MODELS = ['benchmark_size', 'unpenalised', 'ridge', 'lasso', 'enet', 'rf', 'hgb', 'svm',
          'ridge30', 'lasso30', 'enet30']
X, y = load_data()
oof = {m: np.zeros((R, len(y))) for m in MODELS}
t0 = time.time()
for m in MODELS:
    Xm = columns_for(m, X)
    for r in range(R):
        skf = StratifiedKFold(10, shuffle=True, random_state=100 + r)
        for tr, te in skf.split(Xm, y):
            mod = make_model(m).fit(Xm[tr], y[tr])
            oof[m][r, te] = mod.predict_proba(Xm[te])[:, 1]
    print(m, 'done', round(time.time() - t0), 's', flush=True)
    np.savez('oof_predictions.npz', **oof)
print('ALL DONE', flush=True)
