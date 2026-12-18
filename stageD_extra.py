"""Stage D: non-linear (restricted cubic spline) and interaction ridge models, EPP/EPV, Monte Carlo SHAP for the SVM,
local explanations. Everything tuned inside the resampling loops."""
import json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.base import BaseEstimator, TransformerMixin
from common import *
from samplesize import required, max_params, max_r2cs


class RCS(BaseEstimator, TransformerMixin):
    """Harrell restricted cubic spline, 4 knots at the 5th, 35th, 65th, 95th percentiles of the TRAINING data.
    Each variable gives 3 columns: the linear term and 2 non-linear terms."""
    def fit(self, X, y=None):
        self.k_ = np.percentile(X, [5, 35, 65, 95], axis=0)
        return self
    def transform(self, X):
        out = []
        for j in range(X.shape[1]):
            t = self.k_[:, j]; x = X[:, j]; cols = [x]
            d = lambda a, b: (t[-1] - t[b]) if False else None
            pos = lambda u: np.maximum(u, 0) ** 3
            for i in range(len(t) - 2):
                c = (pos(x - t[i]) - pos(x - t[-2]) * (t[-1] - t[i]) / (t[-1] - t[-2])
                     + pos(x - t[-1]) * (t[-2] - t[i]) / (t[-1] - t[-2])) / (t[-1] - t[0]) ** 2
                cols.append(c)
            out += cols
        return np.column_stack(out)


class Inter(BaseEstimator, TransformerMixin):
    """Main effects plus all pairwise products of the (standardised) predictors."""
    def fit(self, X, y=None):
        self.m_, self.s_ = X.mean(0), X.std(0); return self
    def transform(self, X):
        Z = (X - self.m_) / self.s_; p = Z.shape[1]
        prod = [Z[:, i] * Z[:, j] for i in range(p) for j in range(i + 1, p)]
        return np.column_stack([X] + prod)


def ridge_with(tr):
    return make_pipeline(tr, StandardScaler(), LogisticRegressionCV(Cs=CS, cv=inner_cv(), l1_ratios=(0.0,), scoring='neg_log_loss', max_iter=5000))

if __name__ == '__main__':
    X, y = load_data(); Xf = X.iloc[:, :10].values
    R = 3; res = {}; oofx = {}
    for name, tr in [('ridge_rcs', RCS()), ('ridge_inter', Inter())]:
        P = np.zeros((R, len(y))); t0 = time.time()
        for r in range(R):
            for a, b in StratifiedKFold(10, shuffle=True, random_state=100 + r).split(Xf, y):
                P[r, b] = ridge_with(tr).fit(Xf[a], y[a]).predict_proba(Xf[b])[:, 1]
        oofx[name] = P; print(name, round(time.time() - t0), 's', flush=True)
    np.savez('oof_extra.npz', **oofx)
    # CV table with bootstrap CIs (same approach as Stage C)
    rng = np.random.default_rng(7); rows = []
    for name, P in oofx.items():
        pbar = P.mean(0); per = pd.DataFrame([perf(y, P[r]) for r in range(R)]).mean()
        bs = pd.DataFrame([perf(y[i], pbar[i]) for i in [rng.integers(0, len(y), len(y)) for _ in range(1000)] if y[i].min() != y[i].max()])
        r_ = dict(model=name)
        for k in ('auroc', 'auprc', 'brier', 'scaled_brier', 'slope', 'intercept', 'oe'):
            lo, hi = np.percentile(bs[k], [2.5, 97.5]); r_[k] = per[k]; r_[k + '_lo'] = lo; r_[k + '_hi'] = hi
        rows.append(r_)
    pd.DataFrame(rows).to_csv('cv_extra.csv', index=False)
    print(pd.DataFrame(rows)[['model', 'auroc', 'brier', 'slope']].round(3))
    # parameter counts and EPP/EPV
    phi = y.mean(); ev = int(y.sum())
    cols = {'ridge10 (linear)': 10, 'ridge_rcs': RCS().fit(Xf).transform(Xf).shape[1], 'ridge_inter': Inter().fit(Xf).transform(Xf).shape[1], 'ridge30 (all 30 features)': 30}
    out = []
    for k, P_ in cols.items():
        out.append(dict(model=k, params=P_, epp=ev / P_, n_req_conservative=required(P_, phi, 0.15 * max_r2cs(phi))['final'],
                        n_req_literature=required(P_, phi, 0.5864269285223298)['final']))
    pd.DataFrame(out).to_csv('table_epp.csv', index=False); print(pd.DataFrame(out).round(1))
