"""Shared code: data, models, metrics. Seeds fixed for reproducibility."""
import numpy as np, pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

EPS = 1e-4
CS = np.logspace(-2, 1.5, 15)


def load_data():
    d = load_breast_cancer(as_frame=True)
    X = d.data.copy()
    X.columns = [c for c in d.feature_names]
    y = (1 - d.target.values).astype(int)  # 1 = malignant (sklearn codes 0 = malignant)
    return X, y


def inner_cv():
    return StratifiedKFold(5, shuffle=True, random_state=0)


def lr_cv(l1_ratios, solver):
    kw = dict(Cs=CS, cv=inner_cv(), l1_ratios=l1_ratios, scoring='neg_log_loss', max_iter=5000)
    if solver == 'saga':
        kw.update(solver='saga', tol=1e-3)
    elif solver == 'liblinear':
        kw.update(solver='liblinear')
    return make_pipeline(StandardScaler(), LogisticRegressionCV(**kw))


def make_model(name):
    if name in ('unpenalised', 'benchmark_size'):
        return make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=5000))
    if name.startswith('lasso'):
        return lr_cv((1.0,), 'liblinear')
    if name.startswith('ridge'):
        return lr_cv((0.0,), None)
    if name.startswith('enet'):
        return lr_cv((0.2, 0.5, 0.8), 'saga')
    if name == 'rf':
        return GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=1, n_jobs=1),
                            {'max_depth': [3, 6, None], 'min_samples_leaf': [1, 3, 5]},
                            cv=inner_cv(), scoring='neg_log_loss')
    if name == 'hgb':
        return GridSearchCV(HistGradientBoostingClassifier(random_state=1),
                            {'learning_rate': [0.03, 0.1], 'max_depth': [2, 3], 'max_iter': [100, 300],
                             'l2_regularization': [1.0]}, cv=inner_cv(), scoring='neg_log_loss')
    if name == 'svm':
        return make_pipeline(StandardScaler(), GridSearchCV(
            SVC(kernel='rbf', probability=True, random_state=1),
            {'C': [0.1, 1, 10], 'gamma': [0.01, 0.03, 0.1]}, cv=inner_cv(), scoring='neg_log_loss'))
    raise ValueError(name)


def columns_for(name, X):
    if name == 'benchmark_size':
        return X[['mean radius']].values
    if name.endswith('30'):
        return X.values
    return X.iloc[:, :10].values  # 10 pre-specified 'mean' features


# ---------- metrics ----------
def clip(p):
    return np.clip(p, EPS, 1 - EPS)


def cal_slope(y, p):
    lp = logit(clip(p)).reshape(-1, 1)
    return LogisticRegression(C=np.inf, max_iter=2000).fit(lp, y).coef_[0, 0]


def cal_intercept(y, p):
    lp = logit(clip(p))
    return brentq(lambda a: np.sum(y - expit(a + lp)), -30, 30)


def perf(y, p):
    prev = y.mean()
    b = brier_score_loss(y, p)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), brier=b,
                scaled_brier=1 - b / (prev * (1 - prev)), slope=cal_slope(y, p),
                intercept=cal_intercept(y, p), oe=y.mean() / p.mean())


def loess(x, y, xout, span=0.75):
    n = len(x)
    k = int(np.ceil(span * n))
    out = []
    for x0 in xout:
        d = np.abs(x - x0)
        idx = np.argpartition(d, k - 1)[:k]
        h = d[idx].max()
        w = (1 - (d[idx] / h) ** 3) ** 3 if h > 0 else np.ones(k)
        sw = np.sqrt(w)
        A = np.vstack([np.ones(k), x[idx] - x0]).T
        beta = np.linalg.lstsq(A * sw[:, None], y[idx] * sw, rcond=None)[0]
        out.append(beta[0])
    return np.clip(np.array(out), 0, 1)


def net_benefit(y, p, thr):
    n = len(y)
    nb = []
    for t in thr:
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        nb.append(tp / n - fp / n * t / (1 - t))
    return np.array(nb)


def nb_all(y, thr):
    prev = y.mean()
    return prev - (1 - prev) * thr / (1 - thr)
