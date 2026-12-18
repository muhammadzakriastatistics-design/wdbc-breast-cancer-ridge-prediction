"""Stage F: Monte Carlo SHAP for random forest and gradient boosting (final models fitted on all data); ROC curves with 95% bootstrap bands."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
warnings.filterwarnings('ignore')
from common import *
from shaplib import mc_shap
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black'})
X, y = load_data(); Xf = X.iloc[:, :10]; A = Xf.values; n = len(y)
names = [c.replace('mean ', '') for c in Xf.columns]
Z = (A - A.mean(0)) / A.std(0)
lo = lambda m: (lambda M: logit(clip(m.predict_proba(M)[:, 1])))
out = {}; SH = {}
for key, nm, seedv, M in (('rf', 'Random forest', 2, 60), ('hgb', 'Gradient boosting', 3, 150)):
    mod = make_model(key).fit(A, y); SH[key] = mc_shap(lo(mod), A, M=M, seed=seedv); np.save('shap_%s.npy' % key, SH[key])
    out[key] = dict(params={k: (float(v) if v is not None else None) for k, v in mod.best_params_.items()}, mean_abs=list(np.abs(SH[key]).mean(0)))
    print(key, mod.best_params_, np.round(np.abs(SH[key]).mean(0), 2), flush=True)
json.dump(dict(out=out, names=names), open('shap_ml.json', 'w'), indent=1)
# ---- summary plots (two models)
fig, axs = plt.subplots(2, 2, figsize=(10.5, 8.2), gridspec_kw={'width_ratios': [1.6, 1]})
jr = np.random.default_rng(1)
for r, (key, nm, colr) in enumerate((('rf', 'Random forest', '#d95f02'), ('hgb', 'Gradient boosting', '#1b9e77'))):
    S = SH[key]; order = np.argsort(np.abs(S).mean(0))
    for k, j in enumerate(order):
        v = Z[:, j]; c = np.clip((v - np.percentile(v, 2)) / (np.percentile(v, 98) - np.percentile(v, 2) + 1e-9), 0, 1)
        sca = axs[r, 0].scatter(S[:, j], k + jr.uniform(-0.28, 0.28, n), c=c, cmap='coolwarm', s=7, alpha=0.8)
    axs[r, 0].set_yticks(range(10)); axs[r, 0].set_yticklabels([names[j] for j in order]); axs[r, 0].axvline(0, color='black', lw=0.8)
    axs[r, 0].set_title(nm, fontsize=11); axs[r, 0].set_xlabel('SHAP value (effect on log-odds of malignancy)')
    plt.colorbar(sca, ax=axs[r, 0], label='Feature value (low to high)', shrink=0.7)
    axs[r, 1].barh(range(10), np.abs(S).mean(0)[order], color=colr); axs[r, 1].set_yticks(range(10)); axs[r, 1].set_yticklabels([]); axs[r, 1].set_xlabel('Mean |SHAP value|')
fig.tight_layout(); fig.savefig('fig_shap_ml.png', dpi=300, bbox_inches='tight'); plt.close()
# ---- dependence plots (3 strongest features by ridge, same as before)
top = list(np.argsort(-np.abs(np.load('shap_values.npy')).mean(0))[:3])
fig, axs = plt.subplots(2, 3, figsize=(10.5, 6), sharey='row')
for r, (key, nm) in enumerate((('rf', 'Random forest'), ('hgb', 'Gradient boosting'))):
    for c, j in enumerate(top):
        axs[r, c].scatter(A[:, j], SH[key][:, j], s=8, c=np.where(y == 1, '#c0392b', '#2e86c1'), alpha=0.6)
        axs[r, c].axhline(0, color='black', lw=0.7); axs[r, c].set_xlabel('Mean ' + names[j]); axs[r, 0].set_ylabel('SHAP value (log-odds)')
        axs[r, c].set_title('%s: %s' % (nm, names[j]), fontsize=10)
fig.text(0.5, -0.01, 'Red dots = malignant, blue dots = benign', ha='center', fontsize=9.5)
fig.tight_layout(); fig.savefig('fig_shap_dependence_ml.png', dpi=300, bbox_inches='tight'); plt.close()
# ---- ROC with 95% bootstrap bands (out-of-fold predictions)
cvp = pd.read_csv('cv_performance.csv').set_index('model'); oof = np.load('oof_predictions.npz'); grid = np.linspace(0, 1, 201)
rng = np.random.default_rng(5); idx = [rng.integers(0, n, n) for _ in range(500)]; idx = [i for i in idx if y[i].min() != y[i].max()]
fig, ax = plt.subplots(figsize=(6.2, 5.6))
spec = [('ridge', 'Ridge (final)', '#1f4e9c'), ('rf', 'Random forest', '#d95f02'), ('hgb', 'Gradient boosting', '#1b9e77'), ('svm', 'SVM (RBF)', '#7570b3'), ('benchmark_size', 'Size-only benchmark', '#666666')]
for m, nm, col in spec:
    p = oof[m].mean(0); f, t, _ = roc_curve(y, p)
    tp = np.array([np.interp(grid, *roc_curve(y[i], p[i])[:2]) for i in idx])
    ax.fill_between(grid, np.percentile(tp, 2.5, 0), np.percentile(tp, 97.5, 0), color=col, alpha=0.15, lw=0)
    r = cvp.loc[m]; ax.plot(f, t, color=col, lw=2 if m == 'ridge' else 1.4, ls='--' if m == 'benchmark_size' else '-', label='%s: %.3f (%.3f to %.3f)' % (nm, r.auroc, r.auroc_lo, r.auroc_hi))
ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=1); ax.set_xlabel('1 - Specificity'); ax.set_ylabel('Sensitivity'); ax.set_aspect('equal')
ax.legend(frameon=False, fontsize=8, loc='lower right', title='AUROC (95% CI)', title_fontsize=8.5)
fig.savefig('fig3_roc_ci.png', dpi=300, bbox_inches='tight'); plt.close(); print('done')
