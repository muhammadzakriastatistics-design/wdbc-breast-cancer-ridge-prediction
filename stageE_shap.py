"""Stage E: Monte Carlo (permutation sampling) SHAP for the SVM; check of the method on the ridge model; local explanations."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
from common import *
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black'})
X, y = load_data(); Xf = X.iloc[:, :10]; A = Xf.values; n, p = A.shape
names = [c.replace('mean ', '') for c in Xf.columns]

def mc_shap(f, A, M=200, seed=0):
    """Shapley values on the log-odds scale: for each draw use a random feature order and a random background row (marginal expectation)."""
    rng = np.random.default_rng(seed); S = np.zeros_like(A, dtype=float)
    for _ in range(M):
        order = rng.permutation(p); bg = A[rng.integers(0, n, n)]
        cur = bg.copy(); prev = f(cur)
        for j in order:
            cur[:, j] = A[:, j]; new = f(cur); S[:, j] += new - prev; prev = new
    return S / M

lo = lambda m: (lambda Z: logit(clip(m.predict_proba(Z)[:, 1])))
ridge = make_model('ridge').fit(A, y); svm = make_model('svm').fit(A, y)
sh_r = mc_shap(lo(ridge), A, M=100)
exact = np.load('shap_values.npy')
print('check MC vs exact linear SHAP (ridge): corr', np.corrcoef(sh_r.ravel(), exact.ravel())[0, 1], 'mean abs diff', np.abs(sh_r - exact).mean())
sh_s = mc_shap(lo(svm), A, M=200, seed=1); np.save('shap_svm.npy', sh_s)
imp = pd.DataFrame(dict(predictor=names, ridge_exact=np.abs(exact).mean(0), ridge_mc=np.abs(sh_r).mean(0), svm_mc=np.abs(sh_s).mean(0)))
imp.to_csv('importance_svm.csv', index=False); print(imp.round(3))
# the svm tuning chosen on all data
print('svm best params', svm[-1].best_params_)
json.dump(dict(svm_params={k: float(v) for k, v in svm[-1].best_params_.items()},
               corr=float(np.corrcoef(sh_r.ravel(), exact.ravel())[0, 1])), open('svm_final.json', 'w'))
# ---- Figure: SVM SHAP beeswarm + dependence plots (top 3)
order = np.argsort(np.abs(sh_s).mean(0)); jr = np.random.default_rng(1)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={'width_ratios': [1.6, 1]})
Z = (A - A.mean(0)) / A.std(0)
for k, j in enumerate(order):
    v = Z[:, j]; c = np.clip((v - np.percentile(v, 2)) / (np.percentile(v, 98) - np.percentile(v, 2) + 1e-9), 0, 1)
    sca = axs[0].scatter(sh_s[:, j], k + jr.uniform(-0.28, 0.28, n), c=c, cmap='coolwarm', s=7, alpha=0.8)
axs[0].set_yticks(range(10)); axs[0].set_yticklabels([names[j] for j in order]); axs[0].axvline(0, color='black', lw=0.8)
axs[0].set_xlabel('SHAP value (effect on log-odds of malignancy)'); plt.colorbar(sca, ax=axs[0], label='Feature value (low to high)', shrink=0.7)
axs[1].barh(range(10), np.abs(sh_s).mean(0)[order], color='#7570b3'); axs[1].set_yticks(range(10)); axs[1].set_yticklabels([]); axs[1].set_xlabel('Mean |SHAP value|')
fig.savefig('fig_shap_svm.png', dpi=300, bbox_inches='tight'); plt.close()
top = list(np.argsort(-np.abs(exact).mean(0))[:3])
fig, axs = plt.subplots(2, 3, figsize=(10.5, 6), sharey='row')
for c, j in enumerate(top):
    for r, (S, nm, col) in enumerate([(exact, 'Ridge model', '#1f4e9c'), (sh_s, 'SVM', '#7570b3')]):
        axs[r, c].scatter(A[:, j], S[:, j], s=8, c=np.where(y == 1, '#c0392b', '#2e86c1'), alpha=0.6)
        axs[r, c].axhline(0, color='black', lw=0.7); axs[r, c].set_xlabel('Mean ' + names[j]); axs[r, 0].set_ylabel('SHAP value (log-odds)')
        axs[r, c].set_title('%s: %s' % (nm, names[j]), fontsize=10)
fig.text(0.5, -0.01, 'Red dots = malignant, blue dots = benign', ha='center', fontsize=9.5)
fig.tight_layout(); fig.savefig('fig_shap_dependence.png', dpi=300, bbox_inches='tight'); plt.close()
# ---- Local explanations (ridge, exact SHAP) for three patients
pr = ridge.predict_proba(A)[:, 1]
cand = {'A': int(np.argmax(np.where(y == 1, pr, -1))), 'B': int(np.argmin(np.where(y == 0, pr, 2))),
        'C': int(np.argmin(np.abs(pr - 0.5)))}
base = float(logit(clip(pr)).mean() - exact.sum(1).mean())
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True)
loc = []
for ax, (k, i) in zip(axs, cand.items()):
    s = exact[i]; o = np.argsort(np.abs(s))[::-1][:6][::-1]
    ax.barh(range(6), s[o], color=['#c0392b' if v > 0 else '#2e86c1' for v in s[o]]); ax.set_yticks(range(6)); ax.set_yticklabels([names[j] for j in o], fontsize=9)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_title('Patient %s: %s, predicted risk %.1f%%' % (k, 'malignant' if y[i] else 'benign', 100 * pr[i]), fontsize=9.5); ax.set_xlabel('SHAP value (log-odds)')
    loc.append(dict(patient=k, row=i, observed=int(y[i]), predicted=float(pr[i]), top=[(names[j], float(s[j])) for j in o[::-1]]))
fig.savefig('fig_shap_local.png', dpi=300, bbox_inches='tight'); plt.close()
json.dump(dict(local=loc, base_logodds=base), open('local_expl.json', 'w'), indent=1); print(json.dumps(loc, indent=1)[:1500])
