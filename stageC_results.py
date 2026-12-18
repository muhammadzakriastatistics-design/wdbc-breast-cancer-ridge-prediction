"""Stage C: tables, final model, explainability, figures."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve
from sklearn.inspection import permutation_importance
warnings.filterwarnings('ignore')
from common import *

plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 150, 'axes.edgecolor': 'black',
                     'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black'})
COL = {'final': '#1f4e9c', 'rf': '#d95f02', 'hgb': '#1b9e77', 'svm': '#7570b3', 'benchmark_size': '#666666',
       'unpenalised': '#e7298a', 'all': '#999999'}
LAB = {'benchmark_size': 'Size-only benchmark (mean radius)', 'unpenalised': 'Unpenalised logistic regression',
       'ridge': 'Ridge logistic regression', 'lasso': 'LASSO logistic regression',
       'enet': 'Elastic net logistic regression', 'rf': 'Random forest', 'hgb': 'Gradient boosting',
       'svm': 'Support vector machine (RBF)', 'ridge30': 'Ridge, all 30 features', 'lasso30': 'LASSO, all 30 features',
       'enet30': 'Elastic net, all 30 features'}
X, y = load_data()
oof = np.load('oof_predictions.npz')
models = [m for m in LAB if m in oof.files]
rng = np.random.default_rng(7)
B = 1000
rows, pbar = [], {}
for m in models:
    P = oof[m]
    pbar[m] = P.mean(axis=0)
    per = pd.DataFrame([perf(y, P[r]) for r in range(P.shape[0])]).mean()
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        bs.append(perf(y[i], pbar[m][i]))
    bs = pd.DataFrame(bs)
    r = dict(model=m, label=LAB[m])
    for k in ('auroc', 'auprc', 'brier', 'scaled_brier', 'slope', 'intercept', 'oe'):
        lo, hi = np.percentile(bs[k], [2.5, 97.5])
        r[k] = per[k]; r[k + '_lo'] = lo; r[k + '_hi'] = hi
    rows.append(r)
CV = pd.DataFrame(rows)
CV.to_csv('cv_performance.csv', index=False)
print(CV[['model', 'auroc', 'auroc_lo', 'auroc_hi', 'auprc', 'brier', 'scaled_brier', 'slope', 'intercept', 'oe']].round(3).to_string())

# ---------- a-priori final model rule ----------
# Penalised logistic regression (ridge/LASSO/elastic net, 10 pre-specified predictors) is preferred (Occam's razor)
# unless a machine learning model improves cross-validated AUROC or Brier score by a clinically meaningful margin
# (AUROC +0.01 or Brier -0.01). Among penalised models the lowest cross-validated Brier score wins.
pen = CV[CV.model.isin(['ridge', 'lasso', 'enet'])].sort_values('brier')
FINAL = pen.iloc[0].model
best_pen = pen.iloc[0]
ml = CV[CV.model.isin(['rf', 'hgb', 'svm'])]
ml_better = ml[((ml.auroc - best_pen.auroc) >= 0.01) | ((best_pen.brier - ml.brier) >= 0.01)]
print('FINAL (rule):', FINAL, '| ML models clearly better:', list(ml_better.model))
json.dump(dict(final=FINAL, ml_clearly_better=list(ml_better.model)), open('final_choice.json', 'w'))

# ---------- final model on all data ----------
Xf = X.iloc[:, :10]
fm = make_model(FINAL).fit(Xf.values, y)
lrm = fm[-1]
sc = fm[0]
beta_std = lrm.coef_[0]
b0_std = lrm.intercept_[0]
mu, sd = sc.mean_, sc.scale_
beta_orig = beta_std / sd
b0_orig = b0_std - np.sum(beta_std * mu / sd)
chosen = dict(C=float(np.ravel(lrm.C_)[0]), l1_ratio=(float(np.ravel(lrm.l1_ratio_)[0]) if hasattr(lrm, 'l1_ratio_') else None))
coef = pd.DataFrame(dict(predictor=Xf.columns, mean=mu, sd=sd, beta_std=beta_std, beta_orig=beta_orig))
unp = make_model('unpenalised').fit(Xf.values, y)
coef['beta_std_unpenalised'] = unp[-1].coef_[0]
coef['or_per_sd'] = np.exp(beta_std)
coef.to_csv('final_coefficients.csv', index=False)
json.dump(dict(intercept_std=float(b0_std), intercept_orig=float(b0_orig), tuning=chosen), open('final_model_meta.json', 'w'))
print(coef.round(4).to_string()); print('intercept (orig)', b0_orig, chosen)
p_app = fm.predict_proba(Xf.values)[:, 1]

# ---------- explainability ----------
Z = (Xf.values - mu) / sd
SH = Z * beta_std  # exact linear SHAP on log-odds scale (independent-feature assumption)
np.save('shap_values.npy', SH)
rfm = make_model('rf').fit(Xf.values, y)
pi = permutation_importance(rfm, Xf.values, y, scoring='roc_auc', n_repeats=30, random_state=3, n_jobs=1)
imp = pd.DataFrame(dict(predictor=Xf.columns, mean_abs_shap=np.abs(SH).mean(0), rf_perm_auc_drop=pi.importances_mean))
imp.to_csv('importance.csv', index=False); print(imp.round(4).to_string())

# ---------- decision curve numbers ----------
thr = np.linspace(0.01, 0.99, 99)
dca = pd.DataFrame(dict(thr=thr, treat_all=nb_all(y, thr), treat_none=0.0))
for m in ['benchmark_size', 'unpenalised', FINAL, 'rf', 'hgb', 'svm']:
    dca[m] = net_benefit(y, pbar[m], thr)
dca.to_csv('dca.csv', index=False)

# ======================= FIGURES =======================
# F1 flow diagram
fig, ax = plt.subplots(figsize=(7.2, 4.2)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
def box(x, yy, w, h, t, fc='#eef3fb'):
    ax.add_patch(FancyBboxPatch((x, yy), w, h, boxstyle='round,pad=0.05', fc=fc, ec='black', lw=1))
    ax.text(x + w / 2, yy + h / 2, t, ha='center', va='center', fontsize=10)
def arr(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color='black'))
box(2.5, 4.9, 5, 0.9, 'Patients in WDBC dataset\nn = 569 (fine needle aspirate images)')
box(2.5, 3.5, 5, 0.9, 'Eligible for analysis: n = 569\nExcluded: n = 0   |   Missing values: 0')
box(0.3, 1.7, 4.2, 1.1, 'Malignant (outcome present)\nn = 212 (37.3%)', '#fbeaea')
box(5.5, 1.7, 4.2, 1.1, 'Benign (outcome absent)\nn = 357 (62.7%)', '#eaf6ea')
box(1.5, 0.1, 7, 0.95, 'Model development and internal validation\n(bootstrap, B = 1,000; nested 10-fold CV, 3 repeats)')
arr(5, 4.9, 5, 4.45); arr(4, 3.5, 2.4, 2.85); arr(6, 3.5, 7.6, 2.85); arr(2.4, 1.7, 3.5, 1.1); arr(7.6, 1.7, 6.5, 1.1)
fig.savefig('fig1_flow.png', dpi=300, bbox_inches='tight'); plt.close()

# F2 correlation heatmap
C = Xf.corr().values
fig, ax = plt.subplots(figsize=(6.6, 5.6))
im = ax.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1)
names = [c.replace('mean ', '') for c in Xf.columns]
ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xticklabels(names, rotation=45, ha='right'); ax.set_yticklabels(names)
for i in range(10):
    for j in range(10):
        ax.text(j, i, '%.2f' % C[i, j], ha='center', va='center', fontsize=7, color='white' if abs(C[i, j]) > 0.6 else 'black')
plt.colorbar(im, shrink=0.8, label='Pearson correlation'); ax.spines[:].set_visible(False)
fig.savefig('fig2_corr.png', dpi=300, bbox_inches='tight'); plt.close()

# F3 ROC
fig, ax = plt.subplots(figsize=(5.6, 5.2))
for m, nm in [(FINAL, 'Final penalised logistic'), ('rf', 'Random forest'), ('hgb', 'Gradient boosting'), ('svm', 'SVM (RBF)'), ('benchmark_size', 'Size-only benchmark')]:
    f, t, _ = roc_curve(y, pbar[m]); r = CV[CV.model == m].iloc[0]
    ax.plot(f, t, color=COL['final' if m == FINAL else m], lw=2 if m == FINAL else 1.5,
            ls='--' if m == 'benchmark_size' else '-', label='%s (AUROC %.3f)' % (nm, r.auroc))
ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=1); ax.set_xlabel('1 - Specificity'); ax.set_ylabel('Sensitivity')
ax.legend(frameon=False, fontsize=8.5, loc='lower right'); ax.set_aspect('equal')
fig.savefig('fig3_roc.png', dpi=300, bbox_inches='tight'); plt.close()

# F4 calibration (LOESS) with bootstrap band for final model
grid = np.linspace(0.01, 0.99, 60)
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
for ax, (m, nm) in zip(axs, [(FINAL, 'Final penalised logistic'), ('rf', 'Random forest'), ('hgb', 'Gradient boosting')]):
    p = pbar[m]; lo = loess(p, y.astype(float), grid)
    bs = np.array([loess(p[i], y[i].astype(float), grid) for i in [rng.integers(0, len(y), len(y)) for _ in range(150)]])
    ax.fill_between(grid, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0), color=COL['final' if m == FINAL else m], alpha=0.2)
    ax.plot(grid, lo, color=COL['final' if m == FINAL else m], lw=2); ax.plot([0, 1], [0, 1], 'k:', lw=1)
    r = CV[CV.model == m].iloc[0]
    ax.set_title('%s\nslope %.2f, intercept %.2f' % (nm, r.slope, r.intercept), fontsize=9.5)
    ax.set_xlabel('Predicted probability'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.plot(p, np.full_like(p, -0.015) + 0.0, '|', color='black', alpha=0.15, ms=4, clip_on=False)
axs[0].set_ylabel('Observed proportion')
fig.savefig('fig4_calibration.png', dpi=300, bbox_inches='tight'); plt.close()

# F5 DCA
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
for ax, xmax in zip(axs, (0.99, 0.5)):
    ax.plot(thr, dca.treat_all, color='#999999', lw=1.5, label='Treat all'); ax.axhline(0, color='black', lw=1.2, label='Treat none')
    for m, nm in [(FINAL, 'Final penalised logistic'), ('rf', 'Random forest'), ('hgb', 'Gradient boosting'), ('benchmark_size', 'Size-only benchmark')]:
        ax.plot(thr, dca[m], color=COL['final' if m == FINAL else m], lw=2 if m == FINAL else 1.4, ls='--' if m == 'benchmark_size' else '-', label=nm)
    ax.set_xlim(0, xmax); ax.set_ylim(-0.05, 0.40); ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit')
axs[0].set_title('Full range (0 to 100%)', fontsize=10); axs[1].set_title('Zoom: 0 to 50%', fontsize=10)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
fig.savefig('fig5_dca.png', dpi=300, bbox_inches='tight'); plt.close()

# F6 SHAP beeswarm + bar
order = np.argsort(np.abs(SH).mean(0))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={'width_ratios': [1.6, 1]})
ax = axs[0]; jr = np.random.default_rng(1)
for k, j in enumerate(order):
    v = Z[:, j]; c = np.clip((v - np.percentile(v, 2)) / (np.percentile(v, 98) - np.percentile(v, 2) + 1e-9), 0, 1)
    sca = ax.scatter(SH[:, j], k + jr.uniform(-0.28, 0.28, len(v)), c=c, cmap='coolwarm', s=7, alpha=0.8)
ax.set_yticks(range(10)); ax.set_yticklabels([names[j] for j in order]); ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('SHAP value (effect on log-odds of malignancy)'); plt.colorbar(sca, ax=ax, label='Feature value (low to high)', shrink=0.7)
axs[1].barh(range(10), np.abs(SH).mean(0)[order], color=COL['final']); axs[1].set_yticks(range(10)); axs[1].set_yticklabels([])
axs[1].set_xlabel('Mean |SHAP value|')
fig.savefig('fig6_shap.png', dpi=300, bbox_inches='tight'); plt.close()

# F7 coefficients unpenalised vs penalised
fig, ax = plt.subplots(figsize=(7, 4.4)); w = 0.38; xx = np.arange(10)
ax.bar(xx - w / 2, coef.beta_std_unpenalised, w, color=COL['unpenalised'], label='Unpenalised')
ax.bar(xx + w / 2, coef.beta_std, w, color=COL['final'], label='Penalised (final model)')
ax.set_xticks(xx); ax.set_xticklabels(names, rotation=45, ha='right'); ax.axhline(0, color='black', lw=0.8)
ax.set_ylabel('Standardised coefficient (log-odds per SD)'); ax.legend(frameon=False)
fig.savefig('fig7_coefs.png', dpi=300, bbox_inches='tight'); plt.close()

# F8 optimism (bootstrap) distribution for final model if available
try:
    o = np.load('boot_optimism_%s.npz' % FINAL)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, k, t in zip(axs, ('auroc', 'brier', 'slope'), ('AUROC optimism', 'Brier score optimism', 'Calibration slope optimism')):
        ax.hist(o[k], bins=30, color=COL['final'], alpha=0.85); ax.axvline(o[k].mean(), color='black', lw=1.5)
        ax.set_title('%s\nmean %.4f' % (t, o[k].mean()), fontsize=9.5); ax.set_xlabel('Apparent minus test (bootstrap)')
    axs[0].set_ylabel('Bootstrap samples')
    fig.savefig('fig8_optimism.png', dpi=300, bbox_inches='tight'); plt.close()
except FileNotFoundError:
    print('bootstrap file for final model not yet available')
print('figures done')
