"""Stage G: decision curves with a 95% bootstrap band for the final model; local SHAP explanations of the three machine learning models."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
from common import *
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black'})
X, y = load_data(); n = len(y); oof = np.load('oof_predictions.npz'); dca = pd.read_csv('dca.csv'); thr = dca.thr.values
pr = oof['ridge'].mean(0); rng = np.random.default_rng(9)
bs = np.array([net_benefit(y[i], pr[i], thr) for i in [rng.integers(0, n, n) for _ in range(500)]])
lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0); np.save('dca_band.npy', np.vstack([lo, hi]))
COL = {'ridge': '#1f4e9c', 'rf': '#d95f02', 'hgb': '#1b9e77', 'benchmark_size': '#666666'}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
for ax, xmax in zip(axs, (0.99, 0.5)):
    ax.plot(thr, dca.treat_all, color='#999999', lw=1.5, label='Treat all'); ax.axhline(0, color='black', lw=1.2, label='Treat none')
    ax.fill_between(thr, lo, hi, color=COL['ridge'], alpha=0.2, lw=0, label='Ridge, 95% bootstrap band')
    for m, nm in [('ridge', 'Ridge (final)'), ('rf', 'Random forest'), ('hgb', 'Gradient boosting'), ('benchmark_size', 'Size-only benchmark')]:
        ax.plot(thr, dca[m], color=COL[m], lw=2 if m == 'ridge' else 1.4, ls='--' if m == 'benchmark_size' else '-', label=nm)
    ax.set_xlim(0, xmax); ax.set_ylim(-0.05, 0.40); ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit')
axs[0].set_title('Full range (0 to 100%)', fontsize=10); axs[1].set_title('Zoom: 0 to 50%', fontsize=10)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.2))
fig.savefig('fig5_dca.png', dpi=300, bbox_inches='tight'); plt.close()
# lower end of the band against treat-all and treat-none
above = [(t, a, b, c) for t, a, b, c in zip(thr, lo, dca.treat_all, dca.ridge) if a <= max(b, 0)]
print('thresholds where lower band <= max(treat all, 0):', [round(t, 2) for t, _, _, _ in above][:20], len(above))
# ---- local SHAP of the three ML models for the same three patients
loc = json.load(open('local_expl.json'))['local']; nm = json.load(open('shap_ml.json'))['names']
SH = {'Support vector machine': np.load('shap_svm.npy'), 'Random forest': np.load('shap_rf.npy'), 'Gradient boosting': np.load('shap_hgb.npy')}
from sklearn.pipeline import Pipeline
fig, axs = plt.subplots(3, 3, figsize=(11.5, 8.6), sharex=False)
for r, (mn, S) in enumerate(SH.items()):
    for c, l_ in enumerate(loc):
        s = S[l_['row']]; o = np.argsort(np.abs(s))[::-1][:5][::-1]; ax = axs[r, c]
        ax.barh(range(5), s[o], color=['#c0392b' if v > 0 else '#2e86c1' for v in s[o]]); ax.set_yticks(range(5)); ax.set_yticklabels([nm[j] for j in o], fontsize=9); ax.axvline(0, color='black', lw=0.8)
        ax.set_title('%s\nPatient %s (%s)' % (mn, l_['patient'], 'malignant' if l_['observed'] else 'benign'), fontsize=9.5)
        if r == 2: ax.set_xlabel('SHAP value (log-odds)')
fig.subplots_adjust(wspace=0.8, hspace=0.55); fig.savefig('fig_shap_local_ml.png', dpi=300, bbox_inches='tight'); plt.close()
for mn, S in SH.items(): print(mn, [(l_['patient'], round(float(S[l_['row']].sum()), 2)) for l_ in loc])
