"""Log-loss (cross-entropy) of the out-of-fold predictions with bootstrap 95% CI."""
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
from common import load_data, clip
X,y=load_data(); oof=np.load('oof_predictions.npz'); rng=np.random.default_rng(11)
ms=['benchmark_size','unpenalised','ridge','lasso','enet','rf','hgb','svm','ridge30','lasso30','enet30']
idx=[rng.integers(0,len(y),len(y)) for _ in range(1000)]
rows=[]
for m in ms:
    P=oof[m]; pt=np.mean([log_loss(y,clip(P[r])) for r in range(3)]); pb=clip(P.mean(0))
    bs=[log_loss(y[i],pb[i]) for i in idx if y[i].min()!=y[i].max()]
    rows.append(dict(model=m,logloss=pt,logloss_lo=np.percentile(bs,2.5),logloss_hi=np.percentile(bs,97.5)))
pd.DataFrame(rows).to_csv('logloss.csv',index=False)
