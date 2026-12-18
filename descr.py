import json, numpy as np, pandas as pd
from scipy import stats
from common import load_data
import samplesize as ss
X,y=load_data()
rows=[]
for c in X.columns[:10]:
    a=X.loc[y==1,c]; b=X.loc[y==0,c]
    t=stats.mannwhitneyu(a,b)
    rows.append(dict(feature=c, overall='%.3f (%.3f)'%(X[c].mean(),X[c].std()), malignant='%.3f (%.3f)'%(a.mean(),a.std()), benign='%.3f (%.3f)'%(b.mean(),b.std()),
                     smd=(a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2), p=t.pvalue, minv=X[c].min(), maxv=X[c].max()))
T=pd.DataFrame(rows); T.to_csv('table1.csv',index=False); print(T.to_string())
print('n',len(y),'events',y.sum(),'prev',y.mean(),'missing',int(X.isna().sum().sum()))
C=X.iloc[:,:10].corr(); print(C.round(2).to_string())
# sample size table
phi=y.mean(); mx=ss.max_r2cs(phi); out=[]
for lab,R2 in [('Conservative: 15% of max R2cs',0.15*mx),('Moderate: 30% of max R2cs',0.30*mx),('Literature-informed: Nagelkerke R2 = 0.80',0.80*mx)]:
    for P in (10,30):
        r=ss.required(P,phi,R2); out.append(dict(assumption=lab,R2cs=R2,P=P,**{k:float(v) for k,v in r.items() if k!='P'}))
    out.append(dict(assumption=lab,R2cs=R2,P='max P at N=569',final=float(ss.max_params(569,phi,R2))))
S=pd.DataFrame(out); S.to_csv('table_samplesize.csv',index=False); print(S.round(1).to_string())
print('max R2cs',mx)
