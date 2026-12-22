"""Cross-check of sample size (pmsampsize 0.1.0) and SHAP values (shap 0.54.1). Run inside this folder."""
import io,contextlib
from pmsampsize.pmsampsize import pmsampsize as pm
phi=212/569
for kw in [dict(csrsquared=0.15*0.7330336606529122),dict(csrsquared=0.30*0.7330336606529122),dict(nagrsquared=0.80)]:
    for P in (10,30,55):
        f=io.StringIO()
        try:
            with contextlib.redirect_stdout(f): pm('b',P,prevalence=phi,**kw)
        except Exception as e: print(e)
        print(kw,P);print(f.getvalue())
import numpy as np,shap,warnings;warnings.filterwarnings('ignore')
import sys;sys.path.insert(0,'.')
from common import *
X,y=load_data();X10=X.iloc[:,:10].values
m=make_model('ridge').fit(X10,y);Z=m[0].transform(X10)
ex=shap.LinearExplainer(m[1],Z);s=ex.shap_values(Z);print('ridge',dict(zip(X.columns[:10],np.abs(s).mean(0).round(3))))
for n in ('rf','hgb'):
    g=make_model(n).fit(X10,y);e=shap.TreeExplainer(g.best_estimator_);v=e.shap_values(X10)
    v=np.array(v[1] if isinstance(v,list) else v); v=v[:,:,1] if v.ndim==3 else v
    print(n,'(native scale)',dict(zip(X.columns[:10],np.abs(v).mean(0).round(3))))
