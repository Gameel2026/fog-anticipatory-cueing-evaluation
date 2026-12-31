import os,sys; sys.argv=sys.argv[:1]
import numpy as np,pandas as pd
from devcheck_ctl import cohort_meta, full_ev
import mx_burden as mb
for c in ("defog","tdcsfog"):
    m=cohort_meta(c); ev=full_ev(m); L=(ev.ee-ev.es)*0.5 if hasattr(ev,"ee") else None
    f=ev.fog.astype(bool)
    st=np.flatnonzero(f&(ev.first|~np.r_[False,f[:-1]])); en=[]
    n=len(f); e=np.flatnonzero(f&np.r_[(~f[1:])|ev.first[1:],True])+1; L=(e-st)*.5
    print(c,"episodes",len(st),"hours",round(n/7200,1),"participants",m.subject.nunique(),"with FoG",len(set(m.subject[st])),"FoG%",round(100*f.mean(),1),"median IQR",np.percentile(L,[50,25,75]),"zone%",round(100*ev.zone.astype(bool).mean(),1))
    el=(m.fog_type.to_numpy())[st]; print(pd.Series(el).value_counts(normalize=True).mul(100).round(1).to_dict())
