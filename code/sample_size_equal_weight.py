"""participants with episodes needed for 80% power (two-sided 5%), difference GB-preFoG - GB-detect in timely starts above matched moments, five cohorts, for both weightings of the paper"""
import os,sys; OUTF=sys.argv[1] if len(sys.argv)>1 else 'results_devcheck/v19/sample_size_equal_weight.csv'; os.environ["WEIGHT"]="episodes"; sys.argv=["x","none"]
import io,contextlib
import numpy as np, pandas as pd
from scipy.stats import norm
class r: pass
g={'__name__':'rest'}; src=open('devcheck_v19rest.py',encoding='utf8').read(); src=src[:src.index('\nR = pd.DataFrame({"shifts"')]   # functions only, nothing is written
with contextlib.redirect_stdout(io.StringIO()): exec(src,g)
r.SETS,r.W,r.pool,r.combo=g['SETS'],g['W'],g['pool'],g['combo']
K=r.SETS["five"]; z=(norm.ppf(.975)+norm.ppf(.8))**2; V=0; T=0; M=0; D=[]; E=[]
for c in K:
    P=r.pool((c,)); d=np.asarray(P.infl(r.combo((c,),r.W["H - HGB-D"],"eq","timely"))); e=np.asarray(P.ep,float); n=len(e); th=d.sum()/e.sum(); v=n/(n-1)*((d-th*e)**2).sum()/e.sum()**2
    V+=v/len(K)**2; T+=th/len(K); M+=int((e>0).sum()); D.append(d); E.append(e); print(c,"participants with episodes",int((e>0).sum()),"difference %.2f SE %.2f"%(100*th,100*v**.5))
d=np.concatenate(D); e=np.concatenate(E); n=len(e); th=d.sum()/e.sum(); se=np.sqrt(n/(n-1)*((d-th*e)**2).sum())/e.sum()
OUT=[]
for nm,t,s in(("episode weight",th,se),("equal weight per cohort",T,V**.5)):
    OUT.append({"weight":nm,"difference":100*t,"se":100*s,**{f"{x} pp":int(np.ceil(z*s*s*M/(x/100)**2)) for x in (2,3,4,5)},"participants with episodes":M,"detectable pp":100*z**.5*s}); print("%-24s difference %.2f SE %.2f | needed for 2 / 3 / 4 / 5 points:"%(nm,100*t,100*s),[int(np.ceil(z*s*s*M/x**2)) for x in(.02,.03,.04,.05)],"| detectable with",M,": %.1f points"%(100*z**.5*s))

pd.DataFrame(OUT).to_csv(OUTF,index=False)
