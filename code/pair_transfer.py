"""Laboratory-to-home transfer: forest trained on tdcsfog pairs only, scored on home pairs; onset shifts, one place, one task run. One seed."""
import sys; sys.argv=["x","new"]
from pair_checks import *
from scipy.special import expit
t=np.load("results_devcheck/ssl/pairs_tdcsfog.npz"); TA=np.nan_to_num(t["A"]).astype(np.float32); ty=t["LAB"].astype(int); T3=("Turning-ST","Turning-DT","Turning-C")
z=lambda X,Q:(X-np.median(Q,0))/(np.percentile(Q,75,0)-np.percentile(Q,25,0)+1e-9)
m=RandomForestClassifier(300,min_samples_leaf=5,n_jobs=2,random_state=42).fit(z(TA,TA),ty)
b=make(Y); FQ=F[np.r_[b[0],b[1]]]; sys.stdout.flush()
for name,y,kw in (("main",Y,{}),("onset -1 s",shift(Y,-2),{}),("onset -0.5 s",shift(Y,-1),{}),("onset +0.5 s",shift(Y,1),{}),("onset +1 s",shift(Y,2),{}),("same recording",Y,dict(key="run")),("same recording, onset -1 s",shift(Y,-2),dict(key="run")),("same recording, onset +1 s",shift(Y,2),dict(key="run")),("same task run",Y,dict(key="rec")),("turning in place, same recording",Y,dict(key="run",elem=T3)),("turning in place, same task run",Y,dict(key="rec",elem=T3))):
    p,q,_=make(y,**kw)
    a=auc(np.r_[p,q],np.r_[np.ones(len(p)),np.zeros(len(q))].astype(int),m.predict_proba(z(F[np.r_[p,q]],FQ))[:,1],500); print(f"{name:34s} {len(p):5d} pairs {a[3]} people AUC {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}] above .5 {a[4]}/{a[5]}",flush=True)
