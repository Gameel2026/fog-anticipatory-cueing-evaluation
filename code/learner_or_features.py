"""Gain of gradient boosting divided into learner (same 23 features as the random forest) and feature set, at equal cue-on time. Home: official event list. Six cohorts, equal weight per cohort and episode-weighted beside it. Five seeds in every cohort."""
import sys; sys.argv=["x"]
import os, pickle, numpy as np, pandas as pd, mx_burden as mb, mx5_anticipation as mx5
from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC, A_, H_, HD, D_
import mx3_twente as m3; m3.log=lambda *a: None
OLD="results_devcheck/controllers"; GD,GA="G23 detection model","G23 anticipation model"
def cues(c,sd,n):
    if n in (GD,GA) and c!="defog":
        z=pickle.load(open(os.path.join(OLD,c,f"seed{sd}",n.replace(" ","_")+".pkl"),"rb")); return {k:np.unpackbits(v,count=m).astype(bool) for k,(v,m) in z["cues"].items()}
    return load_cues(c,sd,n)
N={"D*":D_,"HGB-D":HD,"H":H_,"A":A_,"G23-D":GD,"G23-A":GA}; M={}; COH=("twente","tdcsfog","defog","fogstar","multimodal","daphnet")
for c in COH:
    ev=full_ev(cohort_meta(c)); si,_,ns=mb._index(ev); S=[]
    for sd in (42,1,2,3,4):
        cs=float(pd.read_csv(os.path.join(OUTC,c,f"seed{sd}","terms_base.csv"),nrows=1)["c_star"].iloc[0]); o={}
        for l,n in N.items():
            cu={k[1]:v for k,v in cues(c,sd,n).items() if k[0]=="burden"}; o[l]=mx5.interp_counts([float(v.mean()) for v in cu.values()],[np.stack([mb.false_deliveries(ev,v),np.bincount(si,weights=(v&ev.fog).astype(float),minlength=ns)]) for v in cu.values()],cs)
        S.append(o)
    M[c]={k:np.mean([x[k] for x in S],0) for k in S[0]}; M[c]["f"]=np.bincount(si,weights=ev.fog.astype(float),minlength=ns); M[c]["h"]=np.bincount(si,minlength=ns)*.5/3600; print(c,"done",flush=True)
ST=(("detection","learner","G23-D","D*"),("detection","feature set","HGB-D","G23-D"),("detection","both","HGB-D","D*"),("pre-FoG","learner","G23-A","A"),("pre-FoG","feature set","H","G23-A"),("pre-FoG","both","H","A")); rng=np.random.default_rng(2026); R=[]
ix={c:rng.integers(0,len(M[c]["h"]),(2000,len(M[c]["h"]))) for c in COH}
def st(c,x,ii): m=M[c]; f=m["f"][ii].sum(-1); h=m["h"][ii].sum(-1); return 100*m[x][1][ii].sum(-1)/np.maximum(f,1e-9), m[x][0][ii].sum(-1)/h, f, h
for nm,cl in (("six",COH),("home",("defog",)),("without Twente and tdcsfog",("defog","fogstar","multimodal","daphnet"))):
    for W in ("equal","pooled"):
        for t,s,x,o in ST:
            def val(I):
                X=[st(c,x,I(c)) for c in cl]; O=[st(c,o,I(c)) for c in cl]
                if W=="equal": return np.mean([a[0]-b[0] for a,b in zip(X,O)],0), np.mean([a[1] for a in X],0)/np.mean([b[1] for b in O],0)
                F=sum(a[2] for a in X); H=sum(a[3] for a in X); return sum((a[0]-b[0])*a[2] for a,b in zip(X,O))/F, sum(a[1]*a[3] for a in X)/sum(b[1]*b[3] for b in O)
            v=val(lambda c:np.arange(len(M[c]["h"]))); b=val(lambda c:ix[c]); q=[np.nanquantile(z,[.025,.975]) for z in b]; R.append((nm,W,t,s,v[0],*q[0],v[1],*q[1]))
R=pd.DataFrame(R,columns=["set","weight","target","step","fog pp","lo","hi","cue ratio","r lo","r hi"]); R.to_csv("results_devcheck/g23/learner_or_features.csv",index=False); print(R.round(2).to_string(index=False))
