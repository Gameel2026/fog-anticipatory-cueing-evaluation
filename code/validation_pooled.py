"""Pooled validation of the matched reference on synthetic cues, five cohorts, home with the official event times: equal cohort weight and episode weight."""
import numpy as np, pandas as pd
O="results_devcheck/newref/"; R4=("timely","single runs","three_windows_6s","single_window_2s"); Z={}
for f in (O+"val_cB_lg.npz",O+"val_cB_sm.npz","results_devcheck/newref/val_hmnew.npz"):
    z=np.load(f); Z.update({k:z[k] for k in z.files if k.count("|")==1 or k.split("|")[2] in ("D3","obs","true")})
F=("tdcsfog","daphnet","multimodal","defog","fogstar"); rng=np.random.default_rng(1); out=[]
gs=[g for g in dict.fromkeys(k.split("|")[1] for k in Z if k.count("|")==2) if all(f"{c}|{g}|D3" in Z for c in F)]
print("cues",len(gs),{c:Z[f"{c}|{gs[0]}|D3"].shape for c in F})
for W in ("equal","episodes"):
    for g in gs:
        n=min(len(Z[f"{c}|{g}|D3"]) for c in F)
        for i,u in enumerate(R4):
            E={c:Z[f"{c}|episodes"].sum() for c in F}; w={c:(100/E[c]/5 if W=="equal" else 100/sum(E.values())) for c in F}
            d=np.concatenate([(Z[f"{c}|{g}|obs"][:n]-Z[f"{c}|{g}|D3"][:n])[:,i]*w[c] for c in F],1); t=np.concatenate([Z[f"{c}|{g}|true"][:n,i]*w[c] for c in F],1).sum(1).mean() if g.startswith("ANT") else 0
            S=np.vstack([np.ones(d.shape[1]),rng.choice((-1,1),(1999,d.shape[1]))]); N=d@S.T; o=d.sum(1,keepdims=True)
            out.append((W,g,u,n,d.sum(1).mean(),t,d.sum(1).mean()-t,100*((N>=o-1e-9).mean(1)<=.05).mean(),100*((N<=o+1e-9).mean(1)<=.05).mean()))
T=pd.DataFrame(out,columns=["weight","cue","rule","reps","diff","true","bias","above","below"]); T.to_csv("results_devcheck/newref/validation_pooled_new.csv",index=False)
A=T[~T.cue.str.startswith("ANT")]; print(A.groupby(["weight","rule"]).agg(bias=("bias",lambda x:x.abs().max()),above=("above","mean"),amax=("above","max"),below=("below","mean"),bmax=("below","max")).round(2).to_string())
print(A.assign(a=A.bias.abs()).sort_values("a",ascending=False).groupby(["weight","rule"]).head(3).sort_values(["weight","rule"]).round(2).to_string()); print(T[T.cue.str.startswith("ANT")].round(2).to_string())
