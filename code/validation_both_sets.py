"""Bias of the matched reference on synthetic cues, two independent sets of 60 repetitions together (home with the official event list)."""
import numpy as np, pandas as pd
O="results_devcheck/newref/"; R4=("timely","single runs","three_windows_6s","single_window_2s"); Z={}
for f in (O+"val_cB_lg.npz",O+"val_cB_sm.npz","results_devcheck/newref/val_hmnew.npz"):
    z=np.load(f); Z.update({k:z[k] for k in z.files if k.count("|")==1 or k.split("|")[2] in ("D3","obs","true")})
CO=("tdcsfog","daphnet","multimodal","defog","fogstar","stanford","abc"); rows=[]
for k in Z:
    c,g,*q=k.split("|")
    if q!=["D3"] or c not in CO: continue
    n=min(len(Z[k]),60); d=Z[f"{c}|{g}|obs"][:n]-Z[k][:n]-(Z[f"{c}|{g}|true"][:n] if g.startswith("ANT") else 0)
    rows+=[(1,c,g,u,x) for i,u in enumerate(R4) if u!="single runs" for x in 100*d[:,i].sum(1)/Z[c+"|episodes"].sum()]
D=pd.read_csv("results_devcheck/v21/parts_validation.csv"); D["bias"]=100*(D.credited-D.matched-D.added)/D.episodes
A=pd.concat([pd.DataFrame(rows,columns=["set","cohort","generator","rule","bias"]),D.assign(set=2)[["set","cohort","generator","rule","bias"]]]); A=A[A.generator!="G-ACT"]
C=A.groupby(["cohort","generator","rule"]).bias.mean(); five=["tdcsfog","daphnet","multimodal","defog","fogstar"]; P=C.loc[five].groupby(["generator","rule"]).mean(); T=pd.concat([C.reset_index(),P.reset_index().assign(cohort="five cohorts, equal weight")]); T.to_csv("results_devcheck/newref/validation_both_sets.csv",index=False)
N=T[~T.generator.str.startswith("ANT")]; print(N.assign(a=N.bias.abs()).groupby(["cohort","rule"]).a.max().unstack().round(2).to_string()); print(P[P.index.get_level_values(0).str.startswith("ANT")].round(2).to_string())
