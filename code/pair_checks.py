"""Does the rise of the home pair AUC hold? One model seed. usage: breakhome.py old|new  (window features, random forest, held-out participants)"""
import os,sys,pickle; V = ''; sys.argv=sys.argv[:1]
PART,NP=int(os.environ.get("PART",0)),int(os.environ.get("NP",1))
import numpy as np,pandas as pd,mx3_twente as m3; from sklearn.ensemble import RandomForestClassifier; from sklearn.metrics import roc_auc_score; from joblib import Parallel,delayed
import mx4_reeval as m4; C=os.environ.get("COH","defog"); CK=os.path.join(m4.OUT,C,"checkpoints"); M,_,info=pickle.load(open(os.path.join(CK,"cohort.pkl"),"rb")); del _; M=M.reset_index(drop=True); n=len(M); F=np.nan_to_num(np.asarray(np.load(os.path.join(CK,"features_F4.npy"),mmap_mode="r"),np.float32)); EN=info.get("elements",{})
Y=M.y2.to_numpy(); S=M.subject.to_numpy(); SG=pd.factorize(M.subject.astype(str)+"_"+M.seg.astype(str))[0]; EL=M.element.to_numpy(); RUN=M.run.to_numpy(); IX=np.arange(n)
first=np.r_[True,SG[1:]!=SG[:-1]]; ss=np.maximum.accumulate(np.where(first,IX,0)); ef=first|np.r_[True,EL[1:]!=EL[:-1]]; es0=np.maximum.accumulate(np.where(ef,IX,0)); ends=np.r_[np.flatnonzero(first)[1:],n]; se=ends[np.cumsum(first)-1]
def onsets(y): f=y==2; return np.flatnonzero(f&(first|np.r_[True,~f[:-1]]))
def shift(y,d):                        # every onset moved by d windows, end unchanged; onset stays inside the segment and after the previous episode
    y=y.copy()
    for s in onsets(y):
        if d<0: a=max(ss[s],s+d); a=max(a,(np.flatnonzero(y[ss[s]:s]==2)[-1]+ss[s]+2) if (y[ss[s]:s]==2).any() else a); y[a:s]=2
        elif y[s:s+d+1].all() and (y[s:min(s+d+1,se[s])]==2).all() and s+d<se[s]: y[s:s+d]=1
    return y
def merge(y,g):
    y=y.copy()
    for s in onsets(y):
        p=np.flatnonzero(y[ss[s]:s]==2)
        if len(p) and s-(p[-1]+ss[s]+1)<g: y[p[-1]+ss[s]+1:s]=2
    return y
def make(y,leads=range(2,9),seed=7,key="base",prev=0,far=0,elem=None,typ=None):
    y4=m3.relabel(M,y); ev=onsets(y); last=np.where(y==2,IX,-10**6); last=np.maximum.accumulate(last); last=np.where(last<ss,-10**6,last); since=IX-last; nxt=np.full(n,10**6); nx=10**6; 
    f=y==2
    for i in range(n-1,-1,-1):
        if i+1<n and first[i+1]: nx=10**6
        nxt[i]=nx-i if nx<10**6 else 10**6
        if f[i]: nx=i
    elig=(IX-ss>=15)&(since>prev); neg=(y4==0)&elig&(nxt>far); tb=np.digitize(IX-ss,[30,60,120,240]); K=[S,EL,tb]
    if "rec" in key: K+=[SG]
    if "run" in key: K+=[RUN]
    if "med" in key: K+=[M.med.to_numpy()]
    if "pos" in key: K+=[np.digitize(IX-es0,[6,12,20,30,45,60,90,120])]
    if "since" in key: K+=[np.digitize(np.minimum(since,10**5),[12,20,40,80,160])]
    k=pd.Series(list(zip(*K))).factorize()[0]; pool=pd.Series(np.flatnonzero(neg)).groupby(k[neg]).apply(np.array).to_dict(); r=np.random.default_rng(seed); pp,nn,on=[],[],[]
    for s in ev:
        if elem is not None and EN[EL[s]] not in elem: continue
        if typ is not None and M.fog_type.iloc[s]!=typ: continue
        c=[s-l for l in leads if s-l>=ss[s]+15 and elig[s-l] and (y4[s-l]==1 or (l>8 and y4[s-l]==0)) and not (y[s-l:s]==2).any()]
        if not c: continue
        w=c[r.integers(len(c))]; q=pool.get(k[w])
        if q is None: continue
        pp.append(w); nn.append(q[r.integers(len(q))]); on.append(s)
    return np.array(pp,int),np.array(nn,int),np.array(on,int)
def rf(tr,te,y): return RandomForestClassifier(int(os.environ.get("TREES",300)),min_samples_leaf=5,n_jobs=1,random_state=42).fit(F[tr],y).predict_proba(F[te])[:,1]
def score(pp,nn,folds=5,train=None):   # training pairs from other participants; train = pairs used for training when it is another set
    PT=np.r_[pp,nn]; y=np.r_[np.ones(len(pp)),np.zeros(len(nn))].astype(int); tp=PT if train is None else np.r_[train[0],train[1]]; ty=y if train is None else np.r_[np.ones(len(train[0])),np.zeros(len(train[1]))].astype(int)
    P=np.unique(np.r_[S[PT],S[tp]]); g=dict(zip(np.random.default_rng(2026).permutation(P),np.arange(len(P))%folds)); G=np.array([g[s] for s in S[PT]]); TG=np.array([g[s] for s in S[tp]]); o=np.zeros(len(y))
    for f in range(folds): o[G==f]=rf(tp[TG!=f],PT[G==f],ty[TG!=f])
    return PT,y,o
def auc(PT,y,o,B=500):
    s=S[PT]; P=np.unique(s); ix={p:np.flatnonzero(s==p) for p in P}; r=np.random.default_rng(7); b=[]
    for _ in range(B): i=np.concatenate([ix[p] for p in r.choice(P,len(P))]); b.append(roc_auc_score(y[i],o[i]))
    q=[roc_auc_score(y[ix[p]],o[ix[p]]) for p in P if len(ix[p])>=10]; return roc_auc_score(y,o),np.quantile(b,.025),np.quantile(b,.975),len(P),int(sum(x>.5 for x in q)),len(q)
def run(name,y,kw,sc={}):
    p=make(y,**kw); 
    if len(p[0])<40: return f"{name:58s} {len(p[0])} pairs, too few"
    a=auc(*score(p[0],p[1],**sc)); return f"{name:58s} {len(p[0]):5d} pairs {a[3]:2d} people  AUC {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]  above .5: {a[4]}/{a[5]}"
if __name__=="__main__":
    J=[("5 folds",Y,{}),("same medication state",Y,dict(key="med")),("same recording",Y,dict(key="run")),("same recording, no FoG in previous 30 s",Y,dict(key="run",prev=60)),("same recording, matched on time since the previous episode",Y,dict(key="run since")),("same task run",Y,dict(key="rec")),("same task run, matched on time since the previous episode",Y,dict(key="rec since"))]
    J+=[(f"lead {a}-{b} s, same recording",Y,dict(leads=range(2*a,2*b+1),key="run")) for a,b in ((1,2),(3,4),(5,7),(8,12),(13,20))]
    if C=="defog": J+=[("turning in place only, same recording",Y,dict(key="run",elem=("Turning-ST","Turning-DT","Turning-C")))]
    print(C,V,"episodes",len(onsets(Y)),"recordings",len(set(zip(S,RUN))),flush=True)
    for i,j in enumerate(J):
        if i%NP==PART: print(f"{i:02d}",C,run(*j),flush=True)
