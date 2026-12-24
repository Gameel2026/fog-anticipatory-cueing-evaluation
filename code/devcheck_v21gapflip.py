import sys
A_ = sys.argv[1:]; sys.argv = sys.argv[:1]
from devcheck_v21main import *
R = []
for l in A_:
    l = {"further": "two further"}.get(l, l); P = pool(SETS[l] if l in SETS else (l,), "x20"); cl = SETS[l] if l in SETS else (l,)
    for k in ("H", "HGB-D", "A", "D*", "H - HGB-D", "target", "learner"):
        q = [sum(w * z(c, f"{a}|eq|timely|z", 20) for a, w in W[k].items()) for c in cl]; r = P.flip(q, mc=20000); R.append({"set": l, "quantity": k, "est": r[0], "lo": r[1], "hi": r[2], "p": r[3]})
D = pd.DataFrame(R); D.to_csv(os.path.join(O1, f"flip10_{'_'.join(A_)}.csv"), index=False); print(D.round(4).to_string(index=False))
