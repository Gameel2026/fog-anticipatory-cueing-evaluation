import os
import pandas as pd
import devcheck_pardoel_ref as pr
import devcheck_pardoel_score as ps
from joblib import Parallel, delayed


def go(c):
    pr.AHEAD = 50; ps.PT = os.path.join(ps.OUT, "parts_10s"); ps.score(c)


if __name__ == "__main__":
    Parallel(n_jobs=4)(delayed(go)(c) for c in ps.COH); ps.PT = os.path.join(ps.OUT, "parts_10s"); T = ps.tables(); T.to_csv(os.path.join(ps.OUT, "configurations_10s.csv"), index=False); A = pd.read_csv(os.path.join(ps.OUT, "configurations.csv")); assert (T["credited before onset"] - A["credited before onset"]).abs().max() < 1e-9
    for k in ("credited before onset", "general", "situation", "approach", "matched share"):
        T[k + "_"] = [ps.f1(x) for x in T[[k, k + " lo", k + " hi"]].to_numpy()]
    pd.set_option("display.width", 250); print(T[["set", "configuration"] + [c for c in T if c.endswith("_")]].to_string())
