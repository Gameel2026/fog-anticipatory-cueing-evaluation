"""One further seed of the home cohort through the same steps as seed 42 (stage 1 driver). Usage: seed_home.py cues|score|split SEED JOBS"""
import sys; W, SD, J = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sys.argv = sys.argv[:1]
import os, numpy as np
C = "defog"
if __name__ == "__main__":
    if W == "cues":
        import devcheck_v20cues as v; v.load_cues = lambda *a: {}; v.run(C, SD, J)
    if W == "score":
        import devcheck_v20score as v; v.run(C, [SD])
    if W.startswith("split"):
        import devcheck_v21real as v; v.split(C, int(W[5:]), [SD])
    if W == "blind":
        import devcheck_v21real as v; v.blind(C, 20)
