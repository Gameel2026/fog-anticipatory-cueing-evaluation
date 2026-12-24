import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
rows = []
for p in range(1, 31):
    for s in range(1, 5):
        element = np.tile(np.repeat(["walking", "turning", "walking", "doorway"], [40, 20, 40, 12]), 3)
        n = len(element)
        rate = np.where(element == "turning", 0.030, np.where(element == "doorway", 0.030, 0.003))
        fog, busy = np.zeros(n, int), 0
        for i in range(4, n):
            if i >= busy and rng.random() < rate[i]:
                length = int(rng.integers(3, 12))
                fog[i:i + length] = 1
                busy = i + length + 4
        onsets = np.flatnonzero(np.diff(np.r_[0, fog]) == 1)
        random, situation = np.zeros(n, int), np.zeros(n, int)
        i = 0
        while i < n:
            off, on = rng.geometric(1 / 14), rng.geometric(1 / 6)
            random[i + off:i + off + on] = 1
            i += off + on
        provoking = np.isin(element, ["turning", "doorway"])
        situation[provoking & (rng.random(n) < 0.85)] = 1
        approach = random.copy()
        for o in onsets:
            if rng.random() < 0.4:
                approach[max(0, o - int(rng.integers(3, 8))):o + 1] = 1
        rows.append(pd.DataFrame({"participant": f"P{p:02d}", "segment": s, "element": element, "fog": fog, "cue_random": random, "cue_situation": situation, "cue_approach": approach}))
pd.concat(rows).to_csv("example_windows.csv", index=False)
