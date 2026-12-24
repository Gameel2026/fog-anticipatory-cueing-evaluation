import os
import numpy as np, pandas as pd
from scipy import signal
ROOT = os.path.dirname(os.path.abspath(__file__))
fs = 60
sos = signal.butter(3, (0.3, 15.0), btype="bandpass", fs=fs, output="sos")
n = 60 * fs
rows = []
x = np.zeros(n); x[0] = 1
h = signal.sosfilt(sos, x)
a = np.cumsum(np.abs(h)) / np.abs(h).sum(); e = np.cumsum(h ** 2) / np.sum(h ** 2)
for q in (0.9, 0.95, 0.99):
    rows.append({"filter": "3rd-order Butterworth 0.3-15 Hz, causal", "quantity": f"past extent holding {int(q * 100)}% of |h|", "seconds": np.searchsorted(a, q) / fs})
    rows.append({"filter": "3rd-order Butterworth 0.3-15 Hz, causal", "quantity": f"past extent holding {int(q * 100)}% of h^2", "seconds": np.searchsorted(e, q) / fs})
z = np.zeros(2 * n + 1); z[n] = 1
y = signal.sosfiltfilt(sos, z)
tot = np.abs(y).sum(); fut = np.abs(y[n + 1:])
cf = np.cumsum(fut) / fut.sum()
for q in (0.9, 0.95, 0.99):
    rows.append({"filter": "same filter, forward-backward (zero-phase)", "quantity": f"future extent holding {int(q * 100)}% of the future |kernel|", "seconds": (np.searchsorted(cf, q) + 1) / fs})
for t in (0.5, 1.0, 2.0, 4.0):
    rows.append({"filter": "same filter, forward-backward (zero-phase)", "quantity": f"share of |kernel| at future lags beyond {t} s", "seconds": np.nan, "share": np.abs(y[n + int(t * fs):]).sum() / tot})
rows.append({"filter": "same filter, forward-backward (zero-phase)", "quantity": "share of |kernel| at future lags", "seconds": np.nan, "share": fut.sum() / tot})
R = pd.DataFrame(rows); R.to_csv(os.path.join(ROOT, "results_devcheck", "twente_filter_extent.csv"), index=False)
print(R.round(4).to_string(index=False))
