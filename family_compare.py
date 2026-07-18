#!/usr/bin/env python3
"""family_compare.py — Grid: Quelle vs. re-voiced, je Zeile ein Sound."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft
import sms

pairs = [(sys.argv[i], sys.argv[i + 1]) for i in range(1, len(sys.argv) - 1, 2)]
out = "family_compare.png"
n = len(pairs)
fig, ax = plt.subplots(n, 2, figsize=(11, 2.3 * n))
if n == 1:
    ax = ax.reshape(1, 2)

for row, (src, voiced) in enumerate(pairs):
    for col, path in enumerate([src, voiced]):
        x, sr = sms.load_wav(path)
        f, tt, Z = stft(x, sr, nperseg=512, noverlap=384)
        S = 20 * np.log10(np.abs(Z) + 1e-6)
        ax[row, col].pcolormesh(tt, f, S, vmin=-80, vmax=0,
                                cmap="magma", shading="auto")
        ax[row, col].set_ylim(0, 5000)
        ax[row, col].set_title(("Quelle: " if col == 0 else "Stimme: ") +
                               path, fontsize=9)
        ax[row, col].set_ylabel("Hz")
ax[-1, 0].set_xlabel("s"); ax[-1, 1].set_xlabel("s")
plt.tight_layout()
plt.savefig(out, dpi=105)
print("gespeichert:", out)
