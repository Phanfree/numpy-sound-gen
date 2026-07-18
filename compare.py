#!/usr/bin/env python3
"""compare.py — Waveform + Spektrogramm von Original vs. Resynthese nebeneinander."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft
import sms

orig, synth, out = sys.argv[1], sys.argv[2], sys.argv[3]
xo, sr = sms.load_wav(orig)
xs, _ = sms.load_wav(synth)

fig, ax = plt.subplots(2, 2, figsize=(11, 6))
for col, (x, name) in enumerate([(xo, "Original: " + orig),
                                 (xs, "Resynthese: " + synth)]):
    t = np.arange(len(x)) / sr
    ax[0, col].plot(t, x, lw=0.5, color="#2a7")
    ax[0, col].set_title(name, fontsize=10)
    ax[0, col].set_ylim(-1.05, 1.05)
    ax[0, col].set_xlabel("s")
    f, tt, Z = stft(x, sr, nperseg=512, noverlap=384)
    S = 20 * np.log10(np.abs(Z) + 1e-6)
    ax[1, col].pcolormesh(tt, f, S, vmin=-80, vmax=0, cmap="magma", shading="auto")
    ax[1, col].set_ylim(0, min(5000, sr / 2))
    ax[1, col].set_xlabel("s")
    ax[1, col].set_ylabel("Hz")

plt.tight_layout()
plt.savefig(out, dpi=110)
print("gespeichert:", out)
