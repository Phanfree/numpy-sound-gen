#!/usr/bin/env python3
"""make_sources.py — synthetische Test-Quellen (unterschiedlicher Charakter)."""
import numpy as np
import sms

SR = 11025


def _t(dur):
    return np.arange(int(dur * SR)) / SR


def bell():
    t = _t(1.4)
    ratios = [1.0, 2.76, 5.4, 8.9]            # inharmonisch = metallisch
    amps = [1.0, 0.6, 0.4, 0.25]
    y = sum(a * np.sin(2 * np.pi * 440 * r * t) for r, a in zip(ratios, amps))
    y *= np.exp(-t * 3.5)                       # langer Ausklang
    return y


def bird():
    # schnelle auf/ab Chirps mit Pausen
    y = np.zeros(int(1.4 * SR))
    for start, f1, f2, d in [(0.05, 2200, 3400, 0.12), (0.25, 3200, 2000, 0.10),
                             (0.5, 2500, 3800, 0.14), (0.8, 3600, 2400, 0.09),
                             (1.0, 2300, 3500, 0.13)]:
        t = _t(d)
        f = np.linspace(f1, f2, len(t))
        chirp = np.sin(2 * np.pi * np.cumsum(f) / SR)
        env = np.sin(np.pi * np.linspace(0, 1, len(t))) ** 0.5
        i0 = int(start * SR)
        y[i0:i0 + len(t)] += chirp * env
    return y


def morse():
    # "SOS": ... --- ...  bei fester Tonhoehe
    unit = 0.07
    pattern = [1, 1, 1, 0, 3, 3, 3, 0, 1, 1, 1]   # 1=dit,3=dah,0=luecke
    y = []
    for p in pattern:
        if p == 0:
            y.append(np.zeros(int(unit * 2 * SR)))
        else:
            t = _t(unit * p)
            tone = np.sin(2 * np.pi * 700 * t)
            edge = int(0.005 * SR)
            tone[:edge] *= np.linspace(0, 1, edge)
            tone[-edge:] *= np.linspace(1, 0, edge)
            y.append(tone)
            y.append(np.zeros(int(unit * SR)))
    return np.concatenate(y)


if __name__ == "__main__":
    for name, fn in [("src_glocke", bell), ("src_vogel", bird),
                     ("src_morse", morse)]:
        y = fn()
        y /= np.max(np.abs(y)) + 1e-12
        sms.save_wav(name + ".wav", y, SR)
        print("erzeugt:", name + ".wav", "(%.2fs)" % (len(y) / SR))
