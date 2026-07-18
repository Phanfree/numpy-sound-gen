#!/usr/bin/env python3
"""
noise_family.py — Batch geraeuschhafter Quellen durch EINE Rausch-Faerbung.

  python3 noise_family.py metallisch wav_in/schuss.wav wav_in/donner.wav
  python3 noise_family.py holz *.wav

Ausgabe: nfam_<faerbung>_<quelle>.wav
"""
import sys
import os
import voice as V
import sms


def main():
    name = sys.argv[1]
    if name not in V.NOISE_VOICES:
        print("Faerbungen:", ", ".join(V.NOISE_VOICES)); return
    print("Rausch-Faerbung:", name, "->", len(sys.argv) - 2, "Quellen")
    for f in sys.argv[2:]:
        x, sr = sms.load_wav(f)
        y, sr = V.render_noise(x, sr, name)
        base = os.path.splitext(os.path.basename(f))[0]
        out = "nfam_%s_%s.wav" % (name, base)
        sms.save_wav(out, y, sr)
        print("  %-16s -> %s" % (f, out))


if __name__ == "__main__":
    main()
