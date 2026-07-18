#!/usr/bin/env python3
"""
family.py — einen Batch Quell-Sounds durch EINE Stimme rendern (Sound-Familie).

  python3 family.py synth  ping.wav src_glocke.wav src_vogel.wav src_morse.wav
  python3 family.py glas   *.wav

Ausgabe: fam_<stimme>_<quelle>.wav  je Quelle.
"""
import sys
import os
import numpy as np
import voice as V
import sms


def main():
    voicename = sys.argv[1]
    infiles = sys.argv[2:]
    if voicename not in V.VOICES:
        print("Stimmen:", ", ".join(V.VOICES)); return
    print("Stimme:", voicename, "->", len(infiles), "Quellen")
    for f in infiles:
        x, sr = sms.load_wav(f)
        y, sr = V.render_voice(x, sr, voicename)
        base = os.path.splitext(os.path.basename(f))[0]
        out = "fam_%s_%s.wav" % (voicename, base)
        sms.save_wav(out, y, sr)
        print("  %-16s -> %s" % (f, out))


if __name__ == "__main__":
    main()
