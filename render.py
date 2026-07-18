#!/usr/bin/env python3
"""
render.py — WAV analysieren und resynthetisieren.

  python3 render.py ping.wav out.wav
  python3 render.py ping.wav out_hi.wav --pitch 1.5 --dur 1.0
  python3 render.py ping.wav out_var.wav --seed 3      # leichte Variante

Regler:
  --pitch F     Frequenz-Faktor (2.0 = Oktave hoeher)
  --dur   F     Zeit-Dehnung (0.5 = halb so lang)
  --bright F    Timbre heller (>1) / dumpfer (<1)
  --residual F  Anteil des Rausch-Teils (0 = nur Sinus-Partials)
  --seed  N     Zufallssaat des Rausch-Teils (fuer Varianten)
"""
import argparse
import numpy as np
import sms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infile")
    ap.add_argument("outfile")
    ap.add_argument("--pitch", type=float, default=1.0)
    ap.add_argument("--dur", type=float, default=1.0)
    ap.add_argument("--bright", type=float, default=1.0)
    ap.add_argument("--residual", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    x, sr = sms.load_wav(args.infile)
    params = sms.analyze(x, sr)
    ntr = len(params["tracks"])
    strongest = sorted(params["tracks"], key=lambda t: np.sum(t["amp"]),
                       reverse=True)[:5]
    print(f"[analyse] {args.infile}: sr={sr}, {len(x)} samples, "
          f"{len(x)/sr:.3f}s, {ntr} partials verfolgt")
    for i, t in enumerate(strongest):
        print(f"  partial {i+1}: ~{t['freq'].mean():6.1f} Hz  "
              f"(start {t['freq'][0]:.0f} -> ende {t['freq'][-1]:.0f} Hz), "
              f"{len(t['freq'])} frames")

    y, sr = sms.synthesize(params, pitch=args.pitch, dur=args.dur,
                           bright=args.bright, residual=args.residual,
                           seed=args.seed)
    sms.save_wav(args.outfile, y, sr)
    print(f"[synthese] -> {args.outfile}  ({len(y)/sr:.3f}s)")


if __name__ == "__main__":
    main()
