"""
sms.py — Spectral Modeling Synthesis (Analyse -> Resynthese) mit numpy/scipy.

Idee (nach Serra/Smith): ein Klang wird zerlegt in
  1. deterministischen Teil  = Summe verfolgter Sinus-Partials (Frequenz/Amplitude
     bewegen sich ueber die Zeit)
  2. stochastischen Teil     = gefiltertes Rauschen, das dem Rest-Spektrum folgt
Aus diesen Parametern wird der Klang komplett neu synthetisiert. Ergebnis klingt
wie die Vorlage, ist aber prozedural (Tonhoehe/Laenge/Timbre steuerbar).

Nur numpy + scipy. Laeuft offline 1:1 auf dem Pi Zero 2.
"""

from __future__ import annotations
import numpy as np
from scipy.io import wavfile
from scipy.signal import get_window, stft, istft


# ---------------------------------------------------------------- WAV I/O ----

def load_wav(path):
    """WAV -> (float64 mono in [-1,1], samplerate). Behandelt uint8/int16/int32/float."""
    sr, data = wavfile.read(path)
    x = data.astype(np.float64)
    dt = data.dtype
    if dt == np.uint8:          # 8-bit PCM ist unsigned, DC-Offset 128
        x -= 128.0
        x /= 128.0
    elif dt == np.int16:
        x /= 32768.0
    elif dt == np.int32:
        x /= 2147483648.0
    # float bleibt wie es ist
    if x.ndim > 1:              # Stereo -> Mono
        x = x.mean(axis=1)
    x -= np.mean(x)             # Rest-DC raus
    peak = np.max(np.abs(x)) + 1e-12
    return x / peak, sr


def save_wav(path, x, sr):
    """float64 [-1,1] -> 16-bit WAV (mit weichem Limiter gegen Clipping)."""
    x = np.asarray(x, dtype=np.float64)
    peak = np.max(np.abs(x)) + 1e-12
    if peak > 1.0:
        x = x / peak
    wavfile.write(path, sr, (x * 32767.0).astype(np.int16))


# ------------------------------------------------------------- Analyse -------

def _parabolic(mag, k):
    """Parabolische Interpolation um Bin k -> (feiner Offset, feiner Peak-Wert)."""
    if k <= 0 or k >= len(mag) - 1:
        return 0.0, mag[k]
    a, b, c = mag[k - 1], mag[k], mag[k + 1]
    denom = (a - 2 * b + c)
    if denom == 0:
        return 0.0, b
    d = 0.5 * (a - c) / denom
    return d, b - 0.25 * (a - c) * d


def _frame_peaks(spec, sr, n_fft, thresh_db, max_peaks, amp_scale):
    """Peaks eines Frame-Spektrums -> Liste (freq_hz, zeit_amp).

    amp_scale kalibriert die FFT-Magnitude auf die reale Sinus-Amplitude im
    Zeitbereich (= 2 / sum(window)); ohne das ist der Sinus-Teil falsch skaliert.
    """
    mag = np.abs(spec)
    if mag.max() <= 0:
        return []
    mag_db = 20 * np.log10(mag / mag.max() + 1e-12)
    peaks = []
    for k in range(1, len(mag) - 1):
        if mag[k] > mag[k - 1] and mag[k] >= mag[k + 1] and mag_db[k] > thresh_db:
            d, pval = _parabolic(mag, k)
            freq = (k + d) * sr / n_fft
            peaks.append((freq, pval * amp_scale))
    peaks.sort(key=lambda p: p[1], reverse=True)
    return peaks[:max_peaks]


def analyze(x, sr, n_fft=1024, hop=256, window="hann",
            thresh_db=-60.0, max_peaks=40, max_tracks=60,
            match_hz=60.0, min_track_frames=3, min_freq=60.0):
    """
    Klang -> Parameter-Dict:
      tracks: Liste von {start, freq[], amp[]}  (Sinus-Partials ueber Zeit)
      residual: {stft-Parameter, mag[frames, bins]}  (stochastisches Rest-Spektrum)
      meta: sr, hop, n_fft, n_frames, length
    """
    win = get_window(window, n_fft)
    amp_scale = 2.0 / np.sum(win)      # FFT-Magnitude -> Zeitbereich-Amplitude
    n = len(x)
    starts = np.arange(0, max(1, n - n_fft), hop)
    n_frames = len(starts)

    # --- pro Frame Peaks finden ---
    frame_peaks = []
    for s in starts:
        frame = x[s:s + n_fft] * win
        spec = np.fft.rfft(frame)
        pk = _frame_peaks(spec, sr, n_fft, thresh_db, max_peaks, amp_scale)
        pk = [p for p in pk if p[0] >= min_freq]      # Sub-Bass-Muell raus
        frame_peaks.append(pk)

    # --- Partial-Tracking: greedy nearest-frequency ueber Frames ---
    tracks = []          # aktive + fertige Tracks
    active = []           # Indizes in `tracks`, die noch weiterlaufen
    for fi, peaks in enumerate(frame_peaks):
        used = [False] * len(peaks)
        still = []
        for ti in active:
            tr = tracks[ti]
            lastf = tr["freq"][-1]
            best, bestj = match_hz, -1
            for j, (f, a) in enumerate(peaks):
                if used[j]:
                    continue
                if abs(f - lastf) < best:
                    best, bestj = abs(f - lastf), j
            if bestj >= 0:
                f, a = peaks[bestj]
                used[bestj] = True
                tr["freq"].append(f)
                tr["amp"].append(a)
                still.append(ti)
            # sonst: Track endet in diesem Frame
        # uebrige Peaks starten neue Tracks
        for j, (f, a) in enumerate(peaks):
            if not used[j]:
                tracks.append({"start": fi, "freq": [f], "amp": [a]})
                still.append(len(tracks) - 1)
        active = still

    # --- schwache/kurze Tracks verwerfen, staerkste behalten ---
    tracks = [t for t in tracks if len(t["freq"]) >= min_track_frames]
    tracks.sort(key=lambda t: np.sum(t["amp"]), reverse=True)
    tracks = tracks[:max_tracks]
    for t in tracks:
        t["freq"] = np.asarray(t["freq"])
        t["amp"] = np.asarray(t["amp"])

    # --- deterministischen Teil synthetisieren, um Residuum zu bilden ---
    det = _synth_tracks(tracks, sr, hop, n)
    residual = x[:len(det)] - det if len(det) else x.copy()

    # --- stochastisches Modell: geglaettetes STFT-Magnitudenspektrum des Rests ---
    f_ax, t_ax, Z = stft(residual, sr, window=window, nperseg=n_fft,
                         noverlap=n_fft - hop, boundary="zeros", padded=True)
    res_mag = np.abs(Z)
    res_mag[f_ax < min_freq, :] = 0.0            # tieffrequentes Rumpeln raus
    # ueber Frequenz glaetten -> spektrale Huellkurve statt Feinstruktur
    res_env = _smooth_cols(res_mag, k=9)

    return {
        "tracks": tracks,
        "residual": {"mag": res_env, "n_fft": n_fft, "hop": hop, "window": window},
        "meta": {"sr": sr, "hop": hop, "n_fft": n_fft,
                 "n_frames": n_frames, "length": n},
    }


def _smooth_cols(M, k=9):
    """Jede Spalte (=ein Frame-Spektrum) ueber die Frequenz glaetten."""
    if k < 3:
        return M
    ker = np.ones(k) / k
    out = np.empty_like(M)
    for j in range(M.shape[1]):
        out[:, j] = np.convolve(M[:, j], ker, mode="same")
    return out


# ----------------------------------------------------------- Synthese --------

def _synth_tracks(tracks, sr, hop, n_out, pitch=1.0, dur=1.0, bright=1.0):
    """Sinus-Partials -> Zeitsignal (phasenkontinuierlich).

    pitch  : Frequenz-Faktor (2.0 = eine Oktave hoeher)
    dur    : Zeit-Dehnung (2.0 = doppelt so lang)
    bright : hebt/senkt hohe Partials (>1 heller, <1 dumpfer)
    """
    total = int(round(n_out * dur))
    if total <= 0 or not tracks:
        return np.zeros(max(0, total))
    out = np.zeros(total)
    nyq = sr * 0.5
    for tr in tracks:
        f = tr["freq"] * pitch
        a = tr["amp"].copy()
        if bright != 1.0:                       # Timbre-Tilt anhand Frequenz
            a = a * (tr["freq"] / (tr["freq"].mean() + 1e-9)) ** np.log2(max(bright, 1e-6))
        nf = len(f)
        # Frame-Zeitachse (gedehnt) auf Sample-Achse interpolieren
        frame_pos = (tr["start"] + np.arange(nf)) * hop * dur
        smp = np.arange(total)
        lo, hi = frame_pos[0], frame_pos[-1]
        inside = (smp >= lo) & (smp <= hi)
        if not np.any(inside):
            continue
        idx = smp[inside]
        fi = np.interp(idx, frame_pos, f)
        ai = np.interp(idx, frame_pos, a)
        fi = np.clip(fi, 0.0, nyq)              # kein Aliasing
        phase = np.cumsum(2 * np.pi * fi / sr)
        seg = ai * np.sin(phase)
        # weiche Raender gegen Klicks
        edge = min(64, len(seg) // 2)
        if edge > 0:
            ramp = np.linspace(0, 1, edge)
            seg[:edge] *= ramp
            seg[-edge:] *= ramp[::-1]
        out[idx] += seg
    return out


def _synth_residual(res, sr, dur=1.0, amount=1.0, seed=0):
    """Stochastischer Teil: weisses Rauschen, gefiltert auf das Rest-Spektrum."""
    mag = res["mag"]
    if mag.size == 0 or amount <= 0:
        return np.zeros(0)
    n_fft, hop = res["n_fft"], res["hop"]
    rng = np.random.default_rng(seed)
    if dur != 1.0:                              # Frames zeitlich strecken/stauchen
        nfr = max(1, int(round(mag.shape[1] * dur)))
        xp = np.linspace(0, 1, mag.shape[1])
        xq = np.linspace(0, 1, nfr)
        mag = np.stack([np.interp(xq, xp, mag[i]) for i in range(mag.shape[0])])
    # zufaellige Phase draufsetzen, dann ISTFT
    phase = rng.uniform(-np.pi, np.pi, size=mag.shape)
    Z = mag * np.exp(1j * phase)
    _, y = istft(Z, sr, window=res["window"], nperseg=n_fft,
                 noverlap=n_fft - hop, boundary=True)
    return y * amount


def synthesize(params, pitch=1.0, dur=1.0, bright=1.0,
               residual=1.0, seed=0):
    """Parameter -> Audio (float64). Alle Regler optional."""
    meta = params["meta"]
    sr, hop, n = meta["sr"], meta["hop"], meta["length"]
    det = _synth_tracks(params["tracks"], sr, hop, n,
                        pitch=pitch, dur=dur, bright=bright)
    sto = _synth_residual(params["residual"], sr, dur=dur, amount=residual, seed=seed)
    m = max(len(det), len(sto))
    out = np.zeros(m)
    if len(det):
        out[:len(det)] += det
    if len(sto):
        out[:len(sto)] += sto
    peak = np.max(np.abs(out)) + 1e-12
    return out / peak if peak > 1 else out, sr
