"""
voice.py — Timbre-Transfer: verschiedene Quell-Sounds durch EINE gemeinsame
"Instrument-Stimme" rendern, damit sie als Familie zusammenklingen.

Prinzip:
  Quelle  --> Kontroll-Signal  f0(t) (Tonhoehe) + A(t) (Lautstaerke)
  Stimme  --> feste Klangfarbe: Frequenz-Verhaeltnisse + Obertonrezeptur + Rausch
  Render  --> Oszillatorbank(f0 * ratios) * amps * A(t)   [+ optional Rauschrest]

Die Quelle liefert also nur noch *was wann wie laut* (ihre Identitaet), die
Stimme bestimmt *wie es klingt* (der gemeinsame Charakter).
"""

from __future__ import annotations
import numpy as np
from scipy.signal import get_window, stft, istft
from scipy.ndimage import uniform_filter1d, median_filter
import sms


# ---------------------------------------------------------- Stimm-Presets ----
# ratios : Frequenz-Vielfache von f0 (ganzzahlig = harmonisch, krumm = metallisch)
# amps   : relative Amplitude je Teilton (= die Obertonrezeptur = das Timbre)
# noise  : Anteil des originalen Rausch-Rests, der beigemischt wird (0..1)

def _harm(n):        # ganzzahlige Harmonische 1..n
    return np.arange(1, n + 1, dtype=float)


# Optionale Keys je Stimme:
#   detune       : Bruchteil (0.005 = ~9 ct) fuer eine verstimmte Zweitschicht
#   vibrato      : Tiefe als Bruchteil der Frequenz (0.008 ~ 14 ct)
#   vibrato_rate : Vibrato-Frequenz in Hz

VOICES = {
    # ---- harmonisch, "sauber" ------------------------------------------------
    # voller Synth (saegezahn-artig: alle Harmonischen, 1/n)
    "synth": {
        "ratios": _harm(10), "amps": 1.0 / _harm(10),
        "noise": 0.12, "detune": 0.004,
    },
    # Orgel / Drawbar: betonte Oktav-/Quint-Obertoene, sehr sauber
    "orgel": {
        "ratios": np.array([1, 2, 3, 4, 6, 8]),
        "amps": np.array([1.0, 0.6, 0.75, 0.4, 0.3, 0.2]),
        "noise": 0.04, "vibrato": 0.004, "vibrato_rate": 6.0,
    },
    # hohl / Klarinette-artig: nur ungerade Harmonische
    "hohl": {
        "ratios": np.array([1, 3, 5, 7, 9]),
        "amps": np.array([1.0, 0.4, 0.25, 0.15, 0.1]),
        "noise": 0.06,
    },
    # Chip / 8-bit-Blip: ungerade Harmonische bis hoch (buzzy, retro)
    "chip": {
        "ratios": np.array([1, 3, 5, 7, 9, 11, 13, 15]),
        "amps": 1.0 / np.array([1, 3, 5, 7, 9, 11, 13, 15]),
        "noise": 0.02,
    },
    # ---- ausdrucksstark (Detune / Vibrato) -----------------------------------
    # Streicher-Ensemble: dichte Obertoene, breit verstimmt + Vibrato
    "streicher": {
        "ratios": _harm(12), "amps": 1.0 / _harm(12) ** 0.9,
        "noise": 0.08, "detune": 0.007, "vibrato": 0.008, "vibrato_rate": 5.5,
    },
    # Floete: fast reiner Ton, viel Atem-Rauschen, sanftes Vibrato
    "floete": {
        "ratios": np.array([1, 2, 3]), "amps": np.array([1.0, 0.2, 0.06]),
        "noise": 0.28, "vibrato": 0.006, "vibrato_rate": 5.0,
    },
    # E-Piano / Rhodes: starker Grundton + "Tine"-Glanz hoeher, leicht detune
    "epiano": {
        "ratios": np.array([1, 2, 3, 4, 5, 6]),
        "amps": np.array([1.0, 0.5, 0.3, 0.55, 0.15, 0.2]),
        "noise": 0.05, "detune": 0.004,
    },
    # ---- inharmonisch / metallisch -------------------------------------------
    # glaesern / Celesta: hell, hohe Teiltoene, leicht inharmonisch
    "celesta": {
        "ratios": np.array([1.0, 2.01, 4.02, 7.05, 10.2]),
        "amps": np.array([1.0, 0.6, 0.35, 0.2, 0.12]),
        "noise": 0.03,
    },
    # Glocke (bronze): klassische Glocken-Teiltoene inkl. Hum + Terz
    "glas": {
        "ratios": np.array([1.0, 2.0, 2.76, 3.76, 5.4, 6.8]),
        "amps": np.array([1.0, 0.5, 0.65, 0.3, 0.25, 0.15]),
        "noise": 0.05,
    },
    "bronze": {
        "ratios": np.array([0.56, 1.0, 1.5, 2.0, 2.66, 3.5, 5.4]),
        "amps": np.array([0.4, 1.0, 0.4, 0.5, 0.35, 0.3, 0.2]),
        "noise": 0.05,
    },
    # ---- dunkel / atmosphaerisch ---------------------------------------------
    # Drone: Suboktave + tiefe Obertoene, breit, leises Vibrato
    "drone": {
        "ratios": np.array([0.5, 1.0, 1.5, 2.0, 3.0]),
        "amps": np.array([0.5, 1.0, 0.3, 0.5, 0.2]),
        "noise": 0.1, "detune": 0.008, "vibrato": 0.003, "vibrato_rate": 3.0,
    },
}


# ------------------------------------------------ Kontroll-Signal aus Quelle -

def _yin_f0(frame, sr, tau_min, tau_max, thresh=0.15):
    """Vereinfachtes YIN: robuste Tonhoehe je Frame (kein Oktavsprung).

    Rueckgabe (f0_hz, aperiodicity). aperiodicity ~0 = klar tonal, ~1 = Rauschen.
    """
    W = len(frame)
    d = np.empty(tau_max + 1)
    d[0] = 0.0
    for tau in range(1, tau_max + 1):        # Differenzfunktion
        diff = frame[:W - tau] - frame[tau:W]
        d[tau] = np.dot(diff, diff)
    # kumulativ mittelwert-normiert (das ist der YIN-Trick gegen Oktavfehler)
    cmnd = np.ones(tau_max + 1)
    run = 0.0
    for tau in range(1, tau_max + 1):
        run += d[tau]
        cmnd[tau] = d[tau] * tau / (run + 1e-12)
    # erstes Tal unter Schwelle ab tau_min, sonst globales Minimum
    tau = 0
    for t in range(tau_min, tau_max):
        if cmnd[t] < thresh and cmnd[t] <= cmnd[t + 1]:
            tau = t
            break
    if tau == 0:
        tau = tau_min + int(np.argmin(cmnd[tau_min:tau_max]))
    # parabolische Verfeinerung (Korrektur auf +-1 Bin begrenzen)
    aper = float(cmnd[tau])
    if 0 < tau < tau_max:
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = (a - 2 * b + c)
        if denom != 0:
            off = 0.5 * (a - c) / denom
            tau = tau + float(np.clip(off, -1.0, 1.0))
    return sr / tau, aper


def extract_control(x, sr, n_fft=1024, hop=256, fmin=110.0, fmax=2500.0,
                    aper_thresh=0.55):
    """Quelle -> (f0[frames], amp[frames], hop, sr).

    f0  : Tonhoehe je Frame per YIN (oktavstabil), Luecken/Unvoiced gehalten.
    amp : Frame-Lautstaerke (RMS).
    aper_thresh : ab welcher Aperiodizitaet ein Frame als "kein Ton" gilt
                  (Rauschen/Transient) -> haelt die letzte Tonhoehe.
    """
    win = get_window("hann", n_fft)
    starts = np.arange(0, max(1, len(x) - n_fft), hop)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n_fft - 1, int(sr / fmin))
    f0 = np.zeros(len(starts))
    amp = np.zeros(len(starts))
    aper = np.ones(len(starts))
    for i, s in enumerate(starts):
        seg = x[s:s + n_fft]
        amp[i] = np.sqrt(np.mean((seg * win) ** 2))
        f0[i], aper[i] = _yin_f0(seg, sr, tau_min, tau_max)

    # voiced = laut genug UND periodisch genug
    voiced = (amp > amp.max() * 0.04) & (aper < aper_thresh)
    if voiced.any():
        last = f0[voiced][0]
        for i in range(len(f0)):
            if voiced[i]:
                last = f0[i]
            else:
                f0[i] = last                 # Luecken/Rauschen: Tonhoehe halten
        f0 = median_filter(f0, size=7)       # Ausreisser raus
        f0 = uniform_filter1d(f0, 3)
    else:
        f0[:] = 220.0                        # rein tonloses Signal -> fester Ton
    amp = uniform_filter1d(amp, 3)
    return f0, amp, hop, sr


# ------------------------------------------------------- Render durch Stimme -

def render_voice(x, sr, voice, n_fft=1024, hop=256,
                 residual_mix=None, glide=1.0, seed=0, out_sr=22050):
    """Quell-Audio -> Audio in der Klangfarbe der Stimme.

    glide         : 0..1, wie sehr f0-Bewegungen folgen (1 = voll, 0 = ein Ton)
    residual_mix  : ueberschreibt voice['noise'] falls gesetzt
    out_sr        : Ausgabe-Samplerate (hoeher = Platz fuer Obertoene hoher
                    Quellen; die Synthese ist ohnehin kuenstlich)
    """
    if isinstance(voice, str):
        voice = VOICES[voice]
    ratios = np.asarray(voice["ratios"], float)
    amps = np.asarray(voice["amps"], float)
    noise_amt = voice.get("noise", 0.0) if residual_mix is None else residual_mix

    f0, env, hop, sr = extract_control(x, sr, n_fft=n_fft, hop=hop)
    if glide != 1.0:                      # Tonhoehen-Bewegung abschwaechen
        base = np.median(f0[f0 > 0]) if np.any(f0 > 0) else f0.mean()
        f0 = base + (f0 - base) * glide

    dur = len(x) / sr
    n = int(round(dur * out_sr))           # Ausgabe bei out_sr
    frame_pos_s = np.arange(len(f0)) * hop / sr    # Frame-Zeiten in Sekunden
    tt = np.arange(n) / out_sr
    f0_s = np.interp(tt, frame_pos_s, f0)
    env_s = np.interp(tt, frame_pos_s, env)
    env_s /= env_s.max() + 1e-12

    vib = voice.get("vibrato", 0.0)
    if vib > 0:                            # Tonhoehen-LFO
        f0_s = f0_s * (1 + vib * np.sin(2 * np.pi * voice.get("vibrato_rate", 5.5) * tt))

    nyq = out_sr * 0.5

    def bank(f0arr):
        """Oszillatorbank fuer eine Tonhoehen-Kurve (phasenkohaerent)."""
        bp = np.cumsum(2 * np.pi * f0arr / out_sr)
        o = np.zeros(n)
        for r, a in zip(ratios, amps):
            mask = (f0arr * r) < nyq       # Teiltoene ueber Nyquist weglassen
            o += a * np.where(mask, np.sin(bp * r), 0.0)
        return o

    out = bank(f0_s)
    detune = voice.get("detune", 0.0)      # verstimmte Zweit-/Drittschicht = warm/breit
    if detune > 0:
        out += 0.7 * bank(f0_s * (1 + detune))
        out += 0.7 * bank(f0_s * (1 - detune))
    out *= env_s

    # optional: originalen Rausch-Rest der Quelle beimischen (Luft/Textur)
    if noise_amt > 0:
        params = sms.analyze(x, sr, n_fft=n_fft, hop=hop)
        res = sms._synth_residual(params["residual"], sr, amount=1.0, seed=seed)
        res = np.interp(tt, np.arange(len(res)) / sr, res)   # auf out_sr bringen
        out += noise_amt * res * env_s

    peak = np.max(np.abs(out)) + 1e-12
    return out / peak, out_sr


# ============================================================================
# RAUSCH-MODUS (Cross-Synthesis) — fuer tonlose/geraeuschhafte Quellen.
# Keine Tonhoehe: originale Rausch-Textur behalten, nur die spektrale Faerbung
# durch eine gemeinsame Familien-Huellkurve ersetzen.
# ============================================================================

# Rausch-"Stimmen": jede definiert eine feste spektrale Faerbung.
#   tilt   : Breitband-Neigung in dB/Oktave (negativ = dunkel, positiv = hell)
#   res    : Resonanzen (Formanten) als (freq_hz, bandbreite_hz, verstaerkung)
#   whiten : 0..1 wie stark die Eigenfaerbung der Quelle entfernt wird
NOISE_VOICES = {
    # metallisch: hell, Resonanzen im oberen Mittenbereich -> blechern
    "metallisch": {
        "tilt": 3.0, "whiten": 0.8,
        "res": [(2600, 500, 3.0), (4200, 700, 2.0)],
    },
    # holzig / Box: warme Mitten, gedaempfte Hoehen -> "in einer Holzkiste"
    "holz": {
        "tilt": -3.0, "whiten": 0.7,
        "res": [(700, 300, 3.0), (1500, 500, 1.5)],
    },
    # lofi / Radio: schmales Band 300-3000 Hz -> alter Lautsprecher
    "lofi": {
        "tilt": 0.0, "whiten": 0.6,
        "res": [(1200, 900, 3.0)],
    },
    # luftig: Hoehen-Anhebung -> hauchig/zischend
    "luftig": {
        "tilt": 4.5, "whiten": 0.85,
        "res": [(5000, 2000, 2.0)],
    },
    # sub / dunkel: tiefe Betonung, Hoehen weg -> tiefes Grollen
    "sub": {
        "tilt": -5.0, "whiten": 0.7,
        "res": [(180, 120, 4.0)],
    },
}


def _family_envelope(f_ax, tilt, res, ref=1000.0):
    """Feste Familien-Spektralhuellkurve E_fam(f) aus Tilt + Resonanzen."""
    with np.errstate(divide="ignore"):
        octaves = np.log2((f_ax + 1e-9) / ref)
    env = 10.0 ** ((tilt * octaves) / 20.0)      # Breitband-Neigung
    bumps = np.ones_like(f_ax)
    for fc, bw, g in res:                         # Resonanz-Formanten
        bumps += g * np.exp(-0.5 * ((f_ax - fc) / bw) ** 2)
    env = env * bumps
    return env / (env.max() + 1e-12)


def render_noise(x, sr, noise_voice, n_fft=1024, hop=256, keep_env=True):
    """Geraeuschhafte Quelle -> gleiche Textur, gemeinsame Familien-Faerbung.

    Cross-Synthesis: |STFT| whitenen -> E_fam draufmultiplizieren -> Originalphase
    behalten (Transienten bleiben) -> optional Original-Lautstaerkeverlauf erhalten.
    """
    if isinstance(noise_voice, str):
        noise_voice = NOISE_VOICES[noise_voice]
    whiten = noise_voice.get("whiten", 0.7)

    f_ax, t_ax, Z = stft(x, sr, window="hann", nperseg=n_fft,
                         noverlap=n_fft - hop, boundary="zeros", padded=True)
    mag = np.abs(Z)
    phase = np.angle(Z)

    # Eigenfaerbung der Quelle (geglaettete Spektralhuellkurve je Frame)
    e_src = sms._smooth_cols(mag, k=21) + 1e-9
    e_src /= np.median(e_src, axis=0, keepdims=True) + 1e-12   # nur Form, kein Pegel

    e_fam = _family_envelope(f_ax, noise_voice.get("tilt", 0.0),
                             noise_voice.get("res", []))[:, None]

    new_mag = mag / (e_src ** whiten) * e_fam
    _, y = istft(new_mag * np.exp(1j * phase), sr, window="hann",
                 nperseg=n_fft, noverlap=n_fft - hop, boundary=True)

    if keep_env and len(y):                       # Original-Lautstaerkeverlauf erhalten
        m = min(len(x), len(y))
        x, y = x[:m], y[:m]
        eo = uniform_filter1d(np.abs(x), 220) + 1e-6
        ey = uniform_filter1d(np.abs(y), 220) + 1e-6
        y = y * (eo / ey)

    peak = np.max(np.abs(y)) + 1e-12
    return y / peak, sr
