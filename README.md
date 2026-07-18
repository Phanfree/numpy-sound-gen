# numpy-sound-gen

Kurze Sound-Effekte offline aus einer `.wav`-Vorlage **resynthetisieren** und
verschiedene Geräusche durch **eine gemeinsame Klangfarbe** zu einer zusammen­gehörigen
Serie vereinheitlichen — nur mit `numpy` + `scipy`.

Leichtgewichtig genug für einen **Raspberry Pi Zero 2** (offline; grob 80 ms pro
Sekunde Audio im Ton-Modus, ~20× schneller im Rausch-Modus).

Kein Machine Learning, keine Modelle, keine Cloud — nur klassische DSP:
Spectral Modeling Synthesis, YIN-Tonhöhenschätzung und Cross-Synthesis.

---

## Was es kann

Drei aufeinander aufbauende Fähigkeiten:

### 1. Resynthese (`sms.py` / `render.py`)
Eine `.wav` wird analysiert (verfolgte Sinus-Partials + Rausch-Residuum) und komplett
**prozedural neu erzeugt**. Das Ergebnis klingt wie die Vorlage, ist aber parametrisch
steuerbar (Tonhöhe, Länge, Helligkeit, Varianten) und braucht nur ein paar Zahlen statt
Samples.

```bash
python3 render.py ping.wav out.wav                 # 1:1-Resynthese
python3 render.py ping.wav hoch.wav  --pitch 1.5    # höher
python3 render.py ping.wav kurz.wav  --dur 0.5      # halb so lang
python3 render.py ping.wav var.wav   --seed 3       # leichte Variante
```

### 2. Ton-Modus / Timbre-Transfer (`voice.py` / `family.py`)
Ein Quell-Sound wird auf **Tonhöhe f0(t) + Lautstärke A(t)** reduziert und durch eine
feste **„Instrument-Stimme"** (Obertonrezeptur + Detune + Vibrato) neu gerendert.
Schickt man mehrere verschiedene Sounds durch dieselbe Stimme, klingen sie wie eine
Instrument-Serie — jeder behält aber sein Zeitmuster (Rhythmus, Kontur, Hüllkurve).

```bash
python3 family.py streicher bellen.wav horn.wav kasse.wav   # ein Satz, eine Stimme
```

Stimmen: `synth`, `orgel`, `hohl`, `chip`, `streicher`, `floete`, `epiano`,
`celesta`, `glas`, `bronze`, `drone`.

### 3. Rausch-Modus / Cross-Synthesis (`voice.py` / `noise_family.py`)
Für **geräuschhafte** Quellen (Schuss, Donner, Tippen), die keine Tonhöhe haben: die
originale Rausch-Textur bleibt erhalten (Transienten, Timing), nur die **spektrale
Färbung** wird durch einen gemeinsamen Familien-Filter ersetzt.

```bash
python3 noise_family.py lofi schuss.wav donner.wav tippen.wav
```

Färbungen: `metallisch`, `holz`, `lofi`, `luftig`, `sub`.

---

## Grenzen (ehrlich)

Timbre-Transfer überträgt nur **Tonhöhe + Rhythmus + Hüllkurve**.

- **Tonale Quellen** (Horn, Stimme, Glocke, Kasse, Ping) funktionieren im Ton-Modus
  sehr gut — sie werden zu sauberen „Instrument"-Versionen ihrer selbst.
- **Rausch-/Transient-Quellen** (Schuss, Donner, Tippen) verlieren im Ton-Modus ihre
  Identität (die steckt in der Textur, nicht in der Tonhöhe) und klingen abstrakt.
  Dafür gibt es den Rausch-Modus — und dort ist die **`lofi`-Färbung** in der Praxis
  am brauchbarsten (der Bandpass entfernt genau die Extreme, die sonst abstrakt wirken);
  die stärker verbiegenden Färbungen klingen schnell zu weit weg vom Original.

Kurz: **Je tonaler die Vorlage, desto besser das Ergebnis.**

---

## Installation

```bash
pip install -r requirements.txt
```

`matplotlib` wird nur von den Vergleichs-Skripten (`compare.py`, `family_compare.py`)
gebraucht. Für MP3-Vorlagen vorab mit `ffmpeg` nach WAV wandeln:

```bash
ffmpeg -i input.mp3 -ac 1 -ar 22050 input.wav
```

## Test-Material erzeugen

Das Repo enthält keine Audio-Dateien. Synthetische Test-Quellen (Glocke, Vogel, Morse)
lassen sich generieren mit:

```bash
python3 make_sources.py        # erzeugt src_glocke.wav, src_vogel.wav, src_morse.wav
```

---

## Wie es funktioniert (Kurzfassung)

| Modus | Verfahren |
|---|---|
| Resynthese | STFT → Peak-Picking + Partial-Tracking (deterministischer Teil) + geglättetes Rest-Spektrum (stochastischer Teil) → additive Synthese |
| Ton-Modus | YIN-Tonhöhe (oktavstabil) + RMS-Hüllkurve → Oszillatorbank `f0·ratios` mit fester Obertonrezeptur |
| Rausch-Modus | `\|STFT\|` whitenen → gemeinsame Spektralhüllkurve (Tilt + Formanten) draufmultiplizieren → Originalphase behalten → Lautstärkeverlauf reimposen |

## Dateien

| Datei | Zweck |
|---|---|
| `sms.py` | Spectral Modeling Synthesis (Analyse + Resynthese), WAV-I/O |
| `voice.py` | Timbre-Transfer (Ton-Modus) + Cross-Synthesis (Rausch-Modus), Presets |
| `render.py` | CLI: Resynthese einer Datei mit Reglern |
| `family.py` | CLI: Batch durch eine Instrument-Stimme (Ton-Modus) |
| `noise_family.py` | CLI: Batch durch eine Rausch-Färbung (Rausch-Modus) |
| `make_sources.py` | synthetische Test-Quellen erzeugen |
| `compare.py` / `family_compare.py` | Wellenform-/Spektrogramm-Vergleiche (PNG) |

## Lizenz

MIT — siehe [LICENSE](LICENSE).
