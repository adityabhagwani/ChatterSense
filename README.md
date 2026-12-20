# ChatterSense

**A $15 clip-on sensor that hears machining chatter, suggests a better spindle speed, and logs every event as a decision record.**

Chatter is a self-sustaining vibration between the tool and the part. It ruins surface finish and chips tools, and today it's handled by ear: an experienced machinist hears it, nudges the RPM, and moves on. That decision then disappears. ChatterSense listens with a microphone on an ESP32-S3 and spots the tone that doesn't belong. It suggests a stable spindle speed (with a matching feed), and records what the operator did and whether it worked. Each event becomes one line of structured machinist-decision data: *situation → suggestion → human action → outcome*. That's the raw material a "tribal knowledge" layer between CAD and CAM learns from.

![live view during chatter](docs/live_chatter.png)

## How it works

```mermaid
flowchart LR
    M[MAX9814 mic] -->|analog| E["ESP32-S3<br/>ADC @ 10240 Hz (DMA)<br/>Hann + 1024-pt FFT"]
    E -->|"1 JSON line / 0.1 s<br/>whole spectrum + peaks"| P["Python detector<br/>(same code offline & live)"]
    P -->|suggestion| O[Operator<br/>accept / reject / modify + reason]
    O -->|re-listen 5 s| P
    P --> R[(data/records.jsonl)]
    P -->|L0/L1/L2| L[WS2812B<br/>green / amber / red]
```

**1. Mask what a healthy cut is expected to sound like.** From the RPM and flute count we know the expected tones:
- **Tooth hits** (tooth-passing frequency and all its harmonics, up to Nyquist)
- **Runout** (low spindle harmonics only, see below)
- **Mains hum** (60–300 Hz)

Each gets ±2 bins (±20 Hz) of masking.

**2. Look at what's left.** Noise floor = median of the unmasked bins. The candidate is the largest unmasked local peak. A frame is *flagged* if the candidate is more than **8×** the floor. The MAX9814 has automatic gain control, so only ratios mean anything.

**3. Debounce.** *Chatter* = flagged at the same frequency (±1 bin) for **3 frames in a row** (0.3 s). That rejects clanks and chip hits.

**4. Suggest a speed.** Chatter grows when each tooth meets the wavy surface left by the last tooth out of step. Fit a whole number *k* of chatter waves between tooth hits:

  N_k = 60 · f_c / (flutes · k), restricted to ±15% of the current RPM, closest wins. The feed is scaled by the same ratio to keep chip load constant.

### Worked example
3000 RPM, 4 flutes → 200 tooth hits/s. Chatter at **1850 Hz** → 1850 / 200 = **9.25** waves per tooth hit (out of step).
- k = 9 → 60·1850 / (4·9) = **3083 RPM** (feed 36 → **37.0 IPM**) ← closest, suggested
- k = 10 → **2775 RPM** (alternative)
- k = 8 → 3469 RPM, outside ±15%, not offered

### Why runout is masked only up to 3×
1850 Hz is exactly 37 × 50 Hz (a spindle harmonic at 3000 RPM). It's also within 10 Hz of 31 × 60 Hz. Masking *every* spindle and mains harmonic would hide the chatter itself and blank about 80% of the spectrum. Runout echoes fade fast. We model each order as 0.6× the amplitude of the previous one and mask while its energy is ≥ 10% of the 1× tone, which gives orders 1–3 (50/100/150 Hz). This is a demo-tuned model, to be refit on real recordings ([`runout_model.py`](python/runout_model.py)).

![runout model](docs/runout_model.png)

## Decision record

One JSON object per line, append-only, in `data/records.jsonl`:

```json
{"ts":"2026-12-20T06:52:55+00:00","source":"synthetic","material":"6061-Al","tool":"0.5in 4FL",
 "stickout_in":1.2,"rpm":3000,"flutes":4,"feed_ipm":36,"chatter":true,"chatter_hz":1850,
 "peak_ratio":101.1,"suggested_rpm":3083,"rpm_candidates":[3083,2775],"suggested_feed_ipm":37.0,
 "operator_action":"rejected","applied_rpm":3000,"result":"still_chatter",
 "notes":"thin wall, holding speed; will reduce DOC instead"}
```

On reject or modify the operator is asked for an optional one-line reason. That sentence is where the machinist's knowledge lives. Sample file: [`data/records.jsonl`](data/records.jsonl) (synthetic runs). `python records.py` prints:

```
4 events; 50% suggestions accepted; 67% resolved  (accepted 2, modified 1, rejected 1)
```

## Run it

```bash
pip install -r requirements.txt
cd python
python gen_signals.py                      # data/wav/{clean,chatter,chatter_fixed}.wav
python -m pytest -q tests                  # 14 tests
```

**Phase 1, offline data loop:**
```bash
python run_offline.py ../data/wav/chatter.wav --rpm 3000 --session ../session.example.json \
    --after ../data/wav/chatter_fixed.wav --plot ../docs/spectrum_chatter.png
# CHATTER at 1850 Hz -> SUGGEST 3083 RPM, feed 37.0 IPM -> [a] -> AFTER: CLEAN -> record appended
```

**Phase 2, live:**
```bash
# no board: the Python twin of the firmware feeds the WAVs
python live.py --replay ../data/wav/clean.wav ../data/wav/chatter.wav ../data/wav/chatter_fixed.wav \
    --session ../session.example.json

# with the ESP32-S3 (mic on GPIO1, WS2812B on GPIO10)
arduino-cli compile --upload -p /dev/cu.usbmodemXXXX \
    --fqbn esp32:esp32:esp32s3:CDCOnBoot=cdc firmware/chattersense
python live.py --session ../session.example.json --rpm 3000
# then play clean.wav -> chatter.wav from the laptop speaker; press a, Enter, play chatter_fixed.wav
```
Live keys: `a`/`r`/`m` on a chatter event, `Enter` once the spindle speed is changed (1 s settle + 5 s listen), `R`/`F`/`D` + digits to set rpm/flutes/feed, `Q` quit.

Firmware: hardware-clocked continuous ADC with DMA, so the sample rate is exact (a 8% timing error would turn 1850 Hz into ~1700 Hz and give a wrong RPM). FFT runs on core 1 while core 0 fills the next buffer. It streams the whole spectrum at 1 byte/bin (~7 KB/s) so Python runs the identical detector offline and live. Top-8 peaks alone would miss small, growing chatter next to loud tooth-pass tones.

## Known limitations
- **First-order rule.** Whether a cut is stable also depends on depth of cut, which is what stability-lobe diagrams map. The k-rule picks promising speeds; it doesn't guarantee stability.
- **Chatter frequency shifts after a speed change**, so iterate. That's why every suggestion is followed by a 5 s re-listen and an outcome in the record.
- **MAX9814 AGC:** ratios only, no absolute levels.
- **Runout model is assumed** (0.6×/order, 10% energy cutoff). A loud runout tone well above the floor could false-flag its 4th+ harmonic.
- **Only tested on stand-ins so far:** synthetic WAVs and a laptop speaker. No real mill yet.

## Next steps
1. Real-mill test at a campus shop
2. Accelerometer on the spindle housing vs the mic
3. Threshold vs on-device classifier
4. Export records in Neuramill's dashboard format
5. Pilot with one shop

## Layout
```
python/   detector.py (pure) · records.py · run_offline.py · live.py · gen_signals.py · runout_model.py · tests/
firmware/chattersense/chattersense.ino
data/     records.jsonl · wav/
docs/     figures
```
