import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import detector as d  # noqa: E402
import gen_signals as g  # noqa: E402

FS = g.FS


def run(x, rpm=3000, flutes=4):
    return d.analyze_signal(x, FS, rpm, flutes)


def tone(f, a, dur=2.0):
    t = np.arange(int(dur * FS)) / FS
    return a * np.sin(2 * np.pi * f * t)


def noise(dur=2.0, s=0.02, seed=0):
    return s * np.random.default_rng(seed).standard_normal(int(dur * FS))


def test_rpm_suggestion_worked_example():
    best, cands = d.suggest_rpm(1850, 4, 3000, 2550, 3450)
    assert best == 3083          # k = 9
    assert cands[:2] == [3083, 2775]  # k = 10 is the alternative


def test_default_range_and_feed():
    best, cands = d.suggest_rpm(1850, 4, 3000)   # +-15% -> 2550..3450
    assert cands == [3083, 2775]                 # k=8 (3469) is just outside
    assert d.matching_feed(36.0, 3000, best) == 37.0
    assert d.matching_feed(None, 3000, best) is None


def test_runout_orders_from_model():
    assert d.runout_orders() == 3                # 100%, 36%, 13% kept; 5% dropped


def test_injected_1850_tone_is_chatter():
    r = run(noise() + tone(1850, 0.05))
    assert r["chatter"]
    assert abs(r["chatter_hz"] - 1850) < 5


def test_clean_noise_no_chatter():
    assert not run(noise())["chatter"]


def test_runout_150hz_does_not_flag():
    r = run(noise() + tone(150, 0.2))
    assert r["n_flagged"] == 0


def test_mains_hum_does_not_flag():
    r = run(noise() + tone(60, 0.2) + tone(120, 0.1) + tone(180, 0.1))
    assert r["n_flagged"] == 0


def test_synthetic_files():
    t, clean = g.machining(3000)
    assert not run(clean)["chatter"]
    r = run(clean + g.chatter_tone(t))
    assert r["chatter"] and abs(r["chatter_hz"] - 1850) < 10
    _, fixed = g.machining(3083, seed=8)
    assert not run(fixed, rpm=3083)["chatter"]


def test_tracker_needs_consecutive_frames():
    cfg = d.DetectorConfig()
    tr = d.ChatterTracker(cfg)
    hit = d.FrameResult(True, 1850.0, 185, 20.0, 1.0, None)
    miss = d.FrameResult(False, None, None, 1.0, 1.0, None)
    assert [tr.update(f) for f in [hit, hit, miss, hit, hit, hit]] == [False, False, False, False, False, True]
    # frequency jump resets the run
    tr.reset()
    far = d.FrameResult(True, 900.0, 90, 20.0, 1.0, None)
    assert [tr.update(f) for f in [hit, hit, far]] == [False, False, False]


def room(dur=2.0, seed=3):
    """Realistic room: loud-low / quiet-high noise (like the measured Mac mic) + a 261 Hz fan hum."""
    rng = np.random.default_rng(seed)
    n = int(dur * FS)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    spec *= 1 / np.maximum(f, 50) ** 1.2           # steep slope, ~35 dB over 250 Hz -> 4 kHz
    x = np.fft.irfft(spec, n)
    x = 0.02 * x / x.std()
    return x + tone(261, 0.03, dur)


def frames_mags(x):
    return [d.spectrum(x[i:i + 1024], FS)[1] for i in range(0, len(x) - 1023, 1024)]


def test_room_without_baseline_false_alarms():
    assert run(room())["chatter"]          # the bug seen on the real Mac mic


def test_baseline_fixes_room_and_still_catches_chatter():
    base = d.make_baseline(frames_mags(room(seed=1)))
    freqs = np.fft.rfftfreq(1024, 1 / FS)

    def verdict(x):
        tr = d.ChatterTracker()
        hits = [tr.update(d.analyze_spectrum(freqs, m, 3000, 4, baseline=base)) for m in frames_mags(x)]
        return any(hits), tr

    assert not verdict(room(seed=2))[0]
    hit, tr = verdict(room(seed=2) + tone(1850, 0.01))
    assert hit and abs(tr.best.cand_hz - 1850) < 5


def test_baseline_is_gain_proof():
    base = d.make_baseline(frames_mags(room(seed=1)))
    freqs = np.fft.rfftfreq(1024, 1 / FS)
    m = frames_mags(room(seed=2) + tone(1850, 0.01))[5]
    a = d.analyze_spectrum(freqs, m, 3000, 4, baseline=base)
    b = d.analyze_spectrum(freqs, 7.0 * m, 3000, 4, baseline=base)   # AGC turned everything up
    assert a.flagged and b.flagged and abs(a.peak_ratio - b.peak_ratio) < 1e-6
