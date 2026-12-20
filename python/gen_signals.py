"""Synthetic test WAVs for ChatterSense.

clean.wav          3000 RPM, 4FL: runout (50/100/150 Hz) + tooth-pass harmonics
                   (200, 400, ...) + 60 Hz hum + broadband noise
chatter.wav        same + an 1850 Hz tone that grows from nothing (self-excited)
chatter_fixed.wav  the cut re-run at 3083 RPM, no chatter tone
clean_heavy.wav    a heavier healthy cut at 3000 RPM (louder, still no chatter)

Usage: python gen_signals.py [outdir]   (default: ../data/wav)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from detector import RUNOUT_R

FS = 10240      # 10 Hz/bin at N=1024
DUR = 12.0
SEED = 7


def machining(rpm, flutes=4, dur=DUR, fs=FS, seed=SEED, tooth_gain=1.0, noise=0.02):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fs)) / fs
    f_s = rpm / 60
    f_tp = f_s * flutes
    x = np.zeros_like(t)
    # runout: echoes fade per the runout model (amplitude x0.6 per order)
    for k in range(1, 11):
        x += 0.06 * RUNOUT_R ** (k - 1) * np.sin(2 * np.pi * k * f_s * t + rng.uniform(0, 6.28))
    # tooth passing: strong fundamental, decaying harmonics up to ~3 kHz
    k = 1
    while k * f_tp < 3000:
        x += tooth_gain * 0.10 / k ** 0.8 * np.sin(2 * np.pi * k * f_tp * t + rng.uniform(0, 6.28))
        k += 1
    # mains hum leaking into the mic chain
    for k, a in [(1, 0.04), (2, 0.02), (3, 0.015)]:
        x += a * np.sin(2 * np.pi * k * 60 * t + rng.uniform(0, 6.28))
    x += noise * rng.standard_normal(len(t))   # broadband cutting noise
    return t, x


def chatter_tone(t, f=1850, a_max=0.12, t_on=1.0, tau=0.8):
    """Self-excited growth: starts at t_on, rises like 1-exp, small FM wobble."""
    env = a_max * np.clip(1 - np.exp(-(t - t_on) / tau), 0, None) * (t > t_on)
    wobble = 0.5 * np.sin(2 * np.pi * 0.7 * t)          # +-0.5 Hz drift
    phase = 2 * np.pi * np.cumsum(f + wobble) / FS
    return env * np.sin(phase)


def write(path, x):
    x = 0.8 * x / np.max(np.abs(x))
    wavfile.write(path, FS, (x * 32767).astype(np.int16))
    print(f"wrote {path}")


def main(outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    t, clean = machining(3000)
    write(out / "clean.wav", clean)
    write(out / "chatter.wav", clean + chatter_tone(t))
    _, fixed = machining(3083, seed=SEED + 1)
    write(out / "chatter_fixed.wav", fixed)
    # a heavier but healthy cut at 3000 RPM: louder tooth hits + more cutting noise, no chatter
    _, heavy = machining(3000, seed=SEED + 2, tooth_gain=2.0, noise=0.04)
    write(out / "clean_heavy.wav", heavy)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "wav")
