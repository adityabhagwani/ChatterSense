"""ChatterSense core detector: pure functions, no I/O.

Shared by run_offline.py (WAV files) and live.py (ESP32 serial frames), so the
decision logic is identical in both paths.

Pipeline per frame:
  samples --Hann+FFT--> magnitude spectrum
          --mask expected tones--> noise floor (median) + biggest unexpected peak
          --ratio > thresh--> frame flagged
  ChatterTracker: flagged at the same frequency (+-1 bin) for >= N frames -> chatter
  suggest_rpm: N_k = 60*f_c / (flutes*k), nearest in-range candidate wins.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---- defaults (tune on real signals) ----
N_FFT = 1024
THRESH = 8.0          # candidate / noise floor ratio to flag a frame
N_CONSEC = 3          # consecutive flagged frames at ~same freq = chatter
MASK_BINS = 2         # +- bins masked around each expected tone
RUNOUT_R = 0.6        # runout echo model: each spindle harmonic has 0.6x the amplitude of the last
RUNOUT_CUTOFF = 0.10  # mask spindle harmonics while their energy >= 10% of the 1x (-> orders 1..3)
MAINS_HZ = 60.0
MAINS_ORDERS = 5      # 60,120,...,300 Hz
F_MIN_HZ = 30.0       # probe band: ignore DC / sub-audio bins ...
F_MAX_HZ = None       # ... and optionally above this (laptop demo: 400-3000 Hz, see live.py --mic)


@dataclass
class DetectorConfig:
    thresh: float = THRESH
    n_consec: int = N_CONSEC
    mask_bins: int = MASK_BINS
    runout_r: float = RUNOUT_R
    runout_cutoff: float = RUNOUT_CUTOFF
    mains_hz: float = MAINS_HZ
    mains_orders: int = MAINS_ORDERS
    f_min_hz: float = F_MIN_HZ
    f_max_hz: float | None = F_MAX_HZ


@dataclass
class FrameResult:
    flagged: bool
    cand_hz: float | None      # interpolated frequency of biggest unexpected peak
    cand_bin: int | None
    peak_ratio: float          # candidate magnitude / noise floor
    floor: float
    mask: np.ndarray = field(repr=False)  # True = expected (masked) bin
    ref: np.ndarray | None = field(default=None, repr=False)  # per-bin "1x floor" level, raw units


def spectrum(samples: np.ndarray, fs: float, n: int = N_FFT):
    """Hann window + rFFT of the first n samples. Returns (freqs, mags)."""
    x = np.asarray(samples[:n], dtype=float)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    x = x - x.mean()
    mags = np.abs(np.fft.rfft(x * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    return freqs, mags


def runout_orders(r: float = RUNOUT_R, cutoff: float = RUNOUT_CUTOFF) -> int:
    """How many spindle harmonics to mask: energy of order k is r^(2(k-1))."""
    k = 1
    while r ** (2 * k) >= cutoff:   # energy of order k+1
        k += 1
    return k


def expected_freqs(rpm: float, flutes: int, nyquist: float, cfg: DetectorConfig) -> list[float]:
    """Tones a healthy cut is expected to make (not chatter)."""
    f_s = rpm / 60.0
    f_tp = f_s * flutes
    out = []
    # tooth-passing harmonics, all the way up
    k = 1
    while k * f_tp <= nyquist:
        out.append(k * f_tp)
        k += 1
    # spindle / runout harmonics, low orders only (runout_model.py): masking all
    # of them would blank most of the spectrum and hide e.g. 1850 Hz = 37 x 50 Hz
    orders = runout_orders(cfg.runout_r, cfg.runout_cutoff)
    out += [k * f_s for k in range(1, orders + 1) if k * f_s <= nyquist]
    # mains hum
    out += [k * cfg.mains_hz for k in range(1, cfg.mains_orders + 1) if k * cfg.mains_hz <= nyquist]
    return out


def build_mask(freqs: np.ndarray, rpm: float, flutes: int, cfg: DetectorConfig) -> np.ndarray:
    df = freqs[1] - freqs[0]
    mask = freqs < cfg.f_min_hz
    if cfg.f_max_hz is not None:
        mask |= freqs > cfg.f_max_hz
    for f in expected_freqs(rpm, flutes, freqs[-1], cfg):
        mask |= np.abs(freqs - f) <= cfg.mask_bins * df + 1e-9
    return mask


def _interp_peak(mags: np.ndarray, i: int) -> float:
    """Parabolic interpolation on log magnitude -> fractional bin offset."""
    if i <= 0 or i >= len(mags) - 1:
        return 0.0
    a, b, c = np.log(mags[i - 1] + 1e-12), np.log(mags[i] + 1e-12), np.log(mags[i + 1] + 1e-12)
    den = a - 2 * b + c
    return 0.0 if den == 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def make_baseline(mag_frames) -> np.ndarray:
    """Quiet-room fingerprint: per-bin median over many frames (one frame is too noisy)."""
    return np.median(np.asarray(mag_frames, dtype=float), axis=0)


def analyze_spectrum(freqs: np.ndarray, mags: np.ndarray, rpm: float, flutes: int,
                     cfg: DetectorConfig | None = None, baseline: np.ndarray | None = None) -> FrameResult:
    """One frame's verdict from a magnitude spectrum.

    baseline (optional): quiet-room spectrum, same bins. Each bin is first divided by
    it ("how much louder than the quiet room at this pitch"), which cancels the room's
    slope and steady hums. The usual rule then runs on that ratio spectrum: biggest
    unmasked peak vs the median unmasked level. Using a median (not the raw ratio)
    keeps it gain-proof: if the mic's AGC turns everything up or down, it cancels."""
    cfg = cfg or DetectorConfig()
    mags = np.asarray(mags, dtype=float)
    if baseline is not None and len(baseline) == len(mags):
        base = np.asarray(baseline, dtype=float)
        base = np.maximum(base, 0.05 * np.median(base) + 1e-12)   # no divide-by-~0
    else:
        base = np.ones_like(mags)
    work = mags / base
    mask = build_mask(freqs, rpm, flutes, cfg)
    free = ~mask
    floor = float(np.median(work[free])) if free.any() else 0.0
    ref = floor * base
    # candidate must be unmasked AND a local max: this rejects the leakage skirt
    # of a masked tone poking out of its mask band.
    locmax = np.zeros_like(free)
    locmax[1:-1] = (work[1:-1] >= work[:-2]) & (work[1:-1] >= work[2:])
    ok = free & locmax
    if not ok.any() or floor <= 0:
        return FrameResult(False, None, None, 0.0, floor, mask, ref)
    i = int(np.argmax(np.where(ok, work, -np.inf)))
    ratio = float(work[i] / floor)
    df = freqs[1] - freqs[0]
    # report to whole Hz: bins are ~10 Hz wide, sub-Hz digits would be false precision
    hz = float(round(freqs[i] + _interp_peak(mags, i) * df))
    return FrameResult(ratio > cfg.thresh, hz, i, ratio, floor, mask, ref)


def analyze_frame(samples: np.ndarray, fs: float, rpm: float, flutes: int,
                  cfg: DetectorConfig | None = None) -> FrameResult:
    freqs, mags = spectrum(samples, fs)
    return analyze_spectrum(freqs, mags, rpm, flutes, cfg)


class ChatterTracker:
    """Debounce: chatter = flagged at ~same bin for >= n_consec frames in a row."""

    def __init__(self, cfg: DetectorConfig | None = None):
        self.cfg = cfg or DetectorConfig()
        self.reset()

    def reset(self):
        self.run = 0
        self.run_bin = None
        self.best = None  # strongest frame of the current run
        self.hzs = []     # candidate frequency of every frame in the current run

    @property
    def event_hz(self):
        """Chatter frequency of the current run: median over its frames (less jitter than one frame)."""
        return float(round(np.median(self.hzs))) if self.hzs else None

    def update(self, fr: FrameResult) -> bool:
        if fr.flagged and self.run_bin is not None and abs(fr.cand_bin - self.run_bin) <= 1:
            self.run += 1
        elif fr.flagged:
            self.run, self.best, self.hzs = 1, None, []
        else:
            self.run, self.run_bin, self.best, self.hzs = 0, None, None, []
            return False
        self.run_bin = fr.cand_bin
        self.hzs.append(fr.cand_hz)
        if self.best is None or fr.peak_ratio > self.best.peak_ratio:
            self.best = fr
        return self.run >= self.cfg.n_consec


RPM_RANGE = 0.15  # suggestions limited to +-15% of current rpm


def rpm_limits(rpm: float, frac: float = RPM_RANGE):
    return rpm * (1 - frac), rpm * (1 + frac)


def matching_feed(feed_ipm: float | None, rpm_old: float, rpm_new: float | None):
    """Keep chip load per tooth constant: feed scales with rpm."""
    if feed_ipm is None or rpm_new is None:
        return None
    return round(feed_ipm * rpm_new / rpm_old, 1)


def suggest_rpm(chatter_hz: float, flutes: int, rpm: float, rpm_min: float | None = None,
                rpm_max: float | None = None, k_max: int = 400):
    """First-order stable-speed rule: put a whole number (k) of chatter waves
    between tooth hits. Returns (best, [candidates sorted by distance to rpm])."""
    lo, hi = rpm_limits(rpm)
    rpm_min = lo if rpm_min is None else rpm_min
    rpm_max = hi if rpm_max is None else rpm_max
    cands = []
    for k in range(1, k_max + 1):
        n = 60.0 * chatter_hz / (flutes * k)
        if n < rpm_min:
            break
        if n <= rpm_max:
            cands.append(round(n))
    cands.sort(key=lambda n: abs(n - rpm))
    return (cands[0] if cands else None), cands


def analyze_signal(samples: np.ndarray, fs: float, rpm: float, flutes: int,
                   cfg: DetectorConfig | None = None, hop: int = N_FFT) -> dict:
    """Run frames over a whole recording. Verdict = chatter if any debounced run fired."""
    cfg = cfg or DetectorConfig()
    tr = ChatterTracker(cfg)
    frames, event, event_hz = [], None, None
    for start in range(0, len(samples) - N_FFT + 1, hop):
        fr = analyze_frame(samples[start:start + N_FFT], fs, rpm, flutes, cfg)
        frames.append(fr)
        if tr.update(fr) and (event is None or tr.best.peak_ratio > event.peak_ratio):
            event, event_hz = tr.best, tr.event_hz
    peak_frame = max(frames, key=lambda f: f.peak_ratio) if frames else None
    return {
        "chatter": event is not None,
        "chatter_hz": event_hz,
        "peak_ratio": (event or peak_frame).peak_ratio if frames else 0.0,
        "n_frames": len(frames),
        "n_flagged": sum(f.flagged for f in frames),
        "event_frame": event,
        "peak_frame": peak_frame,
    }
