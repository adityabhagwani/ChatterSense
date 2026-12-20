"""Model how runout (tool wobble) echoes fade, and pick where to stop masking them.

Model: each spindle harmonic k has R times the amplitude of the one before it,
       so its energy (amplitude^2) is  E_k = R^(2(k-1)),  E_1 = 1.
Rule:  mask harmonic k while E_k >= CUTOFF (10% of the first one's energy).

R = 0.6 is a demo-tuned choice: it keeps 150 Hz (k=3) masked at 3000 RPM, which
the spec requires, and drops off by k=4. Refit R on real recordings later.

Usage: python runout_model.py [rpm] [flutes]  -> prints lists, saves data/runout_model.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import detector as d

R = d.RUNOUT_R
CUTOFF = d.RUNOUT_CUTOFF
K_SHOW = 12
FS, N = 10240, 1024
BIN = FS / N
MASK_HZ = 2 * BIN       # +-2 bins
MAINS = [60 * k for k in range(1, 6)]
F_MIN = 30.0


def energies(k_max=K_SHOW, r=R):
    k = np.arange(1, k_max + 1)
    return k, r ** (2 * (k - 1))


runout_orders = d.runout_orders


def bands(rpm, flutes, r=R, cutoff=CUTOFF):
    f_s = rpm / 60
    nyq = FS / 2
    tones = {"runout": [k * f_s for k in range(1, runout_orders(r, cutoff) + 1)],
             "tooth": [k * f_s * flutes for k in range(1, int(nyq // (f_s * flutes)) + 1)],
             "mains": MAINS}
    iv = [(0, F_MIN)] + [(f - MASK_HZ, f + MASK_HZ) for v in tones.values() for f in v]
    iv.sort()
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    probed, prev = [], 0
    for a, b in merged:
        if a > prev:
            probed.append((prev, a))
        prev = b
    if prev < nyq:
        probed.append((prev, nyq))
    return tones, merged, probed


def main(rpm=3000, flutes=4):
    blue, gray, ink, ink2 = "#257de0", "#b4b4b4", "#191919", "#666666"
    f_s = rpm / 60
    k, e = energies()
    keep = e >= CUTOFF
    tones, masked, probed = bands(rpm, flutes)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.4), gridspec_kw={"height_ratios": [3, 1.3]})
    fig.patch.set_facecolor("white")
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#cccccc"); ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors=ink2, labelsize=9)

    a1.bar(k * f_s, e * 100, width=f_s * 0.55, color=np.where(keep, gray, blue))
    a1.axhline(CUTOFF * 100, color=ink2, lw=1, ls="--")
    a1.text(k[-1] * f_s, CUTOFF * 100 + 2, "10% cutoff", ha="right", color=ink2, fontsize=9)
    for kk, ee, kp in zip(k, e, keep):
        if kk <= 5:
            a1.text(kk * f_s, ee * 100 + 1.5, f"{ee*100:.0f}%", ha="center", fontsize=9, color=ink)
    a1.set_xticks(k * f_s, [f"{kk}×\n{kk*f_s:.0f}" for kk in k])
    a1.set_ylabel("energy, % of 1× wobble", color=ink2, fontsize=9)
    a1.set_title(f"Wobble echoes fade fast (each echo {R:.0%} of the last in amplitude) — {rpm} RPM",
                 loc="left", fontsize=11, color=ink)
    a1.text(0.99, 0.95, "gray = masked (expected)\nblue = probed for chatter",
            transform=a1.transAxes, ha="right", va="top", fontsize=9, color=ink2)
    a1.set_ylim(0, 110)

    for lo, hi in masked:
        a2.axvspan(lo, hi, color=gray, lw=0)
    a2.axvline(1850, color=blue, lw=2)
    a2.text(1870, 0.5, "1850 Hz\n(probed)", color=ink, fontsize=9, va="center")
    a2.set_xlim(0, FS / 2); a2.set_yticks([])
    a2.set_xlabel("Hz   (gray = masked bands at %d RPM, %d flutes; white = probed)" % (rpm, flutes),
                  color=ink2, fontsize=9)
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "data" / "runout_model.png"
    fig.savefig(out, dpi=150)

    print(f"runout orders masked: 1..{runout_orders()}")
    for name, v in tones.items():
        print(f"{name}: {[round(x, 1) for x in v]}")
    mw = sum(b - a for a, b in masked)
    print(f"masked bands ({mw/(FS/2):.0%} of 0-{FS//2} Hz):", [(round(a), round(b)) for a, b in masked])
    print("probed bands:", [(round(a), round(b)) for a, b in probed])
    print(f"saved {out}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 3000, int(a[1]) if len(a) > 1 else 4)
