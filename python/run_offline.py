"""Offline data loop: WAV -> verdict -> suggestion -> operator action -> re-check -> record.

Example:
  python run_offline.py ../data/wav/chatter.wav --rpm 3000 --flutes 4 --feed 36 \
      --after ../data/wav/chatter_fixed.wav --session ../session.example.json

Non-interactive (scripts/tests): --action a|r|m [--applied-rpm N] [--reason "..."]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy.io import wavfile

import detector as d
import records as rec


def load_wav(path):
    fs, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return fs, x


def ask(prompt, valid=None, preset=None):
    if preset is not None:
        print(f"{prompt}{preset}")
        return preset
    while True:
        s = input(prompt).strip().lower()
        if valid is None or s in valid:
            return s


def plot_spectrum(path_png, frame_samples, fs, rpm, flutes, fr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    freqs, mags = d.spectrum(frame_samples, fs)
    db = 20 * np.log10(mags + 1e-9)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(freqs, db, color="#666666", lw=1)
    m = fr.mask
    for i in np.flatnonzero(m):
        ax.axvspan(freqs[i] - 5, freqs[i] + 5, color="#dddddd", lw=0, zorder=0)
    ax.axhline(20 * np.log10(fr.floor * d.DetectorConfig().thresh), color="#999999", ls="--", lw=1)
    if fr.cand_hz is not None:
        c = "#ec4647" if fr.flagged else "#257de0"
        ax.plot(fr.cand_hz, db[fr.cand_bin], "o", color=c, ms=8)
        ax.annotate(f"{fr.cand_hz:.0f} Hz, {fr.peak_ratio:.0f}x floor", (fr.cand_hz, db[fr.cand_bin]),
                    xytext=(8, 4), textcoords="offset points", fontsize=9)
    ax.set_xlim(0, fs / 2)
    ax.set_xlabel("Hz  (gray = expected tones, masked; dashed = 8x noise floor)", fontsize=9, color="#666666")
    ax.set_ylabel("dB", fontsize=9, color="#666666")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path_png, dpi=140)
    plt.close(fig)
    print(f"spectrum plot: {path_png}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wav")
    p.add_argument("--rpm", type=float, required=True)
    p.add_argument("--flutes", type=int)
    p.add_argument("--feed", type=float, help="current feed, IPM")
    p.add_argument("--after", help="WAV recorded after the operator's change (fills result)")
    p.add_argument("--session", help="session JSON: source, material, tool, stickout_in, feed_ipm, flutes")
    p.add_argument("--source"); p.add_argument("--material"); p.add_argument("--tool")
    p.add_argument("--stickout", type=float)
    p.add_argument("--rpm-min", type=float); p.add_argument("--rpm-max", type=float)
    p.add_argument("--thresh", type=float, default=d.THRESH)
    p.add_argument("--action", choices=["a", "r", "m"], help="skip the prompt")
    p.add_argument("--applied-rpm", type=float, help="with --action m")
    p.add_argument("--reason", help="skip the reason prompt")
    p.add_argument("--records", default=str(rec.DEFAULT_PATH))
    p.add_argument("--plot", help="save spectrum PNG of the strongest frame")
    a = p.parse_args(argv)

    ctx = rec.load_context(a.session)
    for k, v in [("source", a.source), ("material", a.material), ("tool", a.tool),
                 ("stickout_in", a.stickout), ("feed_ipm", a.feed), ("flutes", a.flutes)]:
        if v is not None:
            ctx[k] = v
    flutes = int(ctx.get("flutes") or 4)
    feed = ctx.get("feed_ipm")
    cfg = d.DetectorConfig(thresh=a.thresh)

    fs, x = load_wav(a.wav)
    r = d.analyze_signal(x, fs, a.rpm, flutes, cfg)
    pf = r["event_frame"] or r["peak_frame"]
    print(f"{a.wav}: fs={fs} Hz, {r['n_frames']} frames, {r['n_flagged']} flagged")
    if a.plot and pf is not None:
        # recompute per-frame results to find the strongest frame's samples
        hop = d.N_FFT
        frames = [d.analyze_frame(x[s:s + hop], fs, a.rpm, flutes, cfg) for s in range(0, len(x) - hop + 1, hop)]
        j = int(np.argmax([f.peak_ratio for f in frames]))
        plot_spectrum(a.plot, x[j * hop:(j + 1) * hop], fs, a.rpm, flutes, frames[j])

    if not r["chatter"]:
        print(f"VERDICT: CLEAN  (biggest unexpected peak {pf.peak_ratio:.1f}x floor"
              + (f" at {pf.cand_hz:.0f} Hz)" if pf and pf.cand_hz else ")"))
        print("no chatter event, nothing logged")
        return 0

    hz = r["chatter_hz"]
    best, cands = d.suggest_rpm(hz, flutes, a.rpm, a.rpm_min, a.rpm_max)
    sfeed = d.matching_feed(feed, a.rpm, best)
    print(f"VERDICT: CHATTER at {hz:.0f} Hz, {r['peak_ratio']:.1f}x noise floor")
    if best is None:
        print("no stable speed in range; consider reducing depth of cut / stickout")
    else:
        alts = ", ".join(str(c) for c in cands[1:]) or "none"
        print(f"SUGGEST: {best} RPM" + (f", feed {sfeed} IPM" if sfeed else "") + f"   (alternatives: {alts})")

    act = ask("operator action [a]ccept / [r]eject / [m]odify: ", {"a", "r", "m"}, a.action)
    action = {"a": "accepted", "r": "rejected", "m": "modified"}[act]
    if action == "accepted":
        applied = best
    elif action == "rejected":
        applied = a.rpm
    else:
        applied = a.applied_rpm if a.applied_rpm is not None else float(ask("applied RPM: "))
    notes = ""
    if action != "accepted":
        notes = a.reason if a.reason is not None else input("reason (optional, Enter to skip): ").strip()

    result = "unknown"
    if a.after:
        fs2, x2 = load_wav(a.after)
        r2 = d.analyze_signal(x2, fs2, applied, flutes, cfg)
        result = "still_chatter" if r2["chatter"] else "clean"
        print(f"AFTER ({a.after} @ {applied:.0f} RPM): {result.upper()}"
              + (f" ({r2['chatter_hz']:.0f} Hz)" if r2["chatter"] else ""))

    record = rec.make_record(ctx=ctx, rpm=a.rpm, flutes=flutes, chatter=True, chatter_hz=hz,
                             peak_ratio=r["peak_ratio"], suggested_rpm=best, rpm_candidates=cands,
                             suggested_feed_ipm=sfeed, operator_action=action, applied_rpm=applied,
                             result=result, notes=notes)
    path = rec.append(record, a.records)
    print(f"record appended -> {path}")
    print("summary:", rec.summarize(path=path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
