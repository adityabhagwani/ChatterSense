import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import live  # noqa: E402
import records as rec  # noqa: E402

WAV = Path(__file__).resolve().parents[2] / "data" / "wav"
CTX = {"source": "synthetic", "material": "6061-Al", "tool": "0.5in 4FL", "stickout_in": 1.2, "feed_ipm": 36}


def drive(tmp_path, keys_on_ask):
    src = live.ReplaySource([str(WAV / f) for f in ("clean.wav", "chatter.wav", "chatter_fixed.wav")],
                            realtime=False)
    out = tmp_path / "r.jsonl"
    s = live.LiveSession(3000, 4, CTX, out, on_change_speed=src.next_file)
    seen = []
    for _ in range(400):
        s.on_frame(*live.decode_frame(src.step()))
        seen.append(s.status)
        if s.state == "ASK":
            for k in keys_on_ask:
                s.on_key(k)
        if s.last_record:
            break
    return s, seen, rec.load(out)


def test_protocol_roundtrip_matches_offline():
    import numpy as np
    import detector as d
    from scipy.io import wavfile
    fs, x = wavfile.read(WAV / "chatter.wav")
    frame = x[30 * 1024:31 * 1024].astype(float) * 2048 / 32768
    a = d.analyze_frame(frame, fs, 3000, 4)
    b = d.analyze_spectrum(*live.decode_frame(live.encode_frame(frame, fs))[1:], 3000, 4)
    assert a.flagged == b.flagged and a.cand_hz == b.cand_hz
    assert abs(np.log(a.peak_ratio / b.peak_ratio)) < 0.1


def test_live_loop_accept(tmp_path):
    s, seen, recs = drive(tmp_path, ["a", "enter"])
    assert seen[:50].count("CLEAN") == 50          # clean.wav: no flags
    assert "CHATTER" in seen and "CHECKING" in seen
    [r] = recs
    assert r["operator_action"] == "accepted" and r["applied_rpm"] == 3083 and r["result"] == "clean"
    assert r["suggested_feed_ipm"] == 37.0 and r["chatter_hz"] == 1850


def test_live_loop_modify_with_reason(tmp_path):
    keys = ["m", "3", "1", "0", "0", "enter"] + list("chip load") + ["enter", "enter"]
    s, seen, [r] = drive(tmp_path, keys)
    assert r["operator_action"] == "modified" and r["applied_rpm"] == 3100
    assert r["notes"] == "chip load" and r["result"] == "clean"
