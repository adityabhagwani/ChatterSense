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
    assert r["feed_ipm"] == 36 and s.ctx["feed_ipm"] == 37.0   # record keeps the event-time feed


def test_live_loop_modify_with_reason(tmp_path):
    keys = ["m", "3", "1", "0", "0", "enter"] + list("chip load") + ["enter", "enter"]
    s, seen, [r] = drive(tmp_path, keys)
    assert r["operator_action"] == "modified" and r["applied_rpm"] == 3100
    assert r["notes"] == "chip load" and r["result"] == "clean"


def test_mic_path_48k(tmp_path):
    """Simulated 48 kHz mic audio through decimation + firmware twin -> same loop."""
    import numpy as np
    from scipy.signal import resample_poly
    from scipy.io import wavfile

    def mic48(name):
        fs, x = wavfile.read(WAV / name)
        return resample_poly(x.astype(float) / 32768 * 0.3, 75, 16)  # 10240 -> 48000, quiet-ish

    m = live.MicSource(rate=48000, start=False)
    assert m.dec == 5 and m.fs == 9600
    out = tmp_path / "r.jsonl"
    s = live.LiveSession(3000, 4, CTX, out)
    statuses = []

    def run(audio):
        for i in range(0, len(audio), 2400):           # 50 ms blocks like the real stream
            m.feed(audio[i:i + 2400])
            while not m.q.empty():
                s.on_frame(*live.decode_frame(m.q.get()))
                statuses.append(s.status)
                if s.state == "ASK":
                    s.on_key("a")        # operator accepts, then changes the spindle

    run(mic48("clean.wav"))
    assert set(statuses) == {"CLEAN"}
    run(mic48("chatter.wav"))
    assert "CHATTER" in statuses
    s.on_key("enter")                                   # "speed changed" -> listen
    run(mic48("chatter_fixed.wav"))
    [r] = rec.load(out)
    assert abs(r["chatter_hz"] - 1850) <= 5 and r["result"] == "clean"
    assert abs(r["suggested_rpm"] - 3083) <= 10


def test_calibrate_then_watch(tmp_path):
    src = live.ReplaySource([str(WAV / "clean.wav")], realtime=False)
    bp = tmp_path / "b.npz"
    s = live.LiveSession(3000, 4, CTX, tmp_path / "r.jsonl", baseline_path=str(bp))
    s.start_calibration()
    for _ in range(40):
        s.on_frame(*live.decode_frame(src.step()))
    assert s.state == "WATCH" and s.baseline is not None and bp.exists()
    assert live.load_baseline(str(bp), 10240) is not None
    assert live.load_baseline(str(bp), 9600) is None         # different input -> re-learn


def test_no_speed_in_range_message(tmp_path):
    import detector as d
    s = live.LiveSession(3000, 4, CTX, tmp_path / "r.jsonl")
    best = d.FrameResult(True, 261.0, 26, 60.0, 1.0, None)
    s._start_event(best)
    assert "No stable speed" in s.message and "None" not in s.message
    s.on_key("a")
    assert s.state == "ASK"                                 # nothing to accept


def test_cooloff_returns_to_clean(tmp_path):
    """Chatter detected, nobody answers, tone stops -> 5 s later back to CLEAN, message cleared."""
    src = live.ReplaySource([str(WAV / f) for f in ("chatter.wav", "clean.wav")], realtime=False)
    s = live.LiveSession(3000, 4, CTX, tmp_path / "r.jsonl")
    seen = []
    for _ in range(240):
        s.on_frame(*live.decode_frame(src.step()))
        seen.append((s.state, s.status))
        if s.state == "ASK" and src.idx == 0 and src.pos > 40 * 1024:
            src.next_file()                       # tone ends (switch to clean)
    i_ask = seen.index(("ASK", "CHATTER"))
    back = [k for k, v in enumerate(seen) if k > i_ask and v == ("WATCH", "CLEAN")]
    assert back, "never cooled off"
    assert s.message == "" and s.event is None and rec.load(tmp_path / "r.jsonl") == []


def test_cooloff_waits_while_typing(tmp_path):
    src = live.ReplaySource([str(WAV / f) for f in ("chatter.wav", "clean.wav")], realtime=False)
    s = live.LiveSession(3000, 4, CTX, tmp_path / "r.jsonl")
    while s.state != "ASK":
        s.on_frame(*live.decode_frame(src.step()))
    s.on_key("m")                                 # operator is typing an rpm
    src.next_file()
    for _ in range(100):
        s.on_frame(*live.decode_frame(src.step()))
    assert s.state == "ASK" and s.typing == "modify"


def test_probe_band_masks_outside():
    import numpy as np
    import detector as d
    cfg = d.DetectorConfig(f_min_hz=400, f_max_hz=3000)
    f = np.arange(512) * 10.0
    m = d.build_mask(f, 3000, 4, cfg)
    assert m[f < 400].all() and m[f > 3000].all() and not m[185]   # 1850 Hz probed
