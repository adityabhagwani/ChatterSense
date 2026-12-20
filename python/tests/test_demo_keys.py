"""Every key order a presenter might hit in the Mac demo, run headless.

The 'speaker' is a ReplaySource whose file switches exactly when a sound key is pressed."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import live  # noqa: E402
import records as rec  # noqa: E402

WAV = Path(__file__).resolve().parents[2] / "data" / "wav"
CTX = {"source": "laptop_mic", "material": "6061-Al", "tool": "0.5in 4FL", "stickout_in": 1.2, "feed_ipm": 36.0}


class Demo:
    def __init__(self, tmp_path):
        sounds = [(str(WAV / f), r, fd) for f, r, fd in live.DEMO_SOUNDS]
        self.src = live.ReplaySource([s[0] for s in sounds] + [str(WAV / "silence.wav")], realtime=False)
        self.src.idx = len(sounds)                         # start silent
        self.player = live.Player(sounds, audio=False)
        self.out = tmp_path / "r.jsonl"
        self.s = live.LiveSession(3000, 4, CTX, self.out)
        self.log = []

    def key(self, k):
        if k.isdigit() and k != "0":
            self.src.idx, self.src.pos = int(k) - 1, 0     # the speaker starts this file
        live.handle_key(self.s, self.player, k)

    def run(self, frames, until=None):
        for _ in range(frames):
            if self.src.pos + 1024 > len(self.src.files[self.src.idx][2]):
                self.src.idx, self.src.pos = len(self.src.files) - 1, 0   # sound ended -> silence
            self.s.on_frame(*live.decode_frame(self.src.step()))
            self.log.append(self.s.status)
            if until and until(self.s):
                return True
        return False

    def records(self):
        return rec.load(self.out)


@pytest.fixture(scope="module", autouse=True)
def silence():
    import numpy as np
    from scipy.io import wavfile
    rng = np.random.default_rng(0)
    wavfile.write(WAV / "silence.wav", 10240, (rng.standard_normal(10240 * 30) * 200).astype(np.int16))
    yield
    (WAV / "silence.wav").unlink()


def test_happy_path(tmp_path):
    d = Demo(tmp_path)
    d.key("3"); assert d.run(60, lambda s: s.state == "ASK")
    d.key("a"); d.key("enter"); d.key("4")
    assert d.run(120, lambda s: s.last_record)
    [r] = d.records()
    assert r["applied_rpm"] == 3083 and r["result"] == "clean" and r["feed_ipm"] == 36.0


def test_press_4_without_enter(tmp_path):
    d = Demo(tmp_path)
    d.key("3"); d.run(60, lambda s: s.state == "ASK")
    d.key("a"); d.key("4")                               # forgot Enter: 4 implies it
    assert d.run(120, lambda s: s.last_record)
    assert d.records()[0]["result"] == "clean"


@pytest.mark.parametrize("seq", [["4"], ["4", "1"], ["1"], ["2"], ["4", "2"], ["1", "4"]])
def test_clean_sounds_never_chatter_in_any_order(tmp_path, seq):
    d = Demo(tmp_path)
    for k in seq:
        d.key(k); d.run(130)
    assert "CHATTER" not in d.log and d.records() == []


def test_unanswered_chatter_cools_off(tmp_path):
    d = Demo(tmp_path)
    d.key("3"); d.run(60, lambda s: s.state == "ASK")
    d.key("1"); d.run(70)
    assert d.s.state == "WATCH" and d.s.status == "CLEAN" and d.s.message == "" and d.records() == []


def test_unanswered_chatter_then_4_cools_off(tmp_path):
    d = Demo(tmp_path)
    d.key("3"); d.run(60, lambda s: s.state == "ASK")
    d.key("4"); d.run(70)                                # 4 without answering
    assert d.s.state == "WATCH" and d.s.status == "CLEAN" and d.records() == []


def test_modify_with_reason_then_4(tmp_path):
    d = Demo(tmp_path)
    d.key("3"); d.run(60, lambda s: s.state == "ASK")
    for k in ["m", "3", "1", "0", "0", "enter", *"round number", "enter", "4"]:
        d.key(k)
    assert d.run(120, lambda s: s.last_record)
    [r] = d.records()
    assert r["operator_action"] == "modified" and r["applied_rpm"] == 3100 and r["result"] == "clean"


def test_reject_then_chatter_continues(tmp_path):
    d = Demo(tmp_path)
    d.key("3"); d.run(30, lambda s: s.state == "ASK")
    d.key("r"); d.key("enter"); d.key("enter")           # no reason; speed unchanged
    d.key("3")                                           # machine still chatters
    assert d.run(120, lambda s: s.last_record)
    assert d.records()[0]["result"] == "still_chatter"


def test_second_event_after_first_record(tmp_path):
    d = Demo(tmp_path)
    for _ in range(2):
        d.key("3"); d.run(60, lambda s: s.state == "ASK")
        d.key("a"); d.key("4")
        d.s.last_record = None
        d.run(120, lambda s: s.last_record)
    assert [r["result"] for r in d.records()] == ["clean", "clean"]
