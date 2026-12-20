import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import records as rec  # noqa: E402
import run_offline  # noqa: E402

WAV = Path(__file__).resolve().parents[2] / "data" / "wav"


def test_data_loop_accept_then_clean(tmp_path):
    out = tmp_path / "r.jsonl"
    run_offline.main([str(WAV / "chatter.wav"), "--rpm", "3000", "--flutes", "4", "--feed", "36",
                      "--after", str(WAV / "chatter_fixed.wav"), "--action", "a", "--records", str(out)])
    [r] = rec.load(out)
    assert r["chatter"] and r["chatter_hz"] == 1850
    assert r["suggested_rpm"] == 3083 and r["rpm_candidates"] == [3083, 2775]
    assert r["suggested_feed_ipm"] == 37.0
    assert r["operator_action"] == "accepted" and r["applied_rpm"] == 3083 and r["result"] == "clean"
    assert rec.summarize(path=out).startswith("1 events; 100% suggestions accepted; 100% resolved")


def test_clean_logs_nothing(tmp_path):
    out = tmp_path / "r.jsonl"
    run_offline.main([str(WAV / "clean.wav"), "--rpm", "3000", "--records", str(out)])
    assert rec.load(out) == []
