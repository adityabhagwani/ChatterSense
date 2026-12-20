"""Decision records: one JSON object per line in data/records.jsonl (append-only).

A record = what the sensor heard + what it suggested + what the operator did + what happened.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "records.jsonl"

CONTEXT_KEYS = ("source", "material", "tool", "stickout_in", "feed_ipm", "flutes")
ACTIONS = ("accepted", "rejected", "modified")
RESULTS = ("clean", "still_chatter", "unknown")


def load_context(path: str | Path | None) -> dict:
    """Session config (JSON): source, material, tool, stickout_in, feed_ipm, flutes..."""
    if not path:
        return {}
    return json.loads(Path(path).read_text())


def _num(v):
    return int(v) if isinstance(v, float) and v.is_integer() else v


def make_record(*, ctx: dict, rpm: float, flutes: int, chatter: bool, chatter_hz: float | None,
                peak_ratio: float, suggested_rpm: int | None, rpm_candidates: list[int],
                suggested_feed_ipm: float | None, operator_action: str, applied_rpm: float | None,
                result: str = "unknown", notes: str = "") -> dict:
    assert operator_action in ACTIONS, operator_action
    assert result in RESULTS, result
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": ctx.get("source", "synthetic"),
        "material": ctx.get("material", ""),
        "tool": ctx.get("tool", ""),
        "stickout_in": ctx.get("stickout_in"),
        "rpm": _num(rpm),
        "flutes": flutes,
        "feed_ipm": ctx.get("feed_ipm"),
        "chatter": chatter,
        "chatter_hz": None if chatter_hz is None else round(chatter_hz),
        "peak_ratio": round(peak_ratio, 1),
        "suggested_rpm": suggested_rpm,
        "rpm_candidates": rpm_candidates,
        "suggested_feed_ipm": suggested_feed_ipm,
        "operator_action": operator_action,
        "applied_rpm": _num(applied_rpm),
        "result": result,
        "notes": notes,
    }


def append(rec: dict, path: str | Path = DEFAULT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return path


def load(path: str | Path = DEFAULT_PATH) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(recs: list[dict] | None = None, path: str | Path = DEFAULT_PATH) -> str:
    """'N events; X% suggestions accepted; Y% resolved' (resolved = result clean,
    out of events whose result is known)."""
    recs = load(path) if recs is None else recs
    ev = [r for r in recs if r.get("chatter")]
    if not ev:
        return "0 chatter events"
    acc = sum(r["operator_action"] == "accepted" for r in ev)
    known = [r for r in ev if r["result"] != "unknown"]
    res = sum(r["result"] == "clean" for r in known)
    parts = [f"{len(ev)} events", f"{100 * acc / len(ev):.0f}% suggestions accepted"]
    parts.append(f"{100 * res / len(known):.0f}% resolved" if known else "resolution unknown")
    by = {}
    for r in ev:
        by[r["operator_action"]] = by.get(r["operator_action"], 0) + 1
    return "; ".join(parts) + f"  ({', '.join(f'{k} {v}' for k, v in sorted(by.items()))})"


if __name__ == "__main__":
    import sys
    print(summarize(path=sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH))
