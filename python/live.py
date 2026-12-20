"""Live ChatterSense: ESP32 spectrum frames -> same detector as offline -> operator -> record.

  python live.py --session ../session.example.json --rpm 3000            # ESP32 on USB
  python live.py --mic --session ../session.example.json --rpm 3000   # Mac mic, no board
      (first run learns the quiet room for 3 s; B re-learns; --calibrate forces it)
  python live.py --replay ../data/wav/clean.wav ../data/wav/chatter.wav ../data/wav/chatter_fixed.wav
                                                                         # no board: fake firmware

Keys (in the plot window):
  any time   1-9 play demo WAV through the speaker (--mic), 0 stop
  watching   R<digits>Enter set rpm   F<digits>Enter set flutes   D<digits>Enter set feed IPM
             N next replay file       Q quit
  on chatter a accept / r reject / m modify (type rpm, Enter) -> reason (type, Enter)
             -> change the spindle, press Enter -> 1 s settle + 5 s listen -> record
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import queue
import sys
import threading
import time

import numpy as np

import detector as d
import records as rec

N = d.N_FFT

# ---------------------------------------------------------------- protocol
def encode_frame(samples_adc: np.ndarray, fs: float, seq: int = 0) -> str:
    """Python twin of the firmware: one JSON line per 1024-sample frame."""
    freqs, mags = d.spectrum(samples_adc, fs)
    mags = mags[: N // 2]
    db = 20 * np.log10(mags + 1e-3)
    spec = np.clip(np.round(2 * db), 0, 255).astype(np.uint8)
    floor = float(np.median(mags[3:]))
    lm = [i for i in range(3, N // 2 - 1) if mags[i] >= mags[i - 1] and mags[i] >= mags[i + 1]]
    top = sorted(lm, key=lambda i: -mags[i])[:8]
    return json.dumps({"seq": seq, "fs": fs, "n": N, "floor": round(floor, 1), "drops": 0,
                       "peaks": [[round(freqs[i], 1), round(float(mags[i]), 1)] for i in top],
                       "spec": base64.b64encode(spec.tobytes()).decode()})


def decode_frame(line: str):
    """JSON line -> (fs, freqs, mags) or None. Uses the whole spectrum; falls back to peaks."""
    try:
        m = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if "fs" not in m:
        return None
    fs, n = float(m["fs"]), int(m.get("n", N))
    freqs = np.arange(n // 2) * fs / n
    if "spec" in m:
        b = np.frombuffer(base64.b64decode(m["spec"]), dtype=np.uint8).astype(float)
        mags = 10 ** (b / 2 / 20)
    else:  # sparse fallback: floor everywhere + the top peaks
        mags = np.full(n // 2, float(m.get("floor", 1.0)))
        for hz, mag in m.get("peaks", []):
            mags[int(round(hz * n / fs))] = mag
    return fs, freqs, mags


# ---------------------------------------------------------------- sources
class SerialSource:
    def __init__(self, port, baud=921600):
        import serial
        self.ser = serial.Serial(port, baud, timeout=1)
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            line = self.ser.readline().decode(errors="ignore").strip()
            if line.startswith("{"):
                self.q.put(line)

    def send(self, cmd: str):
        self.ser.write((cmd + "\n").encode())

    def next_file(self):
        pass


class MicSource:
    """The Mac's built-in mic standing in for the ESP32: same frames, same protocol.

    Mic audio (e.g. 48 kHz) -> stateful anti-alias FIR + decimate by q (48k/5 = 9600 Hz,
    ~9.4 Hz/bin, ~0.107 s per frame) -> 1024-sample frames -> encode_frame (the firmware's
    Python twin). Filter state carries across blocks, so block edges add no clicks."""

    SCALE = 8192  # float [-1, 1] -> "ADC counts", keeps the 0..127.5 dB spec bytes in range

    def __init__(self, device=None, rate=None, start=True):
        from scipy.signal import firwin
        self.rate = float(rate or self._default_rate(device))
        self.dec = max(1, round(self.rate / 10240))
        self.fs = self.rate / self.dec
        self.taps = firwin(97, 0.9 / self.dec) if self.dec > 1 else np.array([1.0])
        self.zi = np.zeros(len(self.taps) - 1)
        self.phase = 0
        self.buf = np.zeros(0)
        self.seq = 0
        self.q = queue.Queue()
        self.device = device
        self.name = "mac mic"
        if start:
            self._start()

    @staticmethod
    def _default_rate(device):
        import sounddevice as sd
        return sd.query_devices(device, "input")["default_samplerate"]

    def feed(self, block: np.ndarray):
        from scipy.signal import lfilter
        y, self.zi = lfilter(self.taps, 1.0, np.asarray(block, dtype=float), zi=self.zi)
        dec = y[self.phase::self.dec]
        self.phase = (self.phase - len(y)) % self.dec
        self.buf = np.concatenate([self.buf, dec])
        while len(self.buf) >= N:
            frame, self.buf = self.buf[:N], self.buf[N:]
            self.q.put(encode_frame(frame * self.SCALE, self.fs, self.seq))
            self.seq += 1

    def _start(self):
        import sounddevice as sd

        def cb(indata, frames, t, status):
            self.feed(indata[:, 0].copy())

        self.stream = sd.InputStream(device=self.device, channels=1, samplerate=self.rate,
                                     blocksize=int(self.rate // 20), callback=cb)
        self.stream.start()

    def send(self, cmd):
        pass

    def next_file(self):
        pass


class ReplaySource:
    """Fake firmware: plays WAVs as 10 frames/s of JSON lines. Each file plays once in
    order; the last one loops. next_file() jumps ahead (used when the operator
    'changes the spindle speed')."""

    def __init__(self, paths, realtime=True):
        from scipy.io import wavfile
        self.files = []
        for p in paths:
            fs, x = wavfile.read(p)
            x = x.astype(float)
            if x.ndim > 1:
                x = x.mean(axis=1)
            self.files.append((p, fs, x * 2048 / 32768))  # int16 WAV -> 12-bit ADC counts
        self.idx, self.pos, self.seq = 0, 0, 0
        self.realtime = realtime
        self.q = queue.Queue()
        self.leds = []
        if realtime:
            threading.Thread(target=self._run, daemon=True).start()

    @property
    def name(self):
        return self.files[self.idx][0].split("/")[-1]

    def step(self) -> str:
        p, fs, x = self.files[self.idx]
        if self.pos + N > len(x):
            if self.idx < len(self.files) - 1:
                self.idx += 1
            self.pos = 0
            p, fs, x = self.files[self.idx]
        line = encode_frame(x[self.pos:self.pos + N], fs, self.seq)
        self.pos += N
        self.seq += 1
        return line

    def _run(self):
        while True:
            fs = self.files[self.idx][1]
            self.q.put(self.step())
            time.sleep(N / fs)

    def send(self, cmd):
        self.leds.append(cmd)

    def next_file(self):
        if self.idx < len(self.files) - 1:
            self.idx, self.pos = self.idx + 1, 0


# ---------------------------------------------------------------- the loop (no UI)
class LiveSession:
    """State machine: (CALIBRATE) -> WATCH -> ASK -> (MODIFY) -> (REASON) -> APPLY -> VERIFY -> WATCH."""

    SETTLE_S, VERIFY_S, CALIB_S, COOLOFF_S = 1.0, 5.0, 3.0, 5.0

    def __init__(self, rpm, flutes, ctx, records_path=rec.DEFAULT_PATH, cfg=None, on_change_speed=None,
                 baseline=None, baseline_path=None):
        self.rpm, self.flutes, self.ctx = float(rpm), int(flutes), dict(ctx)
        self.cfg = cfg or d.DetectorConfig()
        self.tracker = d.ChatterTracker(self.cfg)
        self.records_path = records_path
        self.on_change_speed = on_change_speed or (lambda: None)
        self.state = "WATCH"
        self.buf = ""          # typed text (rpm / reason / settings)
        self.typing = None     # what buf is for: 'R','F','D','modify','reason'
        self.event = None
        self.last = None       # last FrameResult
        self.status = "CLEAN"
        self.message = ""
        self.last_record = None
        self.baseline = baseline           # quiet-room spectrum (None = flat)
        self.baseline_path = baseline_path
        self.calib = []
        self.hold = 0                      # frames to ignore after the sound source switches

    # --- demo sounds: the dashboard knows each sound's true spindle speed
    def on_sound(self, rpm=None, feed=None):
        if rpm is None:
            return
        if self.state == "APPLY":
            self.on_key("enter")           # playing the "after" sound = speed has been changed
        self.rpm = float(rpm)
        if feed is not None:
            self.ctx["feed_ipm"] = feed
        if self.state == "WATCH":
            self.tracker.reset()
        self.hold = round(0.5 * getattr(self, "fps", 10.0))   # skip the previous sound's tail

    # --- quiet-room baseline
    def start_calibration(self):
        self.state, self.status, self.calib = "CALIBRATE", "LEARNING", []
        self.tracker.reset()
        self.message = f"Learning the room: stay quiet ({self.CALIB_S:.0f} s)"

    def _calibrate(self, fs, mags):
        self.calib.append(np.asarray(mags, dtype=float))
        need = max(5, round(self.CALIB_S * fs / N))
        done = len(self.calib)
        self.message = f"Learning the room: stay quiet  [{'#' * (20 * done // need):<20}]"
        if done >= need:
            self.baseline = d.make_baseline(self.calib)
            if self.baseline_path:
                save_baseline(self.baseline_path, self.baseline, fs)
            self.state, self.status, self.calib = "WATCH", "CLEAN", []
            self.message = "Room learned. Watching."

    # --- frames
    def on_frame(self, fs, freqs, mags):
        self.fps = fs / N
        if self.baseline is not None and len(self.baseline) != len(mags):
            self.baseline = None
        fr = d.analyze_spectrum(freqs, mags, self.rpm, self.flutes, self.cfg, self.baseline)
        self.last = fr
        if self.hold > 0 and self.state != "CALIBRATE":
            self.hold -= 1
            return fr
        if self.state == "CALIBRATE":
            self._calibrate(fs, mags)
        elif self.state == "WATCH":
            if self.tracker.update(fr):
                self._start_event(self.tracker.best)
            else:
                self.status = "FLAGGED" if fr.flagged else "CLEAN"
        elif self.state == "ASK":
            # cool-off: chatter gone for COOLOFF_S with no answer -> back to watching
            # only chatter near the event's own pitch restarts the cool-off timer
            if self.tracker.update(fr) and abs(self.tracker.run_bin - self.event_bin) <= 2:
                self.quiet = 0
            else:
                self.quiet += 1
                if not self.typing and self.quiet >= round(self.COOLOFF_S * self.fps):
                    self.state, self.status, self.event, self.message = "WATCH", "CLEAN", None, ""
                    self.tracker.reset()
        elif self.state == "VERIFY":
            self.vframes += 1
            if self.vframes <= self.settle_n:
                return fr
            if self.tracker.update(fr):
                self._finish("still_chatter")
            elif self.vframes >= self.settle_n + self.verify_n:
                self._finish("clean")
            else:
                self.status = "CHECKING"
        self.fps = fs / N
        return fr

    def _start_event(self, best):
        hz = self.tracker.event_hz or best.cand_hz
        self.event_bin = best.cand_bin
        sugg, cands = d.suggest_rpm(hz, self.flutes, self.rpm)
        feed = self.ctx.get("feed_ipm")
        self.event = dict(rpm=self.rpm, feed_ipm=feed, chatter_hz=hz, peak_ratio=best.peak_ratio, suggested_rpm=sugg,
                          rpm_candidates=cands, suggested_feed_ipm=d.matching_feed(feed, self.rpm, sugg))
        self.state, self.status, self.quiet = "ASK", "CHATTER", 0
        head = f"CHATTER at {hz:.0f} Hz ({best.peak_ratio:.0f}x floor)\n"
        if sugg is None:
            lo, hi = d.rpm_limits(self.rpm)
            self.message = (head + f"No stable speed within +-15% ({lo:.0f}-{hi:.0f} RPM): "
                            "reduce depth of cut or stickout\n[r]eject (say what you did)  [m]odify")
            return
        f = f", feed {self.event['suggested_feed_ipm']} IPM" if self.event["suggested_feed_ipm"] else ""
        alts = ", ".join(map(str, cands[1:])) or "none"
        self.message = head + f"Try {sugg} RPM{f}   (alt: {alts})\n[a]ccept  [r]eject  [m]odify"

    def _finish(self, result):
        e = self.event
        ctx = {**self.ctx, "feed_ipm": e["feed_ipm"]}       # feed at the time of the event
        r = rec.make_record(ctx=ctx, rpm=e["rpm"], flutes=self.flutes, chatter=True,
                            chatter_hz=e["chatter_hz"], peak_ratio=e["peak_ratio"],
                            suggested_rpm=e["suggested_rpm"], rpm_candidates=e["rpm_candidates"],
                            suggested_feed_ipm=e["suggested_feed_ipm"], operator_action=e["action"],
                            applied_rpm=e["applied_rpm"], result=result, notes=e.get("notes", ""))
        rec.append(r, self.records_path)
        self.last_record = r
        self.message = f"Logged: {e['action']} -> {result.upper()}   |   {rec.summarize(path=self.records_path)}"
        self.state, self.status, self.event = "WATCH", "CLEAN" if result == "clean" else "CHATTER", None
        self.tracker.reset()

    # --- keys
    def on_key(self, key: str):
        if key is None:
            return
        if self.typing:
            if key == "enter":
                self._typed(self.typing, self.buf.strip())
            elif key == "backspace":
                self.buf = self.buf[:-1]
            elif key == "escape":
                self.typing, self.buf = None, ""
            elif len(key) == 1:
                self.buf += key
            return
        if self.state == "WATCH":
            if key in ("R", "F", "D"):
                self.typing, self.buf = key, ""
            elif key in ("N", "n"):
                self.on_change_speed()
            elif key in ("B", "b"):
                self.start_calibration()
        elif self.state == "ASK":
            e = self.event
            if key == "a" and e["suggested_rpm"] is not None:
                self._apply("accepted", e["suggested_rpm"] or self.rpm)
            elif key == "r":
                e["action"], e["applied_rpm"] = "rejected", self.rpm
                self.typing, self.buf = "reason", ""
                self.message = "Rejected. Reason (optional), Enter:"
            elif key == "m":
                self.typing, self.buf = "modify", ""
                self.message = "Modify: type the RPM you will run, Enter:"
        elif self.state == "APPLY" and key == "enter":
            if float(self.event["applied_rpm"]) != self.rpm:
                self.on_change_speed()        # replay: move on to the "after" recording
            new_rpm = float(self.event["applied_rpm"])
            if self.ctx.get("feed_ipm"):    # operator also scales the feed to keep chip load
                self.ctx["feed_ipm"] = d.matching_feed(self.ctx["feed_ipm"], self.rpm, new_rpm)
            self.rpm = new_rpm
            self.tracker.reset()
            self.state, self.status, self.vframes = "VERIFY", "CHECKING", 0
            fps = getattr(self, "fps", 10.0)
            self.settle_n, self.verify_n = round(self.SETTLE_S * fps), round(self.VERIFY_S * fps)
            self.message = f"Listening at {self.rpm:.0f} RPM for {self.VERIFY_S:.0f} s..."

    def _typed(self, what, text):
        self.typing, self.buf = None, ""
        if what in ("R", "F", "D"):
            try:
                v = float(text)
            except ValueError:
                return
            if what == "R":
                self.rpm = v
            elif what == "F":
                self.flutes = int(v)
            else:
                self.ctx["feed_ipm"] = v
            self.tracker.reset()
        elif what == "modify":
            try:
                v = float(text)
            except ValueError:
                self.typing = "modify"
                return
            self.event["action"], self.event["applied_rpm"] = "modified", v
            self.typing = "reason"
            self.message = "Modified. Reason (optional), Enter:"
        elif what == "reason":
            self.event["notes"] = text
            self._apply(self.event["action"], self.event["applied_rpm"], keep=True)

    def _apply(self, action, applied, keep=False):
        e = self.event
        if not keep:
            e["action"], e["applied_rpm"] = action, applied
        e["applied_rpm"] = int(applied) if float(applied).is_integer() else applied
        self.state = "APPLY"
        self.message = f"{action.capitalize()}. Set spindle to {e['applied_rpm']} RPM, then press Enter."

    @property
    def led(self):
        return {"CLEAN": "L0", "FLAGGED": "L1", "CHECKING": "L1", "LEARNING": "L1"}.get(self.status, "L2")


class Player:
    """Play demo WAVs from the dashboard (keys 1-9, 0 = stop) through the Mac speaker."""

    def __init__(self, sounds, audio=True):
        """sounds: list of (path, true_rpm or None, feed_ipm or None)."""
        self.sounds = [s if isinstance(s, tuple) else (s, None, None) for s in sounds]
        self.paths = [s[0] for s in self.sounds]
        self.proc, self.now, self.audio = None, None, audio

    def play(self, i):
        """Returns (true_rpm, feed) of the sound started, or (None, None)."""
        import subprocess
        self.stop()
        if not 0 <= i < len(self.sounds):
            return None, None
        path, rpm, feed = self.sounds[i]
        if self.audio:
            self.proc = subprocess.Popen(["afplay", path])
        self.now = path.split("/")[-1] + (f" @ {rpm} RPM" if rpm else "")
        return rpm, feed

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.proc, self.now = None, None

    @property
    def playing(self):
        if self.audio and self.proc and self.proc.poll() is not None:
            self.proc, self.now = None, None
        return self.now

    def legend(self):
        return "  ".join(f"{i + 1} {p.split('/')[-1].removesuffix('.wav')}" + (f"({r})" if r else "")
                         for i, (p, r, _) in enumerate(self.sounds)) + "  0 stop"


DEMO_SOUNDS = [  # (file, true spindle rpm, feed IPM) -- the speed each recording was "cut" at
    ("clean.wav", 3000, 36.0),
    ("clean_heavy.wav", 3000, 36.0),
    ("chatter.wav", 3000, 36.0),
    ("chatter_fixed.wav", 3083, 37.0),
]


def handle_key(sess, player, k):
    """Dashboard key routing (shared by the UI and the tests)."""
    if player and not sess.typing and k is not None and k.isdigit():
        if k == "0":
            player.stop()
        else:
            sess.on_sound(*player.play(int(k) - 1))
        return
    sess.on_key(k)


def save_baseline(path, mags, fs):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mags=np.asarray(mags), fs=fs)


def load_baseline(path, fs=None):
    from pathlib import Path
    if not path or not Path(path).exists():
        return None
    z = np.load(path)
    if fs is not None and abs(float(z["fs"]) - fs) > 1:
        return None
    return z["mags"]


# ---------------------------------------------------------------- UI
def run_ui(sess: LiveSession, src, player: Player | None = None):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    for k in list(matplotlib.rcParams):
        if k.startswith("keymap."):
            matplotlib.rcParams[k] = []

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.canvas.manager.set_window_title("ChatterSense live")
    fig.subplots_adjust(top=0.78, bottom=0.2)
    (line,) = ax.plot([], [], color="#666666", lw=1)
    (dot,) = ax.plot([], [], "o", ms=10, color="#ec4647")
    (thr,) = ax.plot([], [], color="#999999", ls="--", lw=1)
    ax.set_ylim(0, 130)
    ax.set_xlabel("Hz   (gray = not probed: expected tones / outside probe band;  dashed = chatter line, 8x quiet-room level)", color="#666666")
    ax.set_ylabel("dB", color="#666666")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    status = fig.text(0.02, 0.86, "", fontsize=34, weight="bold")
    info = fig.text(0.98, 0.95, "", fontsize=10, ha="right", va="top", color="#444444", family="monospace")
    msg = fig.text(0.02, 0.03, "", fontsize=12, va="bottom", family="monospace")
    colors = {"LEARNING": "#666666", "CLEAN": "#0aac23", "FLAGGED": "#f2a600", "CHATTER": "#dc3c3d", "CHECKING": "#257de0"}
    shade = {"coll": None, "key": None}
    last_led = {"cmd": None, "t": 0}

    def on_key(ev):
        k = ev.key
        if k in ("Q",):
            if player:
                player.stop()
            plt.close(fig)
            return
        handle_key(sess, player, k)

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_):
        got = None
        while True:
            try:
                got = decode_frame(src.q.get_nowait()) or got
                if got:
                    sess.on_frame(*got)
            except queue.Empty:
                break
        fr = sess.last
        if got and fr is not None:
            fs, freqs, mags = got
            db = 20 * np.log10(mags + 1e-9)
            line.set_data(freqs, db)
            ax.set_xlim(0, freqs[-1])
            key = (sess.rpm, sess.flutes, len(freqs))
            if shade["key"] != key:
                if shade["coll"] is not None:
                    shade["coll"].remove()
                shade["coll"] = ax.fill_between(freqs, 0, 130, where=fr.mask, step="mid",
                                                color="#e4e4e4", lw=0, zorder=0)
                shade["key"] = key
            thr.set_data(freqs, 20 * np.log10(fr.ref * sess.cfg.thresh + 1e-9))
            if fr.cand_hz is not None and fr.flagged:
                dot.set_data([fr.cand_hz], [db[fr.cand_bin]])
            else:
                dot.set_data([], [])
        status.set_text(sess.status)
        status.set_color(colors.get(sess.status, "#191919"))
        c = sess.ctx
        info.set_text(f"{sess.rpm:.0f} RPM  {sess.flutes} FL  feed {c.get('feed_ipm', '-')} IPM\n"
                      f"{c.get('material', '')}  {c.get('tool', '')}  stickout {c.get('stickout_in', '-')} in\n"
                      f"source {c.get('source', '')}"
                      + (f"   replay: {src.name}" if isinstance(src, ReplaySource) else "")
                      + ("   input: Mac mic" if isinstance(src, MicSource) else "")
                      + (f"\nplaying: {player.playing}" if player and player.playing else ""))
        typed = f"\n> {sess.buf}_" if sess.typing else ""
        hint = ("keys: R rpm  F flutes  D feed  B re-learn room  N next file  Q quit"
                + (f"\nplay:  {player.legend()}" if player else "")) if sess.state == "WATCH" and not sess.message else ""
        msg.set_text((sess.message or hint) + typed)
        now = time.time()
        if sess.led != last_led["cmd"] or now - last_led["t"] > 1.0:
            src.send(sess.led)
            last_led.update(cmd=sess.led, t=now)
        return ()

    anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # noqa: F841
    plt.show()


def find_port():
    ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*") + glob.glob("/dev/ttyACM*"))
    return ports[0] if ports else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--replay", nargs="+", help="WAV files to feed through a fake firmware")
    p.add_argument("--mic", action="store_true", help="use the Mac's microphone instead of the ESP32")
    p.add_argument("--device", help="input device name/index for --mic (python -m sounddevice lists them)")
    p.add_argument("--rpm", type=float, default=3000)
    p.add_argument("--flutes", type=int)
    p.add_argument("--feed", type=float)
    p.add_argument("--session")
    p.add_argument("--source")
    p.add_argument("--thresh", type=float, default=d.THRESH)
    p.add_argument("--records", default=str(rec.DEFAULT_PATH))
    p.add_argument("--baseline", help="quiet-room baseline file (default: data/baseline_<input>.npz)")
    p.add_argument("--calibrate", action="store_true", help="re-learn the quiet room at start")
    p.add_argument("--probe-min", type=float, help="lowest Hz probed for chatter (--mic default 400)")
    p.add_argument("--probe-max", type=float, help="highest Hz probed for chatter (--mic default 3000)")
    p.add_argument("--sounds", nargs="*", help="WAVs playable with keys 1-9 (--mic default: data/wav demo set)")
    a = p.parse_args(argv)

    ctx = rec.load_context(a.session)
    for k, v in [("flutes", a.flutes), ("feed_ipm", a.feed), ("source", a.source)]:
        if v is not None:
            ctx[k] = v
    if a.replay:
        src = ReplaySource(a.replay)
        ctx.setdefault("source", "synthetic")
    elif a.mic:
        dev = int(a.device) if a.device and a.device.isdigit() else a.device
        src = MicSource(dev)
        ctx.setdefault("source", "laptop_mic")
        print(f"listening on mic at {src.rate:.0f} Hz -> fs {src.fs:.0f} Hz ({src.fs / N:.1f} Hz/bin)")
    else:
        port = a.port or find_port()
        if not port:
            sys.exit("no ESP32 serial port found; pass --port or use --replay")
        print(f"reading {port}")
        src = SerialSource(port, a.baud)
    from pathlib import Path
    data = Path(__file__).resolve().parent.parent / "data"
    kind = "replay" if a.replay else "mic" if a.mic else "esp32"
    bpath = a.baseline or (None if a.replay else str(data / f"baseline_{kind}.npz"))
    base = None if a.calibrate else load_baseline(bpath, getattr(src, "fs", None))
    cfg = d.DetectorConfig(thresh=a.thresh)
    if a.mic:   # laptop speaker + mic reproduce ~400-3000 Hz well; skips fan hum + speaker resonance
        cfg.f_min_hz, cfg.f_max_hz = 400.0, 3000.0
    if a.probe_min is not None:
        cfg.f_min_hz = a.probe_min
    if a.probe_max is not None:
        cfg.f_max_hz = a.probe_max
    sounds = [(p, None, None) for p in a.sounds] if a.sounds is not None else (
        [(str(data / "wav" / f), rpm, feed) for f, rpm, feed in DEMO_SOUNDS] if a.mic else [])
    player = Player([s for s in sounds if Path(s[0]).exists()]) if sounds else None
    sess = LiveSession(a.rpm, int(ctx.get("flutes") or 4), ctx, a.records,
                       cfg, on_change_speed=src.next_file,
                       baseline=base, baseline_path=bpath)
    if base is None and not a.replay:
        sess.start_calibration()             # real mic: learn the quiet room first
    elif base is not None:
        print(f"using quiet-room baseline {bpath} (press B to re-learn)")
    if cfg.f_max_hz or cfg.f_min_hz > d.F_MIN_HZ:
        print(f"probing {cfg.f_min_hz:.0f}-{cfg.f_max_hz or src_fs_nyq(src):.0f} Hz for chatter")
    run_ui(sess, src, player)


def src_fs_nyq(src):
    return getattr(src, "fs", 10240) / 2


if __name__ == "__main__":
    main()
