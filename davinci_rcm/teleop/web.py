"""Localhost-only Light Clinical Web workstation for davinci teleop.

Uses only the Python standard library plus existing Pillow/NumPy dependencies.
Strictly binds to 127.0.0.1 and protects every POST endpoint with a per-session
CSRF token. All display telemetry stays read-only and never feeds into control.
"""

from __future__ import annotations

import hmac
import io
import json
import secrets
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Any, Callable
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from .controls import Keys
from .schema import BOUNDARY

UI_HTML_PATH = Path(__file__).with_name("web_ui.html")
MAX_POST_BYTES = 16384
GOAL_KEYS = {"off": "0", "grip": "1", "auto": "2", "release": "3"}
FOLLOW_KEYS = {"hands": "4", "cut": "5", "fixed": "6"}

WEB_KEY_MAP: dict[str, str] = {
    **{f"Key{chr(c)}": chr(c).lower() for c in range(ord("A"), ord("Z") + 1)},
    **{f"Digit{d}": str(d) for d in range(7)},
    "Space": "space",
    "Escape": "escape",
    "Tab": "tab",
    "ShiftLeft": "shift",
    "ShiftRight": "shift",
    "F5": "f5",
    "F9": "f9",
    "ArrowLeft": "left",
    "ArrowRight": "right",
    "ArrowUp": "up",
    "ArrowDown": "down",
}


def _safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _encode_image(rgb: np.ndarray, fmt: str) -> bytes:
    buf = io.BytesIO()
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    if fmt == "PNG":
        img.save(buf, format="PNG")
    else:
        img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _serialize_marks(marks: Any) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    if not isinstance(marks, dict):
        return out
    for key, value in marks.items():
        if value is None or len(value) != 2:
            continue
        x = _safe_float(value[0])
        y = _safe_float(value[1])
        if x is not None and y is not None:
            out[str(key)] = [round(x, 2), round(y, 2)]
    return out


def _serialize_score(score: Any) -> dict[str, Any]:
    if score is None:
        return {
            "cut_mm": 0.0,
            "target_mm": 9.0,
            "overcut_mm": 0.0,
            "torn": 0,
            "verified_done": False,
            "median_strain": None,
            "failure_reason": None,
            "safety_vetoes": 0,
        }
    return {
        "cut_mm": round(_safe_float(getattr(score, "cut_mm", 0.0), 0.0) or 0.0, 2),
        "target_mm": round(_safe_float(getattr(score, "target_mm", 9.0), 9.0) or 9.0, 2),
        "overcut_mm": round(_safe_float(getattr(score, "overcut_mm", 0.0), 0.0) or 0.0, 2),
        "torn": int(getattr(score, "torn", 0) or 0),
        "verified_done": bool(getattr(score, "verified_done", False)),
        "median_strain": (None if getattr(score, "median_strain", None) is None
                          else round(float(score.median_strain), 4)),
        "failure_reason": getattr(score, "failure_reason", None),
        "safety_vetoes": int(getattr(score, "safety_vetoes", 0) or 0),
    }


def _serialize_arms(arms: Any) -> list[dict[str, Any]]:
    if not isinstance(arms, list):
        return []
    out: list[dict[str, Any]] = []
    for row in arms:
        if not isinstance(row, dict):
            continue
        jaw_ratio = _safe_float(row.get("jaw_ratio"))
        jaw_deg = _safe_float(row.get("jaw_deg"))
        out.append({
            "arm": str(row.get("arm", "")),
            "model": str(row.get("model", "")),
            "depth_mm": round(_safe_float(row.get("depth_mm"), 0.0) or 0.0, 1),
            "depth_ratio": round(max(0.0, min(1.0, _safe_float(row.get("depth_ratio"), 0.0) or 0.0)), 3),
            "jaw_ratio": None if jaw_ratio is None else round(max(0.0, min(1.0, jaw_ratio)), 3),
            "jaw_deg": None if jaw_deg is None else round(jaw_deg, 1),
            "committed": bool(row.get("committed", False)),
        })
    return out


def _serialize_events(events: Any) -> list[dict[str, Any]]:
    if not isinstance(events, list):
        return []
    out: list[dict[str, Any]] = []
    for item in events[-8:]:
        if not isinstance(item, dict):
            continue
        out.append({
            "step": int(item.get("step", 0) or 0),
            "arms": [str(a) for a in item.get("arms", ("sys",))],
            "code": str(item.get("code", "ok")),
            "reason": str(item.get("reason", "")),
            "allowed": bool(item.get("allowed", True)),
            "rolled_back": bool(item.get("rolled_back", False)),
        })
    return out


def serialize_display(
    frame: dict[str, Any] | None,
    *,
    offline: bool,
    paused: bool,
    error: str | None = None,
    seq: int = 0,
) -> dict[str, Any]:
    """Convert a Console.display() dict into a JSON-safe browser snapshot."""
    if frame is None:
        return {
            "seq": int(seq),
            "offline": bool(offline),
            "paused": bool(paused),
            "error": error,
            "fault": False,
            "recording": False,
            "steps": 0,
            "wrist": False,
            "goal": "off",
            "follow": "fixed",
            "decision": "ready",
            "decision_reason": "initializing",
            "decision_allowed": True,
            "decision_rolled_back": False,
            "veto_count": 0,
            "score": _serialize_score(None),
            "arms": [],
            "strain_history": [],
            "events": [],
            "marks": {},
            "frame_size": [96, 40],
            "saved": None,
            "boundary": BOUNDARY,
        }

    rgb = frame.get("rgb")
    if rgb is not None:
        h, w = rgb.shape[:2]
        frame_size = [int(w), int(h)]
    else:
        frame_size = [96, 40]

    score = _serialize_score(frame.get("score"))
    decision = str(frame.get("decision", "ok"))
    allowed = bool(frame.get("decision_allowed", decision == "ok"))
    veto_count = frame.get("veto_count")
    if veto_count is None:
        veto_count = score["safety_vetoes"]

    strain_history = [
        round(float(v), 4)
        for v in (frame.get("strain_history") or ())
        if _safe_float(v) is not None
    ][-60:]

    saved = frame.get("saved")
    return {
        "seq": int(seq),
        "offline": bool(offline),
        "paused": bool(paused),
        "error": error,
        "fault": bool(frame.get("fault", False)),
        "recording": bool(frame.get("recording", False)),
        "steps": int(frame.get("steps", 0) or 0),
        "wrist": bool(frame.get("wrist", False)),
        "goal": str(frame.get("goal", "off")),
        "follow": str(frame.get("follow", "fixed")),
        "decision": decision,
        "decision_reason": str(frame.get("decision_reason", "")),
        "decision_allowed": allowed,
        "decision_rolled_back": bool(frame.get("decision_rolled_back", False)),
        "veto_count": int(veto_count),
        "score": score,
        "arms": _serialize_arms(frame.get("arms")),
        "strain_history": strain_history,
        "events": _serialize_events(frame.get("events")),
        "marks": _serialize_marks(frame.get("marks")),
        "frame_size": frame_size,
        "saved": None if saved is None else str(saved),
        "boundary": BOUNDARY,
    }


def _blank_rgb() -> np.ndarray:
    return np.full((40, 96, 3), 11, dtype=np.uint8)


class _SnapshotStore:
    def __init__(self, *, offline: bool, paused: bool) -> None:
        self._lock = Lock()
        self._offline = bool(offline)
        self._paused = bool(paused)
        self._error: str | None = None
        self._frame: dict[str, Any] | None = None
        self._seq = 0
        self._rgb: np.ndarray = _blank_rgb()
        self._jpeg: bytes | None = None
        self._png: bytes | None = None

    def update(
        self,
        frame: dict[str, Any] | None,
        *,
        paused: bool | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            if paused is not None:
                self._paused = bool(paused)
            if error is not None:
                self._error = str(error)
            if frame is not None:
                self._frame = frame
                rgb = frame.get("rgb")
                if rgb is not None:
                    self._rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
                    self._jpeg = None
                    self._png = None
                self._seq += 1

    def state_dict(self, *, paused_override: bool | None = None) -> dict[str, Any]:
        with self._lock:
            paused = self._paused if paused_override is None else bool(paused_override)
            return serialize_display(
                self._frame,
                offline=self._offline,
                paused=paused,
                error=self._error,
                seq=self._seq,
            )

    def frame_bytes(self, *, force_jpeg: bool = False) -> tuple[bytes, str]:
        with self._lock:
            h, w = self._rgb.shape[:2]
            use_png = not force_jpeg and max(w, h) <= 256
            if use_png:
                if self._png is None:
                    self._png = _encode_image(self._rgb, "PNG")
                return self._png, "image/png"
            if self._jpeg is None:
                self._jpeg = _encode_image(self._rgb, "JPEG")
            return self._jpeg, "image/jpeg"


def _tap(keys: Keys, name: str) -> None:
    keys.press(name)
    keys.release(name)


def _is_allowed_origin(origin: str | None) -> bool:
    if not origin:
        return True
    parsed = urlsplit(origin)
    return parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost")


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WebConsoleServer:
    """Thread-safe localhost HTTP workstation serving the Light Clinical UI."""

    def __init__(
        self,
        *,
        keys: Keys | None = None,
        offline: bool = False,
        port: int = 0,
        initial_frame: dict[str, Any] | None = None,
        paused: bool = True,
        on_shutdown: Callable[[], None] | None = None,
    ) -> None:
        self.keys = keys if keys is not None else Keys()
        self.offline = bool(offline)
        self._requested_port = int(port)
        self._on_shutdown = on_shutdown
        self._token = secrets.token_urlsafe(16)
        self._template = UI_HTML_PATH.read_text(encoding="utf-8")
        self._store = _SnapshotStore(offline=offline, paused=paused)
        self._default_paused = bool(paused)
        if initial_frame is not None:
            self._store.update(initial_frame, paused=paused)
        self._httpd: _QuietHTTPServer | None = None
        self._thread: Thread | None = None

    @property
    def token(self) -> str:
        return self._token

    @property
    def port(self) -> int:
        if self._httpd is None:
            return self._requested_port
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def update(
        self,
        frame: dict[str, Any] | None,
        *,
        paused: bool | None = None,
        error: str | None = None,
    ) -> None:
        self._store.update(frame, paused=paused, error=error)

    def _current_paused(self) -> bool:
        if self.keys.ready:
            return bool(self.keys.paused)
        return self._store.state_dict()["paused"]

    def _render_html(self) -> bytes:
        state = self._store.state_dict(paused_override=self._current_paused())
        state_json = json.dumps(state, ensure_ascii=False).replace("</", "<\\/")
        html = (
            self._template
            .replace("__DAVINCI_TOKEN__", self._token)
            .replace("__INITIAL_STATE__", state_json)
        )
        return html.encode("utf-8")

    def _handle_key(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        kind = str(payload.get("type", ""))
        if kind == "blur":
            self.keys.blur()
            return 200, {"ok": True, "paused": bool(self.keys.paused)}
        code = str(payload.get("code", ""))
        name = WEB_KEY_MAP.get(code)
        if name is None:
            return 200, {"ok": True, "ignored": True, "paused": bool(self.keys.paused)}
        if kind == "down":
            self.keys.press(name)
        elif kind == "up":
            self.keys.release(name)
        else:
            return 400, {"ok": False, "error": "invalid key event type"}
        return 200, {"ok": True, "paused": bool(self.keys.paused)}

    def _handle_action(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", ""))
        if action == "toggle_pause":
            _tap(self.keys, "space")
        elif action == "pause":
            _tap(self.keys, "escape")
        elif action == "toggle_record":
            _tap(self.keys, "f9")
        elif action == "reset":
            if not self.keys.paused:
                _tap(self.keys, "escape")
            _tap(self.keys, "f5")
        elif action == "toggle_wrist":
            _tap(self.keys, "tab")
        elif action == "set_goal":
            key = GOAL_KEYS.get(str(payload.get("value", "")))
            if key is None:
                return 400, {"ok": False, "error": "unknown goal"}
            _tap(self.keys, key)
        elif action == "set_follow":
            key = FOLLOW_KEYS.get(str(payload.get("value", "")))
            if key is None:
                return 400, {"ok": False, "error": "unknown follow mode"}
            _tap(self.keys, key)
        elif action == "shutdown":
            if self._on_shutdown is not None:
                self._on_shutdown()
        else:
            return 400, {"ok": False, "error": f"unknown action: {action}"}
        return 200, {"ok": True, "paused": bool(self.keys.paused)}

    def start(self) -> WebConsoleServer:
        if self._httpd is not None:
            return self
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, body: bytes, content_type: str) -> None:
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                    pass

            def _send_json(self, code: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self._send(code, raw, "application/json; charset=utf-8")

            def _read_json(self) -> dict[str, Any] | None:
                length_hdr = self.headers.get("Content-Length")
                try:
                    length = int(length_hdr or "0")
                except ValueError:
                    return None
                if length < 0 or length > MAX_POST_BYTES:
                    return None
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return None
                return data if isinstance(data, dict) else None

            def _authorized(self) -> bool:
                if not _is_allowed_origin(self.headers.get("Origin")):
                    return False
                supplied = self.headers.get("X-Davinci-Token", "")
                return bool(supplied) and hmac.compare_digest(supplied, outer._token)

            def do_GET(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                if path == "/":
                    self._send(HTTPStatus.OK, outer._render_html(), "text/html; charset=utf-8")
                    return
                if path == "/api/state":
                    state = outer._store.state_dict(paused_override=outer._current_paused())
                    self._send_json(HTTPStatus.OK, state)
                    return
                if path == "/api/frame":
                    data, ctype = outer._store.frame_bytes(force_jpeg=False)
                    self._send(HTTPStatus.OK, data, ctype)
                    return
                if path == "/api/frame.jpg":
                    data, ctype = outer._store.frame_bytes(force_jpeg=True)
                    self._send(HTTPStatus.OK, data, ctype)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._authorized():
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "invalid token"})
                    return
                path = urlsplit(self.path).path
                payload = self._read_json()
                if payload is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid json"})
                    return
                if path == "/api/key":
                    code, data = outer._handle_key(payload)
                    self._send_json(code, data)
                    return
                if path == "/api/action":
                    code, data = outer._handle_action(payload)
                    self._send_json(code, data)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

        self._httpd = _QuietHTTPServer(("127.0.0.1", self._requested_port), Handler)
        self._thread = Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        if self._httpd is None:
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._httpd = None
        self._thread = None

    def __enter__(self) -> WebConsoleServer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close()


def launch_web(args) -> int:
    """Start the dedicated simulation worker and local Light Clinical web UI."""
    from .panel import worker

    keys = Keys()
    stop = Event()
    updates: Queue[Any] = Queue(maxsize=1)
    server = WebConsoleServer(
        keys=keys,
        offline=bool(args.offline),
        port=int(getattr(args, "ui_port", 0) or 0),
        paused=True,
        on_shutdown=stop.set,
    )
    server.start()

    def pump() -> None:
        while not stop.is_set():
            try:
                item = updates.get(timeout=0.05)
            except Empty:
                continue
            if isinstance(item, Exception):
                server.update(None, paused=True, error=str(item))
                print(f"davinci teleop error: {item}", flush=True)
            else:
                server.update(item, paused=bool(keys.paused))

    sim_thread = Thread(target=worker, args=(args, keys, stop, updates), daemon=True)
    pump_thread = Thread(target=pump, daemon=True)
    sim_thread.start()
    pump_thread.start()

    print(f"davinci teleop web workstation: {server.url}", flush=True)
    print("Press Ctrl+C in this terminal to save the active episode and exit.", flush=True)
    if not getattr(args, "no_browser", False):
        webbrowser.open(server.url)

    try:
        while not stop.is_set():
            stop.wait(0.2)
    except KeyboardInterrupt:
        print("\nStopping workstation and saving active episode...", flush=True)
    finally:
        stop.set()
        sim_thread.join(timeout=15.0)
        pump_thread.join(timeout=2.0)
        server.close()
    return 0
