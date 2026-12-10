# -*- coding: utf-8 -*-
"""
網頁伺服器 (只用標準函式庫):python -m cubestitch  ->  http://127.0.0.1:8765

GET  /                    網頁
GET  /api/state           全部狀態
GET  /api/events          Server-Sent Events (log / job / prompt / pose / image / result)
GET  /api/img/<name>.jpg  最近的照片
POST /api/run             {"job": "stitch" | "scan" | "draw" | "calibrate" | "home" | "check"}
POST /api/stop            停止 -> 抬筆回 home
POST /api/answer          回答提示 {"id", "action": "nudge"|"ok"|"skip"|"abort", "dz"}
POST /api/settings        {key: value, ...}
POST /api/scene           模擬:{"preset": "photo_l", "seed": 0}
POST /api/forget          {"what": "feedback" | "calibration"}
"""
import argparse
import json
import mimetypes
import os
import queue
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from . import config
from .jobs import App

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

APP = None


def _json(o):
    return json.dumps(o, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _ok(self, obj=None):
        self._send(200, _json({"ok": True, **(obj or {})}))

    def _err(self, msg, code=400):
        self._send(code, _json({"ok": False, "error": str(msg)}))

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    # ---------------------------------------------------------------- GET
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/state":
            return self._send(200, _json(APP.state()))
        if path == "/api/events":
            return self._events()
        if path.startswith("/api/img/"):
            name = os.path.splitext(path[len("/api/img/"):])[0]
            data = APP.images.get(name)
            if data is None:
                return self._err("no image", 404)
            return self._send(200, data, "image/jpeg")
        if path == "/":
            path = "/index.html"
        f = os.path.normpath(os.path.join(STATIC, path.lstrip("/")))
        if not f.startswith(STATIC) or not os.path.isfile(f):
            return self._err("not found", 404)
        ctype = mimetypes.guess_type(f)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        with open(f, "rb") as fh:
            self._send(200, fh.read(), ctype)

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = APP.subscribe()
        try:
            self.wfile.write(("data: " + _json({"type": "state", "data": APP.state()}) + "\n\n").encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    m = q.get(timeout=15)
                    msg = "data: " + _json(m) + "\n\n"
                except queue.Empty:
                    msg = ": ping\n\n"
                self.wfile.write(msg.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            APP.unsubscribe(q)

    # ---------------------------------------------------------------- POST
    def do_POST(self):
        path = urlparse(self.path).path
        try:
            b = self._body()
            if path == "/api/run":
                APP.start(b.get("job"))
                return self._ok()
            if path == "/api/stop":
                APP.stop()
                return self._ok()
            if path == "/api/answer":
                return self._ok({"accepted": APP.answer(b)})
            if path == "/api/settings":
                old = config.settings()
                s = config.update_settings(b)
                if (s["mode"] != old["mode"] or s["robot_ip"] != old["robot_ip"]
                        or s.get("board") != old.get("board")) and not APP.job:
                    APP.reset_hardware()
                APP.publish("state", APP.state())
                return self._ok({"settings": s})
            if path == "/api/scene":
                if config.settings()["mode"] != "sim":
                    return self._err("只有模擬模式可以換場景")
                upd = {}
                if "preset" in b:
                    upd["sim_scene"] = b["preset"]
                if "seed" in b:
                    upd["sim_seed"] = int(b["seed"])
                config.update_settings(upd)
                APP.reset_hardware()
                return self._ok()
            if path == "/api/forget":
                m = config.memory()
                if b.get("what") == "calibration":
                    m["calibration"] = None
                    if config.settings().get("board") == "aruco" and os.path.isfile(config.learned_board_path()):
                        os.remove(config.learned_board_path())
                m["height_bias"], m["xy_offset"] = [], []
                config.save_memory(m)
                APP.publish("state", APP.state())
                return self._ok()
            return self._err("not found", 404)
        except (KeyError, RuntimeError, ValueError) as e:
            return self._err(e)


def main(argv=None):
    global APP
    ap = argparse.ArgumentParser(description="CubeStitch 方塊接縫描繪")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--sim", action="store_true", help="強制模擬模式")
    ap.add_argument("--real", action="store_true", help="強制實機模式")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    if a.sim:
        config.update_settings({"mode": "sim"})
    if a.real:
        config.update_settings({"mode": "real"})
    APP = App()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    url = f"http://{a.host}:{a.port}"
    print(f"CubeStitch 網頁:{url}  (模式:{config.settings()['mode']},Ctrl+C 結束)")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("結束:停止目前工作")
        APP.stop()
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
