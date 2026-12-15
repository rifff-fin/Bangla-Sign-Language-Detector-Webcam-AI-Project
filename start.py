"""Start the BdSL conversation app with one command:   python start.py
(On Windows you can also double-click start.bat.)

First time only it also: downloads the hand model and the BdSL47 data, trains the
sign model (a few minutes) and exports it for the browser. Then it starts a small web
server on this computer and opens the app in your browser. Stop it with Ctrl+C.
Nothing leaves your computer except the browser's own speech services (Listen / some voices).

The server also lets the app train your personal model ("Update my model", personalize.py):
  GET /api/personalize      -> {"state": "none" | "training" | "ready" | "error", ...}
  POST /api/personalize     body {"samples": [[label, f0, ..., f62], ...]} -> starts training
  DELETE /api/personalize   -> deletes the personal model
"""
import argparse
import functools
import http.server
import json
import socket
import sys
import threading
import traceback
import webbrowser
from urllib.parse import urlsplit

import hand_utils as hu
import personalize

WEB_DIR = hu.ROOT / "web"
MODEL = hu.ROOT / "models" / "bdsl_model.joblib"


def ensure_ready():
    """Make sure the model exists and the web folder has the latest copy of it."""
    hu.ensure_hand_model()
    if not MODEL.exists():
        import prepare_bdsl47
        import train
        if not (hu.ROOT / "data" / "bdsl47_features.csv").exists():
            prepare_bdsl47.main(["--download"])
        print("\nTraining the sign model (first time only, takes a few minutes)...")
        train.main([])
    web_model = WEB_DIR / "model.json"
    if (not web_model.exists() or web_model.stat().st_mtime < MODEL.stat().st_mtime
            or not (WEB_DIR / "words_bn.txt").exists()):
        import export_web
        export_web.main([])


class Personal:
    """State of the personal model, shared by the request threads."""
    lock = threading.Lock()
    state, info, message = "none", None, ""
    trainer = staticmethod(personalize.train_personal)   # tests replace this with a fast fake

    @classmethod
    def load(cls):
        cls.state, cls.info, cls.message = "none", None, ""
        if personalize.WEB_OUT.exists():
            try:
                cls.info = json.loads(personalize.WEB_OUT.read_text(encoding="utf-8")).get("personal")
                cls.state = "ready"
            except (OSError, ValueError):
                pass

    @classmethod
    def status(cls):
        with cls.lock:
            return {"state": cls.state, "info": cls.info, "message": cls.message}

    @classmethod
    def start(cls, X, y):
        with cls.lock:
            if cls.state == "training":
                return False
            cls.state, cls.message = "training", f"Training with {len(y)} of your samples…"
        threading.Thread(target=cls._run, args=(X, y), daemon=True).start()
        return True

    @classmethod
    def _run(cls, X, y):
        try:
            info = cls.trainer(X, y)
            with cls.lock:
                cls.state, cls.info, cls.message = "ready", info, ""
        except BaseException as err:          # SystemExit from missing data too
            traceback.print_exc()
            with cls.lock:
                cls.state, cls.message = "error", str(err) or err.__class__.__name__

    @classmethod
    def forget(cls):
        with cls.lock:
            if cls.state == "training":
                return False
            personalize.forget()
            cls.state, cls.info, cls.message = "none", None, ""
            return True


MAX_BODY = 20_000_000


class Handler(http.server.SimpleHTTPRequestHandler):
    # Windows sometimes says .js is "text/plain", and browsers refuse such scripts. Be explicit.
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
                      ".txt": "text/plain; charset=utf-8", ".task": "application/octet-stream",
                      ".wasm": "application/wasm"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")   # always load the newest files
        super().end_headers()

    def log_message(self, *args):
        pass  # keep the terminal quiet

    # ---- personal model API ----
    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _same_origin(self):
        """Only the app itself may change things: no other website open in the browser."""
        origin = self.headers.get("Origin")
        if origin is None:
            return True                       # not sent by a browser page (e.g. curl, tests)
        o = urlsplit(origin)
        host = (self.headers.get("Host") or "").split(":")
        port = host[1] if len(host) > 1 else "80"
        return o.scheme == "http" and o.hostname in ("localhost", "127.0.0.1") and str(o.port or 80) == port

    def do_GET(self):
        if urlsplit(self.path).path == "/api/personalize":
            return self._send_json(200, Personal.status())
        return super().do_GET()

    def do_POST(self):
        if urlsplit(self.path).path != "/api/personalize":
            return self._send_json(404, {"error": "not found"})
        if not self._same_origin() or "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._send_json(403, {"error": "only the app on this computer can do this"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise ValueError("bad request size")
            X, y = personalize.parse_samples(json.loads(self.rfile.read(length)).get("samples"))
        except (ValueError, AttributeError) as err:
            return self._send_json(400, {"error": str(err)})
        if not Personal.start(X, y):
            return self._send_json(409, {"error": "already training"})
        return self._send_json(202, Personal.status())

    def do_DELETE(self):
        if urlsplit(self.path).path != "/api/personalize":
            return self._send_json(404, {"error": "not found"})
        if not self._same_origin():
            return self._send_json(403, {"error": "only the app on this computer can do this"})
        if not Personal.forget():
            return self._send_json(409, {"error": "training is running"})
        return self._send_json(200, Personal.status())


def free_port(start):
    for port in range(start, start + 50):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("No free port found.")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)

    ensure_ready()
    Personal.load()
    port = free_port(args.port)
    handler = functools.partial(Handler, directory=str(WEB_DIR))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://localhost:{port}/"
    print(f"\n  BdSL Conversation is running:  {url}")
    print("  Tip: Microsoft Edge has Bangla voices built in (for Speak).")
    print("  Press Ctrl+C here to stop.\n")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
