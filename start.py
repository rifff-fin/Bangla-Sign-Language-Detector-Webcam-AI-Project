"""Start the BdSL conversation app with one command:   python start.py
(On Windows you can also double-click start.bat.)

First time only it also: downloads the hand model and the BdSL47 data, trains the
sign model (a few minutes) and exports it for the browser. Then it starts a small web
server on this computer and opens the app in your browser. Stop it with Ctrl+C.
Nothing leaves your computer except the browser's own speech services (Listen / some voices).
"""
import argparse
import functools
import http.server
import socket
import sys
import webbrowser

import hand_utils as hu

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
