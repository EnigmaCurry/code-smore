#!/usr/bin/env python3
"""Serves this directory to this computer only: python3 serve.py [PORT] [--open].
Without a port it is 8080, or any free one if that is taken; --open shows it in the browser."""
import functools
import os
import sys
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm",
                      ".webmanifest": "application/manifest+json", ".js": "text/javascript", ".mjs": "text/javascript"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    given = [a for a in sys.argv[1:] if a.isdigit()]
    handler = functools.partial(Handler, directory=os.path.dirname(os.path.abspath(__file__)))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", int(given[0]) if given else 8080), handler)
    except OSError:
        if given:
            raise
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    url = "http://localhost:%d/" % server.server_address[1]
    print(url, flush=True)
    if "--open" in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
