"""Serve synthetic Docker-style manifest and blob responses on loopback."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import sys


def main(root):
    calls = {}

    class Registry(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            with (root / "requests").open("a", encoding="utf-8") as log:
                print(self.path, self.headers.get("Range", "-"), file=log)
            if re.fullmatch(r"/v2/team/sample/manifests/latest", self.path):
                resource = "manifest"
            elif match := re.fullmatch(r"/(?:v2/team/sample/blobs|mirror)/sha256:([0-9a-f]{64})", self.path):
                resource = "blob-" + match[1]
            else:
                self.send_error(404)
                return

            control_path = root / "control.json"
            control = json.loads(control_path.read_text()) if control_path.exists() else {}
            plan = control.get(resource) or [{}]
            index = calls.get(resource, 0)
            calls[resource] = index + 1
            step = plan[min(index, len(plan) - 1)]
            source = root / step.get("file", resource)
            status = step.get("status", 200 if source.is_file() else 404)
            body = source.read_bytes() if source.is_file() and status in {200, 206} else b""
            self.send_response(status)
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(step.get("length", len(body))))
            for key, value in step.get("headers", {}).items():
                self.send_header(key, value)
            self.end_headers()
            try:
                self.wfile.write(body[:step.get("truncate", len(body))])
            except (BrokenPipeError, ConnectionResetError):
                pass

    with HTTPServer(("127.0.0.1", 0), Registry) as server:
        print(server.server_port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
