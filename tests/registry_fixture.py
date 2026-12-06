#!/usr/bin/env python3
"""Controlled HTTP(S) registry for synthetic catalog transfer tests."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import socket
import ssl
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


MEDIA = "application/vnd.docker.distribution.manifest.v2+json"
REPOSITORY = "team/model"
MARKER = "fixture-" + "private-marker"
USERNAME = MARKER + "-user"
PASSWORD = MARKER + "-password"
TOKEN = MARKER + "-token"
DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
ROOT = "/v2/" + REPOSITORY
BLOCK_SIZE = 65536


def certificates(directory):
    """Generate test-only CA and leaves. The caller owns and removes this directory."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def openssl(*args):
        subprocess.run(["openssl", *args], cwd=directory, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
            "-subj", "/CN=Catalog Test CA", "-keyout", "ca.key", "-out", "ca.crt")
    openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
            "-subj", "/CN=Unrelated Test CA", "-keyout", "unknown.key", "-out", "unknown.crt")
    for name, san, days in (("valid", "DNS:localhost,IP:127.0.0.1", "1"),
                            ("wrong", "DNS:wrong.invalid", "1"),
                            ("expired", "DNS:localhost,IP:127.0.0.1", "0")):
        openssl("req", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost",
                "-keyout", name + ".key", "-out", name + ".csr")
        (directory / "leaf.ext").write_text(
            f"subjectAltName={san}\nkeyUsage=digitalSignature,keyEncipherment\n"
            "extendedKeyUsage=serverAuth\n", encoding="ascii")
        if days == "0":
            (directory / "index").touch()
            (directory / "serial").write_text("1000\n", encoding="ascii")
            (directory / "expired.conf").write_text(
                "[ca]\ndefault_ca=test\n[test]\ndatabase=index\nnew_certs_dir=.\n"
                "certificate=ca.crt\nprivate_key=ca.key\nserial=serial\n"
                "default_md=sha256\npolicy=subject\n[subject]\ncommonName=supplied\n",
                encoding="ascii")
            openssl("ca", "-batch", "-config", "expired.conf", "-startdate", "20000101000000Z",
                    "-enddate", "20000102000000Z", "-extfile", "leaf.ext",
                    "-in", name + ".csr", "-out", name + ".crt")
        else:
            openssl("x509", "-req", "-days", days, "-in", name + ".csr", "-CA", "ca.crt",
                    "-CAkey", "ca.key", "-CAcreateserial", "-extfile", "leaf.ext",
                    "-out", name + ".crt")


class Registry(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, state, tls):
        super().__init__(("127.0.0.1", 0), Handler)
        self.state = state
        self.tls = tls
        self.origin = f"{'https' if tls else 'http'}://localhost:{self.server_port}"
        self.counter = 0
        self.tokens = 0
        self.guard = threading.Lock()

    def note(self, line):
        with self.guard, (self.state / "requests").open("a", encoding="ascii") as log:
            log.write(line + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        # HTTP libraries must never print paths, headers or response bodies here.
        pass

    def send(self, status, body=b"", length=None, **headers):
        self.send_response(status)
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body) if length is None else length))
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def mode(self):
        mode = self.server.state / "mode"
        return mode.read_text(encoding="ascii").strip() if mode.exists() else "normal"

    def once(self, name):
        try:
            with (self.server.state / name).open("x"):
                return True
        except FileExistsError:
            return False

    def drop(self):
        self.close_connection = True
        self.connection.shutdown(socket.SHUT_RDWR)

    def scope(self):
        actions = "pull" if self.mode() in {"auth-pull", "redirect-pull", "downgrade-pull",
                                           "cross-pull", "callback-pull"} else "pull,push"
        if self.mode() == "scope":
            actions = "pull"
        return f"repository:{REPOSITORY}:{actions}"

    def realm(self):
        if self.mode() == "untrusted-realm":
            return f"https://127.0.0.1:{self.server.server_port}/outside"
        if self.mode() == "separate-issuer":
            return self.server.origin.replace("localhost", "127.0.0.1") + "/token"
        return self.server.origin + "/token"

    def issue(self, query):
        basic = base64.b64encode(f"{USERNAME}:{PASSWORD}".encode()).decode()
        if self.headers.get("Authorization") != "Basic " + basic:
            self.send(401, MARKER.encode())
        elif query != {"service": ["catalog-fixture"], "scope": [self.scope()]}:
            self.send(403, MARKER.encode())
        elif self.mode() == "redirect-token":
            self.send(307, Location=self.server.origin + "/outside")
        else:
            self.server.tokens += 1
            token = self.server.tokens
            data = {"token": f"{TOKEN}-{token}", "expires_in": 60}
            if self.mode() == "stale-issuer":
                data["issued_at"] = "2000-01-01T00:00:00Z"
            self.send(200, json.dumps(data).encode(), Content_Type="application/json")

    def authorize(self):
        if not self.server.tls or self.mode() == "anonymous":
            if self.headers.get("Authorization"):
                self.send(400)
                return False
            return True

        sent = self.headers.get("Authorization", "")
        accepted = sent == f"Bearer {TOKEN}-{self.server.tokens}" and self.server.tokens > 0
        if self.mode() == "direct":
            accepted = sent == "Bearer " + TOKEN + "-direct"
        if self.mode() == "expire" and accepted and self.server.tokens == 1 and self.command == "POST":
            accepted = False
        if accepted and self.mode() == "forbidden":
            self.send(403, MARKER.encode())
            return False
        if accepted and self.mode() != "rejected":
            return True
        challenge = f'Bearer realm="{self.realm()}",service="catalog-fixture",scope="{self.scope()}"'
        if self.mode() == "malformed":
            challenge += ',realm="https://localhost/duplicate"'
        self.send(401, MARKER.encode(), WWW_Authenticate=challenge)
        return False

    def transfer(self, target, limit):
        left = int(self.headers.get("Content-Length", "-1"))
        if left < 0 or left > limit:
            return None
        digest = hashlib.sha256()
        with target.open("wb") as output:
            while left:
                block = self.rfile.read(min(left, BLOCK_SIZE))
                if not block:
                    return None
                output.write(block)
                digest.update(block)
                left -= len(block)
        return "sha256:" + digest.hexdigest()

    def handle_registry(self):
        request = urlsplit(self.path)
        path = request.path
        query = parse_qs(request.query)
        method = self.command
        state = self.server.state
        mode = self.mode()
        self.server.note(f"{method} {path}")
        if path == "/token":
            self.issue(query)
            return
        if not path.startswith(ROOT + "/"):
            self.send(404)
            return
        if not self.authorize():
            return

        kind, rest = path[len(ROOT) + 1:].split("/", 1)
        if kind == "manifests" and re.fullmatch(r"[A-Za-z0-9_-]+", rest):
            target = state / ("manifest-" + rest)
            if method == "GET":
                if mode == "hide-manifest" and target.exists() and self.once("hidden"):
                    self.drop()
                elif mode in {"redirect-pull", "downgrade-pull", "cross-pull"}                         and rest == "latest":
                    location = f"{ROOT}/manifests/mirror"
                    if mode == "downgrade-pull":
                        location = self.server.origin.replace("https", "http") + location
                    if mode == "cross-pull":
                        location = self.server.origin.replace("localhost", "127.0.0.1") + location
                    self.send(307, Location=location)
                elif target.exists():
                    body = target.read_bytes()
                    self.send(200, body, Content_Type=MEDIA,
                              Docker_Content_Digest="sha256:" + hashlib.sha256(body).hexdigest())
                else:
                    self.send(404)
                return
            if method == "PUT":
                if mode == "deny-manifest":
                    self.send(409, MARKER.encode())
                    return
                staging = target.with_suffix(".part")
                observed = self.transfer(staging, 4 * 1024 * 1024)
                if observed is None or self.headers.get("Content-Type") != MEDIA:
                    self.send(400)
                    return
                manifest = json.loads(staging.read_bytes())
                descriptors = list(manifest["layers"])
                if "config" in manifest:
                    descriptors.append(manifest["config"])
                if any(not (state / ("blob-" + part["digest"])).is_file()
                       for part in descriptors):
                    self.send(400)
                    return
                if mode == "drop-manifest-before" and self.once("before-manifest"):
                    self.drop()
                    return
                staging.replace(target)
                if mode == "pause-after-manifest":
                    threading.Event().wait(15)
                if mode in {"drop-manifest-after", "hide-manifest", "pause-after-manifest"}:
                    self.drop()
                else:
                    self.send(201, Docker_Content_Digest=observed)
                return

        if kind == "blobs":
            if DIGEST.fullmatch(rest) and method in {"HEAD", "GET"}:
                blob = state / ("blob-" + rest)
                if not blob.exists():
                    self.send(404)
                    return
                digest = rest if mode != "wrong-digest" else "sha256:" + "0" * 64
                if method == "HEAD":
                    size = blob.stat().st_size + int(mode == "wrong-size")
                    self.send(200, length=size, Docker_Content_Digest=digest)
                    return
                self.send(200, blob.read_bytes(), Docker_Content_Digest=digest)
                return

            if rest == "uploads/" and method == "POST":
                if self.headers.get("Content-Length") != "0":
                    self.send(411)
                    return
                if mode == "retry-post" and self.once("failed-post"):
                    self.send(503)
                    return
                with self.server.guard:
                    self.server.counter += 1
                    session = str(self.server.counter)
                (state / ("session-" + session)).touch(exist_ok=False)
                location = f"{ROOT}/blobs/uploads/{session}"
                if mode == "cross-location":
                    location = self.server.origin.replace("localhost", "127.0.0.1") + location
                if mode == "bad-location":
                    location += "?unsafe-data"
                offset = "0-31" if mode == "offset" else "0-0"
                self.send(202, Location=location, Range=offset)
                return

            if rest.startswith("uploads/") and method == "PUT":
                session = rest.removeprefix("uploads/")
                if not session.isdecimal() or not (state / ("session-" + session)).exists():
                    self.send(404)
                    return
                expected = query.get("digest", [""])[0]
                if not DIGEST.fullmatch(expected):
                    self.send(400)
                    return
                part = state / ("body-" + session)
                if mode == "drop-blob-before" and self.once("before-blob"):
                    self.rfile.read(min(4096, int(self.headers["Content-Length"])))
                    self.drop()
                    return
                digest = self.transfer(part, 256 * 1024 * 1024)
                if digest != expected:
                    self.send(400)
                    return
                part.replace(state / ("blob-" + digest))
                if mode == "drop-blob-after" and self.once("after-blob"):
                    self.drop()
                else:
                    self.send(201, Location=f"{ROOT}/blobs/{digest}", Docker_Content_Digest=digest)
                return

        self.send(404)

    def do_HEAD(self):
        self.handle_registry()

    def do_GET(self):
        self.handle_registry()

    def do_POST(self):
        self.handle_registry()

    def do_PUT(self):
        self.handle_registry()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--certificates", action="store_true")
    parser.add_argument("--tls", type=Path)
    parser.add_argument("--leaf", default="valid")
    args = parser.parse_args()
    if args.certificates:
        certificates(args.directory)
        return
    with Registry(args.directory, args.tls is not None) as server:
        if args.tls is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.load_cert_chain(args.tls / (args.leaf + ".crt"), args.tls / (args.leaf + ".key"))

            def record_sni(sock, name, ctx):
                server.note("SNI " + ("localhost" if name == "localhost" else "none-or-unexpected"))

            context.set_servername_callback(record_sni)
            server.socket = context.wrap_socket(server.socket, server_side=True)
        print(server.server_port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
