"""Loopback-only regression for the installed Tcl pullModel (TCLLIBPATH required).

Run with python3 -B tests/storage_redirect.py. No public registry is contacted.
Only the servers and assertions run in Python. The client is the native package.
"""
import hashlib
import json
import os
from pathlib import Path
import ssl
import subprocess
import tempfile
import threading
import unittest
from contextlib import ExitStack, contextmanager
from http.server import ThreadingHTTPServer

import registry_fixture as fixture


DATA = b"synthetic-weights" * 8192
DIGEST = "sha256:" + hashlib.sha256(DATA).hexdigest()
MANIFEST = json.dumps({
    "schemaVersion": 2, "mediaType": fixture.MEDIA,
    "layers": [{"mediaType": "application/vnd.ollama.image.model",
                "size": len(DATA), "digest": DIGEST}],
}).encode()
TARGET = "/object%20key?probe=synthetic%2Bmarker&key=a+b&key=%2f%3D&empty="
SETUP = r"""
package require Tcl 8.6
package require -exact tclllama::catalog 0.1.0
set root [::tclllama::catalog::openStore [file normalize store]]
set authority $env(REGISTRY)
set creds [list apply {{context} {
    return [dict create username $::env(FIXTURE_USER) password $::env(FIXTURE_PASS)]
}}]
set auth [dict create operation pull repository team/model registry $authority \
    service catalog-fixture realm https://$authority/token provider $creds]
set observe [list apply {{event} {
    if {[dict get $event event] eq {progress} && $::env(CANCEL)} {
        return cancel
    }
    return continue
}}]
set options [dict create -auth $auth -cafile ca.crt -progress $observe \
    -timeout 3500 -retries 1 -retryDelay 1 -storagePeers $env(PEERS) -redirects $env(HOPS)]
"""
CLIENT = SETUP + r"""
if {[catch {
    ::tclllama::catalog::pullModel $root $authority/team/model:latest $options
} result details]} {
    if {[string first synthetic%2Bmarker [list $result $details]] >= 0} {
        exit 4
    }
    puts [dict get $details -errorcode]
} else {
    puts [dict get $result status]
}
exit 0
"""


class Origin(fixture.Handler):
    def mode(self):
        return "auth-pull"

    def do_GET(self):
        if self.path.startswith("/token?"):
            return self.issue(fixture.parse_qs(fixture.urlsplit(self.path).query))
        if not self.authorize():
            return
        if self.path == fixture.ROOT + "/manifests/latest" and self.server.case != "manifest":
            return self.send(200, MANIFEST)
        location = self.server.location
        self.send(307, Location=location, Set_Cookie="private=synthetic", X_Private="probe")


class Storage(fixture.Handler):
    def do_GET(self):
        server = self.server
        server.hits += 1
        if any(k.lower() in {"authorization", "cookie", "proxy-authorization", "x-private"}
               for k in self.headers) or self.headers["Host"] != server.authority:
            server.leak = True
            return self.send(403)
        if self.path != TARGET:
            return self.send(400)
        if server.case == "challenge":
            return self.send(401, WWW_Authenticate='Bearer realm="https://localhost/token"')
        if server.case == "cycle":
            return self.send(307, Location=TARGET)
        if server.case == "chain":
            return self.send(307, Location=server.next_location)
        if server.case == "retry" and server.hits == 1:
            return self.send(503)
        if server.case == "short":
            return self.send(200, DATA[:-1], length=len(DATA))
        if server.case == "bad-size":
            return self.send(200, DATA, length=len(DATA) + 1)
        if server.case == "bad-digest":
            return self.send(200, DATA[::-1])
        self.send(200, DATA)


@contextmanager
def listener(root, handler, leaf="valid"):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        server.state = root
        server.authority = f"localhost:{server.server_port}"
        server.origin = "https://" + server.authority
        server.tls = True
        server.tokens = server.hits = 0
        server.leak = False
        server.case = "ok"
        # Never log request lines, including on intentional disconnects.
        server.handle_error = lambda *args: None
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(root / (leaf + ".crt"), root / (leaf + ".key"))
        server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, args=(0.03,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class Redirects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        fixture.certificates(cls.root)

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        (self.work / "ca.crt").write_bytes((self.root / "ca.crt").read_bytes())
        self.reg = stack.enter_context(listener(self.root, Origin))
        self.dest = stack.enter_context(listener(self.root, Storage))
        self.reg.location = self.dest.origin + TARGET
        self.peers = self.dest.origin + " 127.0.0.1"
        self.manifest = self.work / "store/manifests/team/model/latest"

    def pull(self, peers=None, hops=4, cancel=False):
        env = dict(os.environ, REGISTRY=self.reg.authority, PEERS=self.peers if peers is None else peers,
                   HOPS=str(hops), CANCEL=str(int(cancel)), FIXTURE_USER=fixture.USERNAME,
                   FIXTURE_PASS=fixture.PASSWORD)
        result = subprocess.run([os.environ.get("TCLSH", "tclsh8.6")], cwd=self.work, env=env,
                                text=True, input=CLIENT, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0)
        self.assertFalse(result.stderr)
        self.assertFalse(self.dest.leak)
        if not self.manifest.exists():
            leftovers = [p.name for p in (self.work / "store").rglob("*")
                         if p.is_file() and p.name != "lock"]
            self.assertEqual(leftovers, [])
        return result.stdout.strip()

    def test_nested_independent_clients(self):
        class Second(Origin):
            def scope(self):
                return f"repository:{fixture.REPOSITORY}:pull"

            def mode(self):
                return "direct"

            def authorize(self):
                if self.headers.get("Authorization", "") not in ("", "Bearer " + fixture.TOKEN + "-direct"):
                    self.server.leak = True
                return super().authorize()

        with listener(self.root, Second) as other, listener(self.root, Storage) as storage:
            other.location = storage.origin + TARGET
            env = dict(os.environ, REGISTRY=self.reg.authority, PEERS=self.peers,
                       HOPS="4", CANCEL="0", FIXTURE_USER=fixture.USERNAME,
                       FIXTURE_PASS=fixture.PASSWORD, SECOND=other.authority,
                       SECOND_PEER=storage.origin, OTHER_TOKEN=fixture.TOKEN + "-direct")
            script = SETUP + r"""
set second [::tclllama::catalog::openStore [file normalize other]]
set direct [list apply {{context} {
    return [dict create token $::env(OTHER_TOKEN) expiresAt [expr {[clock seconds]+90}]]
}}]
set auth2 [dict replace $auth registry $env(SECOND) realm https://$env(SECOND)/token provider $direct]
set opts2 [dict create -auth $auth2 -cafile ca.crt -retries 0 -timeout 4000 -redirects 1 \
    -storagePeers [dict create $env(SECOND_PEER) 127.0.0.1]]
set nested [list apply {{event} {
    if {[dict get $event event] eq "manifest_resolved"} {
        set ref $::env(SECOND)/team/model:latest
        foreach {key value reason} [list -maxBytes 1 LIMIT -storagePeers $::env(PEERS) REDIRECT] {
            if {![catch {
                ::tclllama::catalog::pullModel $::second $ref [dict replace $::opts2 $key $value]
            } msg detail] || [dict get $detail -errorcode] ne [list TCLLLAMA PULL $reason]} {
                error policy
            }
        }
        set result [::tclllama::catalog::pullModel $::second $ref $::opts2]
        puts [dict get $result status]
    }
    return continue
}}]
set before [interp slaves]
set result [::tclllama::catalog::pullModel $root $authority/team/model:latest \
    [dict replace $options -progress $nested]]
puts [dict get $result status]
if {$before ne [interp slaves] || [dict size $::tclllama::catalog::PULLS]} {exit 7}
"""
            result = subprocess.run([os.environ.get("TCLSH", "tclsh8.6")], cwd=self.work,
                                    env=env, text=True, input=script, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0)
            self.assertFalse(result.stderr)
            self.assertEqual(result.stdout.splitlines(), ["published", "published"])
            self.assertEqual((storage.hits, self.dest.hits, self.reg.tokens), (1, 1, 1))
            self.assertFalse(other.leak or storage.leak or self.dest.leak)
            for name in ("store", "other"):
                self.assertEqual((self.work / name / "manifests/team/model/latest").read_bytes(), MANIFEST)

    def test_anonymous_storage_reuse(self):
        self.assertEqual(self.pull(), "published")
        self.assertEqual(self.manifest.read_bytes(), MANIFEST)
        self.assertGreater(self.reg.tokens, 0)
        self.assertEqual(self.pull(), "unchanged")
        self.assertEqual(self.dest.hits, 1)

    def test_default_limit_and_manifest(self):
        self.assertEqual(self.pull(peers=""), "TCLLLAMA PULL REDIRECT")
        self.assertEqual(self.pull(hops=0), "TCLLLAMA PULL REDIRECT")
        self.reg.case = "manifest"
        self.assertEqual(self.pull(), "TCLLLAMA PULL REDIRECT")
        self.assertEqual(self.dest.hits, 0)

    def test_invalid_targets(self):
        for target in ("http://localhost/", "https://127.0.0.1:1/", "//other/path",
                       "https://user@" + self.dest.authority + "/a", self.dest.origin + "/%2e./x",
                       self.dest.origin + "/x#fragment", self.dest.origin + "/invalid%fg"):
            self.reg.location = target
            self.assertEqual(self.pull(), "TCLLLAMA PULL REDIRECT")
        self.assertEqual(self.dest.hits, 0)

    def test_reserved_pins(self):
        for ip in ("127.0.0.1", "169.254.169.254", "10.0.0.1", "192.0.2.1", "224.0.0.1",
                   "0.0.0.0", "012.0.0.1", "172.22.1.5", "100.64.0.1", "198.18.0.1", "::1"):
            self.assertEqual(self.pull("https://storage.invalid " + ip), "TCLLLAMA PULL OPTIONS")
        self.assertEqual(self.reg.tokens, 0)

    def test_chain(self):
        self.dest.case = "chain"
        with listener(self.root, Storage) as second:
            self.dest.next_location = second.origin + TARGET
            peers = self.peers + " " + second.origin + " 127.0.0.1"
            self.assertEqual(self.pull(), "TCLLLAMA PULL REDIRECT")
            self.assertEqual(self.pull(peers, 1), "TCLLLAMA PULL REDIRECT")
            self.assertEqual(second.hits, 0)
            self.assertEqual(self.pull(peers, 2), "published")
            self.assertFalse(second.leak)

    def test_no_issuer_exchange_at_storage(self):
        self.dest.case = "challenge"
        self.assertEqual(self.pull(), "TCLLLAMA PULL HTTP 401")
        self.assertEqual((self.reg.tokens, self.dest.hits), (1, 1))

    def test_no_return_to_authenticated_origin(self):
        self.dest.case = "chain"
        self.dest.next_location = self.reg.origin + fixture.ROOT + "/blobs/" + DIGEST
        self.assertEqual(self.pull(), "TCLLLAMA PULL REDIRECT")
        self.assertEqual(self.dest.hits, 1)

    def test_cycle(self):
        self.dest.case = "cycle"
        self.assertEqual(self.pull(), "TCLLLAMA PULL REDIRECT")
        self.assertEqual(self.dest.hits, 1)

    def test_tls(self):
        for leaf in ("wrong", "expired"):
            with listener(self.root, Storage, leaf) as server:
                self.reg.location = server.origin + TARGET
                self.assertEqual(self.pull(server.origin + " 127.0.0.1"), "TCLLLAMA REGISTRY TLS")
                self.assertEqual(server.hits, 0)

    def test_reject_and_recover(self):
        for case, code in (("short", "TRANSPORT"), ("bad-size", "LENGTH"), ("bad-digest", "INTEGRITY")):
            self.dest.case = case
            self.assertEqual(self.pull(), "TCLLLAMA PULL " + code)
            self.assertFalse(self.manifest.exists())
        self.dest.case = "ok"
        self.assertEqual(self.pull(cancel=True), "TCLLLAMA PULL CANCELLED")
        self.assertFalse(self.manifest.exists())
        self.assertEqual(self.pull(), "published")

    def test_retry(self):
        self.dest.case = "retry"
        self.assertEqual(self.pull(), "published")
        self.assertEqual(self.dest.hits, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
