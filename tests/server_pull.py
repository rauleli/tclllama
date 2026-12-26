"""Test the installed administrative pull route with synthetic loopback TLS peers.

Set TCLLLAMA_TEST_SERVER to the relocated launcher and TCLLIBPATH to its
package and dependencies. Run python3 -B tests/server_pull.py.
"""
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile
import time
import unittest

import registry_fixture as fixture
from storage_redirect import DATA, MANIFEST, Origin, Storage, TARGET, listener


MAX = 2**63 - 1
BOUNDARIES = (2**26, 10**8, 2**31, 2**32, 12 * 2**30)


class Registry(Origin):
    def do_GET(self):
        if self.headers.get("Cookie") or self.headers.get("Authorization") == "Bearer unused":
            self.server.leak = True
            return self.send(403)
        if self.path.startswith("/v2/team/plain/"):
            if self.headers.get("Authorization"):
                self.server.leak = True
                return self.send(403)
            if "/manifests/" in self.path:
                return self.send(200, MANIFEST)
            return self.send(307, Location=self.server.location)
        if self.path.startswith("/v2/team/quota/"):
            if "/manifests/" in self.path:
                return self.send(200, self.server.plan)
            self.server.hits += 1
            return self.send(404)
        return super().do_GET()


class Destination(Storage):
    def do_GET(self):
        if self.server.case == "headers":
            self.server.hits += 1
            time.sleep(1.5)
            return
        if self.server.case == "pause":
            self.server.hits += 1
            self.send_response(200)
            self.send_header("Content-Length", str(len(DATA)))
            self.end_headers()
            self.wfile.write(DATA[:100])
            time.sleep(1.5)
            return
        return super().do_GET()


def manifest(*sizes):
    layer = json.loads(MANIFEST)["layers"][0]
    layers = [dict(layer, size=n, digest=f"sha256:{i:064x}") for i, n in enumerate(sizes, 1)]
    return json.dumps(dict(schemaVersion=2, layers=layers + layers[:1])).encode()


class Pull(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        fixture.certificates(cls.root)
        cred = cls.root / "pair"
        cred.touch(mode=0o600)
        cred.write_text(f"{fixture.USERNAME} {fixture.PASSWORD}")
        cls.reg = cls.enterClassContext(listener(cls.root, Registry))
        cls.dest = cls.enterClassContext(listener(cls.root, Destination))
        cls.reg.location = cls.dest.origin + TARGET
        cls.trust = f"cafile {{{cls.root / 'ca.crt'}}}"
        cls.auth = (f"{cls.trust} realm {cls.reg.origin}/token service catalog-fixture "
                    f"credentials {{{cred}}}")
        cls.peers = f"storagePeers {{{cls.dest.origin} 127.0.0.1}}"

    def setUp(self):
        self.dest.case = "ok"
        self.reg.hits = self.dest.hits = 0
        store = tempfile.TemporaryDirectory()
        self.addCleanup(store.cleanup)
        self.store = Path(store.name)

    @contextmanager
    def service(self, policy="", **settings):
        base = self.reg.authority + "/team/"
        sources = (f"{base}model {{{self.auth} {policy}}} "
                   f"{base}plain {{{self.trust}}} {base}quota {{{self.trust}}}")
        config = self.store / "server.conf"
        config.write_text(f"port 0 writeRoot {{{self.store / 'models'}}} pullSources {{{sources}}} "
                          + " ".join(f"{k} {v}" for k, v in settings.items()))
        cmd = [os.environ["TCLLLAMA_TEST_SERVER"], "--config", str(config)]
        with subprocess.Popen(cmd, cwd=self.store, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as process:
            try:
                self.assertTrue(select.select([process.stdout], [], [], 10)[0])
                line = process.stdout.readline()
                self.assertTrue(line.startswith("tclllama-server ready 127.0.0.1:"))
                self.port = int(line.rsplit(":", 1)[1])
                yield
            finally:
                if process.poll() is None:
                    process.terminate()
                _, diagnostics = process.communicate(timeout=10)
                self.assertNotIn(fixture.MARKER, diagnostics)
                self.assertNotIn(TARGET, diagnostics)
            self.assertEqual(process.returncode, 0)

    def idle(self):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
            try:
                conn.request("GET", "/api/status")
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                state = json.loads(response.read())
                if state["jobs"] == state["correlations"] == state["streams"] == 0:
                    return
            finally:
                conn.close()
            time.sleep(.01)
        self.fail("worker or response still active")

    def pull(self, name, status, stream=False, **fields):
        body = dict(model=f"{self.reg.authority}/team/{name}:latest", stream=stream, **fields)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", "/api/pull", json.dumps(body),
                         {"Content-Type": "application/json", "Connection": "close",
                          "Authorization": "Bearer unused", "Cookie": "unused=1"})
            reply = conn.getresponse()
            data = reply.read()
            self.assertEqual(reply.status, status)
            self.idle()
            self.assertNotIn(fixture.MARKER.encode(), data)
            self.assertNotIn(TARGET.encode(), data)
            if stream:
                self.assertTrue(data.endswith(b"\n"))
                return [json.loads(row) for row in data.splitlines()]
            return json.loads(data)
        finally:
            conn.close()

    def test_quotas(self):
        for budget in (*BOUNDARIES, MAX):
            with self.subTest(budget=budget), self.service(
                    pullBytes=budget, pullMs=86400000, pullRequestMs=3600000, pullIdleMs=300000):
                self.reg.hits = 0
                self.reg.plan = manifest(budget, 1)
                self.assertEqual(self.pull("quota", 413)["error"], "quotaExceeded")
                self.assertEqual(self.reg.hits, 0)
                self.reg.plan = manifest(budget - 1, 1)
                events = self.pull("quota", 200, stream=True)
                self.assertEqual(events[-1]["error"], "notFound")
                self.assertTrue(any(e.get("declaredBytes") == budget for e in events))
                self.assertTrue(any(e.get("total") == budget - 1 for e in events))
                self.assertEqual(self.reg.hits, 1)
                self.assertFalse((self.store / "models/blobs/.tclllama-pull.part").exists())

    def test_unlisted_storage(self):
        with listener(self.root, Storage) as unrelated:
            other = f"storagePeers {{{unrelated.origin} 127.0.0.1}}"
            with self.service("redirects 1 " + other):
                self.assertEqual(self.pull("model", 502)["error"], "pullFailed")
                self.assertEqual((self.dest.hits, unrelated.hits), (0, 0))

    def test_redirects(self):
        with self.service(f"redirects 1 {self.peers}", pullBytes=2**33,
                          pullMs=7200000, pullRequestMs=900000, pullIdleMs=90000):
            for field in ("redirects", "storagePeers", "cafile", "auth", "credentials", "realm",
                          "scheme", "pullBytes", "maxBytes", "pullMs", "pullRequestMs", "pullIdleMs"):
                self.pull("model", 400, **{field: "override"})
            self.assertEqual(self.dest.hits, 0)
            self.assertEqual(self.pull("plain", 502)["error"], "pullFailed")
            self.assertEqual(self.dest.hits, 0)
            events = self.pull("model", 200, stream=True)
            self.assertTrue(any(e.get("completed") == len(DATA) for e in events))
            self.assertEqual(events[-1]["outcome"], "published")
            self.assertEqual(self.pull("model", 200)["reusedBytes"], len(DATA))
            self.assertEqual(self.dest.hits, 1)
            self.assertFalse(self.dest.leak or self.reg.leak)

    def test_idle_and_recovery(self):
        with self.service(f"redirects 1 {self.peers}", pullRequestMs=5000,
                          pullIdleMs=400, pullRetries=0):
            for hits, case in enumerate(("pause", "headers"), 1):
                self.dest.case = case
                start = time.monotonic()
                self.assertEqual(self.pull("model", 502)["error"], "pullFailed")
                self.assertLess(time.monotonic() - start, 1.5)
                self.assertEqual(self.dest.hits, hits)
                self.assertFalse((self.store / "models/blobs/.tclllama-pull.part").exists())
            self.dest.case = "ok"
            self.assertEqual(self.pull("model", 200)["downloadedBytes"], len(DATA))


if __name__ == "__main__":
    unittest.main(verbosity=2)
