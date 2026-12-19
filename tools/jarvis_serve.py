"""Serve a directory read-only over HTTP, only under /<token>/.

    python3 jarvis_serve.py <dir> <token> <port> [api port]

Runs on the Jarvis Labs instance (see jarvis-agent.sh) so the logs, metrics,
samples and checkpoints of a run can be fetched over the instance's HTTPS
endpoint by a machine that cannot SSH in. Directories are listed; nothing can
be written.

/<token>/api/... is passed on to Genera's server (`meadow run . -- serve`,
docs/app.md) on 127.0.0.1:<api port> (8770 unless given), so that the app
reaches it through the one port Jarvis Labs gives the instance, behind the
same token: the app's server address is then https://<endpoint>/<token>/api.
"""

import functools
import http.server
import sys
import urllib.error
import urllib.request


def main():
    root, token, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
    api = int(sys.argv[4]) if len(sys.argv) > 4 else 8770
    prefix = f"/{token}"

    class Handler(http.server.SimpleHTTPRequestHandler):
        def _strip(self):
            if self.path != prefix and not self.path.startswith(prefix + "/"):
                self.send_error(404)
                return False
            self.path = self.path[len(prefix):] or "/"
            return True

        def _api(self):
            """Passes a request under /api/ on to Genera's server; says whether it was one."""
            if not (self.path == "/api" or self.path.startswith("/api/")):
                return False
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else None
            request = urllib.request.Request(
                f"http://127.0.0.1:{api}{self.path[4:] or '/'}", data=body, method=self.command)
            if self.headers.get("Content-Type"):
                request.add_header("Content-Type", self.headers["Content-Type"])
            try:
                with urllib.request.urlopen(request, timeout=60) as r:
                    status, kind, data = r.status, r.headers.get("Content-Type"), r.read()
            except urllib.error.HTTPError as e:
                status, kind, data = e.code, e.headers.get("Content-Type"), e.read()
            except OSError as e:
                status, kind, data = 502, "application/json", (
                    '{"error": "Genera\'s server is not running on the instance: %s"}' % e).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return True

        def do_GET(self):
            if self._strip() and not self._api():
                super().do_GET()

        def do_POST(self):
            if self._strip() and not self._api():
                self.send_error(405)

        def do_DELETE(self):
            if self._strip() and not self._api():
                self.send_error(405)

        def do_HEAD(self):
            if self._strip():
                super().do_HEAD()

        def log_message(self, *args):
            pass

    handler = functools.partial(Handler, directory=root)
    http.server.ThreadingHTTPServer(("0.0.0.0", port), handler).serve_forever()


if __name__ == "__main__":
    main()
