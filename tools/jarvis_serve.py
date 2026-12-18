"""Serve a directory read-only over HTTP, only under /<token>/.

    python3 jarvis_serve.py <dir> <token> <port>

Runs on the Jarvis Labs instance (see jarvis-agent.sh) so the logs, metrics,
samples and checkpoints of a run can be fetched over the instance's HTTPS
endpoint by a machine that cannot SSH in. Directories are listed; nothing can
be written.
"""

import functools
import http.server
import sys


def main():
    root, token, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
    prefix = f"/{token}"

    class Handler(http.server.SimpleHTTPRequestHandler):
        def _strip(self):
            if self.path != prefix and not self.path.startswith(prefix + "/"):
                self.send_error(404)
                return False
            self.path = self.path[len(prefix):] or "/"
            return True

        def do_GET(self):
            if self._strip():
                super().do_GET()

        def do_HEAD(self):
            if self._strip():
                super().do_HEAD()

        def log_message(self, *args):
            pass

    handler = functools.partial(Handler, directory=root)
    http.server.ThreadingHTTPServer(("0.0.0.0", port), handler).serve_forever()


if __name__ == "__main__":
    main()
