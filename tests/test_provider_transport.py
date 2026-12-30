"""The shared provider opener stays strict and is built once."""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kognita.gateway import _provider_opener, _urllib_transport


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_every_call_refuses_redirects_without_forwarding_the_key(status):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            seen.append((self.path, self.headers.get("Authorization")))
            self.send_response(status if self.path == "/first" else 200)
            self.send_header("Location", "/second")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            opener = _provider_opener()
            for _ in range(2):
                assert _urllib_transport("POST", url + "/first", {"Authorization": "Bearer k"}, b"{}")[0] == 502
                assert _urllib_transport("POST", url + "/ok", {}, b"{}")[0] == 200
            assert _provider_opener() is opener
        finally:
            server.shutdown()
            thread.join(5)
    assert seen == [("/first", "Bearer k"), ("/ok", None)] * 2
