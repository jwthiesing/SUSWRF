"""What other computers on the network get with --lan: the polling feed, and nothing else (server.Handler)."""
import types
import unittest

from arhtmodelviewer.server import Handler

HERE = "192.168.1.66"


def ask(path, host=f"{HERE}:8830", client="192.168.1.20", command="GET", **headers):
    """The answer's status: None where the request goes on to the page or the feed."""
    h = Handler.__new__(Handler)
    said = []
    h.headers = {"Host": host, **{k.replace("_", "-"): v for k, v in headers.items()}}
    h.client_address, h.command = (client, 50000), command
    h.connection = types.SimpleNamespace(getsockname=lambda: (HERE if not client.startswith("127.") else "127.0.0.1", 8830))
    h._send = lambda code, *a, **k: said.append(code)
    h.send_response = lambda code, *a: said.append(code)
    h.send_header = lambda *a: None
    h.end_headers = lambda: None
    return said[0] if h._remote_refused(path) else None


class Lan(unittest.TestCase):
    def test_the_feed_is_shared(self):
        for path in ("/poll/", "/poll/grlevel2.cfg", "/poll/warnings.txt", "/remote"):
            self.assertIsNone(ask(path), path)

    def test_nothing_else_is(self):
        for path in ("/api/state", "/api/run/stop", "/api/library", "/index.html"):
            self.assertEqual(ask(path), 403, path)

    def test_a_tunnel_does_not_get_the_feed(self):
        self.assertEqual(ask("/poll/", host="some-words.trycloudflare.com", client="127.0.0.1"), 403)
        self.assertEqual(ask("/poll/", host=HERE, client="127.0.0.1"), 403)
        self.assertEqual(ask("/poll/", X_Forwarded_For="203.0.113.9"), 403)

    def test_a_website_whose_name_points_here_does_not(self):
        self.assertEqual(ask("/poll/", host="evil.example:8830"), 403)

    def test_this_computer_gets_everything(self):
        self.assertIsNone(ask("/api/state", host="127.0.0.1:8830", client="127.0.0.1"))


if __name__ == "__main__":
    unittest.main()
