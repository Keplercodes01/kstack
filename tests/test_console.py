import http.client
import queue
import socket
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import tomllib
from pathlib import Path

from console.__main__ import MODELS, PAGE, Feed, from_our_page, handler, version
from kbench.agents import ClaudeCode, Report, agent_for


def translate(event: dict) -> list[dict]:
    return ClaudeCode("claude-opus-5-5").read(event, Report())


class TranslateTest(unittest.TestCase):
    def test_assistant_blocks(self):
        event = {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "x"},  # hidden thinking shows nothing
                    {"type": "thinking", "thinking": "bend the knees"},
                    {"type": "text", "text": "Squatting."},
                    {"type": "tool_use", "id": "t1", "name": "mcp__robot__look", "input": {"since": 2.0}},
                ]
            },
        }
        self.assertEqual(
            translate(event),
            [
                {"type": "thinking", "text": "bend the knees"},
                {"type": "text", "text": "Squatting."},
                {"type": "tool", "id": "t1", "name": "look", "input": {"since": 2.0}},
            ],
        )

    def test_tool_result_with_pictures(self):
        picture = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "abc"}}
        event = {
            "type": "user",
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "now 3.0 s."}, picture]},
                    {"type": "tool_result", "tool_use_id": "t2", "content": "refused", "is_error": True},
                ]
            },
        }
        self.assertEqual(
            translate(event),
            [
                {"type": "result", "id": "t1", "text": "now 3.0 s.", "images": ["abc"], "error": False},
                {"type": "result", "id": "t2", "text": "refused", "images": [], "error": True},
            ],
        )

    def test_other_events_show_nothing(self):
        self.assertEqual(translate({"type": "system", "subtype": "init"}), [])
        self.assertEqual(translate({"type": "user", "message": {"content": "hello"}}), [])
        self.assertEqual(translate({"type": "system", "subtype": "permission_denied", "message": "not granted"}), [])


class FeedTest(unittest.TestCase):
    def test_a_new_world_starts_over_and_stamps_sim_time(self):
        feed = Feed()
        feed.start(lambda: 1.5)
        feed.add({"type": "prompt", "text": "Wave."})
        feed.set(agent="working", queued=1)
        feed.start(lambda: 0.0)
        feed.add({"type": "prompt", "text": "Squat."})
        self.assertEqual(feed.world, 2)
        self.assertEqual(feed.events, [{"type": "prompt", "text": "Squat.", "t": 0.0}])
        self.assertEqual(feed.status, {"agent": "idle", "queued": 0})


class OtherWebsitesTest(unittest.TestCase):
    def test_only_the_page_itself_may_ask(self):
        mine = socket.gethostname()
        for host in ("127.0.0.1:8700", "localhost:8700", "192.168.1.20:8700", "[::1]:8700", f"{mine}:8700"):
            self.assertTrue(from_our_page(host, None), host)
            self.assertTrue(from_our_page(host, f"http://{host}"), host)
            for origin in ("https://evil.example", "null", "http://127.0.0.1:3000"):
                self.assertFalse(from_our_page(host, origin), (host, origin))
        for host in ("evil.example:8700", "127.0.0.1.evil.example", "", "["):  # a website's own name, pointed here
            self.assertFalse(from_our_page(host, None), host)

    def test_a_refused_request_does_nothing(self):
        console = SimpleNamespace(commands=queue.Queue())
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(console, {}))
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        here = f"127.0.0.1:{server.server_address[1]}"

        def ask(method: str, path: str, **headers) -> int:
            connection = http.client.HTTPConnection(here, timeout=5)
            self.addCleanup(connection.close)
            connection.request(method, path, headers=headers)
            return connection.getresponse().status

        for path in ("/prompt", "/stop", "/zoom", "/voice", "/new", "/update", "/later"):
            self.assertEqual(ask("POST", path, Origin="https://evil.example"), 403)
            self.assertEqual(ask("POST", path, Host="evil.example"), 403)
        self.assertEqual(ask("GET", "/events", Host="evil.example"), 403)
        self.assertTrue(console.commands.empty())
        self.assertEqual(ask("POST", "/stop", Origin=f"http://{here}"), 202)
        self.assertEqual(console.commands.get_nowait(), ("stop",))


    def test_the_voice_is_one_on_this_computer_or_none(self):
        console = SimpleNamespace(commands=queue.Queue())
        about = {"voices": ["Daniel", "Moira"], "voice": "Daniel"}
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(console, about))
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        here = f"127.0.0.1:{server.server_address[1]}"

        def choose(body: str) -> int:
            connection = http.client.HTTPConnection(here, timeout=5)
            self.addCleanup(connection.close)
            connection.request("POST", "/voice", body=body, headers={"Origin": f"http://{here}"})
            return connection.getresponse().status

        self.assertEqual(choose('{"voice": "Nobody"}'), 400)
        self.assertEqual(about["voice"], "Daniel")
        self.assertEqual(choose('{"voice": "Moira"}'), 202)
        self.assertEqual((about["voice"], console.commands.get_nowait()), ("Moira", ("voice", "Moira")))
        self.assertEqual(choose('{"voice": null}'), 202)
        self.assertEqual((about["voice"], console.commands.get_nowait()), (None, ("voice", None)))


class VersionTest(unittest.TestCase):
    def test_the_page_shows_the_version_running(self):
        project = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())["project"]
        self.assertEqual(version(), project["version"])
        self.assertIn('id="version"', PAGE.read_text())


class ModelsTest(unittest.TestCase):
    def test_each_model_on_the_page_runs_in_the_agent_it_is_listed_under(self):
        names = {"claude": "claude-code", "codex": "codex", "agy": "antigravity"}
        for cli, family in MODELS.items():
            for model in family:
                self.assertEqual(agent_for(model).name, names[cli])


if __name__ == "__main__":
    unittest.main()
