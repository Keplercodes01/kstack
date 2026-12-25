import http.client
import queue
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import tomllib
from pathlib import Path

from console.__main__ import MODELS, PAGE, Agent, AntigravityAgent, CodexAgent, Feed, from_our_page, handler, version
from console.video import AZIMUTH, Video
from console.agents import Antigravity, ClaudeCode, Codex, Report, agent_for
from kstack.tools import Jpeg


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
                    {"type": "tool_use", "id": "t1", "name": "mcp__robot__watch", "input": {"since": 2.0}},
                ]
            },
        }
        self.assertEqual(
            translate(event),
            [
                {"type": "thinking", "text": "bend the knees"},
                {"type": "text", "text": "Squatting."},
                {"type": "tool", "id": "t1", "name": "watch", "input": {"since": 2.0}},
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


class DoingTest(unittest.TestCase):
    def test_the_page_is_told_what_the_agent_is_busy_with_and_since_when(self):
        now, feed = [1.0], Feed()
        feed.start(lambda: now[0])
        start = {"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "tool_use", "name": "Edit"}}}
        for t, event, what, since, tokens in (
            (2.0, {"type": "system", "subtype": "status", "status": "requesting"}, "waiting for the model", 2.0, 0),
            (3.0, {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 50}, "thinking", 3.0, 50),
            (5.0, {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 200}, "thinking", 3.0, 200),
            (6.0, start, "writing", 6.0, 0),
        ):
            now[0] = t
            feed.do(*ClaudeCode("claude-opus-5-6").doing(event))
            self.assertEqual(feed.doing, {"what": what, "since": since, "tokens": tokens})
        self.assertIsNone(ClaudeCode("claude-opus-5-6").doing({"type": "result"}))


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

        for path in ("/prompt", "/stop", "/zoom", "/view", "/voice", "/new", "/update", "/later"):
            self.assertEqual(ask("POST", path, Origin="https://evil.example"), 403)
            self.assertEqual(ask("POST", path, Host="evil.example"), 403)
        self.assertEqual(ask("GET", "/events", Host="evil.example"), 403)
        self.assertTrue(console.commands.empty())
        self.assertEqual(ask("POST", "/stop", Origin=f"http://{here}"), 202)
        self.assertEqual(console.commands.get_nowait(), ("stop",))


    def test_the_camera_looks_from_any_of_eight_sides_and_turns_the_shorter_way(self):
        video = Video()
        video._renderer = SimpleNamespace(update_scene=lambda *_: None, render=lambda: np.zeros((2, 2, 3), np.uint8))
        video._camera = SimpleNamespace(azimuth=AZIMUTH)
        video.watch(1)
        for view, end in ((1, -105), (7, -195), (0, -150)):
            video.look_from(view)
            passed = []
            for _ in range(60):
                video._next = 0.0
                video.keep_up(SimpleNamespace(data=None))
                passed.append(video._camera.azimuth)
            self.assertAlmostEqual((passed[-1] - end + 180) % 360, 180, places=2)
            self.assertLessEqual(max(passed) - min(passed), 90)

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


# Stands in for Claude Code: reads a message, says so, and ends its turn.
ECHO = """
import json, sys
for line in sys.stdin:
    message = json.loads(line)
    if message["type"] == "user":
        print(json.dumps({**message, "isReplay": True}), flush=True)
        print(json.dumps({"type": "result"}), flush=True)
    else:
        print(json.dumps({"type": "control_response"}), flush=True)
"""


# Stands in for `codex exec`: says what it was given, and ends. "fail" fails, "wait" waits for Stop.
CODEX = """
import json, sys, time
text = sys.stdin.read()
print(json.dumps({"type": "thread.started", "thread_id": "s1"}), flush=True)
if text == "wait":
    time.sleep(20)
if text == "fail":
    print(json.dumps({"type": "turn.failed", "error": {"message": "out of credit"}}), flush=True)
    sys.exit(1)
seen = open(sys.argv[2]).read() if sys.argv[2] else "no picture"
said = "|".join([text, seen, "resumed " + sys.argv[1]])
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "id": "1", "text": said}}), flush=True)
print(json.dumps({"type": "turn.completed"}), flush=True)
"""

# Stands in for `agy acp`, in the same way; "tool" asks to use one of the robot's tools and then a shell.
ACP = """
import base64, json, sys
def send(**message): print(json.dumps(message), flush=True)
def say(kind, **more): send(method="session/update", params={"update": {"sessionUpdate": kind, **more}})
def ask(name, given):
    options = [{"optionId": "y", "kind": "allow_once"}, {"optionId": "n", "kind": "reject_once"}]
    send(id="q", method="session/request_permission", params={"toolCall": {"name": name, "rawInput": given}, "options": options})
    return json.loads(sys.stdin.readline())["result"]["outcome"]["optionId"]
offered = [{"id": "model", "options": [{"value": "gemini-4-hydrogen"}]}, {"id": "thought_level", "options": [{"value": "low"}, {"value": "high"}]}]
set_to, how = {}, ""
for line in sys.stdin:
    m = json.loads(line); method, p = m["method"], m["params"]
    reply = {}
    if method in ("session/new", "session/resume"):
        how, reply = method[8:], {"sessionId": "s1", "configOptions": offered}
    elif method == "session/set_config_option":
        set_to[p["configId"]] = p["value"]
    elif method == "session/prompt":
        text = p["prompt"][0]["text"]
        seen = [base64.b64decode(part["data"]).decode() for part in p["prompt"] if part["type"] == "image"]
        if text == "fail":
            send(id=m["id"], error={"code": 1, "message": "out of credit"}); continue
        if text == "wait":
            assert json.loads(sys.stdin.readline())["method"] == "session/cancel"
        elif text == "tool":
            text = ask("call_mcp_tool", {"ServerName": "robot_1", "ToolName": "watch"}) + ask("run_command", {"Command": "ls"})
            say("tool_call_update", toolCallId="t", name="call_mcp_tool", status="completed",
                rawInput={"ServerName": "robot_1", "ToolName": "watch", "Arguments": {"camera": "head"}},
                content=[{"content": {"type": "text", "text": "now 1.0 s."}}])
        said = "|".join([text, *(seen or ["no picture"]), how, set_to["thought_level"]])
        for part in (said[:3], said[3:]): say("agent_message_chunk", content={"type": "text", "text": part})
    if "id" in m: send(id=m["id"], result=reply)
"""


class CodexStandIn(Codex):
    def command(self, prompt, url, resume=None, keep=False, picture=None):
        return [sys.executable, "-c", CODEX, str(resume), str(picture or "")]


class AntigravityStandIn(Antigravity):
    def session_command(self):
        return [sys.executable, "-c", ACP]


class TurnAgentTest(unittest.TestCase):
    def start(self, agent, kind, resume=None):
        """The agent, with a watch it can be given: two glimpses, then the file is saved."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        glimpses = [["now 1.0 s.", Jpeg(b"one")], ["now 2.0 s.", Jpeg(b"two")]]
        self.tools = SimpleNamespace(watching=None)

        def glimpse():
            if not glimpses:
                self.tools.watching = None
                return None
            return glimpses.pop(0)

        self.tools.glimpse, self.feed = glimpse, Feed()
        started = agent(kind, "", Path(folder.name), self.feed, self.tools, resume)
        self.addCleanup(started.close)
        return started

    def ask(self, agent, prompt, watch=False, stop=False):
        """What the page shows of it, until the agent is idle again."""
        before = len(self.feed.events)
        with agent.lock:  # it takes the request first, and calls watch() in that turn
            agent.waiting.append(prompt)
            self.tools.watching = object() if watch else None
        if stop:
            self.until(lambda: agent.session)
            time.sleep(0.2)
            agent.interrupt()
        self.until(lambda: any(event["type"] in ("done", "stopped") for event in self.feed.events[before:]))
        self.until(lambda: self.feed.status["agent"] == "idle")
        return [(event["type"], event.get("text", event.get("input"))) for event in self.feed.events[before:]]

    def until(self, true):
        deadline = time.monotonic() + 10
        while not true():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.005)

    def test_codex_watches(self):
        agent = self.start(CodexAgent, CodexStandIn("gpt-6.3-astra", "low"))
        self.assertEqual(self.ask(agent, "Wave.", watch=True), [
            ("text", "Wave.|no picture|resumed None"), ("text", "now 1.0 s.|one|resumed s1"),
            ("text", "now 2.0 s.|two|resumed s1"), ("done", None),
        ])  # fmt: skip

    def test_antigravity_watches_in_one_session(self):
        agent = self.start(AntigravityAgent, AntigravityStandIn("gemini-4-hydrogen", "max"))  # it offers no "max"
        self.assertEqual(self.ask(agent, "Wave.", watch=True), [
            ("text", "Wave.|no picture|new|high"), ("text", "now 1.0 s.|one|new|high"),
            ("text", "now 2.0 s.|two|new|high"), ("done", None),
        ])  # fmt: skip
        agent = self.start(AntigravityAgent, AntigravityStandIn("gemini-4-hydrogen", "low"), resume="s1")
        self.assertEqual(self.ask(agent, "Squat.")[0], ("text", "Squat.|no picture|resume|low"))

    def test_a_problem_ends_the_watch(self):
        for agent, kind in ((CodexAgent, CodexStandIn("gpt-6.3-astra")), (AntigravityAgent, AntigravityStandIn("gemini-4-hydrogen"))):
            shown = self.ask(self.start(agent, kind), "fail", watch=True)
            self.assertEqual([each[0] for each in shown], ["problem", "done"])
            self.assertIn("out of credit", shown[0][1])
            self.assertIsNone(self.tools.watching)

    def test_stop_ends_the_turn_and_the_watch(self):
        for agent, kind in ((CodexAgent, CodexStandIn("gpt-6.3-astra", "low")), (AntigravityAgent, AntigravityStandIn("gemini-4-hydrogen", "low"))):
            started = self.start(agent, kind)
            self.assertIn(("stopped", None), self.ask(started, "wait", watch=True, stop=True))
            self.assertIsNone(self.tools.watching)
            self.assertIn("Go on.", self.ask(started, "Go on.")[0][1])  # and the next request is answered

    def test_a_new_request_ends_the_turn_and_is_taken_up_at_once(self):
        for agent, kind in ((CodexAgent, CodexStandIn("gpt-6.3-astra", "low")), (AntigravityAgent, AntigravityStandIn("gemini-4-hydrogen", "low"))):
            started = self.start(agent, kind)
            started.ask("wait")
            self.until(lambda: started.session)
            time.sleep(0.2)
            asked = time.monotonic()
            started.ask("Go on.")
            self.until(lambda: any("Go on." in event.get("text", "") for event in self.feed.events))
            self.assertLess(time.monotonic() - asked, 5)  # "wait" takes Codex 20 s
            self.until(lambda: self.feed.status["agent"] == "idle")
            kinds = [event["type"] for event in self.feed.events]
            self.assertEqual((kinds.count("done"), kinds.count("stopped"), kinds.count("problem")), (1, 0, 0))

    def test_antigravity_may_use_the_robot_and_its_folder_only(self):
        agent = self.start(AntigravityAgent, AntigravityStandIn("gemini-4-hydrogen", "low"))
        shown = self.ask(agent, "tool")
        self.assertEqual(shown[0], ("tool", {"camera": "head"}))
        self.assertTrue(shown[2][1].startswith("yn|"))  # the robot's tool: yes; a shell: no
        kind, here = Antigravity("gemini-4-hydrogen"), Path("/tmp/agent")
        kept = Path.home() / ".gemini" / "antigravity-cli"
        for name, path, allowed in (
            ("write_file", here / "motion.traj", True), ("write_file", here / ".." / "other", False),
            ("read_file", kept / "brain" / "s1" / "x", True), ("read_file", kept / "brain" / "s2" / "x", False),
            ("write_file", kept / "mcp" / "x", False), ("read_file", Path.home() / ".ssh" / "id", False),
        ):  # fmt: skip
            self.assertEqual(kind.allows({"name": name, "rawInput": {"Path": str(path)}}, "s1", here), allowed, path)


# Stands in for Claude Code in a long thought, which only an urgent message ends.
THINKER = """
import json, sys
def send(**event): print(json.dumps(event), flush=True)
for line in sys.stdin:
    message = json.loads(line)
    if message["message"]["content"] == "think":
        send(**message, isReplay=True)
        message = json.loads(sys.stdin.readline())
        assert message["priority"] == "now"
        send(type="result", subtype="error_during_execution", is_error=True, terminal_reason="aborted_streaming")
    send(**message, isReplay=True)
    send(type="result", terminal_reason="completed")
"""


class WatchTest(unittest.TestCase):
    def test_a_new_request_cuts_the_thought_and_is_no_failure(self):
        class Kind(ClaudeCode):
            def command(self, prompt, url, resume=None):
                return [sys.executable, "-c", THINKER]

        tools, feed = SimpleNamespace(watching=None, glimpse=lambda: None), Feed()
        with tempfile.TemporaryDirectory() as folder:
            agent = Agent(Kind("claude-opus-5-6"), "", Path(folder), feed, tools)
            self.addCleanup(agent.close)
            agent.ask("think")
            deadline = time.monotonic() + 10
            while not agent.busy and time.monotonic() < deadline:
                time.sleep(0.01)
            agent.ask("Wave.")
            while feed.status["agent"] == "working" and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(feed.status, {"agent": "idle", "queued": 0})
            self.assertEqual([event["type"] for event in feed.events], ["done"])  # once, for the request that was finished

    def test_a_turn_that_fails_ends_the_watch(self):
        class Kind(ClaudeCode):
            def command(self, prompt, url, resume=None):
                return [sys.executable, "-c", ECHO.replace('"type": "result"', '"type": "result", "is_error": True')]

        tools, feed = SimpleNamespace(watching=object(), glimpse=lambda: ["now 1.0 s."]), Feed()
        with tempfile.TemporaryDirectory() as folder:
            agent = Agent(Kind("claude-opus-5-6"), "", Path(folder), feed, tools)
            self.addCleanup(agent.close)
            deadline = time.monotonic() + 10
            while tools.watching and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIsNone(tools.watching)

    def test_each_turn_that_ends_is_answered_with_a_glimpse_until_the_watch_ends(self):
        class Kind(ClaudeCode):
            def command(self, prompt, url, resume=None):
                return [sys.executable, "-c", ECHO]

        given = []

        def glimpse():
            given.append(1)
            if len(given) == 3:
                tools.watching = None  # as when the file is saved
                return None
            return ["now 1.0 s.", Jpeg(b"picture")]

        tools = SimpleNamespace(watching=None, glimpse=glimpse)
        feed = Feed()
        with tempfile.TemporaryDirectory() as folder:
            agent = Agent(Kind("claude-opus-5-6"), "", Path(folder), feed, tools)
            self.addCleanup(agent.close)
            tools.watching = object()
            agent.ask("Wave.")
            deadline = time.monotonic() + 10
            while feed.status["agent"] == "working" and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(feed.status, {"agent": "idle", "queued": 0})
            self.assertEqual(len(given), 3)
            self.assertEqual([event["type"] for event in feed.events], ["done"])  # one request, however many glimpses
            tools.watching = object()
            tools.glimpse = lambda: None
            agent.interrupt()
            self.assertIsNone(tools.watching)  # Stop ends a watch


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
