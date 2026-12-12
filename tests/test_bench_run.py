"""Trials run end to end with stand-in agents: short scripts that print Claude
Code's output format, so no model is needed. Each runs in real time."""

import json
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from kbench.agents import ClaudeCode
from kbench.run import SETTLE, _without_pictures, run_trial
from kbench.tasks import TASKS

CONNECTED = {"type": "system", "subtype": "init", "mcp_servers": [{"name": "robot", "status": "connected"}]}
DONE = {"type": "result", "is_error": False, "result": "Done.", "num_turns": 1, "total_cost_usd": 0.0,
        "usage": {"input_tokens": 3, "output_tokens": 2}}  # fmt: skip


def script(*lines: str) -> str:
    return "\n".join(["import json, sys, time", *lines])


def say(event: dict) -> str:
    return f"print(json.dumps({event!r}), flush=True)"


@dataclass(frozen=True)
class StandIn(ClaudeCode):
    code: str = ""

    name = "stand-in"

    def command(self, prompt: str, url: str) -> list[str]:
        return [sys.executable, "-c", self.code, prompt]

    def env(self) -> dict[str, str]:
        return dict(os.environ)


class Trials(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "agent"

    def tearDown(self):
        self.tmp.cleanup()

    def run_with(self, code: str, limit: float | None = None) -> dict:
        return run_trial(TASKS["push_cube"], StandIn("stand-in", code=code), self.folder, limit=limit)

    def test_an_agent_that_does_nothing_fails(self):
        record = self.run_with(script(say(CONNECTED), say(DONE)))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["ended"], "agent finished")
        self.assertIsNone(record["passed_at"])
        self.assertIsNone(record["fell_at"])
        self.assertEqual(record["said"], "Done.")
        self.assertEqual(record["tokens"], {"input_tokens": 3, "output_tokens": 2})

    def test_the_agent_is_told_the_task_and_when_its_time_runs_out(self):
        echo = "print(json.dumps({'type': 'result', 'is_error': False, 'result': sys.argv[1]}), flush=True)"
        record = self.run_with(script(say(CONNECTED), echo), limit=40.0)
        self.assertEqual(
            record["said"],
            "Push the red cube onto the green square. You have until 40 s. Do not stop before the time limit.",
        )
        self.assertEqual(record["prompt"], record["said"])

    def test_the_world_runs_on_until_the_agents_plan_has_played_out(self):
        record = self.run_with(script(
            say(CONNECTED),
            "open('motion.traj', 'w').write('@ 2.0 head_yaw 10\\n')",
            "time.sleep(0.5)",
            say(DONE),
        ))  # fmt: skip
        self.assertEqual(record["saves"], 1)
        self.assertGreaterEqual(record["sim_s"], 2.0 + SETTLE - 0.15)

    def test_the_time_limit_stops_the_agent(self):
        record = self.run_with(script(say(CONNECTED), "time.sleep(60)"), limit=1.0)
        self.assertEqual(record["ended"], "time limit")
        self.assertEqual(record["status"], "failed")
        self.assertAlmostEqual(record["sim_s"], 1.0, delta=0.15)

    def test_an_agent_stopped_at_the_time_limit_still_reports_its_cost(self):
        stopped = {"type": "result", "subtype": "error_during_execution", "is_error": True, "total_cost_usd": 0.5,
                   "usage": {"input_tokens": 7, "output_tokens": 4}}  # what Claude Code prints when interrupted
        record = self.run_with(script(
            say(CONNECTED),
            "import signal",
            "def stop(*_):",
            f"    {say(stopped)}",
            "    sys.exit(0)",
            "signal.signal(signal.SIGINT, stop)",
            "time.sleep(60)",
        ), limit=1.0)  # fmt: skip
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["cost_usd"], 0.5)
        self.assertEqual(record["tokens"], {"input_tokens": 7, "output_tokens": 4})

    def test_an_agent_that_breaks_makes_the_trial_void(self):
        record = self.run_with(script("print('not logged in', file=sys.stderr)", "sys.exit(1)"))
        self.assertEqual(record["status"], "void")
        self.assertIn("not logged in", record["void"])

    def test_an_agent_without_the_robot_makes_the_trial_void(self):
        failed = {"type": "system", "subtype": "init", "mcp_servers": [{"name": "robot", "status": "failed"}]}
        record = self.run_with(script(say(failed), say(DONE)))
        self.assertEqual(record["status"], "void")


class Agent(unittest.TestCase):
    def test_claude_code_gets_no_shell_and_only_the_robots_server(self):
        command = ClaudeCode("claude-opus-5-5").command("Wave.", "http://127.0.0.1:8766/mcp")
        self.assertEqual(command[command.index("--tools") + 1], "Read,Edit,Write")
        self.assertIn("--strict-mcp-config", command)
        self.assertNotIn("--effort", command)
        self.assertEqual(command[2], "Wave.")

    def test_without_a_prompt_claude_code_is_one_conversation_on_its_input(self):
        command = ClaudeCode("claude-opus-5-5").command(None, "http://127.0.0.1:8766/mcp")
        self.assertEqual(command[:4], ["claude", "-p", "--input-format", "stream-json"])
        self.assertEqual(command[command.index("--tools") + 1], "Read,Edit,Write")

    def test_a_parent_claude_code_session_does_not_leak_into_the_agent(self):
        os.environ["CLAUDECODE"], os.environ["CLAUDE_EFFORT"] = "1", "max"
        try:
            env = ClaudeCode("claude-opus-5-5").env()
        finally:
            del os.environ["CLAUDECODE"], os.environ["CLAUDE_EFFORT"]
        self.assertNotIn("CLAUDECODE", env)
        self.assertNotIn("CLAUDE_EFFORT", env)
        self.assertIn("PATH", env)

    def test_transcripts_keep_no_pictures(self):
        event = {"type": "user", "message": {"content": [{"type": "tool_result", "content": [
            {"type": "text", "text": "now 3.0 s."},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD" * 100}},
        ]}]}}  # fmt: skip
        kept = json.dumps(_without_pictures(event))
        self.assertNotIn("QUJD", kept)
        self.assertIn("now 3.0 s.", kept)


if __name__ == "__main__":
    unittest.main()
