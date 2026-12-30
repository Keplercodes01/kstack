"""The Codex and Antigravity agents: how each is started, set up and read. Their outputs here
are copied from what the CLIs print (Codex 0.177, Antigravity 1.5.30); no model is needed."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from console.agents import Antigravity, ClaudeCode, Codex, Report, agent_for

URL = "http://127.0.0.1:8766/mcp"


class Choosing(unittest.TestCase):
    def test_the_models_name_picks_its_agent(self):
        self.assertIsInstance(agent_for("claude-opus-5-5"), ClaudeCode)
        self.assertIsInstance(agent_for("gpt-6.3-astra", "low"), Codex)
        self.assertIsInstance(agent_for("gemini-4-hydrogen"), Antigravity)
        with self.assertRaises(ValueError):
            agent_for("llama-9")


class ClaudeCodeAgent(unittest.TestCase):
    def test_a_forgotten_conversation_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"CLAUDE_CONFIG_DIR": home}):
            project = Path(home) / "projects" / "-console"
            for session in ("s-1", "s-2"):
                (project / session / "tool-results").mkdir(parents=True)
                (project / session / "tool-results" / "view.jpg").write_bytes(b"picture")
                (project / f"{session}.jsonl").write_text("{}")
            ClaudeCode("claude-opus-5-6").forget(None, Path(home))
            self.assertEqual(len(list(project.iterdir())), 4)
            ClaudeCode("claude-opus-5-6").forget("s-1", Path(home))
            self.assertEqual({path.name for path in project.iterdir()}, {"s-2", "s-2.jsonl"})  # the other one stays


class CodexAgent(unittest.TestCase):
    def test_it_gets_no_shell_and_only_the_robots_server(self):
        command = Codex("gpt-6.3-astra").command("Wave.", URL)
        self.assertEqual(command[:4], ["codex", "exec", "--json", "--model"])
        self.assertEqual(command[-2:], ["--", "Wave."])
        disabled = {command[i + 1] for i, word in enumerate(command) if word == "--disable"}
        self.assertLessEqual({"shell_tool", "unified_exec"}, disabled)
        settings = [command[i + 1] for i, word in enumerate(command) if word == "-c"]
        self.assertIn(f'mcp_servers.robot.url="{URL}"', settings)
        self.assertIn("mcp_servers.robot.required=true", settings)
        self.assertIn('sandbox_mode="workspace-write"', settings)
        self.assertIn("--ignore-user-config", command)
        self.assertIn("--ephemeral", command)
        self.assertFalse(any(setting.startswith("model_reasoning_effort") for setting in settings))

    def test_a_kept_conversation_goes_on_by_its_session(self):
        command = Codex("gpt-6.3-astra", "high").command("Now squat.", URL, resume="t-1", keep=True)
        self.assertEqual(command[:3], ["codex", "exec", "resume"])
        self.assertEqual(command[-3:], ["--", "t-1", "Now squat."])
        self.assertNotIn("--ephemeral", command)
        self.assertIn('model_reasoning_effort="high"', command)

    def test_reading_its_output(self):
        agent, report = Codex("gpt-6.3-astra"), Report()
        events = [
            {"type": "thread.started", "thread_id": "t-1"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"id": "i0", "type": "reasoning", "text": "bend the knees"}},
            {"type": "item.completed", "item": {
                "id": "i1", "type": "mcp_tool_call", "server": "robot", "tool": "watch", "arguments": {"since": 2.0},
                "result": {"content": [{"type": "text", "text": "now 3.0 s."}, {"type": "image", "data": "abc", "mimeType": "image/jpeg"}]},
                "error": None, "status": "completed"}},
            {"type": "item.completed", "item": {"id": "i2", "type": "file_change", "changes": [{"path": "/a/motion.traj", "kind": "update"}], "status": "completed"}},
            {"type": "item.completed", "item": {"id": "i3", "type": "agent_message", "text": "Squatting."}},
            {"type": "turn.completed", "usage": {"input_tokens": 10, "cached_input_tokens": 4, "output_tokens": 3}},
        ]  # fmt: skip
        shown = [each for event in events for each in agent.read(event, report)]
        self.assertEqual(
            shown,
            [
                {"type": "thinking", "text": "bend the knees"},
                {"type": "tool", "id": "i1", "name": "watch", "input": {"since": 2.0}},
                {"type": "result", "id": "i1", "text": "now 3.0 s.", "images": ["abc"], "error": False},
                {"type": "tool", "id": "i2.0", "name": "Edit", "input": {"file_path": "/a/motion.traj"}},
                {"type": "text", "text": "Squatting."},
            ],
        )
        self.assertTrue(report.connected)
        self.assertTrue(report.finished)
        self.assertEqual(report.session, "t-1")
        self.assertEqual(report.said, "Squatting.")
        self.assertEqual(report.tokens(), {"input_tokens": 10, "cached_input_tokens": 4, "output_tokens": 3})
        self.assertEqual(report.tools, {"mcp__robot__watch": 1, "apply_patch": 1})

    def test_a_failed_turn_is_an_error(self):
        report = Report()
        Codex("gpt-6.3-astra").read({"type": "turn.failed", "error": {"message": "usage limit reached"}}, report)
        self.assertFalse(report.finished)
        self.assertEqual(report.error, "usage limit reached")


class AntigravityAgent(unittest.TestCase):
    def test_its_folder_gives_it_only_files_and_the_robot(self):
        with tempfile.TemporaryDirectory() as folder:
            Antigravity("gemini-4-hydrogen").prepare(Path(folder), URL)
            servers = json.loads((Path(folder) / ".agents" / "mcp_config.json").read_text())
            agent = (Path(folder) / ".agents" / "agents" / "kstack.md").read_text()
        self.assertEqual(servers, {"mcpServers": {"robot": {"serverUrl": URL}}})
        self.assertIn("tools: [read_file, edit_file, write_file]", agent)
        self.assertIn("commandExecutionPolicy: off", agent)

    def test_its_command(self):
        command = Antigravity("gemini-4-hydrogen", "low").command("-Wave.", URL, resume="c-1", keep=True)
        self.assertEqual(command[:4], ["agy", "--print=-Wave.", "--agent", "kstack"])
        self.assertEqual(command[-4:], ["--effort", "low", "--conversation", "c-1"])
        permissions = json.loads(command[command.index("--settings") + 1])["permissions"]
        self.assertIn("mcp(robot/*)", permissions["allow"])
        self.assertEqual(permissions["deny"], ["command(*)"])

    def test_reading_its_output(self):
        agent, report = Antigravity("gemini-4-hydrogen"), Report()
        watched = {"name": "call_mcp_tool", "parameters": {"Arguments": {"camera": "outside"}, "ServerName": "robot", "ToolName": "watch"}}
        events = [
            {"event": "init", "conversation_id": "c-1", "init": {"model": "gemini-4-hydrogen", "tools": ["run_command"]}},
            {"event": "step_update", "step_update": {"conversation_id": "c-1", "step_index": 0, "state": "DONE", "step_type": "user_input"}},
            {"event": "step_update", "step_update": {"conversation_id": "c-1", "step_index": 1, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "Look"}},
            {"event": "step_update", "step_update": {"conversation_id": "c-1", "step_index": 1, "state": "DONE", "step_type": "agent_response", "text_delta": "ing."}},
            {"event": "step_update", "step_update": {"conversation_id": "c-1", "step_index": 2, "state": "ACTIVE", "step_type": "tool", "tool_name": "call_mcp_tool", "tool_info": watched}},
            {"event": "step_update", "step_update": {"conversation_id": "c-1", "step_index": 2, "state": "DONE", "step_type": "tool", "tool_name": "call_mcp_tool", "tool_info": {**watched, "output": "now 3.0 s."}}},
            {"event": "step_update", "step_update": {"conversation_id": "c-1", "step_index": 3, "state": "ERROR", "step_type": "tool", "tool_name": "write_file",
             "tool_info": {"name": "write_file", "parameters": {"Path": "/a/motion.traj"}, "error": {"type": "TOOL_ERROR", "message": "refused"}}}},
            {"event": "result", "result": {"conversation_id": "c-1", "status": "SUCCESS", "response": "Done.\n", "num_turns": 1,
             "usage": {"input_tokens": 6, "output_tokens": 3, "thinking_tokens": 2, "cache_read_tokens": 0, "total_tokens": 11}}},
        ]  # fmt: skip
        shown = [each for event in events for each in agent.read(event, report)]
        self.assertEqual(
            shown,
            [
                {"type": "text", "text": "Looking."},
                {"type": "tool", "id": "c-1.2", "name": "watch", "input": {"camera": "outside"}},
                {"type": "result", "id": "c-1.2", "text": "now 3.0 s.", "images": [], "error": False},
                {"type": "tool", "id": "c-1.3", "name": "Write", "input": {"file_path": "/a/motion.traj"}},
                {"type": "result", "id": "c-1.3", "text": "refused", "images": [], "error": True},
            ],
        )
        self.assertTrue(report.connected)
        self.assertTrue(report.finished)
        self.assertEqual(report.session, "c-1")
        self.assertEqual(report.said, "Done.\n")
        self.assertEqual(report.tokens(), {"input_tokens": 6, "output_tokens": 3, "thinking_tokens": 2, "cache_read_tokens": 0})
        self.assertEqual(report.tools, {"mcp__robot__watch": 1, "write_file": 1})

    def test_a_failed_run_is_an_error(self):
        report = Report()
        Antigravity("gemini-4-hydrogen").read({"event": "result", "result": {"status": "ERROR", "error": "unknown agent"}}, report)
        self.assertFalse(report.finished)
        self.assertEqual(report.error, "unknown agent")


if __name__ == "__main__":
    unittest.main()
