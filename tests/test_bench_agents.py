"""The Codex and Gemini CLI agents: how each is started, set up and read. Their outputs here
are copied from what the CLIs print (Codex 0.177, Gemini CLI 0.73); no model is needed."""

import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from kbench.agents import ClaudeCode, Codex, Gemini, Report, agent_for

URL = "http://127.0.0.1:8766/mcp"


class Choosing(unittest.TestCase):
    def test_the_models_name_picks_its_agent(self):
        self.assertIsInstance(agent_for("claude-opus-5-5"), ClaudeCode)
        self.assertIsInstance(agent_for("gpt-6.3-astra", "low"), Codex)
        self.assertIsInstance(agent_for("gemini-3.5-flash"), Gemini)
        with self.assertRaises(ValueError):
            agent_for("llama-9")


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
                "id": "i1", "type": "mcp_tool_call", "server": "robot", "tool": "look", "arguments": {"since": 2.0},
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
                {"type": "tool", "id": "i1", "name": "look", "input": {"since": 2.0}},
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
        self.assertEqual(report.tools, {"mcp__robot__look": 1, "apply_patch": 1})

    def test_a_failed_turn_is_an_error(self):
        report = Report()
        Codex("gpt-6.3-astra").read({"type": "turn.failed", "error": {"message": "usage limit reached"}}, report)
        self.assertFalse(report.finished)
        self.assertEqual(report.error, "usage limit reached")


class GeminiAgent(unittest.TestCase):
    def test_its_folder_settings_give_it_only_files_and_the_robot(self):
        with tempfile.TemporaryDirectory() as folder:
            Gemini("gemini-3.5-flash", "low").prepare(Path(folder), URL)
            settings = json.loads((Path(folder) / ".gemini" / "settings.json").read_text())
        self.assertEqual(settings["mcpServers"]["robot"]["httpUrl"], URL)
        self.assertEqual(
            settings["tools"]["core"],
            ["read_file", "write_file", "replace", "mcp_robot_instructions", "mcp_robot_body", "mcp_robot_look"],
        )
        override = settings["modelConfigs"]["customOverrides"][0]
        self.assertEqual(override["modelConfig"]["generateContentConfig"]["thinkingConfig"]["thinkingLevel"], "LOW")

    def test_its_command_and_env(self):
        agent = Gemini("gemini-3.5-flash")
        command = agent.command("-Wave.", URL, resume="s-1", keep=True)
        self.assertEqual(command[:2], ["gemini", "--prompt=-Wave."])
        self.assertEqual(command[-2:], ["--resume", "s-1"])
        self.assertIn("stream-json", command)
        self.assertEqual(agent.env()["GEMINI_CLI_TRUST_WORKSPACE"], "true")

    def test_reading_its_output(self):
        agent, report = Gemini("gemini-3.5-flash"), Report()
        events = [
            {"type": "init", "session_id": "s-1", "model": "gemini-3.5-flash"},
            {"type": "message", "role": "user", "content": "Squat."},
            {"type": "message", "role": "assistant", "content": "Squat", "delta": True},
            {"type": "message", "role": "assistant", "content": "ting.", "delta": True},
            {"type": "tool_use", "tool_name": "mcp_robot_look", "tool_id": "c1", "parameters": {"since": 2.0}},
            {"type": "tool_result", "tool_id": "c1", "status": "success", "output": "now 3.0 s."},
            {"type": "tool_use", "tool_name": "write_file", "tool_id": "c2", "parameters": {"file_path": "motion.traj", "content": "@ 1 head_yaw 10\n"}},
            {"type": "tool_result", "tool_id": "c2", "status": "error", "error": {"type": "x", "message": "refused"}},
            {"type": "message", "role": "assistant", "content": "Done.", "delta": True},
            {"type": "result", "status": "success", "stats": {"total_tokens": 9, "input_tokens": 6, "output_tokens": 3, "cached": 0}},
        ]  # fmt: skip
        shown = [each for event in events for each in agent.read(event, report)]
        self.assertEqual(
            shown,
            [
                {"type": "text", "text": "Squatting."},
                {"type": "tool", "id": "c1", "name": "look", "input": {"since": 2.0}},
                {"type": "result", "id": "c1", "text": "now 3.0 s.", "images": [], "error": False},
                {"type": "tool", "id": "c2", "name": "Write", "input": {"file_path": "motion.traj", "content": "@ 1 head_yaw 10\n"}},
                {"type": "result", "id": "c2", "text": "refused", "images": [], "error": True},
                {"type": "text", "text": "Done."},
            ],
        )
        self.assertTrue(report.connected)
        self.assertTrue(report.finished)
        self.assertEqual(report.session, "s-1")
        self.assertEqual(report.said, "Done.")
        self.assertEqual(report.tokens(), {"input_tokens": 6, "output_tokens": 3})
        self.assertEqual(report.tools, {"mcp__robot__look": 1, "write_file": 1})

    def test_forgetting_deletes_its_saved_conversation(self):
        with tempfile.TemporaryDirectory() as home:
            chats = Path(home) / ".gemini" / "tmp" / "kbench" / "chats"
            chats.mkdir(parents=True)
            mine, other = chats / "session-2026-12-13T01-00-abcd1234.jsonl", chats / "session-2026-12-13T01-00-ffff0000.jsonl"
            mine.touch(), other.touch()
            with unittest.mock.patch("pathlib.Path.home", return_value=Path(home)):
                Gemini("gemini-3.5-flash").forget("abcd1234-5678", Path("/x/kbench"))
            self.assertFalse(mine.exists())
            self.assertTrue(other.exists())


if __name__ == "__main__":
    unittest.main()
