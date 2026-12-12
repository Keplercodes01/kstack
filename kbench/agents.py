"""The agents kbench can run: so far Claude Code, with any model.

Every agent runs in its own folder outside kstack and kbench and reaches the
robot only through the MCP server. It has no shell: it reads and edits files
in its own folder and nothing else. So it works out its kinematics on the fly,
and it cannot read the scene file or kbench's checks.
"""

import json
import os
from collections import Counter
from dataclasses import dataclass, field

ROBOT_TOOLS = ("instructions", "body", "look")
# A Claude Code session sets CLAUDE* variables for the programs it starts. When
# kbench itself runs inside one, they must not reach the agent, which is a
# session of its own. Only those saying where Claude Code keeps its login stay.
KEEP_ENV = ("CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN")


@dataclass
class Report:
    """What the agent's own output says about its session."""

    connected: bool | None = None  # did the robot's server connect? None: the agent never started
    finished: bool = False  # it ended on its own, without an error
    error: str | None = None
    said: str | None = None  # its last message
    turns: int | None = None
    cost_usd: float | None = None
    total: dict = field(default_factory=dict)  # tokens, as the agent counted them when it ended
    usage: dict = field(default_factory=dict)  # tokens per message, as each began
    tools: Counter = field(default_factory=Counter)  # tool calls by name

    def tokens(self) -> dict:
        """Tokens used: the agent's own total, or, if it was stopped first, its messages
        added up (roughly: each message's output is counted as it began)."""
        return self.total or _tokens(self.usage.values())


@dataclass(frozen=True)
class ClaudeCode:
    model: str  # e.g. claude-opus-5-5
    effort: str | None = None  # low, medium, high, xhigh or max; None leaves the model's default

    name = "claude-code"

    def command(self, prompt: str | None, url: str, resume: str | None = None) -> list[str]:
        """The agent, told `prompt`, with the robot's server at `url` and nothing else. With
        no `prompt` it is one conversation: it takes each request as stream-json on its input,
        and keeps its session so it can go on as `resume` with another model or effort."""
        robot = {"mcpServers": {"robot": {"type": "http", "url": url}}}
        start = ["claude", "-p", prompt] if prompt is not None else ["claude", "-p", "--input-format", "stream-json"]
        command = [
            *start,
            "--model", self.model,
            "--mcp-config", json.dumps(robot), "--strict-mcp-config",
            "--tools", "Read,Edit,Write",  # no shell
            "--allowedTools", ",".join(f"mcp__robot__{tool}" for tool in ROBOT_TOOLS),
            "--permission-mode", "acceptEdits",  # edits in its own folder go through, anything outside is refused
            "--setting-sources", "project,local",  # not the user's own settings
            # nothing carries over between trials; thinking comes as readable summaries, not blanks
            "--settings", json.dumps({"autoMemoryEnabled": False, "showThinkingSummaries": True}),
            "--output-format", "stream-json", "--verbose",
        ]  # fmt: skip
        if prompt is not None:
            command.append("--no-session-persistence")
        if resume:
            command += ["--resume", resume]
        if self.effort:
            command += ["--effort", self.effort]
        return command

    def env(self) -> dict[str, str]:
        return {
            key: value
            for key, value in os.environ.items()
            if key in KEEP_ENV or not (key.startswith("CLAUDE") or key == "AI_AGENT")
        }

    def read(self, event: dict, report: Report) -> str | None:
        """Take in one event of the agent's stream-json output; return what it said, if anything."""
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            servers = {server.get("name"): server.get("status") for server in event.get("mcp_servers", [])}
            report.connected = servers.get("robot") == "connected"
        elif kind == "assistant":
            message = event.get("message", {})
            if message.get("id") and message.get("usage"):
                report.usage[message["id"]] = message["usage"]
            said = []
            for block in message.get("content", []):
                if block.get("type") == "tool_use":
                    report.tools[block.get("name")] += 1
                elif block.get("type") == "text":
                    said.append(block.get("text", ""))
            return "\n".join(said) or None
        elif kind == "result":
            report.finished = not event.get("is_error")
            report.error = None if report.finished else str(event.get("result") or event.get("subtype"))
            report.said = event.get("result")
            report.turns = event.get("num_turns")
            report.cost_usd = event.get("total_cost_usd")
            report.total = _tokens([event.get("usage") or {}])
        return None


def _tokens(usages) -> dict:
    total = Counter()
    for usage in usages:
        total.update({key: value for key, value in usage.items() if key.endswith("tokens") and isinstance(value, int)})
    return dict(total)
