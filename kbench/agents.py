"""The agents kbench can run: Claude Code, Codex and Gemini CLI, each with any of its models.

Every agent runs in its own folder outside kstack and kbench and reaches the
robot only through the MCP server. It has no shell: it reads and edits files
in its own folder and nothing else. So it works out its kinematics on the fly,
and it cannot read the scene file or kbench's checks. Each runs on its user's own
login (a Claude, ChatGPT or Google subscription), with none of the user's own
settings and no memory.

What each CLI cannot match: Codex's models call every tool from inside a JavaScript
sandbox (no files, no network), so a Codex agent can compute with code where the
others cannot; and it edits files only by patching them, with no tool to read one.

All three take the same calls: `command` (how to start it), `env`, `prepare` (files
it needs in its folder first), `read` (one event of its output, as the console page
shows it) and `forget` (delete a conversation it saved).
"""

import json
import os
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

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
    session: str | None = None  # its conversation, to go on with or forget
    turns: int | None = None
    cost_usd: float | None = None
    total: dict = field(default_factory=dict)  # tokens, as the agent counted them when it ended
    usage: dict = field(default_factory=dict)  # tokens per message, as each began
    tools: Counter = field(default_factory=Counter)  # tool calls by name
    text: list = field(default_factory=list)  # a message still coming, in pieces

    def tokens(self) -> dict:
        """Tokens used: the agent's own total, or, if it was stopped first, its messages
        added up (roughly: each message's output is counted as it began)."""
        return self.total or _tokens(self.usage.values())


def agent_for(model: str, effort: str | None = None):
    """The agent CLI that runs `model`, told by its name."""
    if model.startswith("claude-"):
        return ClaudeCode(model, effort)
    if model.startswith(("gpt-", "codex-")):
        return Codex(model, effort)
    if model.startswith("gemini-"):
        return Gemini(model, effort)
    raise ValueError(f"no agent runs {model!r}: Claude models start with claude-, Codex ones with gpt-, Gemini ones with gemini-")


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

    def prepare(self, folder: Path, url: str) -> None:
        pass  # everything goes on its command line

    def read(self, event: dict, report: Report) -> list[dict]:
        """Take in one event of the agent's stream-json output; return what the page shows of it."""
        kind = event.get("type")
        message = event.get("message") or {}
        content = message.get("content")
        out = []
        if kind == "system" and event.get("subtype") == "init":
            servers = {server.get("name"): server.get("status") for server in event.get("mcp_servers", [])}
            report.connected = servers.get("robot") == "connected"
            report.session = event.get("session_id") or report.session
        elif kind == "assistant":
            if message.get("id") and message.get("usage"):
                report.usage[message["id"]] = message["usage"]
            for block in content or []:
                if block.get("type") == "text" and block.get("text", "").strip():
                    out.append({"type": "text", "text": block["text"]})
                elif block.get("type") == "thinking" and block.get("thinking", "").strip():
                    out.append({"type": "thinking", "text": block["thinking"]})
                elif block.get("type") == "tool_use":
                    report.tools[block.get("name")] += 1
                    name = block.get("name", "").removeprefix("mcp__robot__")
                    out.append({"type": "tool", "id": block.get("id"), "name": name, "input": block.get("input") or {}})
        elif kind == "user" and isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_result":
                    parts = block.get("content")
                    parts = [{"type": "text", "text": parts}] if isinstance(parts, str) else parts or []
                    parts = [
                        {"type": "image", "data": part["source"]["data"]}
                        if part.get("type") == "image" and (part.get("source") or {}).get("type") == "base64"
                        else part
                        for part in parts
                    ]
                    out.append(_result(block.get("tool_use_id"), parts, bool(block.get("is_error"))))
        elif kind == "result":
            report.finished = not event.get("is_error")
            report.error = None if report.finished else str(event.get("result") or event.get("subtype"))
            report.said = event.get("result")
            report.turns = event.get("num_turns")
            report.cost_usd = event.get("total_cost_usd")
            report.total = _tokens([event.get("usage") or {}])
        return out

    def forget(self, session: str | None, folder: Path) -> None:
        """Delete a conversation's transcript, which Claude Code keeps so it can resume."""
        if session:
            config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
            for path in (config / "projects").glob(f"*/{session}.jsonl"):
                path.unlink(missing_ok=True)


# Codex features the agent goes without: the shell above all, and anything reaching
# past its folder and the robot (pictures from disk, apps, plugins, the browser,
# the computer, sleeping, memory, hooks).
CODEX_OFF = (
    "shell_tool", "unified_exec", "view_image", "multi_agent", "sleep_tool", "apps", "plugins", "browser_use",
    "computer_use", "image_generation", "goals", "tool_suggest", "memories", "hooks",
)  # fmt: skip


@dataclass(frozen=True)
class Codex:
    model: str  # e.g. gpt-6.3-astra
    effort: str | None = None  # its reasoning effort: low, medium, high, xhigh or max

    name = "codex"

    def command(self, prompt: str, url: str, resume: str | None = None, keep: bool = False) -> list[str]:
        """The agent, told `prompt`, with the robot's server at `url` and nothing else. It
        answers one request and exits; with `keep` it saves its session, which the next
        request goes on with as `resume`."""
        settings = {
            "mcp_servers.robot.url": url,
            "mcp_servers.robot.required": True,  # no robot, no session
            "mcp_servers.robot.default_tools_approval_mode": "approve",
            "sandbox_mode": "workspace-write",  # its patches land in its own folder only
            "approval_policy": "never",
            "web_search": "disabled",
            "project_doc_max_bytes": 0,  # no AGENTS.md
            "agents.max_threads": 1,  # no helpers of its own
        }
        if self.effort:
            settings["model_reasoning_effort"] = self.effort
        command = ["codex", "exec", *(["resume"] if resume else []), "--json", "--model", self.model]
        command += ["--skip-git-repo-check", "--ignore-user-config"]  # not the user's own settings; the login stays
        if not keep:
            command.append("--ephemeral")
        for key, value in settings.items():
            command += ["-c", f"{key}={json.dumps(value)}"]
        for feature in CODEX_OFF:
            command += ["--disable", feature]
        return [*command, "--", *([resume] if resume else []), prompt]

    def env(self) -> dict[str, str]:
        return dict(os.environ)

    def prepare(self, folder: Path, url: str) -> None:
        pass

    def read(self, event: dict, report: Report) -> list[dict]:
        """Take in one event of the agent's JSON output; return what the page shows of it."""
        kind = event.get("type")
        if kind == "thread.started":
            report.connected = True  # it starts only once the robot's server has answered
            report.session = event.get("thread_id") or report.session
        elif kind == "item.completed":
            return self._item(event.get("item") or {}, report)
        elif kind == "turn.completed":
            report.finished, report.error = True, None
            report.turns = (report.turns or 0) + 1
            report.total = _tokens([report.total, event.get("usage") or {}])
        elif kind == "turn.failed":
            report.finished = False
            report.error = str((event.get("error") or {}).get("message") or "the turn failed")
        elif kind == "error":
            report.error = str(event.get("message"))
        return []

    def _item(self, item: dict, report: Report) -> list[dict]:
        kind, number = item.get("type"), item.get("id")
        if kind == "agent_message":
            report.said = item.get("text")
            return [{"type": "text", "text": item["text"]}] if (item.get("text") or "").strip() else []
        if kind == "reasoning":
            return [{"type": "thinking", "text": item["text"]}] if (item.get("text") or "").strip() else []
        if kind == "mcp_tool_call":
            server, tool = item.get("server"), item.get("tool")
            report.tools[f"mcp__{server}__{tool}"] += 1
            error = item.get("error")
            parts = (item.get("result") or {}).get("content") or []
            if error:
                parts = [{"type": "text", "text": str(error.get("message") if isinstance(error, dict) else error)}]
            name = tool if server == "robot" else f"{server}.{tool}"
            shown = {"type": "tool", "id": number, "name": name, "input": item.get("arguments") or {}}
            return [shown, _result(number, parts, bool(error) or item.get("status") == "failed")]
        if kind == "file_change":
            report.tools["apply_patch"] += 1
            changes = item.get("changes") or []
            return [{"type": "tool", "id": f"{number}.{i}", "name": "Edit", "input": {"file_path": change.get("path")}}
                    for i, change in enumerate(changes)]  # fmt: skip
        if kind and kind != "error":
            report.tools[kind] += 1
            return [{"type": "tool", "id": number, "name": kind, "input": {}}]
        return []

    def forget(self, session: str | None, folder: Path) -> None:
        if session:
            try:
                subprocess.run(["codex", "delete", session], capture_output=True, stdin=subprocess.DEVNULL)
            except OSError:
                pass  # no Codex to ask


GEMINI_TOOLS = ("read_file", "write_file", "replace")  # read, write and edit files in its folder
GEMINI_THINKING = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "HIGH", "max": "HIGH"}
GEMINI_SHOWN = {"read_file": "Read", "write_file": "Write", "replace": "Edit"}  # as the page names them


@dataclass(frozen=True)
class Gemini:
    model: str  # e.g. gemini-3.5-flash
    effort: str | None = None  # its thinking level, for Gemini 3 models: low, medium, or high (xhigh, max)

    name = "gemini"

    def command(self, prompt: str, url: str, resume: str | None = None, keep: bool = False) -> list[str]:
        """The agent, told `prompt`. It answers one request and exits; the next goes on with
        its session as `resume`. Its tools and the robot's server are in its folder's settings,
        written by `prepare`."""
        command = [
            "gemini", f"--prompt={prompt}", "--model", self.model, "--output-format", "stream-json",
            "--approval-mode", "yolo",  # it has no tool that reaches past its folder and the robot
            "--allowed-mcp-server-names", "robot", "--extensions", "none",
        ]  # fmt: skip
        if resume:
            command += ["--resume", resume]
        return command

    def env(self) -> dict[str, str]:
        return {**os.environ, "GEMINI_CLI_TRUST_WORKSPACE": "true"}  # so it reads its folder's settings

    def prepare(self, folder: Path, url: str) -> None:
        """Its settings, in its folder: these override the user's own."""
        settings = {
            "mcpServers": {"robot": {"httpUrl": url, "trust": True}},
            "mcp": {"allowed": ["robot"]},
            "tools": {"core": [*GEMINI_TOOLS, *(f"mcp_robot_{tool}" for tool in ROBOT_TOOLS)]},  # these and no others
            "context": {"fileName": "NO-CONTEXT-FILE.md"},  # none of the user's GEMINI.md files
        }
        if self.effort:
            thinking = {"thinkingConfig": {"thinkingLevel": GEMINI_THINKING[self.effort]}}
            override = {"match": {"model": "chat-base-3"}, "modelConfig": {"generateContentConfig": thinking}}
            settings["modelConfigs"] = {"customOverrides": [override]}
        (folder / ".gemini").mkdir(parents=True, exist_ok=True)
        (folder / ".gemini" / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    def read(self, event: dict, report: Report) -> list[dict]:
        """Take in one event of the agent's stream-json output; return what the page shows of it.
        Its messages come in pieces, shown once whole."""
        kind = event.get("type")
        if kind == "init":
            report.connected = True  # its folder's settings name the robot's server, which kbench has started
            report.session = event.get("session_id") or report.session
        elif kind == "message" and event.get("role") == "assistant":
            report.text.append(event.get("content") or "")
            return []
        out = self._said(report)
        if kind == "tool_use":
            name = event.get("tool_name") or ""
            report.tools[name.replace("mcp_robot_", "mcp__robot__", 1)] += 1
            shown = name.removeprefix("mcp_robot_")
            out.append({"type": "tool", "id": event.get("tool_id"), "name": GEMINI_SHOWN.get(shown, shown),
                        "input": event.get("parameters") or {}})  # fmt: skip
        elif kind == "tool_result":
            failed = event.get("status") == "error"
            text = (event.get("error") or {}).get("message") if failed else event.get("output")
            out.append(_result(event.get("tool_id"), [{"type": "text", "text": text or ""}], failed))
        elif kind == "error" and event.get("severity") == "error":
            report.error = str(event.get("message"))
        elif kind == "result":
            report.finished = event.get("status") == "success"
            report.error = None if report.finished else str((event.get("error") or {}).get("message") or report.error)
            stats = event.get("stats") or {}
            report.total = _tokens([{key: stats.get(key) for key in ("input_tokens", "output_tokens")}])
        return out

    def _said(self, report: Report) -> list[dict]:
        text, report.text = "".join(report.text), []
        if not text.strip():
            return []
        report.said = text
        return [{"type": "text", "text": text}]

    def forget(self, session: str | None, folder: Path) -> None:
        """Delete a conversation, which Gemini CLI keeps under its project's name."""
        if session:
            chats = Path.home() / ".gemini" / "tmp" / folder.name / "chats"
            for path in chats.glob(f"session-*-{session[:8]}.json*"):
                path.unlink(missing_ok=True)


def _result(number, parts: list[dict], error: bool) -> dict:
    """A tool's result, as the page shows it: its text and pictures (base64 JPEG)."""
    texts = [part.get("text") or "" for part in parts if part.get("type") == "text"]
    images = [part["data"] for part in parts if part.get("type") == "image" and part.get("data")]
    return {"type": "result", "id": number, "text": "\n".join(texts), "images": images, "error": error}


def _tokens(usages) -> dict:
    total = Counter()
    for usage in usages:
        total.update({key: value for key, value in usage.items() if key.endswith("tokens") and isinstance(value, int)})
    return dict(total)
