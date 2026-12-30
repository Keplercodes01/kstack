"""The agents that can drive the robot: Claude Code, Codex and Antigravity, each with any of its models.

Every agent runs in its own folder outside kstack and reaches the
robot only through the MCP server. It has no shell: it reads and edits files
in its own folder and nothing else. So it works out its kinematics on the fly,
and it cannot read the scene file. Each runs on its user's own
login (a Claude, ChatGPT or Google subscription), with none of the user's own
settings and no memory.

What each CLI cannot match: Codex's models call every tool from inside a JavaScript
sandbox (no files, no network), so a Codex agent can compute with code where the
others cannot; and it edits files only by patching them, with no tool to read one.
Antigravity's agent sees the robot's tools by name only and reads what they do from
its own data folder, which it may read for that; it also keeps a task list.

All three take the same calls: `command` (how to start it), `env`, `prepare` (files
it needs in its folder first), `read` (one event of its output, as the console page
shows it) and `forget` (delete a conversation it saved).
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from kstack.server import port_is_free

HOST = "127.0.0.1"
FIRST_PORT = 8766  # kstack serve takes 8765
STOP_GRACE = 5.0  # seconds a stopped agent gets to exit before it is killed
ROBOT_TOOLS = ("instructions", "body", "watch", "clock")
# A Claude Code session sets CLAUDE* variables for the programs it starts. When
# kstack itself runs inside one, they must not reach the agent, which is a
# session of its own. Only those saying where Claude Code keeps its login stay.
KEEP_ENV = ("CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN")

WAITING = "waiting for the model"  # what an agent is doing once it has a message and nothing has come back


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
    thinking: list = field(default_factory=list)  # the same for its thinking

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
        return Antigravity(model, effort)
    raise ValueError(f"no agent runs {model!r}: Claude models start with claude-, Codex ones with gpt-, Gemini ones with gemini-")


@dataclass(frozen=True)
class ClaudeCode:
    model: str  # e.g. claude-opus-5-6
    effort: str | None = None  # low, medium, high, xhigh or max; None leaves the model's default

    name = "claude-code"

    def command(self, prompt: str | None, url: str, resume: str | None = None) -> list[str]:
        """The agent, told `prompt`, with the robot's server at `url` and nothing else. With
        no `prompt` it is one conversation: it takes each request as stream-json on its input
        and says when it has read it, may get into watch mode, and keeps its session so it can
        go on as `resume` with another model or effort."""
        robot = {"mcpServers": {"robot": {"type": "http", "url": url}}}
        start = ["claude", "-p", prompt] if prompt is not None else ["claude", "-p", "--input-format", "stream-json", "--replay-user-messages", "--include-partial-messages"]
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
        message = event.get("message")
        message = message if isinstance(message, dict) else {}  # a refused tool call is told in plain text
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

    def doing(self, event: dict) -> tuple[str, int] | None:
        """What an event says it is busy with now, and the tokens thought so far; None if nothing new.
        A thought's words come only once it is whole; until then its length is all there is to show."""
        kind, subtype = event.get("type"), event.get("subtype")
        if kind == "system" and subtype == "status" and event.get("status") == "requesting":
            return WAITING, 0
        if kind == "system" and subtype == "thinking_tokens":
            return "thinking", event.get("estimated_tokens") or 0
        started = event.get("event") if kind == "stream_event" else None
        if started and started.get("type") == "content_block_start":
            block = started.get("content_block") or {}
            if block.get("type") == "tool_use":
                return ("writing" if block.get("name") in ("Edit", "Write") else "using a tool"), 0
            return {"thinking": "thinking", "text": "answering"}.get(block.get("type"), WAITING), 0
        return None

    def forget(self, session: str | None, folder: Path) -> None:
        """Delete a conversation's transcript, which Claude Code keeps so it can resume, and the
        folder of the same name beside it, where it keeps every picture the agent saw."""
        if session:
            config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
            for path in (config / "projects").glob(f"*/{session}.jsonl"):
                path.unlink(missing_ok=True)
            for path in (config / "projects").glob(f"*/{session}"):
                shutil.rmtree(path, ignore_errors=True)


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

    def command(
        self, prompt: str, url: str, resume: str | None = None, keep: bool = False, picture: Path | None = None
    ) -> list[str]:
        """The agent, told `prompt` ("-": what comes on its input), with the robot's server at
        `url` and nothing else. It answers one request and exits; with `keep` it saves its
        session, which the next request goes on with as `resume`. It sees `picture` with the prompt."""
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
        if picture:
            command += ["--image", str(picture)]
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


AGY_TOOLS = ("read_file", "edit_file", "write_file")  # read, edit and write files in its folder
AGY_SHOWN = {"read_file": "Read", "edit_file": "Edit", "write_file": "Write"}  # as the page names them
AGY_AGENT = """---
name: kstack
description: Drives a robot through the robot MCP server.
tools: [{tools}]
commandExecutionPolicy: off
---
"""


@dataclass(frozen=True)
class Antigravity:
    model: str  # e.g. gemini-4-hydrogen
    effort: str | None = None  # low, medium, high, xhigh or max, as the model allows

    name = "antigravity"

    def command(self, prompt: str, url: str, resume: str | None = None, keep: bool = False) -> list[str]:
        """The agent (Google's Antigravity CLI), told `prompt`. It answers one request and exits;
        the next goes on with its conversation as `resume`. The robot's server and its tools are
        in its folder, written by `prepare`."""
        robot_docs = Path.home() / ".gemini" / "antigravity-cli" / "mcp" / "robot"  # where it keeps the server's own descriptions
        permissions = {"allow": ["mcp(robot/*)", f"read_file({robot_docs})"], "deny": ["command(*)"]}
        command = [
            "agy", f"--print={prompt}", "--agent", "kstack", "--model", self.model,
            "--output-format", "stream-json",
            "--mode", "accept-edits",  # edits in its own folder go through; anything it cannot ask for is refused
            "--settings", json.dumps({"permissions": permissions}),  # for this run only, never saved
            "--disable-slash-commands",
        ]  # fmt: skip
        if self.effort:
            command += ["--effort", self.effort]
        if resume:
            command += ["--conversation", resume]
        return command

    def session_command(self) -> list[str]:
        """The agent as one conversation kept open, spoken to in the Agent Client Protocol: the
        only way it takes pictures. The robot's server is named when the session starts."""
        return ["agy", "acp", "--agent", "kstack"]

    def allows(self, call: dict, session: str, folder: Path) -> bool:
        """Whether it may make a tool call it asks about: the robot's tools, files in its own
        folder, and what the CLI itself keeps for it (the tools' descriptions, long replies)."""
        given = call.get("rawInput") or {}
        if call.get("name") == "call_mcp_tool":
            return str(given.get("ServerName", "")).startswith("robot")
        if call.get("name") not in AGY_TOOLS or not given.get("Path"):
            return False
        path, kept = Path(given["Path"]).resolve(), Path.home().resolve() / ".gemini" / "antigravity-cli"
        if path.is_relative_to(folder.resolve()):
            return True
        return call["name"] == "read_file" and any(path.is_relative_to(kept / part) for part in ("mcp", f"brain/{session}"))

    def read_update(self, update: dict, report: Report) -> list[dict]:
        """Take in one update of an open session; return what the page shows of it."""
        kind = update.get("sessionUpdate")
        if kind == "agent_message_chunk":
            out = _thought(report)
            report.text.append((update.get("content") or {}).get("text") or "")
            return out
        if kind == "agent_thought_chunk":
            report.thinking.append((update.get("content") or {}).get("text") or "")
        elif kind == "tool_call_update" and update.get("status") in ("completed", "failed"):
            failed = update["status"] == "failed"
            texts, pictures = [], []
            for each in update.get("content") or []:
                part = each.get("content") or {}
                if part.get("type") == "text":
                    texts.append(part.get("text") or "")
                elif part.get("type") == "image":
                    pictures.append({"type": "image", "data": part.get("data")})
            if not texts and isinstance(update.get("rawOutput"), str):
                texts = [update["rawOutput"]]
            given = update.get("rawInput") or {}
            if str(given.get("ServerName", "")).startswith("robot"):  # the CLI adds letters of its own
                given = {**given, "ServerName": "robot"}
            info = {"name": update.get("name"), "parameters": given}
            step = {"conversation_id": "", "step_index": update.get("toolCallId"), "tool_info": info}
            shown, _ = self._tool(step, report)
            parts = [{"type": "text", "text": "\n".join(texts)}, *pictures]
            return self.end(report) + [shown, _result(shown["id"], parts, failed)]
        return []

    def end(self, report: Report) -> list[dict]:
        """What it thought and said that has not been shown yet."""
        return _thought(report) + _said(report)

    def env(self) -> dict[str, str]:
        return dict(os.environ)

    def prepare(self, folder: Path, url: str) -> None:
        """The robot's server, and an agent with only files and that server (no shell, web,
        browser or helpers), in its folder."""
        agents = folder / ".agents"
        (agents / "agents").mkdir(parents=True, exist_ok=True)
        (agents / "mcp_config.json").write_text(json.dumps({"mcpServers": {"robot": {"serverUrl": url}}}, indent=2) + "\n")
        (agents / "agents" / "kstack.md").write_text(AGY_AGENT.format(tools=", ".join(AGY_TOOLS)))

    def read(self, event: dict, report: Report) -> list[dict]:
        """Take in one event of the agent's stream-json output; return what the page shows of it.
        Its messages come in pieces, shown once whole."""
        kind = event.get("event")
        if kind == "init":
            report.connected = True  # its folder names the robot's server, which is already up
            report.session = event.get("conversation_id") or report.session
        elif kind == "step_update":
            step = event.get("step_update") or {}
            if step.get("step_type") == "agent_response":
                report.text.append(step.get("text_delta") or "")
                return _said(report) if step.get("state") == "DONE" else []
            if step.get("step_type") == "tool" and step.get("state") in ("DONE", "ERROR"):
                return _said(report) + self._tool(step, report)
        elif kind == "result":
            out = _said(report)
            result = event.get("result") or {}
            report.finished = result.get("status") == "SUCCESS"
            report.error = None if report.finished else str(result.get("error") or result.get("status"))
            report.said = result.get("response") or report.said
            report.turns = result.get("num_turns")
            usage = result.get("usage") or {}
            report.total = _tokens([{key: value for key, value in usage.items() if key != "total_tokens"}])
            return out
        return []

    def _tool(self, step: dict, report: Report) -> list[dict]:
        info = step.get("tool_info") or {}
        name, parameters = info.get("name") or step.get("tool_name") or "", info.get("parameters") or {}
        number = f"{step.get('conversation_id')}.{step.get('step_index')}"
        if name == "call_mcp_tool":
            server, tool = parameters.get("ServerName"), parameters.get("ToolName")
            report.tools[f"mcp__{server}__{tool}"] += 1
            shown = {"type": "tool", "id": number, "name": tool if server == "robot" else f"{server}.{tool}",
                     "input": parameters.get("Arguments") or {}}  # fmt: skip
        else:
            report.tools[name] += 1
            path = {"file_path": parameters["Path"]} if "Path" in parameters else {}
            shown = {"type": "tool", "id": number, "name": AGY_SHOWN.get(name, name), "input": path}
        error = info.get("error")
        text = (error or {}).get("message") if error else info.get("output")
        return [shown, _result(number, [{"type": "text", "text": str(text or "")}], step.get("state") == "ERROR")]

    def forget(self, session: str | None, folder: Path) -> None:
        if session:
            try:
                subprocess.run(["agy", "conversations", "clean", "--yes", session], capture_output=True, stdin=subprocess.DEVNULL)
            except OSError:
                pass  # no Antigravity to ask


def _said(report: Report) -> list[dict]:
    """A message whose pieces have all come, as the page shows it."""
    text, report.text = "".join(report.text), []
    if not text.strip():
        return []
    report.said = text
    return [{"type": "text", "text": text}]


def _thought(report: Report) -> list[dict]:
    text, report.thinking = "".join(report.thinking), []
    return [{"type": "thinking", "text": text}] if text.strip() else []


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


def empty(folder: Path) -> None:
    """Start the agent's folder empty: nothing from an earlier trial carries over."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)


def free_port() -> int:
    port = FIRST_PORT
    while not port_is_free(HOST, port):
        port += 1
    return port


def wait_for(port: int, timeout: float = 10.0) -> None:
    """Until the robot's server answers: an agent that finds no server gets no robot."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((HOST, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"the robot's server did not start on port {port}")


def stop(process: subprocess.Popen) -> None:
    """Interrupt the agent as Ctrl-C would, so it still reports what it used; kill it if it lingers."""
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=STOP_GRACE)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def tail(lines: list[str], chars: int = 500) -> str:
    return "".join(lines).strip()[-chars:] or "no output"
