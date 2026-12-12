"""Run kbench from the repository root:

    .venv/bin/python -m kbench trial push_cube --model claude-opus-5-5

The model's name picks its agent: claude-* runs in Claude Code, gpt-* in Codex,
gemini-* in Gemini CLI, each on its user's own login. Each trial appends one line
to results/<date>.jsonl.
"""

import argparse
import json
import sys
from datetime import datetime

from . import ROOT
from .agents import agent_for
from .run import request, run_trial
from .tasks import TASKS

RESULTS = ROOT / "results"
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def trial(task_name: str, model: str, effort: str | None, limit: float | None, keep: bool) -> int:
    task, agent = TASKS[task_name], agent_for(model, effort)
    stamp = datetime.now()
    RESULTS.mkdir(exist_ok=True)
    transcript = None
    if keep:
        transcript = RESULTS / "transcripts" / f"{stamp:%Y-%m-%d_%H-%M-%S}_{task.name}_{model}.jsonl"
        transcript.parent.mkdir(exist_ok=True)
    print(f"{task.name}: {request(task, limit or task.limit)!r}  {agent.name} {model}", flush=True)
    record = run_trial(task, agent, transcript=transcript, limit=limit)
    with (RESULTS / f"{stamp:%Y-%m-%d}.jsonl").open("a") as results:
        results.write(json.dumps(record) + "\n")
    print(summary(record))
    if transcript:
        print(f"transcript  {transcript}")
    return 0


def summary(record: dict) -> str:
    parts = [record["status"].upper(), record["task"], record["model"], f"{record['ended']} at {record['sim_s']:g} s"]
    if record["void"]:
        parts.append(record["void"])
    if record["passed_at"] is not None:
        parts.append(f"first done at {record['passed_at']:g} s")
    if record["fell_at"] is not None:
        parts.append(f"fell at {record['fell_at']:g} s")
    parts.append(f"{record['saves']} saves, {record['refused']} refused")
    parts.append(f"{sum(record['tools'].values())} tool calls")
    if record["cost_usd"] is not None:
        parts.append(f"${record['cost_usd']:.2f}")
    return "  ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(prog="kbench")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("trial", help="run one task once with one model")
    one.add_argument("task", choices=sorted(TASKS))
    one.add_argument("--model", required=True, help="e.g. claude-opus-5-5, gpt-6.3-astra or gemini-3.5-flash")
    one.add_argument("--effort", choices=EFFORTS, help="default: the model's own")
    one.add_argument("--limit", type=float, help="sim seconds, instead of the task's own limit")
    one.add_argument("--keep", action="store_true", help="keep the agent's transcript, without its pictures")
    args = parser.parse_args()
    try:
        agent_for(args.model)
    except ValueError as error:
        parser.error(str(error))
    return trial(args.task, args.model, args.effort, args.limit, args.keep)


if __name__ == "__main__":
    sys.exit(main())
