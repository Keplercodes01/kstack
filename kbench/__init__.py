"""kbench: the kstack benchmark.

Tasks in kstack's primary world, driven by different models through an agent
CLI, judged from the sim's true state, which the agent never sees. kbench uses
kstack and changes nothing in it; the harness itself never scores.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the repository: scenes/, results/
