from pathlib import Path

# The robot model and the scenes: beside the packages in the repository, inside kstack once installed.
DATA = next(p for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]) if (p / "models").is_dir())
