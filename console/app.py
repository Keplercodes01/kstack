"""kstack.app: the console as a Mac app, made on the user's own Mac the first time
`kstack` runs, so it opens without Apple's warning for downloaded apps.

It is a small AppleScript applet, built with the Mac's own osacompile. Opening it
starts `kstack` in the background, which opens the page; clicking it in the Dock
opens the page again; quitting it quits the world. If kstack stops by itself, the
app says why and quits.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

APP = Path.home() / "Applications" / "kstack.app"
ICON = Path(__file__).with_name("kstack.icns")
LOG = Path.home() / "Library" / "Logs" / "kstack.log"

SCRIPT = """\
property pid : ""

on run
	set pid to do shell script "export PATH=" & quoted form of {path} & "; " & quoted form of {command} & " > " & quoted form of {log} & " 2>&1 & echo $!"
end run

on reopen
	open location {url}
end reopen

on idle
	try
		do shell script "kill -0 " & pid
	on error
		set said to do shell script "tail -n 5 " & quoted form of {log}
		display dialog "kstack stopped." & return & return & said buttons {{"OK"}} default button 1 with icon caution
		quit
	end try
	return 2
end idle

on quit
	try
		do shell script "kill -INT " & pid
	end try
	continue quit
end quit
"""


def make_app(port: int) -> bool:
    """Make kstack.app in ~/Applications, if this is a Mac, `kstack` is the installed
    command and the app isn't there yet. Says whether it made one."""
    command = Path(sys.argv[0]).absolute()
    if sys.platform != "darwin" or command.name != "kstack" or APP.exists() or not shutil.which("osacompile"):
        return False
    script = SCRIPT.format(
        path=_quoted(os.environ.get("PATH", "")),  # the agent CLIs are found on the user's own PATH
        command=_quoted(str(command)),
        log=_quoted(str(LOG)),
        url=_quoted(f"http://127.0.0.1:{port}"),
    )
    APP.parent.mkdir(exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["osacompile", "-s", "-o", str(APP)], input=script, text=True, check=True, capture_output=True)
        shutil.copyfile(ICON, APP / "Contents" / "Resources" / "applet.icns")
        subprocess.run(["codesign", "--force", "--sign", "-", str(APP)], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        shutil.rmtree(APP, ignore_errors=True)
        return False
    return True


def _quoted(text: str) -> str:
    """An AppleScript string literal."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
