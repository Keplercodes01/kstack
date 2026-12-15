import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from console import app


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("osacompile"), "Mac only")
class MakeAppTest(unittest.TestCase):
    def test_made_once_by_the_kstack_command(self):
        with tempfile.TemporaryDirectory() as folder:
            made = Path(folder) / "Applications" / "kstack.app"
            with mock.patch.object(app, "APP", made), mock.patch.object(app, "LOG", Path(folder) / "kstack.log"):
                with mock.patch.object(sys, "argv", [str(Path(folder) / "console")]):
                    self.assertFalse(app.make_app(8700))  # run some other way, as in a clone
                with mock.patch.object(sys, "argv", [str(Path(folder) / "kstack")]):
                    self.assertTrue(app.make_app(8700))
                    self.assertFalse(app.make_app(8700))  # already there
                    icon, script = (made / "Contents" / "Resources" / part for part in ("applet.icns", "Scripts/main.scpt"))
                    before = script.read_bytes()
                    icon.write_bytes(b"an older icon")
                    self.assertFalse(app.make_app(8700))  # only its icon is replaced
                    self.assertEqual(script.read_bytes(), before)
            self.assertEqual((made / "Contents" / "Resources" / "applet.icns").read_bytes(), app.ICON.read_bytes())
            subprocess.run(["codesign", "--verify", str(made)], check=True)
            script = subprocess.run(
                ["osadecompile", str(made / "Contents" / "Resources" / "Scripts" / "main.scpt")],
                capture_output=True, text=True, check=True,
            ).stdout  # fmt: skip
            self.assertIn(f'"{Path(folder) / "kstack"}"', script)
            self.assertIn('"http://127.0.0.1:8700"', script)


if __name__ == "__main__":
    unittest.main()
