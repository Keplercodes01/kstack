import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from console import update


class UpdateTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run = mock.Mock()
        self.start = mock.Mock()
        for target, value in (
            ("OFF", Path(folder.name) / "kstack" / "off"),
            ("_from_github", lambda: True),
            ("_in_use", lambda port: False),
            ("_latest", lambda: "0.10.0"),
        ):
            self.patch(mock.patch.object(update, target, value))
        self.patch(mock.patch.object(update.metadata, "version", lambda name: "0.9.1"))
        self.patch(mock.patch.object(update.shutil, "which", lambda name: "/bin/uv"))
        self.patch(mock.patch.object(update.subprocess, "run", self.run))
        self.patch(mock.patch.object(update.os, "execve", self.start))
        self.patch(mock.patch.object(update.sys, "argv", ["/bin/kstack", "--body", "upper"]))
        self.patch(mock.patch.dict(update.os.environ))
        self.patch(mock.patch("builtins.print"))

    def patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_newer_release_is_installed_and_started_in_place(self):
        update.update({8700})
        self.assertEqual(self.run.call_args[0][0], ["/bin/uv", "tool", "install", f"git+{update.REPO}@v0.10.0"])
        command, argv, env = self.start.call_args[0]
        self.assertEqual((command, argv), ("/bin/kstack", ["/bin/kstack", "--body", "upper"]))
        self.assertEqual(env[update.UPDATED_FROM], "0.9.1")

    def test_the_new_version_says_so_and_does_not_update_again(self):
        update.os.environ[update.UPDATED_FROM] = "0.9.0"
        self.assertEqual(update.update({8700}), "0.9.1")
        self.assertNotIn(update.UPDATED_FROM, update.os.environ)
        self.run.assert_not_called()

    def test_left_alone(self):
        for target, value in (
            ("_latest", lambda: "0.9.1"),
            ("_latest", lambda: "0.9.0"),
            ("_latest", lambda: None),  # offline
            ("_from_github", lambda: False),  # a clone, or installed from a folder
            ("_in_use", lambda port: port == 8700),  # one is already open
        ):
            with self.subTest(target), mock.patch.object(update, target, value):
                self.assertIsNone(update.update({8700}))
        self.run.assert_not_called()

    def test_turned_off_and_on(self):
        update.choose(False)
        self.assertIsNone(update.update({8700}))
        self.run.assert_not_called()
        update.choose(True)
        update.update({8700})
        self.run.assert_called_once()

    def test_a_failed_update_starts_the_old_version(self):
        for error in (subprocess.CalledProcessError(1, "uv", stderr="no network"), subprocess.TimeoutExpired("uv", 1), OSError("gone")):
            self.run.side_effect = error
            self.assertIsNone(update.update({8700}))
        self.start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
