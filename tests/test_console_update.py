import json
import socket
import subprocess
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from console import update


class Faked(unittest.TestCase):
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


class UpdateTest(Faked):
    def setUp(self):
        super().setUp()
        self.page = mock.Mock()  # says yes
        self.page.return_value.agreed.return_value = True
        self.patch(mock.patch.object(update, "Waiting", self.page))

    def test_nothing_is_installed_without_a_yes(self):
        self.page.return_value.agreed.return_value = False
        self.assertIsNone(update.update({8700}, 8700))
        self.assertIsNone(update.update({8700}))  # no page: nobody to ask
        self.page.side_effect = OSError("port taken")
        self.assertIsNone(update.update({8700}, 8700))
        self.run.assert_not_called()
        self.start.assert_not_called()

    def test_a_newer_release_is_installed_and_started_in_place(self):
        update.update({8700}, 8700)
        self.assertEqual(self.run.call_args[0][0], ["/bin/uv", "tool", "install", f"git+{update.REPO}@v0.10.0"])
        command, argv, env = self.start.call_args[0]
        self.assertEqual((command, argv), ("/bin/kstack", ["/bin/kstack", "--body", "upper"]))
        self.assertEqual(env[update.UPDATED_FROM], "0.9.1")

    def test_the_new_version_says_so_and_does_not_update_again(self):
        update.os.environ[update.UPDATED_FROM] = "0.9.0"
        self.assertEqual(update.update({8700}, 8700), "updated to 0.9.1")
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
                self.assertIsNone(update.update({8700}, 8700))
        self.run.assert_not_called()

    def test_turned_off_and_on(self):
        update.choose(False)
        self.assertIsNone(update.update({8700}, 8700))
        self.run.assert_not_called()
        update.choose(True)
        update.update({8700}, 8700)
        self.run.assert_called_once()

    def test_a_failed_update_starts_the_old_version(self):
        for error in (subprocess.CalledProcessError(1, "uv", stderr="no network"), subprocess.TimeoutExpired("uv", 1), OSError("gone")):
            self.run.side_effect = error
            self.assertEqual(update.update({8700}, 8700), "the update to 0.10.0 failed, still on 0.9.1")
        self.start.assert_not_called()


class WaitingPageTest(Faked):
    """The page that says an update is going on, and its tab, which becomes the console."""

    def setUp(self):
        super().setUp()
        self.answer = "/yes"
        self.opened = mock.Mock(side_effect=lambda url: self.get(self.answer, b""))
        self.patch(mock.patch.object(update.webbrowser, "open", self.opened))
        self.patch(mock.patch.object(update, "SAY_FAILED", 0))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def get(self, path: str = "/", data: bytes | None = None) -> str:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", data, timeout=5) as reply:
            return reply.read().decode()

    def test_it_is_up_while_installing_and_gone_after(self):
        seen = []
        self.run.side_effect = lambda *a, **k: seen.extend([self.get(), json.loads(self.get("/updating"))])
        update.update({8700}, self.port)
        self.opened.assert_called_once_with(f"http://127.0.0.1:{self.port}")
        page, state = seen
        self.assertIn("0.9.1 → 0.10.0", page)
        self.assertIn(f"{update.REPO}/releases/tag/v0.10.0", page)
        self.assertNotIn("{{", page)
        self.assertEqual(state, {"yes": True, "seconds": 0, "failed": False})
        with self.assertRaises(OSError):  # the console can have the port
            self.get()

    def test_the_new_version_takes_over_an_open_tab_only(self):
        with mock.patch.object(update, "STILL_OPEN", 0):  # the tab was closed after the answer
            update.update({8700}, self.port)
        self.assertNotIn(update.PAGE_OPEN, self.start.call_args[0][2])
        self.run.side_effect = lambda *a, **k: self.get("/updating")
        update.update({8700}, self.port)
        environ = self.start.call_args[0][2]
        self.assertIn(update.PAGE_OPEN, environ)
        update.os.environ[update.PAGE_OPEN] = environ[update.PAGE_OPEN]
        self.assertTrue(update.page_is_open())
        self.assertFalse(update.page_is_open())

    def test_a_failure_is_said_and_the_tab_goes_to_the_old_version(self):
        def fail(*args, **kwargs):
            self.get("/updating")
            raise OSError("gone")

        self.run.side_effect = fail
        self.assertIn("failed", update.update({8700}, self.port))
        self.assertTrue(update.page_is_open())

    def test_a_no_opens_the_version_here_in_the_same_tab(self):
        self.answer = "/no"
        self.assertIsNone(update.update({8700}, self.port))
        self.run.assert_not_called()
        self.start.assert_not_called()
        self.assertTrue(update.page_is_open())
        with self.assertRaises(OSError):  # the console can have the port
            self.get()

    def test_it_waits_for_the_answer(self):
        seen = []

        def answer_later(url):
            def person():
                seen.append(json.loads(self.get("/updating"))["yes"])
                self.run.assert_not_called()
                self.get("/no", b"")

            threading.Timer(0.3, person).start()

        self.opened.side_effect = answer_later
        self.assertIsNone(update.update({8700}, self.port))
        self.assertEqual(seen, [None])
        self.run.assert_not_called()

    def test_no_update_no_page(self):
        with mock.patch.object(update, "_latest", lambda: "0.9.1"):
            update.update({8700}, self.port)
        self.opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
