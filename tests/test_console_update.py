import json
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from kstack.body import load_body
from kstack.scenes import load_scene
from kstack.world import World
from console import __main__ as main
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
            ("SAY_FAILED", 0),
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


class NewerTest(Faked):
    def test_a_newer_release_is_found(self):
        self.assertEqual(update.newer(set()), {"here": "0.9.1", "latest": "0.10.0"})

    def test_left_alone(self):
        for target, value in (
            ("_latest", lambda: "0.9.1"),
            ("_latest", lambda: "0.9.0"),
            ("_latest", lambda: None),  # offline
            ("_from_github", lambda: False),  # a clone, or installed from a folder
            ("_in_use", lambda port: port == 8700),  # another is open
        ):
            with self.subTest(target), mock.patch.object(update, target, value):
                self.assertIsNone(update.newer({8700}))

    def test_turned_off_and_on(self):
        update.choose(False)
        self.assertIsNone(update.newer(set()))
        update.choose(True)
        self.assertIsNotNone(update.newer(set()))


class InstallTest(Faked):
    """Installing, with the page that says so, and its tab, which becomes the console."""

    def setUp(self):
        super().setUp()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def get(self, path: str = "/") -> str:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as reply:
            return reply.read().decode()

    def install(self) -> dict:
        """Install, and the environment kstack was started again with."""
        update.install("0.9.1", "0.10.0", self.port)
        command, argv, environ = self.start.call_args[0]
        self.assertEqual((command, argv), ("/bin/kstack", ["/bin/kstack", "--body", "upper"]))
        return environ

    def test_the_release_is_installed_and_started_in_place(self):
        environ = self.install()
        self.assertEqual(self.run.call_args[0][0], ["/bin/uv", "tool", "install", f"git+{update.REPO}@v0.10.0"])
        update.os.environ.update(environ)
        with mock.patch.object(update.metadata, "version", lambda name: "0.10.0"):
            self.assertEqual(update.outcome(), "updated to 0.10.0")
            self.assertIsNone(update.outcome())  # said once

    def test_a_failed_update_starts_the_old_version(self):
        for error in (subprocess.CalledProcessError(1, "uv", stderr="no network"), subprocess.TimeoutExpired("uv", 1), OSError("gone")):
            self.run.side_effect = error
            with mock.patch.dict(update.os.environ, self.install()):
                self.assertEqual(update.outcome(), "the update to 0.10.0 failed, still on 0.9.1")

    def test_the_page_is_up_while_installing_and_gone_after(self):
        seen = []
        self.run.side_effect = lambda *a, **k: seen.extend([self.get(), json.loads(self.get("/updating"))])
        self.install()
        page, state = seen
        self.assertIn("0.9.1 → 0.10.0", page)
        self.assertIn(f"{update.REPO}/releases/tag/v0.10.0", page)
        self.assertNotIn("{{", page)
        self.assertEqual(state, {"seconds": 0, "failed": False})
        with self.assertRaises(OSError):  # the console can have the port
            self.get()

    def test_the_new_version_takes_over_an_open_tab_only(self):
        self.assertNotIn(update.PAGE_OPEN, self.install())
        self.run.side_effect = lambda *a, **k: self.get("/updating")
        update.os.environ.update(self.install())
        self.assertTrue(update.page_is_open())
        self.assertFalse(update.page_is_open())

    def test_a_taken_port_does_not_stop_it(self):
        with mock.patch.object(update, "Waiting", side_effect=OSError("port taken")):
            self.assertIn(update.UPDATED_FROM, self.install())


class OfferTest(unittest.TestCase):
    """The console's side: it asks GitHub every time the page is opened, and the page's answer counts."""

    def setUp(self):
        for patcher in (mock.patch.object(main, "build_server"), mock.patch.object(main, "start_in_background"), mock.patch.object(main, "wait_for"), mock.patch("builtins.print")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.console = main.Console({}, Path("unused"))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), main.handler(self.console, {}))
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def post(self, path: str) -> None:
        urllib.request.urlopen(self.url + path, b"", timeout=5).close()
        self.console._obey()

    def wait_for(self, true) -> None:
        deadline = time.monotonic() + 5
        while not true() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(true())

    def test_github_is_asked_every_time_the_page_is_opened(self):
        found = {"here": "0.9.1", "latest": "0.10.0"}
        with mock.patch.object(main, "newer", return_value=found) as newer:
            for opened in (1, 2):  # a no lasts until the page is opened again
                self.post("/opened")
                self.wait_for(lambda: self.console.feed.update == found)
                self.assertEqual(newer.call_count, opened)
                self.post("/later")
                self.assertIsNone(self.console.feed.update)

    def test_an_offer_reaches_the_page(self):
        self.console.feed.offer({"here": "0.9.1", "latest": "0.10.0"})
        with urllib.request.urlopen(self.url + "/events", timeout=5) as events:
            said = (json.loads(line[6:]) for line in events if line.startswith(b"data: "))
            self.assertEqual(next(each["update"] for each in said if each.get("update")), self.console.feed.update)

    def test_opening_a_page_does_not_undo_a_yes(self):
        self.console.feed.offer({"here": "0.9.1", "latest": "0.10.0"})
        self.post("/update")
        with mock.patch.object(main, "newer", return_value={"here": "0.9.1", "latest": "0.10.0"}):
            main.look_for_update(self.console, set())
        self.assertTrue(self.console.feed.update["accepted"])

    def test_a_yes_ends_the_world_for_it(self):
        self.post("/update")  # nothing was offered
        self.assertIsNone(self.console.updating)
        self.console.feed.offer({"here": "0.9.1", "latest": "0.10.0"})
        self.post("/update")
        self.assertEqual(self.console.updating, {"here": "0.9.1", "latest": "0.10.0"})
        self.assertTrue(self.console.feed.update["accepted"])

    def test_a_no_takes_the_offer_away(self):
        self.console.feed.offer({"here": "0.9.1", "latest": "0.10.0"})
        self.post("/later")
        self.assertIsNone(self.console.feed.update)
        self.assertIsNone(self.console.updating)


class RecordTest(unittest.TestCase):
    """ROLLOUT: the session as a rollout, from the page's switch to the folder."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "rollouts"
        scene = load_scene(None)
        body = load_body(scene.build, start=scene.start(None))
        for patcher in (mock.patch.object(main, "build_server"), mock.patch.object(main, "start_in_background"), mock.patch.object(main, "wait_for"), mock.patch("builtins.print"), mock.patch.object(main, "ROLLOUTS", self.root)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.console = main.Console({}, Path("unused"))
        self.console.scene, self.console.world = scene, World(body, Path(folder.name) / "motion.traj")
        self.console.feed.start(lambda: self.console.world.time)

    def switch(self, on: bool) -> None:
        self.console.commands.put(("record", on))
        self.console._obey()

    def test_on_then_off_leaves_one_folder_with_the_whole_chat(self):
        feed = self.console.feed
        feed.add({"type": "prompt", "text": "before", "model": "Opus", "effort": "low"})
        self.assertFalse(self.root.exists())  # off until switched on
        self.switch(True)
        self.switch(True)
        self.assertIsNotNone(feed.recording)
        self.console.world.advance(0.5)
        feed.add({"type": "text", "text": "after"})
        self.switch(False)
        self.assertIsNone(feed.recording)
        (folder,) = self.root.iterdir()
        self.assertEqual(feed.events[-1], {"type": "saved", "text": str(folder), "t": self.console.world.time})
        chat = (folder / "chat.jsonl").read_text()
        self.assertIn("before", chat)
        self.assertIn("after", chat)
        self.assertIsNone(self.console.world.rollout)

    def test_a_full_disk_ends_it_and_the_page_says_so(self):
        self.switch(True)
        self.console.world.rollout_error = "disk full"
        self.console._keep_chat()
        self.assertIsNone(self.console.feed.recording)
        self.assertIn("disk full", self.console.feed.events[-1]["text"])
        self.switch(True)  # and it can be tried again
        self.assertIsNotNone(self.console.feed.recording)
        self.switch(False)


if __name__ == "__main__":
    unittest.main()
