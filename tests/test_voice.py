"""Run with: .venv/bin/python -m unittest discover tests"""

import shutil
import unittest
from unittest import mock

from kstack.voice import DEFAULT_VOICE, Voice, voices


class VoiceTest(unittest.TestCase):
    def test_with_no_name_it_is_silent(self):
        with mock.patch("subprocess.Popen") as popen:
            Voice(None)("hello")
        popen.assert_not_called()

    def test_a_new_line_cuts_off_the_last(self):
        with mock.patch("subprocess.Popen") as popen:
            mouth = Voice("Daniel")
            mouth("one")
            first = popen.return_value
            first.poll.return_value = None  # still speaking
            mouth("two")
        first.terminate.assert_called_once()
        self.assertEqual(popen.call_args.args[0], ["say", "-v", "Daniel", "two"])

    @unittest.skipUnless(shutil.which("say"), "macOS only")
    def test_the_default_voice_comes_with_macos(self):
        self.assertIn(DEFAULT_VOICE, voices())
        self.assertIn("Eddy (English (UK))", voices())  # names with spaces, as say -v takes them
