import unittest

from console.__main__ import MODELS, Feed
from kbench.agents import ClaudeCode, Report, agent_for


def translate(event: dict) -> list[dict]:
    return ClaudeCode("claude-opus-5-5").read(event, Report())


class TranslateTest(unittest.TestCase):
    def test_assistant_blocks(self):
        event = {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "x"},  # hidden thinking shows nothing
                    {"type": "thinking", "thinking": "bend the knees"},
                    {"type": "text", "text": "Squatting."},
                    {"type": "tool_use", "id": "t1", "name": "mcp__robot__look", "input": {"since": 2.0}},
                ]
            },
        }
        self.assertEqual(
            translate(event),
            [
                {"type": "thinking", "text": "bend the knees"},
                {"type": "text", "text": "Squatting."},
                {"type": "tool", "id": "t1", "name": "look", "input": {"since": 2.0}},
            ],
        )

    def test_tool_result_with_pictures(self):
        picture = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "abc"}}
        event = {
            "type": "user",
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "now 3.0 s."}, picture]},
                    {"type": "tool_result", "tool_use_id": "t2", "content": "refused", "is_error": True},
                ]
            },
        }
        self.assertEqual(
            translate(event),
            [
                {"type": "result", "id": "t1", "text": "now 3.0 s.", "images": ["abc"], "error": False},
                {"type": "result", "id": "t2", "text": "refused", "images": [], "error": True},
            ],
        )

    def test_other_events_show_nothing(self):
        self.assertEqual(translate({"type": "system", "subtype": "init"}), [])
        self.assertEqual(translate({"type": "user", "message": {"content": "hello"}}), [])


class FeedTest(unittest.TestCase):
    def test_a_new_world_starts_over_and_stamps_sim_time(self):
        feed = Feed()
        feed.start(lambda: 1.5)
        feed.add({"type": "prompt", "text": "Wave."})
        feed.set(agent="working", queued=1)
        feed.start(lambda: 0.0)
        feed.add({"type": "prompt", "text": "Squat."})
        self.assertEqual(feed.world, 2)
        self.assertEqual(feed.events, [{"type": "prompt", "text": "Squat.", "t": 0.0}])
        self.assertEqual(feed.status, {"agent": "idle", "queued": 0})


class ModelsTest(unittest.TestCase):
    def test_each_model_on_the_page_runs_in_the_agent_it_is_listed_under(self):
        names = {"claude": "claude-code", "codex": "codex", "agy": "antigravity"}
        for cli, family in MODELS.items():
            for model in family:
                self.assertEqual(agent_for(model).name, names[cli])


if __name__ == "__main__":
    unittest.main()
