"""Unit tests for scripts/discord_mirror.py, against a fake Discord (no network)."""
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import discord_mirror as dm

HOOK = "https://discord.com/api/webhooks/1/tok-"
ENV = {"DISCORD_WEBHOOK_NVIDIA_PRS": HOOK + "nv", "DISCORD_WEBHOOK_AMD_PRS": HOOK + "amd",
       "DISCORD_WEBHOOK_READY_TO_MERGE": HOOK + "ready"}


class FakeDiscord:
    """Stands in for urllib.request.urlopen: keeps messages per webhook; `fail` maps a method to
    a list of errors to raise on its next calls."""

    def __init__(self):
        self.messages, self.calls, self.fail, self.next_id = {}, [], {}, 100

    def __call__(self, req, timeout=None):
        method, url = req.get_method(), req.full_url
        self.calls.append(method)
        if self.fail.get(method):
            raise self.fail[method].pop(0)
        hook, _, rest = url.partition("/messages/")
        hook = hook.split("?")[0]
        if method == "POST":
            self.next_id += 1
            self.messages[str(self.next_id)] = (hook, json.loads(req.data))
            return self._answer({"id": str(self.next_id)})
        if rest not in self.messages or self.messages[rest][0] != hook:
            raise http_error(404, {"code": 10008, "message": "Unknown Message"})
        if method == "DELETE":
            del self.messages[rest]
        else:
            self.messages[rest] = (hook, json.loads(req.data))
        return self._answer(None)

    @staticmethod
    def _answer(body):
        r = mock.MagicMock()
        r.__enter__.return_value = r
        r.read.return_value = json.dumps(body).encode() if body else b""
        r.headers = {}
        return r

    def titles(self):
        return sorted(m["embeds"][0]["description"].split("\n")[0] for _, m in self.messages.values())


def http_error(code, body):
    return urllib.error.HTTPError("https://discord.com", code, "", {}, io.BytesIO(json.dumps(body).encode()))


def item(n, title="t", nvidia=True, amd=True):
    return {"number": n, "title": title, "author": "someone", "needs_nvidia": nvidia, "needs_amd": amd,
            "gpu_targets": ["nvidia", "amd"], "test_tier": 1, "safe_checks": 0}


class MirrorTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.discord = FakeDiscord()
        for p in (mock.patch.dict(os.environ, ENV, clear=True),
                  mock.patch("urllib.request.urlopen", self.discord), mock.patch("time.sleep")):
            p.start()
            self.addCleanup(p.stop)

    def run_once(self, items, ready=(), generated="2026-11-29T10:00:00Z", **kw):
        feed = self.dir / "queue.json"
        feed.write_text(json.dumps({"generated_at": generated, "items": list(items), "ready_to_merge": list(ready)}))
        st = dm.State(self.dir / "state.json", False, kw.pop("before_first_write", None))
        return dm.sync(feed, st, dm.load_webhooks(), False, kw.pop("closed_now", {}))

    def saved(self):
        return json.loads((self.dir / "state.json").read_text())["posts"]

    def test_posts_edits_and_deletes_after_two_runs(self):
        self.run_once([item(1), item(2, nvidia=False)], ready=[{"number": 3, "title": "r"}])
        self.assertEqual(sorted(self.saved()), ["1/amd-prs", "1/nvidia-prs", "2/amd-prs", "3/ready-to-merge"])
        self.run_once([item(1, title="new"), item(2, nvidia=False)])
        self.assertIn("## #1 new", self.discord.titles())
        self.assertIn("3/ready-to-merge", self.saved())   # missing once: kept
        self.run_once([item(1, title="new"), item(2, nvidia=False)])
        self.assertNotIn("3/ready-to-merge", self.saved())
        self.assertEqual(len(self.discord.messages), 3)

    def test_closed_pr_goes_at_once_and_stays_off_until_the_feed_lists_it_again(self):
        self.run_once([item(1), item(2)])
        self.run_once([item(1), item(2)], closed_now={"1": "2026-11-29T10:01:00Z"})
        self.assertEqual(sorted(self.saved()), ["2/amd-prs", "2/nvidia-prs"])
        self.run_once([item(1), item(2)])   # feed built before the closing: still off
        self.assertEqual(len(self.discord.messages), 2)
        self.run_once([item(1), item(2)], generated="2026-11-29T10:05:00Z")   # reopened
        self.assertEqual(len(self.discord.messages), 4)

    def test_message_deleted_by_hand_is_posted_again(self):
        self.run_once([item(1, amd=False)])
        self.discord.messages.clear()
        self.run_once([item(1, title="changed", amd=False)])
        self.assertEqual(self.discord.titles(), ["## #1 changed"])

    def test_deleted_webhook_keeps_the_posts(self):
        self.run_once([item(1, amd=False)])
        self.discord.fail["PATCH"] = [http_error(404, {"code": 10015, "message": "Unknown Webhook"})]
        self.assertEqual(self.run_once([item(1, title="changed", amd=False)]), 1)
        self.assertIn("1/nvidia-prs", self.saved())
        self.assertEqual(self.discord.calls.count("POST"), 1)

    def test_a_run_killed_midway_forgets_nothing_it_posted(self):
        real = self.discord.__call__

        def killed_on_second_post(req, timeout=None):
            if req.get_method() == "POST" and self.discord.messages:
                raise KeyboardInterrupt   # the job is killed
            return real(req, timeout)
        with mock.patch("urllib.request.urlopen", killed_on_second_post), self.assertRaises(KeyboardInterrupt):
            self.run_once([item(1)])
        self.assertEqual(len(self.saved()), 1)   # on disk although the run never ended

    def test_rate_limits_and_dropped_connections_are_retried(self):
        self.discord.fail["POST"] = [http_error(429, {"retry_after": 1.5}), ConnectionResetError("dropped"),
                                     TimeoutError("read"), http_error(502, {})]
        self.assertEqual(self.run_once([item(1, amd=False)]), 0)
        self.assertEqual(len(self.discord.messages), 1)

    def test_nothing_is_written_when_the_state_cannot_be_saved(self):
        with self.assertRaises(SystemExit):
            self.run_once([item(1)], before_first_write="exit 1")
        self.assertEqual(self.discord.calls, [])

    def test_flood_guard(self):
        self.run_once([item(n, amd=False) for n in range(1, 31)])
        self.assertEqual(len(self.discord.messages), dm.MAX_POSTS_PER_RUN)

    def test_without_the_required_webhooks_nothing_happens(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(dm.main(["sync", "--feed", "x", "--state", str(self.dir / "s.json")]), 0)
        self.assertFalse((self.dir / "s.json").exists())

    def test_feed_text_is_inert(self):
        e = dm.message(dm._item({"number": 5, "title": "@everyone **[x](https://evil)**", "url": "https://evil/pull/5",
                                 "red_flags": ["# big", "<@123>"]}), "queue", "any-prs")
        self.assertNotIn("@everyone", e["description"])
        self.assertIn("https://github.com/xcl-dev/xcl/pull/5", e["description"])
        self.assertIn("\\[x\\]", e["description"])
        flags = next(f["value"] for f in e["fields"] if "Red flags" in f["name"])
        self.assertTrue(flags.startswith("- \\#") and "<@1" not in flags)


if __name__ == "__main__":
    unittest.main()
