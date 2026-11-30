#!/usr/bin/env python3
"""Mirror the testing feed (queue.json on the testing-feed branch) into Discord channels.

Run by .github/workflows/discord-mirror.yml. Each run posts the PRs new to the feed, edits the posts
whose text changed and deletes the posts of PRs that left it, were closed or merged, or no longer
need that GPU vendor. The feed decides everything; this script only keeps Discord in step with it.

Discord is reached through one webhook per channel: posting with ?wait=true returns the message id,
and the same webhook can edit and delete its own messages. A webhook cannot list a channel, so the
message ids are kept in a state file, saved after every Discord write (a run cut short forgets
nothing it posted). Standard library only.

    python3 scripts/discord_mirror.py sync --feed queue.json --state state.json [--closed-pr N]
    python3 scripts/discord_mirror.py remove-all --state state.json

Webhook URLs come from DISCORD_WEBHOOK_NVIDIA_PRS and DISCORD_WEBHOOK_AMD_PRS (required: without
both, nothing is done), DISCORD_WEBHOOK_ANY_PRS and DISCORD_WEBHOOK_READY_TO_MERGE (optional).
GITHUB_TOKEN is used read-only, to see which PRs were just closed (the feed can be minutes old).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

USER_AGENT = "xcl-discord-mirror"
VENDOR_NAMES = {"nvidia": "NVIDIA", "amd": "AMD"}
VENDOR_CHANNELS = {"nvidia": "nvidia-prs", "amd": "amd-prs"}   # queue PRs that need that GPU
ANY_CHANNEL = "any-prs"            # queue PRs that need a check but no particular GPU
READY_CHANNEL = "ready-to-merge"   # the feed's ready_to_merge list
# channel -> the environment variable with its webhook URL
WEBHOOK_ENV = {"nvidia-prs": "DISCORD_WEBHOOK_NVIDIA_PRS", "amd-prs": "DISCORD_WEBHOOK_AMD_PRS",
               ANY_CHANNEL: "DISCORD_WEBHOOK_ANY_PRS", READY_CHANNEL: "DISCORD_WEBHOOK_READY_TO_MERGE"}
REQUIRED_CHANNELS = list(VENDOR_CHANNELS.values())
MAX_POSTS_PER_RUN = 20     # flood guard (a first run has ~200 posts to make): the rest go out next runs
MISSING_RUNS_BEFORE_DELETE = 2   # a post goes once its PR is absent from this many runs in a row
TIME_BUDGET_SECONDS = 300  # no new Discord write after this, so the state is saved before the job timeout


def log(msg: str) -> None:
    print(msg, flush=True)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ================================================================ feed

def _item(it: dict) -> dict:
    n = int(it["number"])
    targets = it.get("gpu_targets") or []
    if not isinstance(targets, list):
        raise ValueError("gpu_targets is not a list")
    targets = [str(t).lower() for t in targets]
    return {
        "number": n,
        "gpu_targets": [t for t in targets if t in VENDOR_NAMES],
        "goal": it.get("goal"),
        "title": str(it.get("title") or f"PR #{n}"),
        "url": str(it.get("url") or ""),
        "author": str(it.get("author") or ""),
        "head_sha": str(it.get("head_sha") or ""),
        # which GPUs still need a test (gpu_targets keeps a vendor after its test is done)
        "needs": [v for v in ("nvidia", "amd") if it.get(f"needs_{v}") is True],
        "test_tier": it.get("test_tier") if isinstance(it.get("test_tier"), int) else None,
        "safe_checks": it.get("safe_checks"),
        "not_yet_checks": it.get("not_yet_checks"),
        "disagrees": it.get("disagrees") is True,
        "checked_by": [str(c) for c in (it.get("checked_by") or [])][:5],
        "red_flags": [str(f).strip() for f in (it.get("red_flags") or []) if str(f).strip()]
        if isinstance(it.get("red_flags"), list) else [],
        "triaged_by": str(it.get("triaged_by") or ""),
    }


def parse_feed(body: bytes) -> dict:
    """{"queue": {PR: item}, "ready": {PR: item}, "generated_at": str}. A malformed item is
    skipped; a malformed feed raises ValueError, so nothing is deleted on a bad publish."""
    data = json.loads(body)
    items = data.get("items") if isinstance(data, dict) else None
    ready = (data.get("ready_to_merge") if isinstance(data, dict) else None) or []
    if not isinstance(items, list) or not isinstance(ready, list):
        raise ValueError("the feed has no list of items")
    out: dict = {"queue": {}, "ready": {}, "generated_at": str(data.get("generated_at") or "")}
    for kind, lst in (("queue", items), ("ready", ready)):
        for it in lst:
            try:
                x = _item(it)
                out[kind][x["number"]] = x
            except (KeyError, TypeError, ValueError) as e:
                log(f"feed: skipped a malformed item ({e})")
    return out


# ================================================================ message

def escape(text: str) -> str:
    """Feed text comes from PR titles and AI notes on strangers' PRs: make it inert. No
    markdown, no masked links, no mention syntax (mentions are also turned off per message)."""
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"([\\`*_~|>\[\]<])", r"\\\1", text)
    return text.replace("@", "@\u200b")


def clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def safe_url(url: str, number: int) -> str:
    """Only a link to the PR on github.com; anything else becomes the canonical PR link."""
    if re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/pull/\d+", url or ""):
        return url
    return f"https://github.com/xcl-dev/xcl/pull/{number}"


COLORS = {"nvidia-prs": 0x76B900, "amd-prs": 0xED1C24, ANY_CHANNEL: 0x5865F2, READY_CHANNEL: 0x8957E5}
GH_LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
# what each tier asks of a tester (TESTING.md, "Choose the right test tier")
TIER_TEXT = {
    0: "review + tests, no game needed",
    1: "build + full test suite, no game needed",
    2: "full test suite + 60 s game run (needs a retail game)",
    3: "full test suite + game run + world-load/shader check (needs a retail game)",
}
GOAL_ISSUE = "https://github.com/xcl-dev/xcl/issues/1833"


def _field(name: str, value: str) -> dict:
    return {"name": name, "value": clip(value, 1024) or "-", "inline": True}


def gh_user_link(login: str) -> str:
    """[login](https://github.com/login), or the escaped plain name if it is not a GitHub login."""
    if GH_LOGIN.fullmatch(login):
        return f"[{login}](https://github.com/{login})"
    return escape(login)


def _author_line(item: dict) -> str | None:
    parts = []
    if GH_LOGIN.fullmatch(item["author"]):
        parts.append(f"by {gh_user_link(item['author'])}")
    if item.get("triaged_by"):
        parts.append(f"triaged by {escape(clip(item['triaged_by'], 100))}")
    return " · ".join(parts) or None


def _red_flags_text(item: dict) -> str:
    """The feed's red flags as a bullet list that fits one embed field (1024 chars)."""
    out = ""
    for f in item["red_flags"]:
        text = escape(clip(f, 300))
        line = "- " + ("\\" + text if text.startswith("#") else text) + "\n"   # no heading
        if len(out) + len(line) > 1024:
            break
        out += line
    return out.rstrip()


def _checks_text(item: dict) -> str:
    safe, not_yet = item["safe_checks"] or 0, item["not_yet_checks"] or 0
    who = ", ".join(gh_user_link(u) for u in item["checked_by"])
    done = " + ".join(VENDOR_NAMES[v] for v in ("nvidia", "amd")
                      if v in item["gpu_targets"] and v not in item["needs"])
    by = f"safe by {who}" + (f" ({done})" if done else "") if who else ""
    if item["disagrees"]:
        text = f"testers disagree ({safe} safe, {not_yet} not yet), a third opinion is needed"
    elif safe:
        text = f"{safe} of 2"
    elif not_yet:
        text = f"{not_yet} not yet"
    else:
        return "none yet"
    return text + (f" · {by}" if by else "")


def message(item: dict, kind: str, channel: str) -> dict:
    """The Discord embed for one PR in one channel."""
    n = item["number"]
    # number and title as one large heading line, then the PR link: plain text, easy to click and copy
    e: dict = {"color": COLORS.get(channel, 0x5865F2),
               "description": f"## #{n} {escape(clip(item['title'], 200))}\n### {safe_url(item['url'], n)}"}
    fields = []
    if kind == "queue":
        # only what a person needs to pick a PR; their agent finds the rest (TESTING.md)
        if item["test_tier"] in TIER_TEXT:
            fields.append({"name": "Test", "value": TIER_TEXT[item["test_tier"]], "inline": False})
        fields.append({"name": "Checks", "value": clip(_checks_text(item), 1024), "inline": False})
        if item["goal"] is True:
            fields.append({"name": "Priority", "inline": False,
                           "value": f"helps the world-load goal ([#1833]({GOAL_ISSUE}))"})
        if item["red_flags"]:
            fields.append({"name": "⚠️ Red flags", "value": _red_flags_text(item), "inline": False})
    else:
        # ready to merge: who checked it and on which commit
        if item["checked_by"]:
            fields.append(_field("2 Check", ", ".join(gh_user_link(u) for u in item["checked_by"])))
        if item["head_sha"]:
            fields.append(_field("Commit", f"`{re.sub(r'[^0-9a-fA-F]', '', item['head_sha'])[:10]}`"))
    if _author_line(item):
        # an embed footer cannot hold a link: a full-width field with a blank name instead
        fields.append({"name": "\u200b", "value": _author_line(item), "inline": False})
    e["fields"] = fields
    return e


def preview(e: dict) -> str:
    return "\n".join([e["description"], " · ".join(f"{f['name']}: {f['value']}" for f in e["fields"])])


def content_hash(e: dict) -> str:
    return hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()[:16]


# ================================================================ discord

class DiscordError(RuntimeError):
    pass


class MessageGone(DiscordError):
    pass


WEBHOOK_RE = re.compile(r"^https://(?:canary\.|ptb\.)?discord(?:app)?\.com/api/webhooks/\d+/[\w-]+$")
UNKNOWN_MESSAGE = 10008   # Discord's error code for a deleted message (10015: the webhook is gone)


class Webhook:
    """One channel's webhook. The URL is a secret: it never appears in logs or errors."""

    def __init__(self, channel: str, url: str):
        if not WEBHOOK_RE.match(url):
            raise SystemExit(f"{WEBHOOK_ENV[channel]} is not a Discord webhook URL")
        self.channel = channel
        self._url = url

    def __repr__(self) -> str:
        return f"Webhook({self.channel!r})"

    def _call(self, method: str, suffix: str, payload: dict | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        for attempt in range(5):
            req = urllib.request.Request(self._url + suffix, data=data, method=method, headers={
                "Content-Type": "application/json", "User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    body = r.read()
                    if r.headers.get("x-ratelimit-remaining") == "0":
                        time.sleep(min(float(r.headers.get("x-ratelimit-reset-after") or 1), 30))
                    return json.loads(body) if body else None
            except urllib.error.HTTPError as e:
                text = e.read()[:500]
                try:
                    err = json.loads(text)
                except ValueError:
                    err = None
                err = err if isinstance(err, dict) else {}
                if e.code == 429:
                    time.sleep(min(float(err.get("retry_after", 2)), 30) + 0.25)
                    continue
                if e.code == 404 and err.get("code") == UNKNOWN_MESSAGE:
                    raise MessageGone(f"{self.channel}: message not found") from None
                if e.code >= 500 and attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise DiscordError(f"{self.channel}: {method} HTTP {e.code} "
                                   f"{text[:200].decode(errors='replace')}") from None
            except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as e:
                # connection refused / dropped, timeout, half-read answer
                if attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise DiscordError(f"{self.channel}: Discord unreachable ({type(e).__name__})") from None
        raise DiscordError(f"{self.channel}: rate limited for too long")

    @staticmethod
    def _payload(embed: dict) -> dict:
        return {"content": "", "embeds": [embed], "allowed_mentions": {"parse": []}, "flags": 0}

    def post(self, embed: dict) -> str:
        return str(self._call("POST", "?wait=true", self._payload(embed))["id"])

    def edit(self, mid: str, embed: dict) -> None:
        self._call("PATCH", f"/messages/{int(mid)}", self._payload(embed))

    def delete(self, mid: str) -> None:
        self._call("DELETE", f"/messages/{int(mid)}")


def load_webhooks() -> dict[str, Webhook] | None:
    """{channel: Webhook} for each channel with a webhook; None if a required one is missing."""
    urls = {c: os.environ.get(v, "").strip() for c, v in WEBHOOK_ENV.items()}
    if not all(urls[c] for c in REQUIRED_CHANNELS):
        return None
    return {c: Webhook(c, u) for c, u in urls.items() if u}


# ================================================================ state

class State:
    """posts: {"<PR>/<channel>": {"id", "hash", "posted_at", "missing_runs"}},
    closed: {"<PR>": closed_at} for PRs closed since the feed was built, closed_etag."""

    def __init__(self, path: Path, dry: bool, before_first_write: str | None = None):
        self.path, self.dry, self._before_first_write = path, dry, before_first_write
        self.data = json.loads(path.read_text()) if path.exists() and path.stat().st_size else {}
        self.data.setdefault("posts", {})
        self.data.setdefault("closed", {})

    @property
    def posts(self) -> dict:
        return self.data["posts"]

    def writing(self) -> None:
        """Called before each Discord write. The first time, run the --before-first-write command
        (the workflow pushes an empty commit to the state branch): if the state cannot be saved,
        nothing is written to Discord, so a broken save can never post the same PR run after run."""
        if self._before_first_write:
            command, self._before_first_write = self._before_first_write, None
            if subprocess.run(command, shell=True).returncode != 0:
                raise SystemExit("the state branch cannot be written: nothing posted")

    def save(self) -> None:
        if self.dry:
            return
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, self.path)


def recently_closed(repo: str, st: State) -> dict[str, str]:
    """{PR: closed_at} of the repo's 30 most recently updated closed PRs (read-only). "Not
    modified" answers cost no rate limit. On any error: {} (the feed drops closed PRs too, a few
    minutes later)."""
    if not os.environ.get("GITHUB_TOKEN"):
        return {}
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    headers = {"User-Agent": USER_AGENT, "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
               "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if st.data.get("closed_etag"):
        headers["If-None-Match"] = st.data["closed_etag"]
    req = urllib.request.Request(f"{api}/repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page=30",
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            pulls, st.data["closed_etag"] = json.loads(r.read()), r.headers.get("ETag")
    except urllib.error.HTTPError as e:
        if e.code != 304:
            log(f"closed PRs not read: HTTP {e.code}")
        return {}
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as e:
        log(f"closed PRs not read: {e}")
        return {}
    return {str(p["number"]): str(p.get("closed_at") or now()) for p in pulls}


# ================================================================ sync

def sync(feed_path: Path, st: State, hooks: dict[str, Webhook], dry: bool, closed_now: dict[str, str]) -> int:
    """Post / edit / delete to match the feed. Returns the number of Discord writes that failed."""
    start = time.monotonic()
    if not feed_path.exists():
        log("feed not published: nothing to do")
        return 0
    feed = parse_feed(feed_path.read_bytes())

    # PRs closed on GitHub since the feed was built: the feed still lists them, keep them off.
    # Forgotten once the feed no longer lists the PR, or was built after the closing (then it was
    # reopened: the feed only lists open PRs).
    closed = st.data["closed"]
    closed.update(closed_now)
    just_closed = set(closed_now)
    listed = {str(n) for n in feed["queue"]} | {str(n) for n in feed["ready"]}
    for n in list(closed):
        if n not in listed or (feed["generated_at"] and feed["generated_at"] > closed[n]):
            del closed[n]
    for kind in ("queue", "ready"):
        for n in [n for n in feed[kind] if str(n) in closed]:
            del feed[kind][n]

    # what should be posted: "<PR>/<channel>" -> (item, kind)
    wanted: dict[str, tuple[dict, str]] = {}
    for n, it in feed["queue"].items():
        for ch in ([VENDOR_CHANNELS[v] for v in it["needs"]] or [ANY_CHANNEL]):
            if ch in hooks:
                wanted[f"{n}/{ch}"] = (it, "queue")
    if READY_CHANNEL in hooks:
        for n, it in feed["ready"].items():
            wanted[f"{n}/{READY_CHANNEL}"] = (it, "ready")
    log(f"feed of {feed['generated_at']}: {len(feed['queue'])} to test, {len(feed['ready'])} ready, "
        f"{len(wanted)} post(s) wanted, {len(st.posts)} live{' (dry run)' if dry else ''}")

    failed = 0

    def write(what: str, do) -> bool:
        """Run one Discord write `do()`; False if it failed or the time budget is used up."""
        nonlocal failed
        if time.monotonic() - start > TIME_BUDGET_SECONDS:
            return False
        log(("WOULD " + what) if dry else what)
        if dry:
            return False
        st.writing()
        try:
            do()
            return True
        except MessageGone:
            raise
        except DiscordError as e:
            log(f"  failed: {e}")
            failed += 1
            return False

    def gone(key: str) -> None:
        del st.posts[key]
        st.save()

    # 1. delete posts no longer wanted: at once if the PR was closed, otherwise once it has been
    #    missing for a few runs in a row (a broken or half-made feed must not wipe the channels)
    for key in sorted(st.posts, key=lambda k: int(k.split("/")[0])):
        p, (n, ch) = st.posts[key], key.split("/")
        if key in wanted:
            p["missing_runs"] = 0
            continue
        p["missing_runs"] = p.get("missing_runs", 0) + 1
        shut = n in closed or n in just_closed
        if not shut and p["missing_runs"] < MISSING_RUNS_BEFORE_DELETE:
            log(f"{key}: left the feed, deleting next run if still gone")
            continue
        if ch not in hooks:   # a channel whose webhook was removed: just forget the post
            gone(key)
            continue
        try:
            if write(f"delete #{n} from {ch}" + (": closed or merged" if shut else ""),
                     lambda: hooks[ch].delete(p["id"])):
                gone(key)
        except MessageGone:
            gone(key)
    st.save()

    # 2. edit live posts whose text changed
    for key, (it, kind) in wanted.items():
        p, ch = st.posts.get(key), key.split("/")[1]
        if not p:
            continue
        text = message(it, kind, ch)
        h = content_hash(text)
        if p.get("hash") == h:
            continue
        try:
            if write(f"edit #{key.replace('/', ' in ')}", lambda: hooks[ch].edit(p["id"], text)):
                p["hash"] = h
                st.save()
        except MessageGone:
            gone(key)   # deleted by hand in Discord: posted again below

    # 3. post what is wanted and not live yet, oldest PR first, at most MAX_POSTS_PER_RUN
    todo = sorted((k for k in wanted if k not in st.posts), key=lambda k: int(k.split("/")[0]))
    for key in todo[:MAX_POSTS_PER_RUN]:
        n, ch = key.split("/")
        text = message(*wanted[key], ch)
        mid = []
        if write(f"post #{n} to {ch}:\n    " + preview(text).replace("\n", "\n    "),
                 lambda: mid.append(hooks[ch].post(text))):
            st.posts[key] = {"id": mid[0], "hash": content_hash(text), "posted_at": now(), "missing_runs": 0}
            st.save()
    if len(todo) > MAX_POSTS_PER_RUN:
        log(f"{len(todo) - MAX_POSTS_PER_RUN} post(s) held back by the flood guard, they go out next runs")
    if time.monotonic() - start > TIME_BUDGET_SECONDS:
        log("time budget used up: the rest is done next run")
    st.save()
    return failed


def remove_all(st: State, hooks: dict[str, Webhook], dry: bool) -> int:
    """Delete every message the mirror posted."""
    failed = 0
    for key in sorted(st.posts):
        n, ch = key.split("/")
        log(f"{'WOULD DELETE' if dry else 'delete'} #{n} from {ch}")
        if dry:
            continue
        try:
            if ch in hooks:
                st.writing()
                hooks[ch].delete(st.posts[key]["id"])
        except MessageGone:
            pass
        except DiscordError as e:
            log(f"  failed: {e}")
            failed += 1
            continue
        del st.posts[key]
        st.save()
    return failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["sync", "remove-all"])
    ap.add_argument("--feed", type=Path, help="queue.json (sync)")
    ap.add_argument("--state", type=Path, required=True, help="state file, read and written")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "xcl-dev/xcl"))
    ap.add_argument("--closed-pr", type=int, help="a PR just closed or merged (its posts go at once)")
    ap.add_argument("--closed-at", default="", help="when --closed-pr was closed")
    ap.add_argument("--before-first-write", help="shell command run before the first Discord write; "
                    "if it fails, nothing is written")
    ap.add_argument("--dry-run", action="store_true", help="print what it would do; change nothing")
    a = ap.parse_args(argv)
    hooks = load_webhooks()
    if hooks is None:
        log("no webhook for " + " / ".join(WEBHOOK_ENV[c] for c in REQUIRED_CHANNELS) + ": nothing to do")
        return 0
    st = State(a.state, a.dry_run, a.before_first_write)
    if a.command == "remove-all":
        return 1 if remove_all(st, hooks, a.dry_run) else 0
    if a.feed is None:
        ap.error("sync needs --feed")
    closed_now = recently_closed(a.repo, st)
    if a.closed_pr:
        closed_now[str(a.closed_pr)] = a.closed_at or now()
    return 1 if sync(a.feed, st, hooks, a.dry_run, closed_now) else 0


if __name__ == "__main__":
    sys.exit(main())
