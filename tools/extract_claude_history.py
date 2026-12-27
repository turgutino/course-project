"""Extract the Claude session history of THIS project into a readable, re-runnable digest.

Why: the project rule is "nothing may exist only in chat" (AUTONOMY.md rule 8), but the chat
transcript itself is a 29 MB jsonl outside the project folder. This script makes the history
reproducible and auditable from inside the project.

What it does
  1. Reads the Claude Code transcript(s) for this project.
  2. Keeps the real user messages (drops tool results, AUTONOMY TICK cron prompts and
     <task-notification> noise), pairs each with the following assistant reply.
  3. Writes a Markdown digest grouped by day, with a per-day index at the top.
  4. Extracts embedded base64 images (screenshots) to a folder, because Claude Code deletes the
     temporary files under %LOCALAPPDATA%\\Temp\\claude\\... while the base64 stays in the jsonl.

Usage (from the project root, Windows):
    python tools/extract_claude_history.py
    python tools/extract_claude_history.py --transcript "<path to .jsonl>" --out CLAUDE_CURRENT_HISTORY_DIGEST.md

The original CLAUDE_HISTORY_DIGEST.md and transcript_images/ are preserved. The current
digest is a separate record; it cannot reconstruct absent historical raw transcripts.

Re-run it whenever new sessions have happened; the output is regenerated from scratch and is
therefore always current. Never edit the generated file by hand.
"""
import argparse
import base64
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_PROFILE_KEY = re.sub(r"[^A-Za-z0-9]", "-", PROJECT_ROOT)
DEFAULT_TRANSCRIPT_DIR = os.path.join(
    os.path.expanduser("~"), ".claude", "projects", PROJECT_PROFILE_KEY
)

SKIP_PREFIXES = ("AUTONOMY TICK", "<task-notification>")
ASSISTANT_CHARS = 700  # keep the digest readable; the raw jsonl keeps everything

# Claude Code stores an image twice: once as an image block, once as a text placeholder with the
# temporary file path. The placeholder turn must not become a separate entry, otherwise the
# assistant reply is attached to the placeholder instead of to the real message.
IMAGE_PLACEHOLDER = re.compile(r"^(\[Image: source: .*\]\s*)+$", re.S)


def is_tool_result(entry):
    content = (entry.get("message") or {}).get("content")
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "tool_result" for b in content
    )


def text_of(entry):
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def images_of(entry):
    """Returns [(media_type, bytes)] for every base64 image in one entry."""
    out = []
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "image":
                continue
            source = block.get("source") or {}
            if source.get("type") == "base64" and source.get("data"):
                out.append((source.get("media_type", "image/png"), base64.b64decode(source["data"])))
    return out


def load_entries(paths):
    entries = []
    for path in paths:
        with open(path, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    entries.sort(key=lambda e: e.get("timestamp") or "")
    return entries


def build_turns(entries):
    """Groups the transcript into (timestamp, user_text, [assistant_texts], [images])."""
    turns = []
    current = None
    for entry in entries:
        kind = entry.get("type")
        stamp = entry.get("timestamp") or ""
        if kind == "user":
            if is_tool_result(entry):
                continue
            text = text_of(entry).strip()
            imgs = images_of(entry)
            if text.startswith(SKIP_PREFIXES):
                continue
            # a bare placeholder for an image already captured on the previous turn: keep the
            # current turn open so the assistant reply still lands on the real message
            if not imgs and IMAGE_PLACEHOLDER.match(text):
                continue
            if not text and not imgs:
                continue
            current = {"ts": stamp, "user": text, "assistant": [], "images": imgs}
            turns.append(current)
        elif kind == "assistant" and current is not None:
            text = text_of(entry).strip()
            if text:
                current["assistant"].append(text)
    return turns


def write_digest(turns, out_path, source_paths):
    per_day = Counter(t["ts"][:10] for t in turns)
    lines = []
    lines.append("# Claude session history — generated digest\n")
    lines.append(
        "Generated by `tools/extract_claude_history.py`. **Do not edit by hand** — re-run the "
        "script after every session so the record stays current.\n"
    )
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ")
    lines.append(f"Sources: {len(source_paths)} transcript file(s)")
    for p in source_paths:
        lines.append(f"- `{p}`")
    lines.append("")
    lines.append(
        "Kept: every real user message (verbatim) and the following assistant reply, truncated "
        f"to {ASSISTANT_CHARS} characters. Dropped: tool results, `AUTONOMY TICK` cron prompts, "
        "`<task-notification>` noise. The raw transcript keeps everything.\n"
    )
    lines.append(f"Turns: **{len(turns)}** across **{len(per_day)}** days.\n")
    lines.append("## Index by day\n")
    lines.append("| Day | Turns |")
    lines.append("|---|---|")
    for day in sorted(per_day):
        lines.append(f"| {day} | {per_day[day]} |")
    lines.append("")

    by_day = defaultdict(list)
    for turn in turns:
        by_day[turn["ts"][:10]].append(turn)

    for day in sorted(by_day):
        lines.append(f"\n---\n\n## {day}\n")
        for turn in by_day[day]:
            stamp = turn["ts"][11:16]
            lines.append(f"### [{stamp}] user\n")
            body = turn["user"] or "_(image only)_"
            lines.append(body + "\n")
            if turn["images"]:
                lines.append(f"_{len(turn['images'])} image(s) — see transcript_images/_\n")
            if turn["assistant"]:
                joined = "\n\n".join(turn["assistant"])
                if len(joined) > ASSISTANT_CHARS:
                    joined = joined[:ASSISTANT_CHARS].rstrip() + " […]"
                lines.append("**assistant:** " + joined.replace("\n", "\n> ") + "\n")
            else:
                lines.append("**assistant:** _(no text reply)_\n")

    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return len(turns), per_day


def write_images(turns, images_dir):
    os.makedirs(images_dir, exist_ok=True)
    written = []
    n = 0
    for turn in turns:
        for media, data in turn["images"]:
            n += 1
            ext = ".png" if "png" in media else (".jpg" if "jpeg" in media or "jpg" in media else ".bin")
            day = turn["ts"][:10] or "unknown"
            stamp = turn["ts"][11:19].replace(":", "")
            path = os.path.join(images_dir, f"{day}_{stamp}_{n:02d}{ext}")
            with open(path, "wb") as handle:
                handle.write(data)
            written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcript", default=None, help="one .jsonl file (default: all in the project dir)")
    parser.add_argument("--out", default="CLAUDE_CURRENT_HISTORY_DIGEST.md")
    parser.add_argument("--images-dir", default="recovery/current_transcript_images")
    args = parser.parse_args()
    historical_digest = os.path.normcase(os.path.join(PROJECT_ROOT, "CLAUDE_HISTORY_DIGEST.md"))
    if os.path.normcase(os.path.abspath(args.out)) == historical_digest:
        parser.error("Preserve the historical digest: choose a separate --out file.")

    if args.transcript:
        paths = [args.transcript]
    else:
        paths = sorted(
            os.path.join(DEFAULT_TRANSCRIPT_DIR, f)
            for f in os.listdir(DEFAULT_TRANSCRIPT_DIR)
            if f.endswith(".jsonl")
        )
    missing = [p for p in paths if not os.path.exists(p)]
    if missing or not paths:
        sys.exit(f"transcript not found: {missing or DEFAULT_TRANSCRIPT_DIR}")

    entries = load_entries(paths)
    turns = build_turns(entries)
    total, per_day = write_digest(turns, args.out, paths)
    images = write_images(turns, args.images_dir)

    print(f"entries read     : {len(entries)}")
    print(f"turns written    : {total}")
    print(f"days             : {len(per_day)}")
    print(f"images extracted : {len(images)} -> {args.images_dir}/")
    print(f"digest           : {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
