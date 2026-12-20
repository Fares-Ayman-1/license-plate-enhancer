# Checks one notes file for the Arabic code guide:
#   python docs/code-guide/check_notes.py docs/code-guide/notes/gui_1.json
# Every non-blank source line in the file's range must sit inside exactly one block
# and be explained by at least one line note of that block.
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def check(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    src = (ROOT / data["file"]).read_text(encoding="utf-8").splitlines()
    first, last = data["range"]
    problems = []
    if not 1 <= first <= last <= len(src):
        problems.append(f"range {first}-{last} is outside 1-{len(src)}")
    expect = first
    for b in data["blocks"]:
        tag = f"block {b['start']}-{b['end']} ({b.get('title', '')[:30]})"
        if b["start"] != expect:
            problems.append(f"{tag}: starts at {b['start']}, expected {expect} (blocks must be contiguous)")
        if b["end"] < b["start"]:
            problems.append(f"{tag}: end before start")
        expect = b["end"] + 1
        for key in ("title", "summary"):
            if not str(b.get(key, "")).strip():
                problems.append(f"{tag}: empty {key}")
        covered = set()
        for n in b["lines"]:
            if not n.get("text", "").strip():
                problems.append(f"{tag}: empty note at {n['from']}")
            if n["from"] < b["start"] or n["to"] > b["end"] or n["to"] < n["from"]:
                problems.append(f"{tag}: note {n['from']}-{n['to']} outside the block")
            covered.update(range(n["from"], n["to"] + 1))
        missing = [i for i in range(b["start"], b["end"] + 1) if src[i - 1].strip() and i not in covered]
        if missing:
            problems.append(f"{tag}: lines without a note: {missing}")
    if expect != last + 1:
        problems.append(f"blocks end at {expect - 1}, range ends at {last}")
    return problems


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    bad = 0
    for p in sys.argv[1:]:
        problems = check(p)
        bad += len(problems)
        print(f"{p}: {'OK' if not problems else str(len(problems)) + ' problem(s)'}")
        for x in problems:
            print("  -", x)
    sys.exit(1 if bad else 0)
