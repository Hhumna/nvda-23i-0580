import datetime
import json
import pathlib
import sys

p = pathlib.Path("prompts.jsonl")
n = sum(1 for _ in p.open(encoding="utf-8")) + 1 if p.exists() else 1
rec = {
    "id": f"P{n:03d}",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "tool": "Claude (chat)",
    "task": sys.argv[1],
    "prompt": sys.argv[2],
    "response": sys.argv[3],
    "parent_id": sys.argv[4] if len(sys.argv) > 4 else None,
    "decision": "",
    "verification": "",
    "evidence_ref": "",
}
with p.open("a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("logged", rec["id"])
