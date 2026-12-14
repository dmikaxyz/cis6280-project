"""Per report: preset name, sample seed, mean boxes, mean agent_s per episode, and the worker count of its run.
    python tools/agent_s_table.py results/dev
Workers come from the run folder's run.log header (WORKERS=...) when there is one, else '?'."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tidy_results import name_of  # noqa: E402

for path in sorted(Path(sys.argv[1]).rglob("*.json")):
    if path.name == "params.json":
        continue
    try:
        r = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        continue
    if "config" not in r:
        continue
    eps = r.get("episodes") or r.get("results") or []
    log = path.parent / "run.log"
    m = re.search(r"WORKERS=(\d+)", log.read_text()) if log.exists() else None
    workers = m.group(1) if m else "?"
    summ = r.get("summary", {})
    boxes = summ.get("mean_max_placed")
    agent_s = summ.get("agent_s") or summ.get("mean_agent_s")
    if agent_s is None and eps:
        vals = [e.get("agent_s") for e in eps if isinstance(e, dict) and e.get("agent_s") is not None]
        agent_s = sum(vals) / len(vals) if vals else None
    print(f"{name_of(r['config']) or '?':10s} {path.parent.name[:40]:40s} {path.stem[-3:]:>4s} "
          f"boxes {boxes if boxes is None else round(boxes, 3)}  agent_s {agent_s if agent_s is None else round(agent_s, 1)}  workers {workers}")
