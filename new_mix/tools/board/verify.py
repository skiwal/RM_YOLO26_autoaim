"""Check saved benchmark invariants using the standard library. No rerun or model imports."""
import csv
import json
from pathlib import Path
import sys


def require(test, message):
    if not test:
        raise ValueError(message)


def verify(path):
    config = json.loads((path/"run.json").read_text(encoding="utf8"))["config"]
    with (path/"summary.csv").open(encoding="utf8") as f:
        summaries = list(csv.DictReader(f))
    cells = {(v,m) for v in config["versions"] for m in config["modes"]}
    require(len(summaries) == len(cells), "unexpected number of cells")
    for row in summaries:
        v,m = row["version"],row["mode"]
        cells.remove((v,m))
        p = path/(v+"_"+m)
        s = json.loads((p/"summary.json").read_text(encoding="utf8"))
        require(s["physical_camera_drops"] is None,"file replay cannot report physical camera drops")
        require(s["completed"] == int(row["completed"]),"inconsistent completed count")
        if not config["smoke"]:
            require(s["measured_s"] >= 120, "short sustained test")
        else:
            require(s["thermal_status"] == "smoke_only","smoke cannot be a thermal test")
        with (p/"frames.csv").open(encoding="utf8") as f:
            events = list(csv.DictReader(f))
        done = [e for e in events if e["status"]=="completed"]
        require(len(events)==s["submitted"] and len(done)==s["completed"], "submitted/completed")
        require(all(0 < float(e["dt_s"]) <= .2 for e in done),"invalid time step")
        require(len(set(e["slot"] for e in events)) == len(events), "duplicate slots")
        require(s["ontime"]+s["deadline_missed"]==len(done),"late frame accounting")
        require(sum(int(e["late"]) for e in done)==s["deadline_missed"],"deadline mismatch")
        require(sum(int(e["over_period"]) for e in done)==s["compute_over_period"],"compute mismatch")
        if m=="cached":
            require(s["scheduled"] is None and s["evicted"] is None,"unexpected pacing")
        else:
            require(s["scheduled"]==s["unserved_slots"]+len(events),"arrival slots")
            for k in ("expired_before","evicted"):
                require(s[k]==sum(e["status"]==k for e in events),k)
            require(s["expired_before"]+s["evicted"]+s["completed"]==len(events),"queue balance")
            require(s["expired_after"]==sum(int(e["expired_after"]) for e in done),"expired results")
        for stat in s["percentiles"].values():
            require(0 <= stat["p50"] <= stat["p95"] <= stat["p99"],"percentiles")
        if s["sensors"]["watts"]["mean"] is None:
            require(s["sensors"]["board_j"] is None, "unmeasured energy must be unknown")
        require(all(n==sum(int(e.get("count_"+key) or 0) for e in done)
                    for key,n in s.get("stage_counts",{}).items()),"stage counts")
    require(not cells,"missing cells")
    print(f"{path.name}: {len(summaries)} cells, accounting OK")


if __name__=="__main__":
    if not sys.argv[1:]:
        raise SystemExit("usage: python3 tools/board/verify.py RUN_DIR [RUN_DIR ...]")
    for root in sys.argv[1:]:
        verify(Path(root))
