"""One-off repair after two runner processes overlapped (2026-12-01 ~04:03-04:04 UTC).

Rebuilds run_log.json sessions from raw_events/*.jsonl, which are written by the
same process that wrote the matching reply file. Session IDs recorded in the old
log whose reply was overwritten by the overlapping runner are kept under
"superseded_overlap_sessions"; their reply text was not retained.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import run_first_five as runner

old = json.loads(runner.LOG_FILE.read_text(encoding="utf-8"))
plan = json.loads(runner.FIRST_FIVE_FILE.read_text(encoding="utf-8"))
jobs = {(j["scene_id"], j["context_level"]): j for j in plan["jobs"]}

sessions = []
for raw in sorted(runner.RAW_EVENTS.glob("*/*.jsonl")):
    level, scene = raw.parent.name, raw.stem
    job = jobs[(scene, level)]
    sid = init_model = result = None
    models = set()
    for line in raw.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "system" and e.get("subtype") == "init":
            sid, init_model = e.get("session_id"), e.get("model")
        elif e.get("type") == "assistant":
            models.add(e["message"].get("model"))
        elif e.get("type") == "result":
            result = e
    images = [*job["context_images"], job["target_image"]]
    reply = runner.reply_path(job)
    valid, error = runner.validate_reply(reply, job)
    if reply.read_text(encoding="utf-8") != (result or {}).get("result"):
        valid, error = False, "reply file does not match raw events"
    sessions.append({
        "context_level": level, "scene_id": scene, "session_id": sid,
        "init_model": init_model, "assistant_models": sorted(map(str, models)),
        "expected_images": runner.LEVEL_IMAGE_COUNTS[level], "attached_images": len(images),
        "attached_order": images, "target_attached_last": True,
        "reply_valid": valid, "validation_error": error,
        "result_subtype": result.get("subtype"), "stop_reason": result.get("stop_reason"),
        "usage": result.get("usage"), "cost_usd": result.get("total_cost_usd"),
        "reply_file": reply.relative_to(runner.ROOT).as_posix(),
        "raw_events_file": raw.relative_to(runner.ROOT).as_posix(),
        "completed_at": datetime.fromtimestamp(raw.stat().st_mtime, timezone.utc).isoformat(),
    })

kept = {s["session_id"] for s in sessions}
superseded = [
    {k: s.get(k) for k in ("scene_id", "context_level", "session_id", "reply_valid", "cost_usd", "completed_at")}
    for s in old["sessions"] if s.get("session_id") not in kept
]
order = {key: i for i, key in enumerate(jobs)}
sessions.sort(key=lambda s: order[(s["scene_id"], s["context_level"])])

new = {k: v for k, v in old.items() if k not in ("sessions", "failures")}
new.update(
    sessions=sessions,
    failures=[s for s in old["failures"]],
    superseded_overlap_sessions=superseded,
    overlap_note=(
        "Two runner processes ran concurrently for about one minute. The jobs listed in "
        "superseded_overlap_sessions were sampled twice; the reply kept is the one that finished "
        "last (timing, not content). Superseded reply text was overwritten and is not retained. "
        "Sessions killed mid-call when the overlap was stopped returned no reply and are not listed."
    ),
    valid_replies=sum(runner.validate_reply(runner.reply_path(j), j)[0] for j in jobs.values()),
    status="paused_after_overlap_repair",
    last_updated=datetime.now(timezone.utc).isoformat(),
)
new["remaining_jobs"] = len(jobs) - new["valid_replies"]
runner.save_json(runner.LOG_FILE, new)
print(f"kept {len(sessions)} sessions, superseded {len(superseded)}, valid {new['valid_replies']}/{len(jobs)}")
for s in superseded:
    print("  superseded:", s["context_level"], s["scene_id"], s["session_id"])
