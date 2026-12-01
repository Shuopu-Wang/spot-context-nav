"""Run the first five planned scenes at all three context levels on Claude Fable 5.2.

Each job is a fresh, tool-less Claude Code print session pinned to
claude-fable-5-2. The combined prompt and the planned images are sent as one
user message (text first, context images in plan order, target last) through
stream-json input, so the evaluator sees only the planned attachments.
Resumable: jobs with a valid saved reply are skipped. Invalid replies are kept
verbatim and not retried.
"""

from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
PLAN_FILE = RUN / "job_plan.json"
FIRST_FIVE_FILE = RUN / "first_five_job_plan.json"
LOG_FILE = RUN / "run_log.json"
MODEL = "claude-fable-5-2"
EFFORT = "high"
SYSTEM_PROMPT = "You are a careful visual evaluator."
RESULTS = RUN / MODEL
RAW_EVENTS = RESULTS / "raw_events"
LEVEL_IMAGE_COUNTS = {"no_context": 1, "medium_context": 6, "high_context": 11}
LIMIT_MARKERS = ("usage limit", "rate limit", "quota", "credit balance", "limit reached", "overloaded")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json(path: Path, data) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_reply(path: Path, job: dict) -> tuple[bool, str | None]:
    try:
        reply = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        return False, f"expected one JSON object: {error}"
    if not isinstance(reply, dict):
        return False, "expected one JSON object"
    decision = reply.get("decision")
    if decision == "wait":
        if "points" in reply:
            return False, "wait must omit points"
        return True, None
    if decision != "path":
        return False, "decision must be path or wait"
    points = reply.get("points")
    if not isinstance(points, list) or not 2 <= len(points) <= 60:
        return False, "path needs 2-60 points"
    for point in points:
        if not isinstance(point, list) or len(point) != 2 or not all(
            type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in point
        ):
            return False, "each point must be a numeric [x, y] pair in [0, 1]"
    if points[0] != job["start"]:
        return False, f"first point must equal start {job['start']}"
    if points[-1] != job["goal"]:
        return False, f"last point must equal goal {job['goal']}"
    return True, None


def reply_path(job: dict) -> Path:
    return RESULTS / job["context_level"] / f"{job['scene_id']}.txt"


def build_message(job: dict) -> tuple[str, list[str]]:
    base_prompt = (RUN / job["prompt_file"]).read_text(encoding="utf-8-sig").rstrip()
    combined = base_prompt + "\n\n" + job["prompt_suffix"]
    images = [*job["context_images"], job["target_image"]]
    expected = LEVEL_IMAGE_COUNTS[job["context_level"]]
    if len(images) != expected or images[-1] != job["target_image"]:
        raise ValueError(f"planned {len(images)} images, expected {expected} with target last")
    content = [{"type": "text", "text": combined}]
    for rel in images:
        path = ROOT / rel
        media = {".png": "image/png", ".webp": "image/webp"}.get(path.suffix.lower(), "image/jpeg")
        content.append({"type": "image", "source": {
            "type": "base64", "media_type": media,
            "data": base64.b64encode(path.read_bytes()).decode("ascii")}})
    message = {"type": "user", "message": {"role": "user", "content": content}}
    return json.dumps(message), images


def run_job(job: dict, workdir: Path) -> dict:
    message, images = build_message(job)
    command = [
        "claude", "-p", "--model", MODEL, "--effort", EFFORT,
        "--tools", "", "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
        "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        "--system-prompt", SYSTEM_PROMPT,
    ]
    completed = subprocess.run(
        command, input=message + "\n", cwd=workdir, capture_output=True,
        text=True, encoding="utf-8", errors="replace", check=False,
    )
    raw_file = RAW_EVENTS / job["context_level"] / f"{job['scene_id']}.jsonl"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file.write_text(completed.stdout, encoding="utf-8")

    session_id = init_model = result = None
    assistant_models: set[str] = set()
    for line in completed.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "system" and event.get("subtype") == "init":
            session_id, init_model = event.get("session_id"), event.get("model")
        elif event.get("type") == "assistant":
            assistant_models.add(event.get("message", {}).get("model"))
        elif event.get("type") == "result":
            result = event

    destination = reply_path(job)
    destination.parent.mkdir(parents=True, exist_ok=True)
    reply_text = result.get("result") if result else None
    if isinstance(reply_text, str):
        destination.write_text(reply_text, encoding="utf-8")  # raw reply, unaltered

    model_ok = init_model == MODEL and assistant_models == {MODEL}
    if reply_text is None:
        valid, error = False, "no result event / empty reply"
    elif not model_ok:
        valid, error = False, f"model mismatch: init={init_model} assistant={sorted(map(str, assistant_models))}"
    else:
        valid, error = validate_reply(destination, job)
    diagnostics = (completed.stdout[-1500:] + "\n" + completed.stderr).casefold()
    return {
        "context_level": job["context_level"],
        "scene_id": job["scene_id"],
        "session_id": session_id,
        "init_model": init_model,
        "assistant_models": sorted(map(str, assistant_models)),
        "expected_images": LEVEL_IMAGE_COUNTS[job["context_level"]],
        "attached_images": len(images),
        "attached_order": images,
        "target_attached_last": images[-1] == job["target_image"],
        "reply_valid": valid,
        "validation_error": error,
        "exit_code": completed.returncode,
        "result_subtype": result.get("subtype") if result else None,
        "stop_reason": result.get("stop_reason") if result else None,
        "usage": result.get("usage") if result else None,
        "cost_usd": result.get("total_cost_usd") if result else None,
        "reply_file": destination.relative_to(ROOT).as_posix(),
        "raw_events_file": raw_file.relative_to(ROOT).as_posix(),
        "usage_limit": any(m in diagnostics for m in LIMIT_MARKERS) and not valid,
        "stderr_tail": completed.stderr[-1000:] or None,
        "completed_at": now(),
    }


def main() -> int:
    plan = json.loads(PLAN_FILE.read_text(encoding="utf-8-sig"))
    scenes = list(dict.fromkeys(job["scene_id"] for job in plan["jobs"]))[:5]
    jobs = [job for job in plan["jobs"] if job["scene_id"] in scenes]
    save_json(FIRST_FIVE_FILE, {"config": plan["config"], "jobs": jobs})

    log = json.loads(LOG_FILE.read_text(encoding="utf-8")) if LOG_FILE.exists() else {
        "model_id": MODEL,
        "effort": EFFORT,
        "system_prompt": SYSTEM_PROMPT,
        "backend": "Claude Code CLI print mode, fresh session per job, tools disabled, "
                   "safe mode, no session persistence, images sent as base64 content blocks via stream-json input",
        "fallback_model": None,
        "mode": "first_five",
        "planned_scenes": len(scenes),
        "planned_jobs": len(jobs),
        "plan_source": "output/job_plan.json (copied unchanged)",
        "sessions": [],
        "failures": [],
        "started_at": now(),
    }
    log["status"] = "running"
    save_json(LOG_FILE, log)

    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(scenes)  # optional: first N scenes only
    with tempfile.TemporaryDirectory(prefix="fable_eval_") as workdir:
        for job in jobs:
            if job["scene_id"] not in scenes[:limit]:
                continue
            if validate_reply(reply_path(job), job)[0]:
                continue
            try:
                record = run_job(job, Path(workdir))
            except Exception as error:  # keep going; log the failure
                record = {"context_level": job["context_level"], "scene_id": job["scene_id"],
                          "reply_valid": False, "validation_error": f"runner error: {error}",
                          "usage_limit": False, "completed_at": now()}
            log["sessions"].append(record)
            if not record["reply_valid"]:
                log["failures"].append({k: record.get(k) for k in (
                    "scene_id", "context_level", "session_id", "validation_error", "reply_file", "completed_at")})
            valid = sum(validate_reply(reply_path(j), j)[0] for j in jobs)
            log.update(valid_replies=valid, remaining_jobs=len(jobs) - valid, last_updated=now())
            save_json(LOG_FILE, log)
            state = "valid" if record["reply_valid"] else f"INVALID: {record['validation_error']}"
            print(f"{valid}/{len(jobs)} valid | {job['context_level']:<14} {job['scene_id']} | "
                  f"imgs {record.get('attached_images')} | ${record.get('cost_usd') or 0:.3f} | {state}", flush=True)
            if record.get("usage_limit"):
                log["status"] = "usage_limit_reached"
                save_json(LOG_FILE, log)
                print("Usage limit detected; stopping.", flush=True)
                return 2

    valid = sum(validate_reply(reply_path(j), j)[0] for j in jobs)
    log["status"] = "complete" if valid == len(jobs) else "complete_with_invalid_replies"
    log["last_updated"] = now()
    save_json(LOG_FILE, log)
    print(f"Done: {valid}/{len(jobs)} valid replies.", flush=True)
    return 0 if valid == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
