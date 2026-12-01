"""Resume the full run_004 evaluation using its prompt snapshots."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
PLAN_FILE = RUN / "job_plan.json"
LOG_FILE = RUN / "run_log.json"
RESULTS = RUN / "gpt-6-astra"
MODEL = "gpt-6-astra"
CODEX = (
    Path.home()
    / "AppData"
    / "Roaming"
    / "npm"
    / "node_modules"
    / "@openai"
    / "codex"
    / "node_modules"
    / "@openai"
    / "codex-win32-x64"
    / "vendor"
    / "x86_64-pc-windows-msvc"
    / "bin"
    / "codex.exe"
)
LEVEL_IMAGE_COUNTS = {
    "no_context": 1,
    "medium_context": 6,
    "high_context": 11,
}
LIMIT_MARKERS = (
    "usage limit",
    "rate limit",
    "quota",
    "allowance",
    "insufficient credits",
    "spend control",
    "limit reached",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_log(log: dict) -> None:
    temporary = LOG_FILE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    temporary.replace(LOG_FILE)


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
        if (
            not isinstance(point, list)
            or len(point) != 2
            or not all(
                type(value) in (int, float)
                and math.isfinite(value)
                and 0 <= value <= 1
                for value in point
            )
        ):
            return False, "each point must be a numeric [x, y] pair in [0, 1]"
    if points[0] != job["start"]:
        return False, f"first point must equal start {job['start']}"
    if points[-1] != job["goal"]:
        return False, f"last point must equal goal {job['goal']}"
    return True, None


def reply_path(job: dict) -> Path:
    return RESULTS / job["context_level"] / f"{job['scene_id']}.txt"


def valid_count(jobs: list[dict]) -> int:
    return sum(validate_reply(reply_path(job), job)[0] for job in jobs)


def parse_events(stdout: str) -> tuple[str | None, dict | None, str | None]:
    session_id = None
    usage = None
    agent_message = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "thread.started":
            session_id = event.get("thread_id")
        elif event.get("type") == "turn.completed":
            usage = event.get("usage")
        elif event.get("type") == "item.completed":
            item = event.get("item", {})
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                agent_message = item["text"]
    return session_id, usage, agent_message


def run_job(job: dict) -> dict:
    prompt_path = RUN / job["prompt_file"]
    base_prompt = prompt_path.read_text(encoding="utf-8-sig").rstrip()
    combined_prompt = base_prompt + "\n\n" + job["prompt_suffix"]
    image_relpaths = [*job["context_images"], job["target_image"]]
    expected = LEVEL_IMAGE_COUNTS[job["context_level"]]
    if len(image_relpaths) != expected:
        raise ValueError(f"planned {len(image_relpaths)} images, expected {expected}")
    if image_relpaths[-1] != job["target_image"]:
        raise ValueError("target image is not last")
    images = [(ROOT / relative).resolve() for relative in image_relpaths]
    missing = [str(path) for path in images if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing images: {missing}")

    destination = reply_path(job)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(CODEX),
        "exec",
        "--json",
        "--ephemeral",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "-m",
        MODEL,
        "-c",
        'model_reasoning_effort="medium"',
        "-c",
        'service_tier="default"',
        "-o",
        str(destination),
        combined_prompt,
    ]
    for image in images:
        command.extend(("-i", str(image)))

    completed = subprocess.run(
        command,
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    session_id, usage, agent_message = parse_events(completed.stdout)
    # On Windows the npm .cmd wrapper can leave --output-last-message empty even
    # when the JSONL event stream contains the completed raw agent message.
    if agent_message is not None:
        destination.write_text(agent_message, encoding="utf-8")
    valid, validation_error = validate_reply(destination, job)
    diagnostics = "\n".join((completed.stdout, completed.stderr)).strip()
    limited = any(marker in diagnostics.casefold() for marker in LIMIT_MARKERS)
    return {
        "context_level": job["context_level"],
        "scene_id": job["scene_id"],
        "session_id": session_id,
        "expected_images": expected,
        "attached_images": expected,
        "target_attached_last": True,
        "reply_valid": valid,
        "validation_error": validation_error,
        "exit_code": completed.returncode,
        "usage": usage,
        "reply_file": destination.relative_to(ROOT).as_posix(),
        "usage_limit": limited,
        "diagnostic_tail": diagnostics[-2000:] if completed.returncode or not valid else None,
        "completed_at": now(),
    }


def main() -> int:
    plan = json.loads(PLAN_FILE.read_text(encoding="utf-8-sig"))
    jobs = plan["jobs"]
    log = json.loads(LOG_FILE.read_text(encoding="utf-8-sig"))
    log.setdefault("sessions", [])
    log.setdefault("failures", [])
    log["mode"] = "full"
    log["status"] = "running"
    log["resumed_at"] = now()
    log["valid_replies"] = valid_count(jobs)
    log["remaining_jobs"] = len(jobs) - log["valid_replies"]
    save_log(log)
    print(
        f"Starting with {log['valid_replies']}/{len(jobs)} valid replies; "
        f"{log['remaining_jobs']} jobs remain.",
        flush=True,
    )

    attempted_keys: set[tuple[str, str]] = set()
    for job in jobs:
        key = (job["scene_id"], job["context_level"])
        valid, _ = validate_reply(reply_path(job), job)
        if valid or key in attempted_keys:
            continue
        attempted_keys.add(key)
        try:
            record = run_job(job)
        except Exception as error:
            record = {
                "context_level": job["context_level"],
                "scene_id": job["scene_id"],
                "session_id": None,
                "expected_images": LEVEL_IMAGE_COUNTS[job["context_level"]],
                "attached_images": 0,
                "target_attached_last": False,
                "reply_valid": False,
                "validation_error": f"runner error: {error}",
                "exit_code": None,
                "usage": None,
                "reply_file": reply_path(job).relative_to(ROOT).as_posix(),
                "usage_limit": False,
                "diagnostic_tail": None,
                "completed_at": now(),
            }
        log["sessions"].append(record)
        if not record["reply_valid"]:
            log["failures"].append({
                "scene_id": record["scene_id"],
                "context_level": record["context_level"],
                "session_id": record["session_id"],
                "error": record["validation_error"],
                "reply_file": record["reply_file"],
                "completed_at": record["completed_at"],
            })
        complete = valid_count(jobs)
        log["valid_replies"] = complete
        log["remaining_jobs"] = len(jobs) - complete
        log["last_updated"] = now()
        if record["usage_limit"]:
            log["status"] = "usage_limit_reached"
        elif complete == len(jobs):
            log["status"] = "validating_full_export"
        else:
            log["status"] = "running"
        save_log(log)
        state = "valid" if record["reply_valid"] else f"invalid: {record['validation_error']}"
        print(
            f"{complete}/{len(jobs)} valid | {job['scene_id']} "
            f"{job['context_level']} | {state}",
            flush=True,
        )
        if record["usage_limit"]:
            print("Usage limit detected; stopping.", flush=True)
            return 2

    complete = valid_count(jobs)
    log["valid_replies"] = complete
    log["remaining_jobs"] = len(jobs) - complete
    if complete != len(jobs):
        log["status"] = "incomplete_with_failures"
        log["last_updated"] = now()
        save_log(log)
        print(f"Stopped with {complete}/{len(jobs)} valid replies.", flush=True)
        return 1

    export = subprocess.run(
        [
            sys.executable,
            str(ROOT / "export_trajlab.py"),
            str(RESULTS),
            "--model",
            MODEL,
            "--plan",
            str(PLAN_FILE),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    destination = RESULTS / "trajlab_import.json"
    entries = None
    if export.returncode == 0 and destination.is_file():
        entries = len(json.loads(destination.read_text(encoding="utf-8-sig")))
    if export.returncode != 0 or entries != len(jobs):
        log["status"] = "export_failed"
        log["export_error"] = export.stdout[-4000:]
        log["export_entries"] = entries
        log["last_updated"] = now()
        save_log(log)
        print(export.stdout, flush=True)
        return 1
    log["status"] = "complete"
    log["full_export"] = destination.relative_to(ROOT).as_posix()
    log["export_entries"] = entries
    log["last_updated"] = now()
    save_log(log)
    print(f"Complete: wrote {entries} entries to {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
