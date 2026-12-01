"""Run every remaining job in job_plan.json on Claude Fable 5.2 (same settings as run_first_five.py).

Skips jobs that already have a valid reply. Holds a lock file so only one
runner can be active. Invalid replies are kept verbatim and not retried.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import run_first_five as r

LOCK = r.RUN / "runner.lock"


def main() -> int:
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"Another runner holds {LOCK}; exiting.", flush=True)
        return 3
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        return run()
    finally:
        LOCK.unlink(missing_ok=True)


def run() -> int:
    jobs = json.loads(r.PLAN_FILE.read_text(encoding="utf-8-sig"))["jobs"]
    log = json.loads(r.LOG_FILE.read_text(encoding="utf-8"))
    log.update(mode="full", planned_scenes=len({j["scene_id"] for j in jobs}), planned_jobs=len(jobs),
               status="running", full_run_started_at=r.now())
    r.save_json(r.LOG_FILE, log)

    def valid_total() -> int:
        return sum(r.validate_reply(r.reply_path(j), j)[0] for j in jobs)

    print(f"Starting with {valid_total()}/{len(jobs)} valid replies.", flush=True)
    with tempfile.TemporaryDirectory(prefix="fable_eval_") as workdir:
        for job in jobs:
            if r.reply_path(job).exists():
                continue  # valid, or an invalid reply kept for review (not retried)
            try:
                record = r.run_job(job, Path(workdir))
            except Exception as error:
                record = {"context_level": job["context_level"], "scene_id": job["scene_id"],
                          "reply_valid": False, "validation_error": f"runner error: {error}",
                          "usage_limit": False, "completed_at": r.now()}
            log["sessions"].append(record)
            if not record["reply_valid"]:
                log["failures"].append({k: record.get(k) for k in (
                    "scene_id", "context_level", "session_id", "validation_error", "reply_file", "completed_at")})
            valid = valid_total()
            log.update(valid_replies=valid, remaining_jobs=len(jobs) - valid, last_updated=r.now())
            r.save_json(r.LOG_FILE, log)
            state = "valid" if record["reply_valid"] else f"INVALID: {record['validation_error']}"
            print(f"{valid}/{len(jobs)} valid | {job['context_level']:<14} {job['scene_id']} | "
                  f"imgs {record.get('attached_images')} | ${record.get('cost_usd') or 0:.3f} | {state}", flush=True)
            if record.get("usage_limit"):
                log["status"] = "usage_limit_reached"
                r.save_json(r.LOG_FILE, log)
                print("Usage limit detected; stopping.", flush=True)
                return 2

    valid = valid_total()
    log["status"] = "complete" if valid == len(jobs) else "complete_with_invalid_replies"
    log["last_updated"] = r.now()
    r.save_json(r.LOG_FILE, log)
    print(f"Done: {valid}/{len(jobs)} valid replies.", flush=True)
    return 0 if valid == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
