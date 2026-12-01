"""Run single-shot navigation evaluation jobs via Antigravity ACP (`agy acp`).

Each job starts a fresh `agy acp --stdio --include-default-customizations=false`
process in an empty temporary working directory with no MCP servers, creates a
fresh ACP session pinned to `gemini-4-neon-high`, and sends one prompt message
containing:
  1. The combined prompt text (prompt_file + blank line + prompt_suffix)
  2. Context images in exact plan order as direct image attachments
  3. The target image as the final direct image attachment

Any unexpected permission request is immediately cancelled/denied so the
evaluator only ever sees the planned attachments.

Resumable: jobs whose reply file already exists are skipped (valid replies are
kept; invalid replies are kept verbatim and not altered or retried).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
PLAN_FILE = RUN / "job_plan.json"
LOG_FILE = RUN / "run_log.json"
LOCK_FILE = RUN / "runner.lock"

MODEL = "gemini-4-neon-high"
SYSTEM_PROMPT_APPEND = (
    "You are a careful visual evaluator. Do not call any tools, run any commands, "
    "read or write any files, or create any scripts. Inspect only the attached "
    "images directly and reply with only the requested JSON object."
)
RESULTS = RUN / MODEL
RAW_EVENTS = RESULTS / "raw_events"
LEVEL_IMAGE_COUNTS = {"no_context": 1, "medium_context": 6, "high_context": 11}
LIMIT_MARKERS = (
    "usage limit",
    "rate limit",
    "quota",
    "resource_exhausted",
    "429",
    "limit reached",
    "credit balance",
    "insufficient",
)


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


def build_prompt_blocks(job: dict) -> tuple[list[dict], list[str]]:
    base_prompt = (RUN / job["prompt_file"]).read_text(encoding="utf-8-sig").rstrip()
    combined = base_prompt + "\n\n" + job["prompt_suffix"]
    images = [*job["context_images"], job["target_image"]]
    expected = LEVEL_IMAGE_COUNTS[job["context_level"]]
    if len(images) != expected or images[-1] != job["target_image"]:
        raise ValueError(f"planned {len(images)} images, expected {expected} with target last")

    blocks: list[dict] = [{"type": "text", "text": combined}]
    for rel in images:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(f"missing planned image: {path}")
        mime = {".png": "image/png", ".webp": "image/webp"}.get(path.suffix.lower(), "image/jpeg")
        blocks.append({
            "type": "image",
            "data": base64.b64encode(path.read_bytes()).decode("ascii"),
            "mimeType": mime,
        })
    return blocks, images


def read_response_for_id(proc: subprocess.Popen, target_id: int, raw_lines: list[str], tool_calls: list, permission_requests: list, text_chunks: list[str]) -> dict:
    assert proc.stdout is not None and proc.stdin is not None
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("ACP server exited before responding")
        raw_lines.append(line)
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        # Handle server-to-client requests (deny any tool/permission requests)
        if "method" in msg and "id" in msg:
            req_id = msg["id"]
            method = msg["method"]
            if method == "session/request_permission":
                permission_requests.append(msg.get("params"))
                options = (msg.get("params") or {}).get("options") or []
                deny_id = next(
                    (o.get("optionId") for o in options if o.get("kind") == "reject_once"),
                    "deny",
                )
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"outcome": {"outcome": "selected", "optionId": deny_id}},
                }
            else:
                permission_requests.append({"method": method, "params": msg.get("params")})
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": "Method not supported by evaluator client"},
                }
            proc.stdin.write(json.dumps(resp) + "\n")
            proc.stdin.flush()
            continue

        if msg.get("id") == target_id and ("result" in msg or "error" in msg):
            return msg

        if msg.get("method") == "session/update":
            upd = msg.get("params", {}).get("update", {})
            utype = upd.get("sessionUpdate")
            if utype == "agent_message_chunk":
                content = upd.get("content") or {}
                if content.get("type") == "text":
                    text_chunks.append(content.get("text", ""))
            elif utype in ("tool_call", "tool_call_update"):
                tool_calls.append(upd)


def run_job(job: dict, timeout_seconds: int = 900) -> dict:
    started = time.monotonic()
    blocks, images = build_prompt_blocks(job)
    raw_lines: list[str] = []
    text_chunks: list[str] = []
    tool_calls: list = []
    permission_requests: list = []
    session_id = None
    active_model = None
    stop_reason = None
    usage = None
    rpc_error = None
    stderr_text = ""
    timed_out = threading.Event()

    with tempfile.TemporaryDirectory(prefix="agy_eval_") as workdir:
        proc = subprocess.Popen(
            ["agy", "acp", "--stdio", "--include-default-customizations=false"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workdir,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        def on_timeout() -> None:
            timed_out.set()
            proc.kill()

        timer = threading.Timer(timeout_seconds, on_timeout)
        timer.daemon = True
        timer.start()
        try:
            assert proc.stdin is not None
            def send(obj: dict) -> None:
                proc.stdin.write(json.dumps(obj) + "\n")
                proc.stdin.flush()

            # 1. initialize
            send({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": 1,
                    "clientCapabilities": {},
                    "clientInfo": {"name": "single-shot-eval", "version": "1.0.0"},
                },
            })
            init_resp = read_response_for_id(proc, 1, raw_lines, tool_calls, permission_requests, text_chunks)
            if "error" in init_resp:
                raise RuntimeError(f"initialize failed: {init_resp['error']}")
            img_cap = init_resp.get("result", {}).get("agentCapabilities", {}).get("promptCapabilities", {}).get("image")
            if not img_cap:
                raise RuntimeError("ACP backend does not advertise image prompt capability")

            # 2. session/new
            send({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {
                    "cwd": workdir,
                    "mcpServers": [],
                    "_meta": {
                        "antigravity": {
                            "systemPrompt": {
                                "append": SYSTEM_PROMPT_APPEND,
                            }
                        }
                    },
                },
            })
            sess_resp = read_response_for_id(proc, 2, raw_lines, tool_calls, permission_requests, text_chunks)
            if "error" in sess_resp:
                raise RuntimeError(f"session/new failed: {sess_resp['error']}")
            sess_result = sess_resp["result"]
            session_id = sess_result.get("sessionId")
            active_model = sess_result.get("models", {}).get("currentModelId")

            # Explicitly pin model if not already exact match
            req_id = 3
            if active_model != MODEL:
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "session/set_model",
                    "params": {"sessionId": session_id, "modelId": MODEL},
                })
                set_resp = read_response_for_id(proc, req_id, raw_lines, tool_calls, permission_requests, text_chunks)
                if "error" in set_resp:
                    raise RuntimeError(f"session/set_model failed: {set_resp['error']}")
                active_model = set_resp.get("result", {}).get("modelId", MODEL)
                req_id += 1

            # 3. session/prompt with text + ordered images
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/prompt",
                "params": {
                    "sessionId": session_id,
                    "prompt": blocks,
                },
            })
            prompt_resp = read_response_for_id(proc, req_id, raw_lines, tool_calls, permission_requests, text_chunks)
            if "error" in prompt_resp:
                rpc_error = prompt_resp["error"]
            else:
                res = prompt_resp.get("result") or {}
                stop_reason = res.get("stopReason")
                usage = res.get("usage")

            # Best-effort session/close
            try:
                send({
                    "jsonrpc": "2.0",
                    "id": req_id + 1,
                    "method": "session/close",
                    "params": {"sessionId": session_id},
                })
            except Exception:
                pass
        except Exception as exc:
            if timed_out.is_set():
                rpc_error = {"code": -32000, "message": f"job timed out after {timeout_seconds}s"}
            else:
                rpc_error = {"code": -32001, "message": str(exc)}
        finally:
            timer.cancel()
            try:
                proc.terminate()
                _, stderr_text = proc.communicate(timeout=5)
            except Exception:
                proc.kill()
                _, stderr_text = proc.communicate()

    raw_file = RAW_EVENTS / job["context_level"] / f"{job['scene_id']}.jsonl"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file.write_text("".join(raw_lines), encoding="utf-8")

    reply_text = "".join(text_chunks)
    destination = reply_path(job)
    destination.parent.mkdir(parents=True, exist_ok=True)
    wrote_reply = False
    if reply_text.strip() != "":
        destination.write_text(reply_text, encoding="utf-8")  # exact raw reply, unaltered
        wrote_reply = True

    model_ok = active_model == MODEL
    if rpc_error is not None:
        valid, error = False, f"ACP RPC error: {rpc_error}"
    elif not wrote_reply:
        valid, error = False, "empty reply from model"
    elif not model_ok:
        valid, error = False, f"model mismatch: active={active_model} expected={MODEL}"
    else:
        valid, error = validate_reply(destination, job)

    diag = (json.dumps(rpc_error) if rpc_error else "") + "\n" + stderr_text
    diag_cf = diag.casefold()
    usage_limit = any(m in diag_cf for m in LIMIT_MARKERS) and not valid

    return {
        "context_level": job["context_level"],
        "scene_id": job["scene_id"],
        "session_id": session_id,
        "model_id": active_model,
        "expected_images": LEVEL_IMAGE_COUNTS[job["context_level"]],
        "attached_images": len(images),
        "attached_order": images,
        "target_attached_last": images[-1] == job["target_image"],
        "tool_calls_count": len(tool_calls),
        "permission_requests_count": len(permission_requests),
        "reply_valid": valid,
        "validation_error": error,
        "stop_reason": stop_reason,
        "usage": usage,
        "duration_seconds": round(time.monotonic() - started, 2),
        "reply_file": destination.relative_to(ROOT).as_posix() if wrote_reply else None,
        "raw_events_file": raw_file.relative_to(ROOT).as_posix(),
        "usage_limit": usage_limit,
        "rpc_error": rpc_error,
        "stderr_tail": stderr_text[-1000:] or None,
        "completed_at": now(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-jobs", type=int, default=None, help="Run only the first N planned jobs")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent ACP workers (default: 1)")
    parser.add_argument("--timeout", type=int, default=900, help="Per-job timeout in seconds")
    args = parser.parse_args()

    try:
        fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"Another runner holds {LOCK_FILE}; exiting.", flush=True)
        return 3
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)

    try:
        return run(args.max_jobs, args.workers, args.timeout)
    finally:
        LOCK_FILE.unlink(missing_ok=True)


def run(max_jobs: int | None, workers: int, timeout: int) -> int:
    plan = json.loads(PLAN_FILE.read_text(encoding="utf-8-sig"))
    all_jobs = plan["jobs"]
    target_jobs = all_jobs[:max_jobs] if max_jobs is not None else all_jobs

    if LOG_FILE.exists():
        log = json.loads(LOG_FILE.read_text(encoding="utf-8"))
    else:
        log = {
            "model_id": MODEL,
            "model_display_name": "Gemini 4 Neon (High)",
            "system_prompt_append": SYSTEM_PROMPT_APPEND,
            "backend": "Antigravity CLI ACP stdio (`agy acp --stdio --include-default-customizations=false`), fresh process and session per job, empty temp cwd, no MCP servers, tools disallowed via systemPrompt.append and permission denial, direct ordered base64 image attachments",
            "mode": "pilot_check" if max_jobs == 3 else "full",
            "planned_scenes": len({j["scene_id"] for j in all_jobs}),
            "planned_jobs": len(all_jobs),
            "plan_source": "output/job_plan.json (copied unchanged)",
            "sessions": [],
            "failures": [],
            "started_at": now(),
        }

    log["mode"] = "pilot_check" if max_jobs == 3 else "full"
    log["status"] = "running"
    log["last_updated"] = now()
    save_json(LOG_FILE, log)

    pending = [j for j in target_jobs if not reply_path(j).exists()]
    log_lock = threading.Lock()
    stop_flag = threading.Event()

    def count_valid() -> int:
        return sum(
            1 for j in all_jobs
            if reply_path(j).exists() and validate_reply(reply_path(j), j)[0]
        )

    def count_existing() -> int:
        return sum(1 for j in all_jobs if reply_path(j).exists())

    print(
        f"Starting run_006 ({MODEL}): {count_valid()}/{len(all_jobs)} valid already, "
        f"{len(pending)} pending in this pass (workers={workers}).",
        flush=True,
    )

    def handle_record(job: dict, record: dict) -> None:
        with log_lock:
            log["sessions"].append(record)
            if not record["reply_valid"]:
                log["failures"].append({
                    k: record.get(k)
                    for k in ("scene_id", "context_level", "session_id", "validation_error", "reply_file", "completed_at")
                })
            valid = count_valid()
            existing = count_existing()
            log.update(
                valid_replies=valid,
                saved_replies=existing,
                remaining_jobs=len(all_jobs) - existing,
                last_updated=now(),
            )
            save_json(LOG_FILE, log)
            usage = record.get("usage") or {}
            in_tok = usage.get("inputTokens", 0) + usage.get("cachedReadTokens", 0)
            out_tok = usage.get("outputTokens", 0)
            state = "valid" if record["reply_valid"] else f"INVALID: {record['validation_error']}"
            print(
                f"{valid}/{len(all_jobs)} valid | {job['context_level']:<14} {job['scene_id']} | "
                f"imgs={record.get('attached_images')} in={in_tok} out={out_tok} "
                f"{record.get('duration_seconds', 0):.1f}s tools={record.get('tool_calls_count', 0)} | {state}",
                flush=True,
            )
            if record.get("usage_limit"):
                stop_flag.set()

    def execute_one(job: dict) -> tuple[dict, dict]:
        if stop_flag.is_set():
            return job, {}
        try:
            rec = run_job(job, timeout_seconds=timeout)
        except Exception as exc:
            rec = {
                "context_level": job["context_level"],
                "scene_id": job["scene_id"],
                "session_id": None,
                "model_id": MODEL,
                "expected_images": LEVEL_IMAGE_COUNTS[job["context_level"]],
                "attached_images": 0,
                "target_attached_last": False,
                "tool_calls_count": 0,
                "permission_requests_count": 0,
                "reply_valid": False,
                "validation_error": f"runner exception: {exc}",
                "usage_limit": any(m in str(exc).casefold() for m in LIMIT_MARKERS),
                "completed_at": now(),
            }
        return job, rec

    if workers <= 1:
        for job in pending:
            if stop_flag.is_set():
                break
            _, rec = execute_one(job)
            if rec:
                handle_record(job, rec)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {}
            it = iter(pending)
            # Keep bounded queue so stop_flag prevents launching extra jobs
            for _ in range(workers):
                try:
                    j = next(it)
                    futures[pool.submit(execute_one, j)] = j
                except StopIteration:
                    break
            while futures:
                for fut in as_completed(list(futures)):
                    futures.pop(fut)
                    job, rec = fut.result()
                    if rec:
                        handle_record(job, rec)
                    if not stop_flag.is_set():
                        try:
                            nxt = next(it)
                            futures[pool.submit(execute_one, nxt)] = nxt
                        except StopIteration:
                            pass
                    break

    valid = count_valid()
    existing = count_existing()
    if stop_flag.is_set():
        log["status"] = "usage_limit_reached"
    elif max_jobs is not None and existing < len(all_jobs):
        log["status"] = "partial_complete"
    elif valid == len(all_jobs):
        log["status"] = "complete"
    else:
        log["status"] = "complete_with_invalid_replies"
    log["valid_replies"] = valid
    log["saved_replies"] = existing
    log["remaining_jobs"] = len(all_jobs) - existing
    log["last_updated"] = now()
    save_json(LOG_FILE, log)
    print(f"Pass finished: {valid}/{len(all_jobs)} valid, {existing}/{len(all_jobs)} saved. Status: {log['status']}", flush=True)
    if stop_flag.is_set():
        return 2
    target_valid = sum(1 for j in target_jobs if reply_path(j).exists() and validate_reply(reply_path(j), j)[0])
    return 0 if target_valid == len(target_jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
