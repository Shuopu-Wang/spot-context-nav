"""Validate saved single-shot replies and write one TrajLab bulk import."""

import argparse
import json
import math
from pathlib import Path

SCENE_IDS_FILE = Path(__file__).with_name("trajlab_scene_ids.json")


def parse_reply(file):
    reply = json.loads(file.read_text(encoding="utf-8-sig"))
    if not isinstance(reply, dict):
        raise ValueError("expected one JSON object")
    decision = reply.get("decision")
    if decision == "wait":
        if "points" in reply:
            raise ValueError("wait must omit points")
        return {"decision": "wait"}
    if decision != "path":
        raise ValueError("decision must be path or wait")

    points = reply.get("points")
    if not isinstance(points, list) or not 2 <= len(points) <= 60:
        raise ValueError("path needs 2–60 points")
    for point in points:
        if not isinstance(point, list) or len(point) != 2 or not all(
            type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)
            for value in point
        ):
            raise ValueError("each point must be a numeric [x, y] pair in [0, 1]")
    return {"decision": "path", "points": points}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="output/<run>/<model>")
    parser.add_argument("--model", required=True, help="Exact model identifier used in the run")
    parser.add_argument("--plan", type=Path, default=Path("output/job_plan.json"))
    parser.add_argument("--pilot", action="store_true", help="Export only the first target at all levels")
    args = parser.parse_args()
    try:
        jobs = json.loads(args.plan.read_text(encoding="utf-8-sig"))["jobs"]
        scene_ids = json.loads(SCENE_IDS_FILE.read_text(encoding="utf-8"))
        if not jobs:
            raise ValueError("the job plan has no jobs")
        if any("start" not in job or "goal" not in job for job in jobs):
            raise ValueError("the job plan is missing start or goal coordinates. Regenerate it with plan_jobs.py")
        if args.pilot:
            first_scene = jobs[0]["scene_id"]
            jobs = [job for job in jobs if job["scene_id"] == first_scene]
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Could not load export inputs: {error}\n")

    candidates = []
    errors = []
    for job in jobs:
        stem = job["scene_id"]
        level = job["context_level"]
        file = args.results / level / f"{stem}.txt"
        try:
            scene_id = scene_ids[stem.casefold()]
            reply = parse_reply(file)
            if reply["decision"] == "path":
                if reply["points"][0] != job["start"]:
                    raise ValueError(f"first point must equal the scene start {job['start']}")
                if reply["points"][-1] != job["goal"]:
                    raise ValueError(f"last point must equal the scene goal {job['goal']}")
        except (OSError, ValueError, KeyError) as error:
            errors.append(f"{file}: {error}")
            continue
        candidates.append({
            "scene_id": scene_id,
            "model": f"{args.model}__{level}",
            **reply,
        })

    if errors:
        parser.exit(1, "Export stopped. Missing or invalid replies or scene IDs:\n" + "\n".join(errors) + "\n")

    destination = args.results / ("trajlab_pilot.json" if args.pilot else "trajlab_import.json")
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(candidates, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(f"Wrote {len(candidates)} candidates to {destination}")


if __name__ == "__main__":
    main()
