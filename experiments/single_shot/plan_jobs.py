"""Create the single-shot job plan without making any model calls."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
PROMPTS = {
    "no_context": "no_context_prompt.txt",
    "medium_context": "medium_context_prompt.txt",
    "high_context": "high_context_prompt.txt",
}


def images_in(folder):
    images = {}
    seen = set()
    for path in sorted((ROOT / folder).iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        scene_id = path.stem.casefold()
        if scene_id in seen:
            raise ValueError(f"Duplicate scene ID in {folder}/: {path.stem}")
        seen.add(scene_id)
        images[path.stem] = path.relative_to(ROOT).as_posix()
    if not images:
        raise ValueError(f"No supported image files in {folder}/")
    return images


def make_plan(config, anchors):
    seed = config["seed"]
    medium = config["medium_count"]
    high = config["high_count"]
    if any(type(value) is not int for value in (seed, medium, high)):
        raise ValueError("Use integers for seed, medium_count, and high_count.")
    if not 0 <= medium <= high:
        raise ValueError("Use counts with 0 <= medium_count <= high_count.")

    targets = images_in("input")
    examples = images_in("context")
    jobs = []
    for scene_id, target in targets.items():
        scene_anchors = anchors.get(scene_id.casefold())
        if scene_anchors is None:
            raise ValueError(f"{scene_id}: missing start and goal in trajlab_scene_anchors.json")
        start, goal = (scene_anchors[name] for name in ("start", "goal"))
        for name, point in (("start", start), ("goal", goal)):
            if not isinstance(point, list) or len(point) != 2 or not all(
                type(value) in (int, float) and 0 <= value <= 1 for value in point
            ):
                raise ValueError(f"{scene_id}: {name} must be a normalized [x, y] pair")
        prompt_suffix = (
            f"For the target image, the robot's start is {json.dumps(start)} "
            f"and the goal is {json.dumps(goal)} in normalized image coordinates. "
            "If you propose a path, use the exact start as the first point and "
            "the exact goal as the last point. You can also choose to wait."
        )
        candidates = [
            path for reference_id, path in examples.items()
            if reference_id.casefold() != scene_id.casefold()
        ]
        if len(candidates) < high:
            raise ValueError(
                f"{scene_id}: need {high} context images after excluding the "
                f"target, but only {len(candidates)} are available."
            )
        rng = random.Random(f"{seed}:{scene_id.casefold()}")
        # Use the same random order for both levels to isolate the effect of
        # adding more examples. Keep the order stable when counts change.
        rng.shuffle(candidates)
        for level, count in zip(PROMPTS, (0, medium, high)):
            jobs.append({
                "scene_id": scene_id,
                "context_level": level,
                "prompt_file": PROMPTS[level],
                "prompt_suffix": prompt_suffix,
                "target_image": target,
                "context_images": candidates[:count],
                "start": start,
                "goal": goal,
            })
    return jobs


def main():
    try:
        config = json.loads((ROOT / "context_config.json").read_text(encoding="utf-8-sig"))
        anchors = json.loads((ROOT / "trajlab_scene_anchors.json").read_text(encoding="utf-8-sig"))
        jobs = make_plan(config, anchors)
        missing = [
            prompt for prompt in PROMPTS.values()
            if not (ROOT / prompt).is_file()
            or not (ROOT / prompt).read_text(encoding="utf-8-sig").strip()
        ]
        output = ROOT / "output" / "job_plan.json"
        output.parent.mkdir(exist_ok=True)
        output.write_text(
            json.dumps({"config": config, "jobs": jobs}, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Could not build job plan: {error}") from error

    print(f"Planned {len(jobs)} jobs in output/job_plan.json.")
    if missing:
        print(f"Fill these prompt files before calling the model: {', '.join(missing)}")


if __name__ == "__main__":
    main()
