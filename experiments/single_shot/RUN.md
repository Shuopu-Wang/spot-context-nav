# Single-shot navigation evaluation

Copy the contents of this setup into your existing `single_shot/` folder.
Keep the 39 original camera frames in `input/`. Use the three existing
prompt files in the root for the exact instructions for each condition.

| Item | Contents |
| --- | --- |
| `input/` | Original target frames |
| `context/` | TrajLab compiled human-path overlays, one per scene |
| `no_context_prompt.txt` | No-context instructions |
| `medium_context_prompt.txt` | Medium-context instructions |
| `high_context_prompt.txt` | High-context instructions |
| `context_config.json` | Random seed and adjustable example counts |
| `plan_jobs.py` | Creates `output/job_plan.json` |
| `export_trajlab.py` | Validates model replies and builds the TrajLab upload |
| `trajlab_scene_ids.json` | Maps the 39 target filename stems to their TrajLab scene IDs |
| `trajlab_scene_anchors.json` | Stores the normalized start and goal for each target frame |

The original and overlay share a filename stem. For example,
`input/fri5__5f36d2.png` maps to `context/fri5__5f36d2.jpg`.
Keep the scene IDs in the filenames. The planner checks stems without
regard to file extension or capitalization.

Run `py plan_jobs.py` on Windows or `python3 plan_jobs.py` on macOS and
Linux. Planning works while prompt files are empty. For each target, it
samples without replacement from the context pool after excluding the
matching scene ID. Medium uses the first part of the same shuffled list
used by high. The rest of the current reference pool comes from the 39
evaluation scenes. Use a separate reference pool for an evaluation on
held-out scenes.

Each job contains the target's `start`, `goal`, and a `prompt_suffix`
with those coordinates. The kickoff appends the suffix to the text from
the job's prompt file before sending it. The same target gets identical
coordinates in all three conditions. Regenerate any job plan made before
this update and save new replies under a new run folder.

## Pilot settings

Set `medium_count` to `5` and `high_count` to `10` in
`context_config.json`. No context always uses zero examples. Rerun the
planner after changing the counts, even if `output/job_plan.json` already
exists.

| Condition | Context examples | Total images per request |
| --- | ---: | ---: |
| No context | 0 | 1 |
| Medium context | 5 | 6 |
| High context | 10 | 11 |

The total includes the target frame. Run one target at all three levels
on each backend. Verify that the backend passes every planned image and
that each reply is usable before running a full batch. If you want to use
20 examples for high context, test a 21-image request on each backend
first. Image limits depend on the interface and model.

Once you choose the final counts, regenerate the plan if the settings
changed. Save and reuse that plan across models so each model gets the
same references in the same order.

## Kickoff to paste once into the agent

> Use this folder to run the single-shot evaluation for my selected model.
> Use output/job_plan.json exactly. Generate it with plan_jobs.py if it
> is missing. If its settings differ from context_config.json, or if any
> job lacks start, goal, or prompt_suffix, regenerate it before starting
> a new run. Confirm all referenced prompt files
> are populated and the selected backend can attach the specified images
> directly. For each job, start a fresh session. Append prompt_suffix
> verbatim after a blank line to the text from prompt_file. Send that
> combined prompt, the context_images in order as worked examples, and
> target_image as the final image to evaluate. The no-context job gets
> only its prompt and target. Give the evaluator access only to the
> planned attachments. Use the exact model I selected. Run the first
> target in all three conditions and check the image counts and replies.
> For a pilot, stop after those three jobs. For a full run, finish the
> remaining jobs after the checks pass. Save the model reply text as UTF-8
> under output/<run>/<model>/<context_level>/<scene_id>.txt. Here scene_id
> is the filename stem from the job plan. Keep a copy of the plan and
> prompts with the run, and log model ID, session ID and failures so the
> run can resume. Verify each reply is a single JSON object with either
> decision path and 2–60 normalized points starting at start and ending
> at goal, or decision wait with points omitted. Keep invalid raw replies
> and report them without altering the points. Run export_trajlab.py on
> the model results folder with the exact model ID and the saved plan.
> Use --pilot for a pilot export.
> Report validation failures, missing prompts, or attachment failures.

## TrajLab import

The kickoff runs this command from the `single_shot/` folder. Replace the
example paths and model ID with the values from your run.

```powershell
py export_trajlab.py output/run_001/model_folder --model "exact-model-id" --plan output/run_001/job_plan.json
```

On macOS or Linux, use `python3` in place of `py`. Add `--pilot` to export
the first target at all three context levels. The exporter adds the real
TrajLab scene ID and appends the context level to the model label so
TrajLab can compare the conditions. It reports any missing or invalid
reply before writing an import file. Upload `trajlab_import.json` from
the model results folder under **VLM paths as coordinates** in TrajLab.
The pilot creates `trajlab_pilot.json` for checking the format.

The plan generator runs locally and makes zero model calls.
