"""
data_loader.py
==============
Shared data loader for LIBERO(-plus) verifier evaluation.

The evaluation set is a completed multi-seed LIBERO-plus rollout directory
produced by ImageWAM eval with EVALUATION.save_first_last_frame=true, e.g.:

    <run_dir>/
        libero_10/
            gpu{g}_task{id}_results.json      # per-task success info
            first_last_frames/
                ...--episode=task{id}_trial0_seed{seed}--success={True|False}
                   --task={desc}--first--image.png
                ...--last--image.png
                (also --wrist_image.png variants)
        libero_goal/ ...
        libero_object/ ...
        libero_spatial/ ...

Each trajectory becomes one verifier evaluation sample:
    (init_image_path, final_image_path, instruction, gt_success)

The verifier is asked, given the initial and final scene, whether the robot
completed the instruction (Yes/No). We compare with the ground-truth `success`.

The full instruction text is read from the per-task result JSON
(`task_description`), because the filename `task=...` field is truncated.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Dict, List, Optional

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]

# Filename pattern for saved first/last frames.
#   ...--episode=task{ID}_trial{T}_seed{SEED}--success={True|False}--task={DESC}--{POS}--{CAM}.png
# For single-seed runs the seed suffix may be absent (episode=task{ID}_trial{T}).
_FRAME_RE = re.compile(
    r"--episode=(?P<episode>task(?P<task_id>\d+)_trial(?P<trial>\d+)(?:_seed(?P<seed>\d+))?)"
    r"--success=(?P<success>True|False)"
    r"--task=(?P<desc>.*?)"
    r"--(?P<pos>first|last)"
    r"--(?P<cam>image|wrist_image)\.png$"
)


def _load_task_instructions(run_dir: str) -> Dict[tuple, str]:
    """Map (suite, task_id) -> full instruction (task_description) from result JSONs."""
    mapping: Dict[tuple, str] = {}
    for suite in SUITES:
        suite_dir = os.path.join(run_dir, suite)
        if not os.path.isdir(suite_dir):
            continue
        for fn in os.listdir(suite_dir):
            if not (fn.startswith("gpu") and fn.endswith("_results.json")):
                continue
            try:
                with open(os.path.join(suite_dir, fn)) as f:
                    r = json.load(f)
            except Exception:
                continue
            suite_name = r.get("task_suite", suite)
            task_id = r.get("task_id")
            desc = r.get("task_description")
            if task_id is not None and desc:
                mapping[(suite_name, int(task_id))] = str(desc)
    return mapping


def load_verifier_samples(
    run_dir: str,
    camera: str = "image",
    suites: Optional[List[str]] = None,
) -> List[dict]:
    """Build verifier evaluation samples from a multi-seed rollout directory.

    Args:
        run_dir: the rollout run directory (contains suite subdirs).
        camera:  which camera to use for init/final images ("image" = agentview,
                 "wrist_image" = wrist camera).
        suites:  optional subset of suites to include.

    Returns:
        list of dicts, each:
            {
              index, suite, task_id, trial, seed, group_id,
              instruction, gt_success (bool),
              init_image_path, final_image_path,
            }
        group_id = f"{suite}_task{task_id}_trial{trial}" groups the N seeds of the
        same eval sample together (used for Best-of-N selection).
    """
    instr_map = _load_task_instructions(run_dir)
    use_suites = suites or SUITES

    # Collect per-trajectory frame paths: key -> {first: path, last: path, ...}
    trajs: Dict[str, dict] = {}

    for suite in use_suites:
        frame_dir = os.path.join(run_dir, suite, "first_last_frames")
        if not os.path.isdir(frame_dir):
            continue
        for fn in os.listdir(frame_dir):
            m = _FRAME_RE.search(fn)
            if m is None:
                continue
            if m.group("cam") != camera:
                continue
            task_id = int(m.group("task_id"))
            trial = int(m.group("trial"))
            seed = m.group("seed")
            seed = int(seed) if seed is not None else -1
            success = m.group("success") == "True"
            pos = m.group("pos")

            key = f"{suite}|{task_id}|{trial}|{seed}"
            entry = trajs.setdefault(key, {
                "suite": suite,
                "task_id": task_id,
                "trial": trial,
                "seed": seed,
                "gt_success": success,
                "first": None,
                "last": None,
            })
            entry[pos] = os.path.join(frame_dir, fn)

    samples: List[dict] = []
    skipped = 0
    for key, e in trajs.items():
        if e["first"] is None or e["last"] is None:
            skipped += 1
            continue
        instruction = instr_map.get((e["suite"], e["task_id"]))
        if instruction is None:
            # fall back to the (truncated) desc from filename if JSON missing
            instruction = ""
        samples.append({
            "suite": e["suite"],
            "task_id": e["task_id"],
            "trial": e["trial"],
            "seed": e["seed"],
            "group_id": f"{e['suite']}_task{e['task_id']}_trial{e['trial']}",
            "instruction": instruction,
            "gt_success": bool(e["gt_success"]),
            "init_image_path": e["first"],
            "final_image_path": e["last"],
        })

    # stable ordering + global index
    samples.sort(key=lambda s: (s["suite"], s["task_id"], s["trial"], s["seed"]))
    for i, s in enumerate(samples):
        s["index"] = i

    print(f"[load] run_dir={run_dir}")
    print(f"[load] camera={camera}  suites={use_suites}")
    print(f"[load] trajectories={len(samples)}  (skipped incomplete={skipped})")
    n_pos = sum(1 for s in samples if s["gt_success"])
    print(f"[load] gt success={n_pos}  gt fail={len(samples) - n_pos}")
    return samples


# ── LIBERO verifier prompt (matches libero_discriminator_training_data.json) ──

SYSTEM_PROMPT = (
    "You are a robot manipulation task evaluator. You will be given two images: "
    "the first is the initial scene, and the second is the final scene after the "
    "robot has acted. Your task is to judge whether the robot successfully "
    "completed the given instruction. Answer with only 'Yes' if the task was "
    "successfully completed, or 'No' if it was not."
)


def build_user_prompt(instruction: str) -> str:
    return (
        f"Task instruction: {instruction}\n\n"
        "The first image is the initial scene. The second image is the final scene "
        "after the robot acted. Did the robot successfully complete the task? "
        "Answer Yes or No."
    )


# ── LIBERO-plus perturbation-category mapping ─────────────────────────────────

_CATEGORY_TO_COLUMN = {
    "Camera Viewpoints": "Camera",
    "Robot Initial States": "Robot",
    "Language Instructions": "Language",
    "Light Conditions": "Light",
    "Background Textures": "Background",
    "Sensor Noise": "Noise",
    "Objects Layout": "Layout",
}
CATEGORY_ORDER = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]

# Default location of ImageWAM's LIBERO-plus task_classification.json
DEFAULT_CLASSIFICATION = os.environ.get(
    "TASK_CLASSIFICATION",
    "path/to/ImageWAM/third_party/LIBERO-plus/libero/libero/"
    "benchmark/task_classification.json",
)


def load_category_map(classification_path: Optional[str] = None) -> Optional[Dict[tuple, str]]:
    """Return {(suite, task_id): short_category} or None if the file is missing."""
    path = classification_path or DEFAULT_CLASSIFICATION
    if not os.path.isfile(path):
        print(f"[category] task_classification.json not found at {path}; "
              "per-perturbation breakdown will be skipped.")
        return None
    with open(path) as f:
        data = json.load(f)
    mapping: Dict[tuple, str] = {}
    for suite, tasks in data.items():
        for t in tasks:
            col = _CATEGORY_TO_COLUMN.get(t.get("category"))
            if col:
                mapping[(suite, int(t["id"]))] = col
    return mapping
