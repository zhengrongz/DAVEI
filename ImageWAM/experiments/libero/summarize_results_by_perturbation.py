"""Summarize LIBERO-plus evaluation results by perturbation category.

LIBERO-plus expands each base task into many perturbed variants, grouped into
7 perturbation categories (Camera / Robot / Language / Light / Background /
Noise / Layout). The default summarize_results.py only aggregates by suite,
so this script re-aggregates the same per-task result JSONs by category to
reproduce the paper's LIBERO-plus table.

Usage:
    python summarize_results_by_perturbation.py --output_dir /path/to/run_dir \
        [--classification /path/to/task_classification.json]
"""

import os
import re
import json
import argparse
from collections import defaultdict

import pandas as pd

# Map raw category names in task_classification.json -> short column labels
# used in the paper table.
CATEGORY_TO_COLUMN = {
    "Camera Viewpoints": "Camera",
    "Robot Initial States": "Robot",
    "Language Instructions": "Language",
    "Light Conditions": "Light",
    "Background Textures": "Background",
    "Sensor Noise": "Noise",
    "Objects Layout": "Layout",
}

# Fixed column order matching the paper table.
COLUMN_ORDER = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]

DEFAULT_CLASSIFICATION = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "third_party",
    "LIBERO-plus",
    "libero",
    "libero",
    "benchmark",
    "task_classification.json",
)


def load_task_category_map(classification_path):
    """Return {(suite, task_id): column_label}."""
    with open(classification_path, "r") as f:
        data = json.load(f)

    mapping = {}
    unknown_categories = set()
    for suite, tasks in data.items():
        for task in tasks:
            raw_cat = task["category"]
            column = CATEGORY_TO_COLUMN.get(raw_cat)
            if column is None:
                unknown_categories.add(raw_cat)
                continue
            mapping[(suite, int(task["id"]))] = column

    if unknown_categories:
        print(f"[warn] Unmapped categories ignored: {sorted(unknown_categories)}")
    return mapping


def _parse_task_id_from_filename(filename):
    m = re.match(r"gpu\d+_task(\d+)_results\.json$", filename)
    if m is None:
        return None
    return int(m.group(1))


def summarize_by_perturbation(output_dir, classification_path):
    if not os.path.isfile(classification_path):
        print(f"[info] task_classification.json not found at {classification_path}; "
              "skipping per-perturbation summary (this is expected for standard LIBERO).")
        return None
    cat_map = load_task_category_map(classification_path)

    # counts[column] = [successes, trials]
    counts = defaultdict(lambda: [0, 0])
    missing_map = 0
    total_files = 0

    for suite in SUITES:
        suite_dir = os.path.join(output_dir, suite)
        if not os.path.isdir(suite_dir):
            continue
        for filename in os.listdir(suite_dir):
            if not filename.startswith("gpu") or not filename.endswith("_results.json"):
                continue
            task_id = _parse_task_id_from_filename(filename)
            if task_id is None:
                continue

            with open(os.path.join(suite_dir, filename), "r") as f:
                result = json.load(f)

            total_files += 1
            # Prefer suite/task_id from the JSON payload; fall back to path/filename.
            res_suite = result.get("task_suite", suite)
            res_task_id = int(result.get("task_id", task_id))

            column = cat_map.get((res_suite, res_task_id))
            if column is None:
                missing_map += 1
                continue

            counts[column][0] += int(result["successes"])
            counts[column][1] += int(result["total_episodes"])

    # Build table.
    rows = []
    total_succ = 0
    total_trials = 0
    for column in COLUMN_ORDER:
        succ, trials = counts[column]
        rate = (succ / trials * 100) if trials > 0 else float("nan")
        rows.append({
            "Category": column,
            "Success Rate (%)": f"{rate:.1f}" if trials > 0 else "N/A",
            "Successes": succ,
            "Trials": trials,
        })
        total_succ += succ
        total_trials += trials

    overall_rate = (total_succ / total_trials * 100) if total_trials > 0 else float("nan")
    rows.append({
        "Category": "Avg",
        "Success Rate (%)": f"{overall_rate:.1f}" if total_trials > 0 else "N/A",
        "Successes": total_succ,
        "Trials": total_trials,
    })

    df = pd.DataFrame(rows)

    print("\n=== LIBERO-Plus Results by Perturbation Category ===")
    print(f"Result dir: {output_dir}")
    print(f"Total result files read: {total_files}")
    if missing_map:
        print(f"[warn] {missing_map} result files had no category mapping "
              f"(check that task_classification.json matches this run).")
    print()
    print(df.to_string(index=False))

    # One-line table matching the paper layout.
    print("\n=== One-line (paper layout) ===")
    header = " | ".join(COLUMN_ORDER + ["Avg"])
    values = []
    for column in COLUMN_ORDER:
        succ, trials = counts[column]
        values.append(f"{(succ / trials * 100):.1f}" if trials > 0 else "N/A")
    values.append(f"{overall_rate:.1f}" if total_trials > 0 else "N/A")
    print(header)
    print(" | ".join(values))

    out_csv = os.path.join(output_dir, "summary_by_perturbation.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Run directory containing suite subdirs with *_results.json")
    parser.add_argument("--classification", type=str, default=DEFAULT_CLASSIFICATION,
                        help="Path to LIBERO-plus task_classification.json")
    args = parser.parse_args()

    summarize_by_perturbation(args.output_dir, args.classification)


if __name__ == "__main__":
    main()
