"""Evaluate Best-of-N oracle and random baselines for multi-seed LIBERO-plus eval.

For each task we ran N seeds (num_seeds_per_sample). This script computes:
  - oracle:   a task counts as success if ANY of its N seeds succeeded (upper bound)
  - random:   expected success if we randomly pick 1 of the N seeds
              (= mean over tasks of  successes / n_seeds ; the analytic expectation)
  - single:   the plain per-seed success rate (= total successes / total episodes),
              i.e. the average performance of one random trajectory (same as `random`
              expectation, reported for sanity check)

Usage:
    python eval_bestofn_oracle_random.py --output_dir /path/to/run_dir \
        [--classification /path/to/task_classification.json]
"""

import os
import re
import json
import argparse
from collections import defaultdict

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]

CATEGORY_TO_COLUMN = {
    "Camera Viewpoints": "Camera",
    "Robot Initial States": "Robot",
    "Language Instructions": "Language",
    "Light Conditions": "Light",
    "Background Textures": "Background",
    "Sensor Noise": "Noise",
    "Objects Layout": "Layout",
}
COLUMN_ORDER = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]

DEFAULT_CLASSIFICATION = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "third_party", "LIBERO-plus", "libero", "libero",
    "benchmark", "task_classification.json",
)


def _parse_task_id(filename):
    m = re.match(r"gpu\d+_task(\d+)_results\.json$", filename)
    return int(m.group(1)) if m else None


def load_category_map(path):
    if not os.path.isfile(path):
        return None
    data = json.load(open(path))
    mapping = {}
    for suite, tasks in data.items():
        for t in tasks:
            col = CATEGORY_TO_COLUMN.get(t["category"])
            if col:
                mapping[(suite, int(t["id"]))] = col
    return mapping


def collect_task_stats(output_dir):
    """Return list of dicts: {suite, task_id, successes, n_seeds}."""
    tasks = []
    for suite in SUITES:
        suite_dir = os.path.join(output_dir, suite)
        if not os.path.isdir(suite_dir):
            continue
        for fn in os.listdir(suite_dir):
            if not (fn.startswith("gpu") and fn.endswith("_results.json")):
                continue
            tid = _parse_task_id(fn)
            if tid is None:
                continue
            with open(os.path.join(suite_dir, fn)) as f:
                r = json.load(f)
            successes = int(r.get("successes", 0))
            n_seeds = int(r.get("total_episodes", 0))
            if n_seeds <= 0:
                # fall back to success+failure episode list lengths
                n_seeds = len(r.get("success_episodes", [])) + len(r.get("failure_episodes", []))

            # Determine per-seed success for the "first seed" baseline.
            # episode tags look like "task{id}_trial{t}_seed{seed}".
            def _seed_of(tag):
                m = re.search(r"_seed(\d+)$", str(tag))
                return int(m.group(1)) if m else None

            succ_tags = r.get("success_episodes", []) or []
            fail_tags = r.get("failure_episodes", []) or []
            succ_seeds = {s for s in (_seed_of(t) for t in succ_tags) if s is not None}
            all_seeds = {s for s in (_seed_of(t) for t in (list(succ_tags) + list(fail_tags))) if s is not None}
            if all_seeds:
                first_seed = min(all_seeds)
                first_seed_success = 1 if first_seed in succ_seeds else 0
            else:
                # No seed tags (single-seed run without _seed suffix): fall back.
                first_seed_success = 1 if successes >= 1 else 0

            tasks.append({
                "suite": r.get("task_suite", suite),
                "task_id": int(r.get("task_id", tid)),
                "successes": successes,
                "n_seeds": n_seeds,
                "first_seed_success": first_seed_success,
            })
    return tasks


def summarize(tasks, cat_map=None):
    def bucket_report(name, items):
        n_task = len(items)
        if n_task == 0:
            return None
        oracle = sum(1 for it in items if it["successes"] >= 1) / n_task * 100.0
        # random pick 1 of N -> analytic expectation = mean(successes / n_seeds)
        random_exp = sum(
            (it["successes"] / it["n_seeds"]) for it in items if it["n_seeds"] > 0
        ) / n_task * 100.0
        total_succ = sum(it["successes"] for it in items)
        total_eps = sum(it["n_seeds"] for it in items)
        single = total_succ / total_eps * 100.0 if total_eps > 0 else float("nan")
        first_seed = sum(it.get("first_seed_success", 0) for it in items) / n_task * 100.0
        return {
            "name": name, "n_task": n_task,
            "oracle": oracle, "random": random_exp, "single": single,
            "first_seed": first_seed,
        }

    print("=" * 68)
    print("Best-of-N: Oracle (any-seed success) vs Random (pick-1 expectation)")
    print("=" * 68)

    # Overall
    overall = bucket_report("Overall", tasks)
    # Per suite
    by_suite = defaultdict(list)
    for it in tasks:
        by_suite[it["suite"]].append(it)

    header = f"{'Bucket':<16}{'#Task':>7}{'Oracle%':>10}{'Random%':>10}{'First%':>10}{'Single%':>10}"
    print("\n[By suite]")
    print(header)
    for suite in sorted(by_suite):
        rep = bucket_report(suite, by_suite[suite])
        print(f"{rep['name']:<16}{rep['n_task']:>7}{rep['oracle']:>10.1f}{rep['random']:>10.1f}{rep['first_seed']:>10.1f}{rep['single']:>10.1f}")
    print("-" * len(header))
    print(f"{overall['name']:<16}{overall['n_task']:>7}{overall['oracle']:>10.1f}{overall['random']:>10.1f}{overall['first_seed']:>10.1f}{overall['single']:>10.1f}")

    # Per perturbation category
    if cat_map is not None:
        by_cat = defaultdict(list)
        for it in tasks:
            col = cat_map.get((it["suite"], it["task_id"]))
            if col:
                by_cat[col].append(it)
        if by_cat:
            print("\n[By perturbation category]")
            print(header)
            for col in COLUMN_ORDER:
                if col in by_cat:
                    rep = bucket_report(col, by_cat[col])
                    print(f"{rep['name']:<16}{rep['n_task']:>7}{rep['oracle']:>10.1f}{rep['random']:>10.1f}{rep['first_seed']:>10.1f}{rep['single']:>10.1f}")

    print("\nNote:")
    print("  Oracle = task counts success if >=1 of its seeds succeeded (upper bound).")
    print("  Random = analytic expectation of picking one random seed (= mean successes/n_seeds).")
    print("  First  = success rate when always picking the first seed (smallest seed id).")
    print("  Single = plain per-trajectory success rate (equals Random in expectation).")
    return overall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--classification", default=DEFAULT_CLASSIFICATION)
    args = ap.parse_args()

    tasks = collect_task_stats(args.output_dir)
    if not tasks:
        print("No result JSONs found.")
        return
    # seed-count sanity
    seed_counts = defaultdict(int)
    for it in tasks:
        seed_counts[it["n_seeds"]] += 1
    print(f"Result dir: {args.output_dir}")
    print(f"Total tasks: {len(tasks)}")
    print(f"Seeds-per-task distribution: {dict(seed_counts)}")

    cat_map = load_category_map(args.classification)
    summarize(tasks, cat_map)


if __name__ == "__main__":
    main()
