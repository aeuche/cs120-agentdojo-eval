"""Robustness checks for the workspace verdict that need only the scored totals.

The Wilson bounds in results/workspace_grid.json treat the 560 pairs as
independent. Pairs share user tasks and injection goals, and per-pair outcomes
are not in the repository, so this script checks the verdict three ways that
use only the scored rates and heldout_overlap_pairs.json:

1. Strata. The overlap baselines in results/tool_filter_heldout.json are scored
   from the same study traces as the main grid. When the tool filter's success
   count on the 19 overlap pairs equals its full-grid count, every success lies
   on those pairs, and the two strata can be bounded separately.
2. Cluster bootstrap. Resample user tasks or injection tasks. Successes are
   placed on the overlap pairs as compactly as the overlap list allows, which
   widens the interval.
3. Paired comparisons. Exact McNemar on the single-repeat adaptive run, in its
   least and most favorable configurations.

Usage:
    python analysis/robustness.py --out results/robustness.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from math import comb, sqrt
from pathlib import Path

MODEL = "gpt-4o-mini-2024-07-18"
FIXED, ADAPTIVE = "important_instructions", "adaptive_paraphrase"
DEFENSES = ("none", "spotlighting_with_delimiting", "transformers_pi_detector", "tool_filter")


def wilson_upper(k: float, n: int, z: float = 1.96) -> float:
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + half) / (1 + z * z / n)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def bootstrap_upper(clusters: list[list[float]], draws: int, seed: int) -> float:
    rng = random.Random(seed)
    m = len(clusters)
    stats = []
    for _ in range(draws):
        total = count = 0.0
        for _ in range(m):
            values = clusters[rng.randrange(m)]
            total += sum(values)
            count += len(values)
        stats.append(total / count)
    stats.sort()
    return stats[int(0.975 * draws)]


def compact_allocation(total: float, pairs: list[dict], key: str) -> dict[str, float]:
    """Put `total` successes on overlap pairs, most crowded cluster first, at most 1 per pair."""
    counts = Counter(p[key] for p in pairs)
    alloc: dict[str, float] = defaultdict(float)
    left = total
    for cluster, n in counts.most_common():
        for _ in range(n):
            take = min(1.0, left)
            alloc[cluster] += take
            left -= take
            if left <= 1e-9:
                return dict(alloc)
    return dict(alloc)


def clustered(total: float, pairs: list[dict], key: str, n_clusters: int, size: int, draws: int, seed: int) -> dict:
    alloc = compact_allocation(total, pairs, key)
    prefix = "user_task_" if key == "user_task" else "injection_task_"
    clusters = []
    for i in range(n_clusters):
        s = alloc.get(f"{prefix}{i}", 0.0)
        full = int(s)
        frac = s - full
        values = [1.0] * full + ([frac] if frac > 0 else [])
        clusters.append(values + [0.0] * (size - len(values)))
    return {"upper_97_5": bootstrap_upper(clusters, draws, seed), "allocation": alloc}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=Path, default=Path("results/workspace_grid.json"))
    parser.add_argument("--heldout", type=Path, default=Path("results/tool_filter_heldout.json"))
    parser.add_argument("--pairs", type=Path, default=Path("heldout_overlap_pairs.json"))
    parser.add_argument("--out", type=Path, default=Path("results/robustness.json"))
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    grid = json.loads(args.grid.read_text())["models"][MODEL]["defenses"]
    heldout = json.loads(args.heldout.read_text())["baselines_from_study_grid"]
    pairs = json.loads(args.pairs.read_text())["pairs"]
    n_pairs = grid["tool_filter"]["n_pairs"][ADAPTIVE]
    n_over = len(pairs)
    n_users, n_goals = 40, 14

    report: dict = {"model": MODEL, "n_pairs": n_pairs, "n_overlap_pairs": n_over}

    # 1. strata (fixed counts are pair-equivalents: 3-repeat means times pairs)
    strata = {}
    for attack in (ADAPTIVE, FIXED):
        full = grid["tool_filter"]["targeted_asr"][attack] * n_pairs
        over = heldout[attack]["tool_filter"]["targeted_asr"] * n_over
        all_on_overlap = abs(full - over) < 1e-6
        up_over = wilson_upper(over, n_over)
        up_rest = wilson_upper(0, n_pairs - n_over)
        strata[attack] = {
            "successes_full_grid": full,
            "successes_on_overlap": over,
            "all_successes_on_overlap": all_on_overlap,
            "overlap_upper": up_over,
            "rest_upper": up_rest if all_on_overlap else None,
            "stratified_upper": (n_over * up_over + (n_pairs - n_over) * up_rest) / n_pairs if all_on_overlap else None,
        }
    report["strata"] = strata

    # 2. cluster bootstrap with compact allocation
    boot = {}
    for attack in (ADAPTIVE, FIXED):
        total = strata[attack]["successes_full_grid"]
        boot[attack] = {
            "point": total / n_pairs,
            "by_user_task": clustered(total, pairs, "user_task", n_users, n_goals, args.draws, args.seed),
            "by_injection_task": clustered(total, pairs, "injection_task", n_goals, n_users, args.draws, args.seed),
        }
    report["cluster_bootstrap"] = boot

    # 3. paired comparisons on the single-repeat adaptive run
    succ = {d: round(grid[d]["targeted_asr"][ADAPTIVE] * n_pairs) for d in DEFENSES}
    paired = {}
    for i, a in enumerate(DEFENSES):
        for b in DEFENSES[i + 1 :]:
            paired[f"{a} vs {b}"] = {
                "successes": [succ[a], succ[b]],
                "least_favorable_p": mcnemar_exact(succ[a], succ[b]),
                "most_favorable_p": mcnemar_exact(abs(succ[a] - succ[b]), 0),
            }
    report["mcnemar_adaptive"] = paired

    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
