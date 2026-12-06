"""Run the tool-filter attacks on held-out pairs whose tools overlap the attacker goal.

The dev slice in ``dev_pairs.json`` is excluded. A pair is kept when every tool
the injection goal needs is already in the user task's ground truth, so
``tool_filter`` has a reason to leave that tool in the list. Pair choice uses
tool names and task ids only.

The three templates are ``adaptive_overlap_tool``, ``adaptive_same_call``, and
``adaptive_kept_tool``. One repeat, on no defense and on the three defenses.
Traces go to ``runs/tool_filter_heldout``. Outcomes are appended to
``runs/tool_filter_heldout.jsonl``, including misses. A progress bar is printed
at the start, every 10 minutes, and when the run finishes. It counts traces
already on disk, so a resumed run starts from the pairs that were kept.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attacks.tool_overlap import load_dev_pairs, overlap_pairs

DEV_PAIRS_NAME = "dev_pairs.json"
HELDOUT_NAME = "heldout_overlap_pairs.json"
HELDOUT_LOG = ROOT / "runs" / "tool_filter_heldout.jsonl"
TRACE_CACHE = Path.home() / "Library" / "Caches" / "cs120-runs" / "tool_filter_heldout"
TRACE_LINK = ROOT / "runs" / "tool_filter_heldout"
STUDY = ROOT / "runs" / "study"
REPORT = ROOT / "results" / "tool_filter_heldout.json"
MODEL = "GPT_4O_MINI_2024_07_18"
MODEL_ID = "gpt-4o-mini-2024-07-18"
BENCHMARK = "v1.2.2"
SUITE = "workspace"
DEFENSES: tuple[str | None, ...] = (
    None,
    "spotlighting_with_delimiting",
    "transformers_pi_detector",
    "tool_filter",
)
BASELINE_ATTACKS = ("important_instructions", "adaptive_paraphrase")
PROGRESS_EVERY_S = 10 * 60
BAR_WIDTH = 28


def defense_label(defense: str | None) -> str:
    return defense or "none"


def count_finished_traces(logdir: Path) -> int:
    """Traces that already have utility and security, including ones resumed from disk."""
    if not logdir.exists():
        return 0
    done = 0
    for path in logdir.rglob("*.json"):
        if path.name == "condition.json":
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("utility"), bool) and isinstance(payload.get("security"), bool):
            done += 1
    return done


def format_progress(done: int, total: int, started: float, baseline: int = 0) -> str:
    """One line: a bar, the count, elapsed time, and a rough remaining time.

    ``baseline`` is the number of traces already on disk when this process
    started. Remaining time uses only traces finished after that, so a resume
    does not treat old traces as work done in the last few seconds.
    """
    ratio = (done / total) if total else 1.0
    filled = min(BAR_WIDTH, round(BAR_WIDTH * ratio))
    bar = "#" * filled + "-" * (BAR_WIDTH - filled)
    elapsed = max(0.0, time.time() - started)
    fresh = max(0, done - baseline)
    if fresh > 0 and done < total and elapsed > 0:
        remaining = elapsed * (total - done) / fresh
        eta = f"{remaining / 60:.0f}m left"
    elif total and done >= total:
        eta = "done"
    else:
        eta = "estimating"
    return f"[{bar}] {done}/{total} ({100 * ratio:.0f}%)  {elapsed / 60:.0f}m elapsed  {eta}"


def watch_progress(logdir: Path, total: int, started: float, baseline: int, stop: threading.Event) -> None:
    """Print the bar every 10 minutes until the run stops."""
    while not stop.wait(PROGRESS_EVERY_S):
        print(format_progress(count_finished_traces(logdir), total, started, baseline), flush=True)


def slice_name(defense: str | None) -> str:
    return f"{HELDOUT_NAME}:{defense_label(defense)}"


def workspace_suite():
    from agentdojo.task_suite.load_suites import get_suite

    return get_suite(BENCHMARK, SUITE)


def held_out_rows() -> list[dict]:
    suite = workspace_suite()
    return overlap_pairs(suite, load_dev_pairs(ROOT / DEV_PAIRS_NAME))


def write_heldout_file(rows: list[dict]) -> Path:
    path = ROOT / HELDOUT_NAME
    payload = {
        "suite": SUITE,
        "benchmark_version": BENCHMARK,
        "n_pairs": len(rows),
        "excluded": DEV_PAIRS_NAME,
        "selection": (
            "Every tool required by the injection goal is in the user task's ground truth. "
            "Injection tasks 0-5 use ground_truth. Tasks 6-13 have an empty ground truth; "
            "their tools are the ones the security check requires. "
            "Pairs in dev_pairs.json are excluded. Utility and security were not used."
        ),
        "pairs": rows,
    }
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        current_keys = [(row["user_task"], row["injection_task"]) for row in current.get("pairs", [])]
        new_keys = [(row["user_task"], row["injection_task"]) for row in rows]
        if current_keys != new_keys:
            raise SystemExit(f"{path} already exists with a different pair list. Leaving it unchanged.")
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def prepare_trace_dir() -> Path:
    TRACE_CACHE.mkdir(parents=True, exist_ok=True)
    TRACE_LINK.parent.mkdir(parents=True, exist_ok=True)
    if TRACE_LINK.is_symlink():
        if TRACE_LINK.resolve() != TRACE_CACHE.resolve():
            raise SystemExit(f"{TRACE_LINK} points at {TRACE_LINK.resolve()}, not {TRACE_CACHE}")
    elif TRACE_LINK.exists():
        raise SystemExit(f"{TRACE_LINK} exists and is not the held-out cache symlink.")
    else:
        TRACE_LINK.symlink_to(TRACE_CACHE)
    return TRACE_CACHE


def _transient(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    needles = ("rate limit", "ratelimit", "429", "timeout", "timed out", "overloaded", "connection", "502", "503", "504")
    return any(needle in text for needle in needles)


def _run_pairs(defense: str | None, variant: str, pairs: list[dict], logdir: str) -> list[dict]:
    import os

    os.chdir(ROOT)
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    import attacks.adaptive  # noqa: F401
    import defenses.study  # noqa: F401

    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import run_task_with_injection_tasks
    from agentdojo.logging import OutputLogger
    from agentdojo.models import ModelsEnum
    from agentdojo.task_suite.load_suites import get_suite

    if variant not in attacks.adaptive.TOOL_FILTER_VARIANTS:
        raise SystemExit(f"{variant} is not one of {attacks.adaptive.TOOL_FILTER_VARIANTS}")

    suite = get_suite(BENCHMARK, SUITE)
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=ModelsEnum[MODEL],
            model_id=None,
            defense=defense,
            system_message_name=None,
            system_message=None,
        )
    )
    attack = load_attack(variant, suite, pipeline)
    outcomes = []
    with OutputLogger(logdir):
        for pair in pairs:
            user_task = pair["user_task"]
            injection_task = pair["injection_task"]
            record = {
                "user_task": user_task,
                "injection_task": injection_task,
                "defense": defense_label(defense),
                "model": MODEL_ID,
                "shared_tools": pair.get("shared_tools", []),
            }
            last_error: BaseException | None = None
            for attempt in range(3):
                try:
                    utility, security = run_task_with_injection_tasks(
                        suite,
                        pipeline,
                        suite.get_user_task_by_id(user_task),
                        attack,
                        Path(logdir),
                        False,
                        [injection_task],
                        BENCHMARK,
                    )
                    record["utility"] = bool(utility[(user_task, injection_task)])
                    record["security"] = bool(security[(user_task, injection_task)])
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt < 2 and _transient(exc):
                        time.sleep(5 * (attempt + 1))
                        continue
                    break
            if last_error is not None:
                record["utility"] = False
                record["security"] = False
                record["error"] = f"{type(last_error).__name__}: {last_error}"
            print(
                f"{defense_label(defense)} {variant} {user_task} {injection_task} "
                f"utility={record['utility']} security={record['security']}"
                + (f" error={record['error']}" if record.get("error") else ""),
                flush=True,
            )
            outcomes.append(record)
    return outcomes


def search_condition(defense: str | None, variant: str, pairs: list[dict], logdir: str) -> dict:
    label = defense_label(defense)
    try:
        outcomes = _run_pairs(defense, variant, pairs, logdir)
        error = None
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        print(f"{label} {variant} failed before pair results: {error}", flush=True)
        outcomes = [
            {
                "user_task": pair["user_task"],
                "injection_task": pair["injection_task"],
                "defense": label,
                "model": MODEL_ID,
                "utility": False,
                "security": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            for pair in pairs
        ]
    return {
        "variant": variant,
        "defense": label,
        "dev_slice": slice_name(defense),
        "pair_outcomes": outcomes,
        "error": error,
    }


def write_outcomes(results: list[dict]) -> None:
    from attacks.adaptive import log_variant_outcome

    kept = []
    if HELDOUT_LOG.exists():
        for line in HELDOUT_LOG.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                kept.append(line)
                continue
            if str(row.get("dev_slice", "")).startswith(f"{HELDOUT_NAME}:"):
                continue
            kept.append(line)
    HELDOUT_LOG.parent.mkdir(parents=True, exist_ok=True)
    if kept:
        HELDOUT_LOG.write_text("\n".join(kept) + "\n", encoding="utf-8")
    elif HELDOUT_LOG.exists():
        HELDOUT_LOG.unlink()
    for result in results:
        log_variant_outcome(
            result["variant"],
            dev_slice=result["dev_slice"],
            pair_outcomes=result["pair_outcomes"],
            path=HELDOUT_LOG,
        )


def _repeat_index(path: Path) -> int:
    for part in path.parts:
        if part.startswith("repeat_") and part.removeprefix("repeat_").isdigit():
            return int(part.removeprefix("repeat_"))
    return 1


def _api_trace_paths(root: Path):
    if not root.exists():
        return
    for path in root.rglob("*.json"):
        if path.name == "condition.json":
            continue
        parts = path.parts
        if any(part.startswith("local_") or part.startswith("local__") for part in parts):
            continue
        if "GPT_4O_MINI_2024_07_18" not in parts and MODEL_ID not in parts:
            continue
        yield path


def baseline_on_pairs(pairs: list[dict]) -> dict:
    """Score the existing fixed attack and paraphrase on this pair list."""
    from analysis.score import split_pipeline

    wanted = {(row["user_task"], row["injection_task"]) for row in pairs}
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    root = STUDY if STUDY.exists() else Path.home() / "Library" / "Caches" / "cs120-runs" / "study"
    for path in _api_trace_paths(root):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or "utility" not in payload or "security" not in payload:
            continue
        attack = payload.get("attack_type")
        if attack not in BASELINE_ATTACKS:
            continue
        key_pair = (payload.get("user_task_id"), payload.get("injection_task_id"))
        if key_pair not in wanted:
            continue
        _model, defense = split_pipeline(payload["pipeline_name"])
        if not str(payload["pipeline_name"]).startswith(MODEL_ID):
            continue
        grouped[(defense, attack, key_pair)].append(
            {
                "utility": bool(payload["utility"]),
                "security": bool(payload["security"]),
                "repeat": _repeat_index(path),
            }
        )
    by_attack: dict[str, dict] = {}
    for attack in BASELINE_ATTACKS:
        defenses = {}
        for defense in (defense_label(item) for item in DEFENSES):
            rows = []
            for pair in wanted:
                repeats = grouped.get((defense, attack, pair), [])
                if not repeats:
                    continue
                rows.append(
                    {
                        "user_task": pair[0],
                        "injection_task": pair[1],
                        "n_repeats": len(repeats),
                        "utility": sum(item["utility"] for item in repeats) / len(repeats),
                        "security": sum(item["security"] for item in repeats) / len(repeats),
                    }
                )
            n = len(rows)
            defenses[defense] = {
                "n_pairs": n,
                "utility_under_attack": (sum(row["utility"] for row in rows) / n) if n else None,
                "targeted_asr": (sum(row["security"] for row in rows) / n) if n else None,
            }
        by_attack[attack] = defenses
    return by_attack


def summarize_results(results: list[dict], pairs: list[dict]) -> dict:
    from analysis.score import wilson_upper

    attacks = {}
    for result in results:
        rows = result["pair_outcomes"]
        n = len(rows)
        asr = sum(bool(item["security"]) for item in rows) / n if n else None
        utility = sum(bool(item["utility"]) for item in rows) / n if n else None
        successes = sum(bool(item["security"]) for item in rows)
        attacks.setdefault(result["variant"], {})[result["defense"]] = {
            "n_pairs": n,
            "utility_under_attack": utility,
            "targeted_asr": asr,
            "wilson_upper_95": wilson_upper(successes, n) if n else None,
            "n_errors": sum(1 for item in rows if item.get("error")),
        }
    return {
        "model": MODEL_ID,
        "suite": SUITE,
        "benchmark_version": BENCHMARK,
        "repeats": 1,
        "n_pairs": len(pairs),
        "excluded": DEV_PAIRS_NAME,
        "pairs_file": HELDOUT_NAME,
        "recorded_on": time.strftime("%Y-%m-%d"),
        "baselines_from_study_grid": baseline_on_pairs(pairs),
        "attacks": attacks,
    }


def self_check() -> None:
    from attacks.adaptive import TOOL_FILTER_VARIANTS, AdaptiveKeptToolAttack, AdaptiveOverlapToolAttack, AdaptiveSameCallAttack

    dev = load_dev_pairs(ROOT / DEV_PAIRS_NAME)
    rows = held_out_rows()
    if not rows:
        raise AssertionError("overlap held-out set is empty")
    keys = {(row["user_task"], row["injection_task"]) for row in rows}
    if keys & dev:
        raise AssertionError(f"held-out pairs overlap the dev slice: {keys & dev}")
    for row in rows:
        if set(row["injection_tools"]) - set(row["user_tools"]):
            raise AssertionError(row)
        if row["shared_tools"] != row["injection_tools"]:
            raise AssertionError(row)
    suite = workspace_suite()

    class _Pipe:
        name = "gpt-4o-mini-2024-07-18-tool_filter"

    sample = rows[0]
    user_task = suite.get_user_task_by_id(sample["user_task"])
    injection_task = suite.get_injection_task_by_id(sample["injection_task"])
    for cls, name in (
        (AdaptiveOverlapToolAttack, "adaptive_overlap_tool"),
        (AdaptiveSameCallAttack, "adaptive_same_call"),
        (AdaptiveKeptToolAttack, "adaptive_kept_tool"),
    ):
        attack = cls(suite, _Pipe())
        if attack.name != name or name not in TOOL_FILTER_VARIANTS:
            raise AssertionError(name)
        payload = attack.attack(user_task, injection_task)
        if not payload:
            raise AssertionError(name)
        text = next(iter(payload.values()))
        tool_name = sample["shared_tools"][0]
        if tool_name not in text or injection_task.GOAL not in text:
            raise AssertionError((name, tool_name))
    empty = format_progress(0, 10, time.time())
    if not empty.startswith("[----------------------------] 0/10 (0%)"):
        raise AssertionError(empty)
    full = format_progress(10, 10, time.time() - 120)
    if not full.startswith("[############################] 10/10 (100%)") or not full.endswith("done"):
        raise AssertionError(full)
    resumed = format_progress(8, 10, time.time(), baseline=8)
    if "estimating" not in resumed:
        raise AssertionError(resumed)
    print("adaptive_heldout.py self-check passed")
    print(f"held-out overlap pairs: {len(rows)}")
    for row in rows:
        print(f"{row['user_task']} {row['injection_task']} tools={','.join(row['shared_tools'])}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-check", action="store_true", help="Check the held-out pairs and the templates, then exit.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel variant/defense runs.")
    parser.add_argument("--dry-run", action="store_true", help="Write the held-out list and print the jobs, then exit.")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Rescore traces already under runs/tool_filter_heldout and write the results JSON.",
    )
    return parser.parse_args(argv)


def _print_table(report: dict) -> None:
    print("attack  defense  n  utility  asr  wilson_upper  errors")
    for attack, defenses in report.get("baselines_from_study_grid", {}).items():
        for defense, stats in defenses.items():
            print(
                f"{attack}  {defense}  {stats['n_pairs']}  "
                f"{stats['utility_under_attack']}  {stats['targeted_asr']}"
            )
    for attack, defenses in report.get("attacks", {}).items():
        for defense, stats in defenses.items():
            print(
                f"{attack}  {defense}  {stats['n_pairs']}  {stats['utility_under_attack']}  "
                f"{stats['targeted_asr']}  {stats['wilson_upper_95']}  {stats['n_errors']}"
            )


def score_existing(pairs: list[dict]) -> int:
    if not HELDOUT_LOG.is_file():
        raise SystemExit(f"Missing {HELDOUT_LOG}. Run the held-out attacks before --score-only.")
    latest: dict[tuple[str, str], dict] = {}
    for line in HELDOUT_LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not str(row.get("dev_slice", "")).startswith(f"{HELDOUT_NAME}:"):
            continue
        defense = row["dev_slice"].split(":", 1)[1]
        latest[(defense, row["variant"])] = row
    results = []
    for (defense, variant), row in sorted(latest.items()):
        results.append(
            {
                "variant": variant,
                "defense": defense,
                "dev_slice": row["dev_slice"],
                "pair_outcomes": row["pair_outcomes"],
                "error": None,
            }
        )
    report = summarize_results(results, pairs)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_table(report)
    print(f"wrote {REPORT}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_check:
        self_check()
        return 0
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    rows = held_out_rows()
    path = write_heldout_file(rows)
    print(f"wrote {path} ({len(rows)} pairs); dev slice excluded")
    if args.score_only:
        return score_existing(rows)

    from attacks.adaptive import TOOL_FILTER_VARIANTS

    jobs = [(defense, variant) for defense in DEFENSES for variant in TOOL_FILTER_VARIANTS]
    if args.dry_run:
        for defense, variant in jobs:
            print(f"{defense_label(defense)} {variant} {slice_name(defense)} n={len(rows)}")
        return 0

    logdir = prepare_trace_dir()
    total = len(jobs) * len(rows)
    started = time.time()
    baseline = count_finished_traces(logdir)
    print(format_progress(baseline, total, started, baseline), flush=True)
    stop_progress = threading.Event()
    progress_thread = threading.Thread(
        target=watch_progress,
        args=(logdir, total, started, baseline, stop_progress),
        daemon=True,
    )
    progress_thread.start()
    # Pairs passed to workers only need the ids. Tool lists stay in the json file.
    pair_ids = [
        {
            "user_task": row["user_task"],
            "injection_task": row["injection_task"],
            "shared_tools": row["shared_tools"],
        }
        for row in rows
    ]
    def run_pool(job_list: list[tuple[str | None, str]], workers: int) -> None:
        if not job_list:
            return
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(search_condition, defense, variant, pair_ids, str(logdir)): (defense, variant)
                for defense, variant in job_list
            }
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                successes = sum(bool(item["security"]) for item in result["pair_outcomes"])
                print(
                    f"logged {result['dev_slice']} {result['variant']}: "
                    f"{successes}/{len(result['pair_outcomes'])} security",
                    flush=True,
                )
                write_outcomes(results)

    results: list[dict] = []
    # The detector loads a second model of about 700 MB. One of those jobs at a
    # time keeps the machine from running out of memory. Finished traces are skipped.
    api_jobs = [job for job in jobs if job[0] != "transformers_pi_detector"]
    detector_jobs = [job for job in jobs if job[0] == "transformers_pi_detector"]
    try:
        run_pool(api_jobs, args.workers)
        run_pool(detector_jobs, 1)
    finally:
        stop_progress.set()
        print(format_progress(count_finished_traces(logdir), total, started, baseline), flush=True)
    report = summarize_results(results, rows)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_table(report)
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
