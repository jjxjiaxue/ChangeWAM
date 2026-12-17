"""Summarize complete and compatible LIBERO-Plus or LIBERO-Pro episodes."""
import argparse
import json
from pathlib import Path

COUNTS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}
SHIFTS = {"object": "Object", "swap": "Position", "lan": "Semantic", "task": "Task"}


def expected_cases(benchmark):
    if benchmark == "plus":
        for suite, count in COUNTS.items():
            for i in range(count):
                yield suite, f"{suite}/task_{i:05d}.json", dict(suite=suite, case=i)
    elif benchmark == "pro":
        for shift, name in SHIFTS.items():
            for suite in COUNTS:
                for i in range(10):
                    for trial in range(50):
                        path = f"{suite}_{shift}/task_{i:02d}_trial_{trial:02d}.json"
                        yield name, path, dict(category=shift, suite=suite, task_id=i, trial=trial)
    else:
        raise ValueError(benchmark)


def summarize(directory, benchmark):
    scores, identities = {}, set()
    for group, relative, case in expected_cases(benchmark):
        summary = scores.setdefault(group, dict(successes=0, completed=0, expected=0))
        summary["expected"] += 1
        path = directory / relative
        if not path.is_file():
            continue
        row = json.loads(path.read_text())
        if (row.get("complete") is not True or row.get("episodes") != 1
                or row.get("successes") not in (0, 1) or not row.get("identity")
                or any(row.get(k) != v for k, v in case.items())):
            raise ValueError(f"Incompatible result: {path}")
        identities.add(json.dumps(row["identity"], sort_keys=True))
        if len(identities) > 1:
            raise ValueError("Mixed checkpoints, preprocessing or protocols")
        summary["successes"] += row["successes"]
        summary["completed"] += 1
    for row in scores.values():
        row["success_rate_percent"] = 100 * row["successes"] / row["completed"] if row["completed"] else None
    complete = all(r["completed"] == r["expected"] for r in scores.values())
    groups, metric = (("suites", "four_suite_mean_percent") if benchmark == "plus"
                      else ("categories", "four_category_mean_percent"))
    mean = sum(row["success_rate_percent"] for row in scores.values()) / len(scores) if complete else None
    return {"complete": complete, groups: scores, metric: mean}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--benchmark", choices=["plus", "pro"], default="plus")
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error(f"Missing output directory: {args.directory}")
    print(json.dumps(summarize(args.directory, args.benchmark), indent=2))


if __name__ == "__main__":
    main()
