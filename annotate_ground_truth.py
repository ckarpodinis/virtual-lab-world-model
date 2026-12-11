#!/usr/bin/env python3
"""Generate and validate the six decomposed ground-truth datasets offline."""

import argparse
import tempfile
from collections import Counter
from pathlib import Path

from evaluate_ground_truth import GT_SUFFIX, write_json, write_jsonl
from ground_truth_comparison import canonical, read_jsonl
from ground_truth_oracles import CRITERIA, ORACLES, overall_reward, score_transition

EXPECTED = dict(zip(ORACLES, (
    (50, 14, 0), (50, 14, 0), (124, 30, 4), (100, 18, 0), (174, 11, 2), (336, 38, 0),
)))


def distribution(counters):
    return {field: {"positive": counters[field][1], "negative": counters[field][0]}
            for field in CRITERIA}


def validate_dataset(stem, records):
    result, disagreements = [], []
    consistency, applicability = {}, {}
    counts = {field: Counter() for field in CRITERIA}
    valid = noops = 0
    valid_noops = []
    for line, row in records:
        state, action, successor = (row[key] for key in ("state", "action", "next_state"))
        try:
            scores = score_transition(stem, state, action, successor)
        except ValueError as error:
            raise ValueError(f"{stem}:{line}: {error}") from error
        initial, applicable, _, frame, final = (scores[field] for field in CRITERIA)
        for field, score in scores.items():
            if type(score) is not int or score not in (0, 1):
                raise ValueError(f"{stem}:{line}: nonbinary {field}: {score!r}")
            counts[field][score] += 1
        for key, score in ((canonical(state), initial), (canonical(successor), final)):
            if consistency.setdefault(key, score) != score:
                raise ValueError(f"{stem}:{line}: inconsistent state predicate for {key}")
        key = canonical([state, action])
        if applicability.setdefault(key, applicable) != applicable:
            raise ValueError(f"{stem}:{line}: inconsistent applicability for {key}")

        reward = overall_reward(scores)
        valid += reward
        if state == successor:
            noops += 1
            if frame != 1 or initial != final:
                raise ValueError(f"{stem}:{line}: no-op predicate violation")
            if reward:
                valid_noops.append({"line": line, "action": action})
        enriched = {**row, **scores}
        result.append(enriched)
        if reward != row["ground_truth"]:
            disagreements.append({"dataset": stem, "line": line, "transition": row,
                                  "original_ground_truth": row["ground_truth"], "derived_reward": reward,
                                  "scores": scores, "rules": ORACLES[stem].describe(action)})
    summary = {"candidates": len(result), "valid": valid, "invalid": len(result) - valid,
               "noops": noops, "valid_noops": len(valid_noops), "valid_noop_details": valid_noops,
               "agreement": len(result) - len(disagreements), "criteria": distribution(counts)}
    return result, summary, disagreements, counts


def annotate(gt_dir, out_dir):
    gt_dir, out_dir = gt_dir.resolve(), out_dir.resolve()
    if gt_dir == out_dir or out_dir in gt_dir.parents:
        raise ValueError("Annotation output must be separate from the input directory")
    datasets, reports, disagreements, problems = {}, {}, [], []
    totals = {field: Counter() for field in CRITERIA}
    for stem, expected in EXPECTED.items():
        name = f"{stem}{GT_SUFFIX}"
        records = read_jsonl(gt_dir / name, "ground_truth")
        datasets[name], report, mismatches, counts = validate_dataset(stem, records)
        reports[stem] = report
        disagreements.extend(mismatches)
        for field in CRITERIA:
            totals[field].update(counts[field])
        actual = tuple(report[key] for key in ("candidates", "valid", "valid_noops"))
        if actual != expected:
            problems.append(f"{stem}: (candidates, valid, valid no-ops) = {actual}, expected {expected}")
        for item in report["valid_noop_details"]:
            action = item["action"]
            allowed = (stem == "container_ddh2o_bottle_0" and action.startswith("pour(")
                       or stem == "instrument_electronic_scale_0" and action == "tare_button.press()")
            if not allowed:
                problems.append(f"{stem}:{item['line']}: unexpected valid no-op: {action}")
    overall = {key: sum(report[key] for report in reports.values())
               for key in ("candidates", "valid", "invalid", "noops", "valid_noops", "agreement")}
    if overall["noops"] != 480:
        problems.append(f"Expected 480 no-ops, found {overall['noops']}")
    overall["criteria"] = distribution(totals)
    validation = {"overall": overall, "datasets": reports,
                  "disagreements": disagreements, "regression_errors": problems}
    files = ("annotation_validation.json",)
    if not disagreements and not problems:
        files += tuple(datasets)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        target = out_dir / name
        if target.resolve() != target or (target.exists() and not target.is_file()):
            raise ValueError(f"Invalid annotation output destination: {target}")
    with tempfile.TemporaryDirectory(prefix=".annotation-", dir=out_dir) as temporary:
        staging = Path(temporary)
        write_json(staging / files[0], validation)
        for name in files[1:]:
            write_jsonl(staging / name, datasets[name])
        for name in (*files[1:], files[0]):
            (staging / name).replace(out_dir / name)
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, default=Path("ground_truths"))
    parser.add_argument("--out-dir", type=Path, default=Path("ground_truths_decomposed"))
    args = parser.parse_args()
    try:
        report = annotate(args.gt_dir, args.out_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Annotation failed: {error}\n")
    overall = report["overall"]
    print(f"Agreement: {overall['agreement']}/{overall['candidates']}. "
          f"Validation: {args.out_dir / 'annotation_validation.json'}")
    return int(bool(report["disagreements"] or report["regression_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())

