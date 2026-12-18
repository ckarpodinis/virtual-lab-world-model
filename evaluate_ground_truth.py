#!/usr/bin/env python3
"""Compare judged transitions and recompute paired rule extraction offline."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from action_identity import Canonicalizer
from epistemic_diagnostics import config_path
from ground_truth_epistemic import epistemic_report
from ground_truth_comparison import (
    COUNT_KEYS, FIELDS, compare_causal_rules, compare_preconditions, component_scores,
    grouped_metrics, judgment_diagnostics, match_transitions, metrics, read_jsonl, summarize,
)
from ground_truth_propagation import (
    applicability_groups, causal_witnesses, coverage as diagnostic_coverage, precondition_witnesses,
    propagation_diagnostics, rule_witness_summary,
)
from ground_truth_reports import judgment_html, rules_html, summary_html
from run_pipeline import DEFAULT_THRESHOLD

ROOT = Path(__file__).resolve().parent
GT_SUFFIX = "_ground_truth.jsonl"
TEMPLATE_SUFFIX = "_mdp_template.json"
EXTRACTORS = ("build_possibilistic_world_model.py", "extract_preconditions_possibilistic.py",
              "extract_causal_rules.py")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_gt_transition(annotation):
    return {
        **{field: annotation[field] for field in FIELDS},
        "reward": annotation["ground_truth"],
        "is_noop": annotation["state"] == annotation["next_state"],
        **component_scores(annotation),
        **{field: annotation[field] for field in ("reason", "error_type") if field in annotation},
    }


def extract(mdps, directory, source, template, templates, rules, threshold, ignore_features):
    world = directory / f"{source}_world_model.json"
    preconditions = directory / f"{source}_preconditions.json"
    commands = [
        [mdps, "-o", world, "--threshold", threshold],
        [world, "--template", template, "-o", preconditions],
        [*templates, preconditions, "-o", rules],
    ]
    if ignore_features:
        commands[0].extend(["--ignore-features", *ignore_features])
    for script, arguments in zip(EXTRACTORS, commands):
        result = subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, arguments)],
                                env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
                                encoding="utf-8", errors="replace")
        if result.returncode:
            raise ValueError(f"{source} {script} exited {result.returncode}:\n"
                             f"{result.stderr or result.stdout}")
    return read_json(preconditions), read_json(rules)


def extract_pair(out_dir, directory, stem, pairs, template, templates, threshold, ignore_features):
    llm_mdps, gt_mdps = (directory / f"{source}_mdps.jsonl" for source in ("llm", "gt"))
    write_jsonl(llm_mdps, (row for _, row, _ in pairs))
    write_jsonl(
            gt_mdps,
            (build_gt_transition(annotation) for _, _, annotation in pairs)
    )
    outputs = {}
    for source, mdps in (("llm", llm_mdps), ("gt", gt_mdps)):
        # Keep each collection directly usable by evaluate_precedence.py. Stage raw rule
        # files with the subject artifacts until both extraction runs have succeeded.
        rules = directory / f"{source}_rules.json"
        outputs[source] = extract(mdps, directory, source, template, templates, rules,
                                  threshold, ignore_features)
    comparisons = {
        "preconditions": compare_preconditions(outputs["llm"][0], outputs["gt"][0]),
        "causal_rules": compare_causal_rules(outputs["llm"][1], outputs["gt"][1]),
    }
    for source in ("llm", "gt"):
        (directory / f"{source}_rules.json").replace(out_dir / f"{source}_rules" / f"{stem}_rules.json")
    return comparisons


def prepare_output(out_dir, inputs):
    out_dir = out_dir.resolve()
    for path in inputs:
        path = path.resolve()
        if path == out_dir or out_dir in path.parents:
            raise ValueError(f"Output directory must not overlap input directory {path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def previous_artifacts(out_dir):
    summary = out_dir / "summary.json"
    if not summary.exists() and not summary.is_symlink():
        return set()
    if summary.resolve() != summary:
        raise ValueError(f"Report path must not be a link: {summary}")
    previous = read_json(summary)
    stems = previous.get("datasets") if isinstance(previous, dict) else None
    if not isinstance(stems, dict) or "overall" not in previous:
        raise ValueError(f"Existing summary is not a ground-truth evaluation: {summary}")
    paths = {Path(name) for name in ("summary.html", "summary.json", "evaluation_config.json")}
    for stem in stems:
        if stem in {"", ".", ".."} or Path(stem).name != stem:
            raise ValueError(f"Invalid dataset name in {summary}: {stem!r}")
        names = [
            "judgment_comparison.json", f"{stem}_judgment_diff.html",
            "preconditions_comparison.json", "preconditions_diff.html",
            "causal_rules_comparison.json", "causal_rules_diff.html",
        ]
        for source in ("llm", "gt"):
            names.extend(f"{source}_{suffix}" for suffix in (
                "mdps.jsonl", "world_model.json", "preconditions.json", "rules.json",
            ))
            paths.add(Path(f"{source}_rules") / f"{stem}_rules.json")
        paths.update(Path(stem) / name for name in names)
    return paths


def publish_reports(staging, out_dir, previous):
    files = {path.relative_to(staging) for path in staging.rglob("*") if path.is_file()}
    for relative in files | previous:
        target = out_dir / relative
        if target.resolve() != target or (target.exists() and not target.is_file()):
            raise ValueError(f"Invalid evaluation artifact destination: {target}")
        if relative in files and relative not in previous and target.exists():
            raise ValueError(f"Evaluation would overwrite an unrelated file: {target}")
    for directory in sorted(path for path in staging.iterdir() if path.is_dir()):
        (out_dir / directory.name).mkdir(exist_ok=True)
    for relative in sorted(previous - files):
        (out_dir / relative).unlink(missing_ok=True)
    for relative in sorted(files, key=lambda path: (path.name.startswith("summary."), path)):
        (staging / relative).replace(out_dir / relative)


def evaluate(gt_dir, llm_dir, templates_dir, out_dir, *, threshold=DEFAULT_THRESHOLD,
             ignore_features=(), allow_partial=False):
    for directory in (gt_dir, llm_dir, templates_dir):
        if not directory.is_dir():
            raise ValueError(f"Input directory does not exist: {directory}")
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    gt_paths = {path.name.removesuffix(GT_SUFFIX): path for path in sorted(gt_dir.glob(f"*{GT_SUFFIX}"))}
    templates = {path.name.removesuffix(TEMPLATE_SUFFIX): path
                 for path in sorted(templates_dir.glob(f"*{TEMPLATE_SUFFIX}"), key=str)}
    if not gt_paths:
        raise ValueError(f"No *{GT_SUFFIX} datasets found in {gt_dir}")
    if not templates:
        raise ValueError(f"No *{TEMPLATE_SUFFIX} files found in {templates_dir}")
    if any(stem in {"", ".", "..", "gt_rules", "llm_rules", "summary.json", "summary.html",
                    "evaluation_config.json"} for stem in gt_paths):
        raise ValueError("A GT file has an empty or reserved dataset stem")
    if gt_dir.resolve() in out_dir.resolve().parents:
        raise ValueError("Generated artifacts must be outside the GT directory")
    out_dir = prepare_output(out_dir, (gt_dir, llm_dir, templates_dir))
    lock = out_dir / ".evaluation-in-progress"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as error:
        raise ValueError(f"Evaluation output is already locked: {out_dir}") from error
    try:
        previous = previous_artifacts(out_dir)
        with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=out_dir) as temporary:
            staging = Path(temporary)
            (staging / "llm_rules").mkdir()
            (staging / "gt_rules").mkdir()
            summary = evaluate_datasets(gt_paths, llm_dir, templates, staging, threshold,
                                        tuple(ignore_features), allow_partial)
            publish_reports(staging, out_dir, previous)
    finally:
        lock.unlink()
    print(f"Evaluation summary: {out_dir / 'summary.html'}")
    return summary


def judgment_experiment(llm_path, llm_fingerprint):
    path = config_path(llm_path)
    if not path.is_file():
        return {"configuration_status": "unavailable"}
    try:
        config = read_json(path)
        if (not isinstance(config, dict) or config.get("status") != "completed" or
                config.get("judged_sha256") != llm_fingerprint["sha256"]):
            return {"configuration_status": "unverified", "path": str(path.resolve())}
        return {"configuration_status": "verified", "file": fingerprint(path), "details": config}
    except (OSError, ValueError):
        return {"configuration_status": "unreadable", "path": str(path.resolve())}


def evaluate_datasets(gt_paths, llm_dir, templates, out_dir, threshold, ignore_features,
                      allow_partial):
    config = {
        "repository_revision": revision(), "python_version": sys.version.split()[0],
        "threshold": threshold, "ignore_features": ignore_features, "allow_partial": allow_partial,
        "templates": [fingerprint(path) for path in templates.values()],
        "oracle_specification": fingerprint(ROOT / "ground_truths/oracle_specification.md"),
        "gt_datasets": [fingerprint(path) for path in gt_paths.values()],
        "implementation": [fingerprint(ROOT / name) for name in (
            *EXTRACTORS, "action_identity.py", "evaluate_ground_truth.py",
            "ground_truth_comparison.py", "ground_truth_reports.py", "ground_truth_oracles.py",
            "ground_truth_propagation.py", "ground_truth_epistemic.py", "epistemic_diagnostics.py",
        )],
        "judgment_sources": {
            "llm": "original reward",
            "gt": "manual labels, component scores and diagnostics from GT annotations",
        },
        "llm_extraction": "recomputed",
    }
    config["judgment_experiments"] = {}
    summary = {"datasets": {}, "templates_without_gt": sorted(templates.keys() - gt_paths.keys()),
               "overall": {}, "rules": {}, "failed": False}
    rule_totals = {name: Counter() for name in ("preconditions", "applicability",
                                                   "causal_rules", "directed_edges")}
    all_rows = []
    canonicalizer = None
    for stem, gt_path in gt_paths.items():
        llm_path = llm_dir / f"{stem}_mdps.jsonl"
        has_llm = llm_path.is_file()
        directory = out_dir / stem
        directory.mkdir()
        item = {
            "gt_input": fingerprint(gt_path),
            "llm_input": fingerprint(llm_path) if has_llm else None,
            "expected_llm_input": str(llm_path.resolve()),
            "template": str(templates[stem].resolve()) if stem in templates else None,
            "reports": {}, "metrics": metrics({}), "status": "blocked",
        }
        summary["datasets"][stem] = item
        if has_llm:
            config["judgment_experiments"][stem] = judgment_experiment(llm_path, item["llm_input"])
        try:
            gt = read_jsonl(gt_path, "ground_truth")
            llm = read_jsonl(llm_path, "reward") if has_llm else []
            rows, pairs, duplicates = match_transitions(llm, gt)
            for row in rows:
                row['mdp'] = stem
            all_rows.extend(rows)
            counts = summarize(rows)
            conflicts = sum(group["conflicting_gt"] for group in duplicates)
            unmatched = counts["unmatched_llm"] + counts["unmatched_gt"]
            item.update(metrics=counts, duplicate_identities=len(duplicates),
                        conflicting_gt_identities=conflicts,
                        judgment_coverage="full" if not unmatched and pairs else
                        "matched_subset" if pairs else "none")
            diagnostics = judgment_diagnostics(rows)
            item['criteria'] = diagnostics['criteria']
            propagation = propagation_diagnostics(rows, threshold, ignore_features, detailed=True)
            epistemic = epistemic_report(rows, detailed=True)
            experiment = config["judgment_experiments"].get(stem)
            if experiment is not None:
                experiment["observed_diagnostic_coverage"] = epistemic["coverage"]
                experiment["epistemic_diagnostics_enabled"] = (
                    True if epistemic["coverage"]["available"] else
                    experiment.get("details", {}).get("epistemic_diagnostics_enabled")
                )
            report = dict(metrics=counts, transitions=rows, duplicates=duplicates, diagnostics=diagnostics,
                          epistemic_uncertainty=epistemic,
                          criterion_error_propagation=propagation,
                          by_action=grouped_metrics(rows, "action"),
                          by_error_type=grouped_metrics(rows, "error_type"))
            write_json(directory / "judgment_comparison.json", report)
            html_file = f"{stem}_judgment_diff.html"
            (directory / html_file).write_text(judgment_html(stem, report), encoding="utf-8")
            item["reports"]["Judgments"] = html_file
            problems = []
            if not has_llm:
                problems.append(f"Missing LLM judgments: {llm_path}")
            if stem not in templates:
                problems.append(f"Missing subject template: {stem}{TEMPLATE_SUFFIX}")
            if conflicts:
                problems.append(f"{conflicts} conflicting GT duplicate identities")
            if not pairs:
                problems.append("No matched transitions")
            if unmatched and not allow_partial:
                problems.append("Strict matching requires equal transition multiplicities")
            if problems:
                raise ValueError(". ".join(problems))
            comparisons = extract_pair(out_dir, directory, stem, pairs, templates[stem],
                                       list(templates.values()), threshold, ignore_features)
            if canonicalizer is None:
                canonicalizer = Canonicalizer([read_json(path) for path in templates.values()])
            worlds = {side: read_json(directory / f"{side}_world_model.json") for side in ("gt", "llm")}
            groups = applicability_groups(propagation["transitions"], threshold, ignore_features)
            preconditions = precondition_witnesses(comparisons["preconditions"], groups, worlds)
            causal = causal_witnesses(comparisons["causal_rules"], preconditions, canonicalizer,
                                      read_json(templates[stem])["object"])
            comparisons["preconditions"]["criterion_error_propagation"] = preconditions
            comparisons["causal_rules"]["criterion_error_propagation"] = causal
            item["rule_witnesses"] = rule_witness_summary(preconditions, causal)
            item["rule_counts"] = {}
            coverage = "partial" if unmatched else "full"
            for name, comparison in comparisons.items():
                filename = f"{name}_diff.html"
                comparison["coverage"] = coverage
                write_json(directory / f"{name}_comparison.json", comparison)
                (directory / filename).write_text(
                    rules_html(f"{stem} — {name.replace('_', ' ')} ({coverage} coverage)", comparison,
                               witness_page=html_file),
                    encoding="utf-8",
                )
                item["reports"][name.replace("_", " ").capitalize()] = filename
                item["rule_counts"][name] = comparison["counts"]
                rule_totals[name].update(comparison["counts"])
            for parent, name in (("preconditions", "applicability"), ("causal_rules", "directed_edges")):
                counts = comparisons[parent][name]["counts"]
                item["rule_counts"][name] = counts
                rule_totals[name].update(counts)
            item["status"] = coverage
        except (OSError, ValueError, KeyError, TypeError) as error:
            item["error"] = str(error)
            summary["failed"] = True
            print(f"{stem}: {error}", file=sys.stderr)

    summary["overall"] = metrics({key: sum(item["metrics"][key] for item in summary["datasets"].values())
                                  for key in COUNT_KEYS})
    propagation = propagation_diagnostics(all_rows, threshold, ignore_features)
    witness_counts = {stem: item["rule_witnesses"] for stem, item in summary["datasets"].items()
                      if "rule_witnesses" in item}
    total = Counter()
    for counts in witness_counts.values():
        total.update(counts)
    propagation["rule_witnesses"] = {
        "coverage": diagnostic_coverage(len(witness_counts), len(gt_paths)),
        "overall": dict(total), "by_mdp": witness_counts,
    }
    summary["criterion_error_propagation"] = propagation
    summary["diagnostics"] = judgment_diagnostics(all_rows)
    summary["epistemic_uncertainty"] = epistemic_report(all_rows, detailed=True)
    summary["by_action"] = grouped_metrics(all_rows, "action")
    summary["by_error_type"] = grouped_metrics(all_rows, "error_type")
    summary["rules"] = {name: dict(counts) for name, counts in rule_totals.items()}
    for stem in summary["templates_without_gt"]:
        print(f"{stem}: no ground-truth annotations")
    write_json(out_dir / "evaluation_config.json", config)
    write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.html").write_text(summary_html(summary), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, default=Path("ground_truths"))
    parser.add_argument("--llm-dir", type=Path, required=True)
    parser.add_argument("--templates-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--ignore-features", nargs="+", default=[])
    parser.add_argument("--allow-partial", action="store_true",
                        help="Extract both branches from the same matched subset when coverage differs.")
    args = parser.parse_args()
    try:
        summary = evaluate(**vars(args))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ground-truth evaluation failed: {error}\n")
    raise SystemExit(1 if summary["failed"] else 0)


if __name__ == "__main__":
    main()

