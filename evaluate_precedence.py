"""Evaluate explicit directed precedence edges, independently of extraction.

Action records may be strings ("name(key=value)") or dictionaries with
"action"/"name", "parameters", and "source"/"object"/"owner". Rule records
use "producer" and "consumer" (or generated "action"), with optional
producer_source/consumer_source. Unqualified actions require an owner or an
unambiguous match in the run templates. Semantic parameters are normalized by the shared action_identity module.
"""

import argparse
import json
from pathlib import Path

from action_identity import Canonicalizer, edge_key


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))



def evaluate(results_dir, ground_truth):
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise ValueError(f"Results directory does not exist: {results_dir}")
    truth = read_json(ground_truth)
    if not isinstance(truth, dict):
        raise ValueError("Ground truth must be a JSON object")
    truth_rules = truth.get("rules", truth.get("derived_precedence"))
    if not isinstance(truth_rules, list):
        raise ValueError("Ground truth must contain 'rules' or 'derived_precedence'")
    templates_by_stem = {}
    for path in sorted(results_dir.parent.glob("*_mdp_template.json")):
        templates_by_stem[path.name.removesuffix("_mdp_template.json")] = read_json(path)
    canonical = Canonicalizer(list(templates_by_stem.values()))
    generated, expected = {}, {}
    generated_strengths = {}
    for path in sorted(results_dir.glob("*_rules.json")):
        data = read_json(path)
        stem = path.name.removesuffix("_rules.json")
        owner = data.get("object") or templates_by_stem.get(stem, {}).get("object")
        for rule in data["rules"]:
            if rule.get("producer") is None:
                continue
            try:
                edge = canonical.edge(rule, owner)
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
            key = edge_key(edge)
            generated[key] = edge
            generated_strengths.setdefault(key, set()).add(rule.get("strength"))
    for rule in truth_rules:
        if rule.get("producer") is None:
            raise ValueError("Scored ground-truth rules must have a producer")
        edge = canonical.edge(rule, truth.get("object"))
        expected[edge_key(edge)] = edge
    matched = sorted(generated.keys() & expected.keys())
    extra = sorted(generated.keys() - expected.keys())
    missing = sorted(expected.keys() - generated.keys())
    tp, fp, fn = len(matched), len(extra), len(missing)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # Count unique directed edges, as in the primary evaluation. When an
    # edge occurs more than once, any STRONG instance takes precedence;
    # retain all observed strengths so duplicate annotations remain visible.
    for key, edge in generated.items():
        strengths = generated_strengths[key]
        edge["strength"] = ("STRONG" if "STRONG" in strengths else
                            "WEAK" if "WEAK" in strengths else None)
        edge["observed_strengths"] = sorted(strengths, key=str)
    tp_strong = sum(generated[k]["strength"] == "STRONG" for k in matched)
    tp_weak = sum(generated[k]["strength"] == "WEAK" for k in matched)
    fp_strong = sum(generated[k]["strength"] == "STRONG" for k in extra)
    fp_weak = sum(generated[k]["strength"] == "WEAK" for k in extra)
    return {
        "similarity_score": 100 * f1, "precision": precision, "recall": recall,
        "f1": f1, "tp": tp, "fp": fp, "fn": fn,
        "tp_strong": tp_strong, "tp_weak": tp_weak,
        "strong_tp_rate": tp_strong / tp if tp else 0.0,
        "fp_strong": fp_strong, "fp_weak": fp_weak,
        "matched_rules": [generated[k] for k in matched],
        "false_positive_rules": [generated[k] for k in extra],
        "missing_rules": [expected[k] for k in missing],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--ground-truth", default=Path("ground_truths/ground_truth_virtual_lab.json"), type=Path)
    parser.add_argument("-o", "--output", type=Path,
                        help="Default: RESULTS_DIR/precedence_evaluation.json")
    args = parser.parse_args()
    try:
        result = evaluate(args.results_dir, args.ground_truth)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Evaluation failed: {error}\n")
    output = args.output or args.results_dir / "precedence_evaluation.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Ground-truth precedence evaluation\n----------------------------------")
    for key in ("tp", "fp", "fn"):
        print(f"{key.upper()}: {result[key]}")
    print(f"\nPrecision: {result['precision']:.4f}\nRecall:    {result['recall']:.4f}")
    print(f"F1:        {result['f1']:.4f}")
    print(f"Similarity score: {result['similarity_score']:.2f} / 100")
    print("\nStrength of matched rules\n-------------------------")
    print(f"STRONG TP: {result['tp_strong']}")
    print(f"WEAK TP:   {result['tp_weak']}")
    print(f"Strong TP rate: {100 * result['strong_tp_rate']:.2f}%")
    print("\nFalse positives by strength\n---------------------------")
    print(f"STRONG FP: {result['fp_strong']}")
    print(f"WEAK FP:   {result['fp_weak']}")
    print(f"Evaluation saved to {output}")


if __name__ == "__main__":
    main()
