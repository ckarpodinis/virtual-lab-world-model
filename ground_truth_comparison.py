"""Transition alignment and semantic comparisons for the oracle experiment."""

import json
from collections import Counter, defaultdict
from itertools import zip_longest

FIELDS = ("state", "action", "next_state")
CLASSES = {(1, 1): "TP", (0, 0): "TN", (1, 0): "FP", (0, 1): "FN"}
COUNT_KEYS = ("llm_count", "gt_count", "TP", "TN", "FP", "FN")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)


def identity(record):
    return canonical([record[field] for field in FIELDS])


def json_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_jsonl(path, judgment):
    records = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                record = json.loads(line, object_pairs_hook=json_object)
                label = record[judgment]
                if type(label) is not int or label not in (0, 1):
                    raise ValueError(f"{judgment} must be integer 0 or 1")
                if not all(isinstance(record[field], dict) for field in ("state", "next_state")):
                    raise ValueError("state and next_state must be JSON objects")
                if not isinstance(record["action"], str) or not record["action"]:
                    raise ValueError("action must be a nonempty string")
                if judgment == "ground_truth":
                    for field in ("reason", "error_type"):
                        if record.get(field) is not None and not isinstance(record[field], str):
                            raise ValueError(f"{field} must be a string or null")
                identity(record)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            records.append((line_number, record))
    return records


def metrics(counts):
    result = {key: counts.get(key, 0) for key in COUNT_KEYS}
    tp, tn, fp, fn = (result[key] for key in ("TP", "TN", "FP", "FN"))
    matched = tp + tn + fp + fn

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return dict(result, matched=matched, agreements=tp + tn, disagreements=fp + fn,
                unmatched_llm=result["llm_count"] - matched,
                unmatched_gt=result["gt_count"] - matched,
                llm_coverage=ratio(matched, result["llm_count"]),
                gt_coverage=ratio(matched, result["gt_count"]),
                accuracy=ratio(tp + tn, matched), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn))


def summarize(rows):
    counts = Counter()
    for row in rows:
        counts["llm_count"] += row["llm_line"] is not None
        counts["gt_count"] += row["gt_line"] is not None
        if row["classification"]:
            counts[row["classification"]] += 1
    return metrics(counts)


def grouped_metrics(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field] or "(unannotated)"].append(row)
    return {key: summarize(group) for key, group in sorted(groups.items())}


def comparison_row(key, llm, gt, conflict):
    llm_line, original = llm or (None, {})
    gt_line, annotation = gt or (None, {})
    reward, label = original.get("reward"), annotation.get("ground_truth")
    classification = CLASSES.get((reward, label))
    transition = original or annotation
    return {
        "identity": json.loads(key),
        **{field: transition[field] for field in FIELDS},
        "llm_line": llm_line, "gt_line": gt_line, "reward": reward, "ground_truth": label,
        "classification": classification,
        "agreement": classification in ("TP", "TN") if classification else None,
        "match_status": ("conflicting_gt" if conflict else "matched" if classification
                         else "unmatched_llm" if llm else "unmatched_gt"),
        "reason": annotation.get("reason"), "error_type": annotation.get("error_type"),
        "llm_metadata": {key: value for key, value in original.items()
                         if key not in (*FIELDS, "reward")},
    }


def match_transitions(llm, gt):
    def group(records):
        groups = defaultdict(list)
        for line, record in records:
            groups[identity(record)].append((line, record))
        return groups

    llm_groups, gt_groups = group(llm), group(gt)
    rows, pairs, duplicates = [], [], []
    for key in llm_groups.keys() | gt_groups.keys():
        original, annotations = llm_groups.get(key, []), gt_groups.get(key, [])
        labels = {row["ground_truth"] for _, row in annotations}
        conflict = len(labels) > 1
        if len(original) > 1 or len(annotations) > 1:
            duplicates.append(dict(identity=json.loads(key), llm_lines=[n for n, _ in original],
                                   gt_lines=[n for n, _ in annotations],
                                   gt_judgments=sorted(labels), conflicting_gt=conflict))
        if conflict:
            rows.extend(comparison_row(key, row, None, True) for row in original)
            rows.extend(comparison_row(key, None, row, True) for row in annotations)
            continue
        for first, second in zip_longest(original, annotations):
            rows.append(comparison_row(key, first, second, False))
            if first and second:
                pairs.append((first[0], first[1], second[1]["ground_truth"]))
    rows.sort(key=lambda row: (row["llm_line"] is None, row["llm_line"] or row["gt_line"]))
    duplicates.sort(key=lambda group: canonical(group["identity"]))
    return rows, sorted(pairs, key=lambda pair: pair[0]), duplicates


def compare_records(llm, gt, key, classification=None, evidence=canonical):
    """Compare emitted records, retaining duplicate evidence and classification values."""
    def index(records):
        groups = defaultdict(list)
        for row in records:
            groups[canonical(key(row))].append(row)
        return groups

    left, right = index(llm), index(gt)
    rows = []
    for identifier in sorted(left.keys() | right.keys()):
        first, second = left.get(identifier, []), right.get(identifier, [])
        presence = "common" if first and second else "llm_only" if first else "gt_only"
        changed = bool(first and second and
                       Counter(map(evidence, first)) != Counter(map(evidence, second)))
        classification_changed = bool(
            classification and first and second and
            {classification(row) for row in first} != {classification(row) for row in second}
        )
        rows.append(dict(identity=json.loads(identifier), presence=presence, llm=first, gt=second,
                         changed=changed, classification_changed=classification_changed))
    counts = Counter(row["presence"] for row in rows)
    return dict(rows=rows, counts={
        **{name: counts[name] for name in ("common", "llm_only", "gt_only")},
        "changed": sum(row["changed"] for row in rows),
        "classification_changed": sum(row["classification_changed"] for row in rows),
    })


def compare_preconditions(llm, gt):
    def rules(data):
        return [dict(rule, action=action["action"]) for action in data["actions"]
                for rule in action["preconditions"]]

    def applicability(data):
        return [{key: value for key, value in action.items() if key != "preconditions"}
                for action in data["actions"]]

    result = compare_records(
        rules(llm), rules(gt), lambda row: [row["action"], row["variable"], row["value"]],
        lambda row: row["type"],
    )
    result["applicability"] = compare_records(applicability(llm), applicability(gt),
                                              lambda row: row["action"])
    return result


def compare_causal_rules(llm, gt):
    def key(row):
        return [
            row.get("canonical_producer") or row["producer"],
            row.get("canonical_consumer") or row["action"],
            row["precondition"],
        ]

    def evidence(row):
        # Canonical action fields supersede display spellings of the endpoints.
        fields = dict(row)
        for semantic, raw in (("canonical_producer", "producer"),
                              ("canonical_consumer", "action")):
            if fields.get(semantic) is not None:
                fields.pop(raw, None)
        return canonical(fields)

    def strength(row):
        return row["strength"]

    result = compare_records(llm["rules"], gt["rules"], key, strength, evidence)
    result["directed_edges"] = compare_records(
        [row for row in llm["rules"] if row["producer"] is not None],
        [row for row in gt["rules"] if row["producer"] is not None],
        lambda row: key(row)[:2], strength, evidence,
    )
    return result

