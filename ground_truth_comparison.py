"""Transition alignment and semantic comparisons for the oracle experiment."""

import json
from collections import Counter, defaultdict
from itertools import zip_longest

from ground_truth_oracles import CRITERIA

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
                for field in CRITERIA:
                    if field in record and (type(record[field]) is not int or record[field] not in (0, 1)):
                        raise ValueError(f"{field} must be integer 0 or 1 when present")
                identity(record)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            records.append((line_number, record))
    return records


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(counts):
    result = {key: counts.get(key, 0) for key in COUNT_KEYS}
    tp, tn, fp, fn = (result[key] for key in ("TP", "TN", "FP", "FN"))
    matched = tp + tn + fp + fn

    return dict(result, matched=matched, agreements=tp + tn, disagreements=fp + fn,
                unmatched_llm=result["llm_count"] - matched,
                unmatched_gt=result["gt_count"] - matched,
                llm_coverage=ratio(matched, result["llm_count"]),
                gt_coverage=ratio(matched, result["gt_count"]),
                accuracy=ratio(tp + tn, matched), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                false_positive_rate=ratio(fp, fp + tn), false_negative_rate=ratio(fn, fn + tp),
                gt_positive_support=tp + fn, gt_negative_support=tn + fp)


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


def component_scores(record):
    return {field: record[field] for field in CRITERIA if field in record}


def comparison_row(key, llm, gt, conflict):
    llm_line, original = llm or (None, {})
    gt_line, annotation = gt or (None, {})
    reward, label = original.get("reward"), annotation.get("ground_truth")
    classification = CLASSES.get((reward, label))
    transition = original or annotation
    llm_scores, gt_scores = (component_scores(record) for record in (original, annotation))
    is_noop = transition["state"] == transition["next_state"]
    return {
        "llm_scores": llm_scores, "gt_scores": gt_scores, "gt_annotation": gt[1] if gt else None,
        "component_classifications": {field: CLASSES.get((llm_scores.get(field), gt_scores.get(field)))
                                      for field in CRITERIA},
        "is_noop": is_noop, "transition_type": "no_op" if is_noop else "state_changing",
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
        score_values = {field: sorted({row[field] for _, row in annotations if field in row})
                        for field in CRITERIA}
        conflict = len(labels) > 1 or any(len(values) > 1 for values in score_values.values())
        if len(original) > 1 or len(annotations) > 1:
            duplicates.append(dict(identity=json.loads(key), llm_lines=[n for n, _ in original],
                                   gt_lines=[n for n, _ in annotations],
                                   gt_judgments=sorted(labels), gt_component_values=score_values,
                                   conflicting_gt=conflict))
        if conflict:
            rows.extend(comparison_row(key, row, None, True) for row in original)
            rows.extend(comparison_row(key, None, row, True) for row in annotations)
            continue
        for first, second in zip_longest(original, annotations):
            rows.append(comparison_row(key, first, second, False))
            if first and second:
                pairs.append((first[0], first[1], second[1]))
    rows.sort(key=lambda row: (row["llm_line"] is None, row["llm_line"] or row["gt_line"]))
    duplicates.sort(key=lambda group: canonical(group["identity"]))
    return rows, sorted(pairs, key=lambda pair: pair[0]), duplicates


def criterion_metrics(rows):
    results = {}
    for field in CRITERIA:
        counts = Counter()
        for row in rows:
            llm, gt = row["llm_scores"].get(field), row["gt_scores"].get(field)
            counts["llm_count"] += llm is not None
            counts["gt_count"] += gt is not None
            counts["gt_labeled_positive"] += gt == 1
            counts["gt_labeled_negative"] += gt == 0
            if (classification := CLASSES.get((llm, gt))) is not None:
                counts[classification] += 1
        score = metrics(counts)
        matched = score["matched"]
        results[field] = dict(
            score, gt_labeled_positive=counts["gt_labeled_positive"],
            gt_labeled_negative=counts["gt_labeled_negative"],
            evaluation_coverage=ratio(matched, len(rows)),
            status="full" if matched and matched == len(rows) else
                   "partial" if matched else "unavailable",
        )
    return results


def error_analysis(rows):
    """Reward false positives by manual category and overlapping GT failures."""
    negatives = Counter()
    false_positives = Counter()
    errors = set()
    for row in rows:
        if row["gt_line"] is None:
            continue
        category = row["error_type"] or "(unannotated)"
        errors.add(category)
        outcome = row["classification"]
        negatives[category] += outcome in ("TN", "FP")
        false_positives[category] += outcome == "FP"
    total_fp = sum(false_positives.values())
    overlaps = {}
    for field in CRITERIA:
        gt_scores = [row["gt_scores"][field] for row in rows if field in row["gt_scores"]]
        fp_scores = [row["gt_scores"][field] for row in rows
                     if row["classification"] == "FP" and field in row["gt_scores"]]
        failures, fp_failures = gt_scores.count(0), fp_scores.count(0)
        overlaps[field] = {
            "gt_failures": failures, "gt_labeled": len(gt_scores),
            "fraction_of_labeled_gt": ratio(failures, len(gt_scores)),
            "fp_with_failure": fp_failures, "fp_with_gt_score": len(fp_scores),
            "fraction_of_all_fp": ratio(fp_failures, total_fp) if fp_scores else None,
        }
    return {
        "total_fp": total_fp,
        "original_error_categories": {
            name: {"fp": false_positives[name], "matched_gt_negative": negatives[name],
                   "fraction_of_all_fp": ratio(false_positives[name], total_fp),
                   "within_category_fp_rate": ratio(false_positives[name], negatives[name])}
            for name in sorted(errors)
        },
        "overlapping_violations": overlaps,
    }


def repeated_judgments(rows, state_only):
    groups = {}
    for row in rows:
        positions = (("state", CRITERIA[0]), ("next_state", CRITERIA[4])) if state_only else (
            ("state", "action_applicability"),
        )
        for position, field in positions:
            identifier = [row.get("mdp"), row[position]]
            if not state_only:
                identifier.append(row["action"])
            group = groups.setdefault(canonical(identifier), {"llm": [], "gt": set()})
            if field in row["gt_scores"]:
                group["gt"].add(row["gt_scores"][field])
            if field in row["llm_scores"]:
                group["llm"].append({
                    "score": row["llm_scores"][field], "line": row["llm_line"], "position": position,
                    "state": row["state"], "action": row["action"], "next_state": row["next_state"],
                })

    sizes, counts = Counter(), Counter()
    conflicts, gt_conflicts = [], []
    for key, group in sorted(groups.items()):
        observed = group["llm"]
        gt = group["gt"]
        scores = {item["score"] for item in observed}
        size = len(observed)
        sizes[size] += 1
        counts["llm_count"] += bool(scores)
        counts["gt_count"] += bool(gt)
        counts["repeated"] += size > 1
        if len(gt) > 1:
            gt_conflicts.append({"group": json.loads(key), "scores": sorted(gt)})
        if len(scores) > 1:
            conflicts.append({"group": json.loads(key), "size": size, "observations": observed})
        if len(scores) == len(gt) == 1:
            classification = CLASSES[(next(iter(scores)), next(iter(gt)))]
            counts[classification] += 1

    return {
        "unique_groups": len(groups), "scored_groups": counts["llm_count"],
        "repeated_groups": counts["repeated"], "contradictory_groups": len(conflicts),
        "contradiction_rate": ratio(len(conflicts), counts["repeated"]),
        "group_sizes": dict(sorted(sizes.items())), "conflicts": conflicts,
        "gt_conflicts": gt_conflicts, "unique_group_metrics": metrics(counts),
    }


def judgment_diagnostics(rows):
    result = {"criteria": criterion_metrics(rows), "reward_error_analysis": error_analysis(rows)}
    for label, key in (("by_action", "action"), ("by_error_type", "error_type"),
                       ("by_transition_type", "transition_type")):
        groups = defaultdict(list)
        for row in rows:
            groups[row[key] or "(unannotated)"].append(row)
        result[label] = {name: criterion_metrics(group) for name, group in sorted(groups.items())}
        if key == "transition_type":
            result["reward_by_transition_type"] = {
                name: dict(metrics=summarize(groups[name]), **error_analysis(groups[name]))
                for name in ("no_op", "state_changing")
            }
    result["repeated_judgments"] = {
        "state_consistency": repeated_judgments(rows, state_only=True),
        "action_applicability": repeated_judgments(rows, state_only=False),
    }
    return result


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

