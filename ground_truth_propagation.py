"""Offline diagnostics for the propagation of reported criterion judgments."""

from collections import Counter, defaultdict

from build_possibilistic_world_model import _filtered_state
from epistemic_diagnostics import AUDIT_FIELD, available_audit
from ground_truth_comparison import CLASSES, CRITERIA, FIELDS, canonical, metrics, ratio

INITIAL, ACTION, EFFECTS, FRAME, SUCCESSOR = CRITERIA
JUDGMENT_CATEGORIES = (
    "fully_correct", "overall_agreement_with_criterion_errors", "overall_fp", "overall_fn",
)
REJECTION_RELATIONS = ("identical", "proper_subset", "proper_superset", "partial_overlap", "disjoint")
COMPENSATION = ("correct_only", "incorrect_only", "both", "none", "indeterminate")


def coverage(available, total):
    return {"available": available, "total": total, "fraction": ratio(available, total),
            "status": "full" if available and available == total else
                      "partial" if available else "unavailable"}


def distribution(values, categories):
    counts = Counter(values)
    total = sum(counts.values())
    return {"denominator": total, "categories": {
        category: {"count": counts[category], "fraction": ratio(counts[category], total)}
        for category in categories
    }}


def rejection_relation(gt, llm):
    if llm == gt:
        return "identical"
    if llm < gt:
        return "proper_subset"
    if llm > gt:
        return "proper_superset"
    return "partial_overlap" if llm & gt else "disjoint"


def transition_detail(row):
    """Describe one matched occurrence, retaining its original rewards."""
    gt, llm = row["gt_scores"], row["llm_scores"]
    gt_rejections = [field for field in CRITERIA if gt.get(field) == 0]
    llm_rejections = [field for field in CRITERIA if llm.get(field) == 0]
    components = row["component_classifications"]
    missed = [field for field in CRITERIA if components[field] == "FP"]
    introduced = [field for field in CRITERIA if components[field] == "FN"]
    detected = [field for field in CRITERIA if components[field] == "TN"]
    accepted = [field for field in CRITERIA if components[field] == "TP"]
    complete = all(components.values())
    outcome = row["classification"]
    integrity = {}
    for source, scores, reward in (("gt", gt, row["ground_truth"]), ("llm", llm, row["reward"])):
        if len(scores) == len(CRITERIA) and reward != (derived := min(scores.values())):
            integrity[source] = {"stored": reward, "criterion_minimum": derived, "outcome": outcome}

    disagreements = len(missed) + len(introduced)
    category = None
    if complete:
        category = {"FP": "overall_fp", "FN": "overall_fn"}.get(outcome)
        if category is None:
            category = "overall_agreement_with_criterion_errors" if disagreements else "fully_correct"

    relation = None
    compensation = None
    if outcome == "TN":
        if complete and not integrity:
            relation = rejection_relation(set(gt_rejections), set(llm_rejections))
        if missed:
            if complete and not integrity:
                compensation = ("both" if detected and introduced else "correct_only" if detected
                                else "incorrect_only" if introduced else "none")
            else:
                compensation = "indeterminate"
    audit = available_audit(row.get("llm_metadata", {}), CRITERIA)
    witness_audit = {field: audit[field] for field in (*missed, *introduced) if field in audit}
    return {
        **({AUDIT_FIELD: witness_audit} if witness_audit else {}),
        "mdp": row["mdp"], "llm_line": row["llm_line"], "gt_line": row["gt_line"],
        **{field: row[field] for field in FIELDS},
        "is_noop": row["is_noop"], "outcome": outcome,
        "gt_reward": row["ground_truth"], "llm_reward": row["reward"],
        "gt_scores": gt, "llm_scores": llm,
        "missed_violations": missed, "introduced_violations": introduced,
        "detected_violations": detected, "correctly_accepted_criteria": accepted,
        "observed_disagreements": disagreements,
        "paired_criterion_count": sum(outcome is not None for outcome in components.values()),
        "criterion_disagreements": disagreements if complete else None,
        "judgment_category": category, "reward_integrity_issues": integrity,
        "gt_rejection_set": gt_rejections if complete else None,
        "llm_rejection_set": llm_rejections if complete else None,
        "rejection_relation": relation, "compensation_category": compensation,
    }


def reward_outcomes(rows):
    counts = Counter(row["outcome"] for row in rows)
    return {outcome: counts[outcome] for outcome in ("TP", "TN", "FP", "FN")}


def line_reference(row):
    return {"mdp": row["mdp"], "llm_line": row["llm_line"], "gt_line": row["gt_line"]}


def criterion_compensation(rows):
    result = {}
    for field in CRITERIA:
        missed = [row for row in rows if field in row["missed_violations"]]
        rejected = [row for row in missed if row["outcome"] == "TN"]
        result[field] = {
            "coverage": coverage(sum(field in row["gt_scores"] and field in row["llm_scores"]
                                     for row in rows), len(rows)),
            "missed_count": len(missed), "outcomes": reward_outcomes(missed),
            "rejection_categories": distribution(
                (row["compensation_category"] for row in rejected), COMPENSATION),
            "compensating_criteria": {
                other: {
                    "correctly_detected": sum(other in row["detected_violations"] for row in rejected),
                    "incorrectly_introduced": sum(other in row["introduced_violations"] for row in rejected),
                    "gt_score_missing": sum(row["llm_scores"].get(other) == 0 and
                                            other not in row["gt_scores"] for row in rejected),
                }
                for other in CRITERIA if other != field
            },
        }
    return result


STATE_GROUPS = {
    "initial": (INITIAL,), "successor": (SUCCESSOR,),
    "either": (INITIAL, SUCCESSOR), "both": (INITIAL, SUCCESSOR),
}


def state_consistency_errors(rows, detailed):
    result = {}
    for group, fields in STATE_GROUPS.items():
        required = set(fields)
        observed = [row for row in rows
                    if required <= row["gt_scores"].keys() & row["llm_scores"].keys()
                    or (group == "either" and required.intersection(row["missed_violations"]))]
        affected = [row for row in observed if
                    (required <= set(row["missed_violations"]) if group == "both"
                     else bool(required.intersection(row["missed_violations"])))]
        rejected = [row for row in affected if row["outcome"] == "TN"]
        alternatives = {
            "action_applicability": (ACTION,), "required_effects": (EFFECTS,),
            "frame_conditions": (FRAME,), "another_state_consistency": (INITIAL, SUCCESSOR),
        }
        def alternative_counts(criteria):
            reported = [row for row in rejected if any(row["llm_scores"].get(field) == 0
                                                      for field in criteria)]
            return {
                "count": len(reported),
                "correctly_detected": sum(bool(set(criteria).intersection(row["detected_violations"]))
                                          for row in reported),
                "incorrectly_introduced": sum(bool(set(criteria).intersection(row["introduced_violations"]))
                                              for row in reported),
                "gt_score_missing": sum(any(row["llm_scores"].get(field) == 0 and field not in row["gt_scores"]
                                            for field in criteria) for row in reported),
            }

        result[group] = {
            "coverage": coverage(len(observed), len(rows)), "affected": len(affected),
            "outcomes": reward_outcomes(affected),
            "rejection_alternatives": {name: alternative_counts(criteria) for name, criteria in alternatives.items()},
            "multiple_alternatives": sum(list(row["llm_scores"].values()).count(0) > 1 for row in rejected),
            "complete_llm_rejection_scores": sum(len(row["llm_scores"]) == len(CRITERIA) for row in rejected),
        }
        if detailed:
            result[group]["transitions"] = [line_reference(row) for row in affected]

    initial_tn = [row for row in rows if row["outcome"] == "TN" and INITIAL in row["missed_violations"]]
    case_coverage = coverage(sum(ACTION in row["gt_scores"] and ACTION in row["llm_scores"]
                                 for row in initial_tn), len(initial_tn))
    cases = {}
    for case, field in (("A_genuine_applicability_violation", "detected_violations"),
                        ("B_incorrect_applicability_violation", "introduced_violations")):
        buckets = defaultdict(list)
        for row in initial_tn:
            if ACTION not in row[field]:
                continue
            count = list(row["llm_scores"].values()).count(0)
            key = "multiple" if count > 1 else "sole" if len(row["llm_scores"]) == len(CRITERIA) else "unknown"
            buckets[key].append(line_reference(row))
        cases[case] = {"counts": {key: len(buckets[key]) for key in ("sole", "multiple", "unknown")}}
        if detailed:
            cases[case]["transitions"] = dict(buckets)
    return {"groups": result, "initial_state_applicability_cases": cases,
            "initial_state_applicability_case_coverage": case_coverage}


def grouped_state_actions(rows, ignore_features=()):
    groups = defaultdict(list)
    for row in rows:
        key = canonical([row["mdp"], _filtered_state(row["state"], ignore_features), row["action"]])
        groups[key].append(row)
    return dict(sorted(groups.items()))


def successor_summary(rows, source, threshold):
    rewards = [row[f"{source}_reward"] for row in rows]
    maximum = max(rewards)
    return {"candidate_successors": len(rewards), "accepted_candidates": sum(rewards),
            "rejected_candidates": len(rewards) - sum(rewards), "maximum_reward": maximum,
            "applicable": maximum >= threshold}


def applicability_groups(rows, threshold, ignore_features=()):
    result = []
    for index, candidates in enumerate(grouped_state_actions(rows, ignore_features).values(), 1):
        first = candidates[0]
        mdp, state, action = first["mdp"], _filtered_state(first["state"], ignore_features), first["action"]
        gt, llm = (successor_summary(candidates, source, threshold) for source in ("gt", "llm"))
        outcome = CLASSES[llm["applicable"], gt["applicable"]]
        transition_errors = [row for row in candidates if row["outcome"] in ("FP", "FN")]
        criterion_errors = [row for row in candidates if row["observed_disagreements"]]
        preserved = None
        if transition_errors or criterion_errors:
            if outcome == "TP" and any(row["outcome"] == "TP" for row in candidates):
                preserved = "shared_accepted_successor"
            elif outcome == "TN" and gt["maximum_reward"] == llm["maximum_reward"] == 0:
                preserved = "all_successors_rejected"
        result.append({
            "group": index, "mdp": mdp, "state": state, "action": action,
            "gt": gt, "llm": llm, "outcome": outcome, "preserved_by": preserved,
            "transition_errors": len(transition_errors), "transitions_with_criterion_errors": len(criterion_errors),
            "witnesses": [row for row in candidates if row["outcome"] == outcome] if outcome in ("FP", "FN") else [],
            "nonpropagating_errors": [line_reference(row) for row in candidates
                                      if preserved and (row["outcome"] in ("FP", "FN")
                                                        or row["observed_disagreements"])],
            "candidates": candidates,
        })
    return result


def group_metrics(groups):
    counts = Counter(group["outcome"] for group in groups)
    return metrics(dict(counts, llm_count=len(groups), gt_count=len(groups)))


def metrics_by(groups, field):
    grouped = defaultdict(list)
    for group in groups:
        grouped[group[field]].append(group)
    return {key: group_metrics(members) for key, members in sorted(grouped.items())}


def inconsistent_initial_groups(rows, threshold, detailed):
    """Count original states separately from the projected world-model groups."""
    result = []
    all_groups = grouped_state_actions(rows)
    for members in all_groups.values():
        affected = [row for row in members if row["gt_scores"].get(INITIAL) == 0]
        if not affected:
            continue
        observations = {
            source: {field: sorted({row[f"{source}_scores"][field] for row in members
                                    if field in row[f"{source}_scores"]})
                     for field in (INITIAL, ACTION)}
            for source in ("gt", "llm")
        }
        gt, llm = (successor_summary(members, source, threshold) for source in ("gt", "llm"))
        rejected = [row for row in affected if row["llm_reward"] == 0]
        entry = {
            "mdp": members[0]["mdp"], "state": members[0]["state"], "action": members[0]["action"],
            "observed_scores": observations,
            "initial_score_compared": any(INITIAL in row["llm_scores"] for row in affected),
            "incorrect_initial_acceptance": any(INITIAL in row["missed_violations"] for row in affected),
            "affected_transitions": len(affected),
            "incorrect_initial_acceptance_transitions": sum(INITIAL in row["missed_violations"] for row in affected),
            "rejected_transitions": len(rejected),
            "rejected_with_paired_applicability_scores": sum(ACTION in row["gt_scores"] and
                                                            ACTION in row["llm_scores"] for row in rejected),
            "rejected_with_genuine_applicability_violation": sum(ACTION in row["detected_violations"] for row in rejected),
            "rejected_with_incorrect_applicability_violation": sum(ACTION in row["introduced_violations"] for row in rejected),
            "rejected_with_unknown_gt_applicability": sum(row["llm_scores"].get(ACTION) == 0 and
                                                         ACTION not in row["gt_scores"] for row in rejected),
            "outcome": CLASSES[llm["applicable"], gt["applicable"]], "gt": gt, "llm": llm,
        }
        if detailed:
            entry["transitions"] = [line_reference(row) for row in members]
        result.append(entry)

    def counts(groups):
        return {
            "inconsistent_pairs": len(groups),
            "initial_score_coverage": coverage(sum(group["initial_score_compared"] for group in groups), len(groups)),
            "pairs_with_initial_acceptance_error": sum(group["incorrect_initial_acceptance"] for group in groups),
            "contradictory_pairs": sum(any(len(scores) > 1 for fields in group["observed_scores"].values()
                                            for scores in fields.values()) for group in groups),
            "outcomes": reward_outcomes(groups),
            **{field: sum(group[field] for group in groups) for field in (
                "affected_transitions", "incorrect_initial_acceptance_transitions", "rejected_transitions",
                "rejected_with_paired_applicability_scores",
                "rejected_with_genuine_applicability_violation", "rejected_with_incorrect_applicability_violation",
                "rejected_with_unknown_gt_applicability",
            )},
        }
    by_action = defaultdict(list)
    for group in result:
        by_action[group["action"]].append(group)
    return {
        "coverage": coverage(sum(any(INITIAL in row["gt_scores"] for row in group)
                                 for group in all_groups.values()), len(all_groups)),
        "overall": counts(result),
        "by_action": {key: counts(group) for key, group in sorted(by_action.items())},
        **({"groups": result} if detailed else {}),
    }


def propagation_diagnostics(aligned, threshold, ignore_features=(), *, detailed=False):
    """Use matched rows only, preserving occurrence order and source line references."""
    rows = [transition_detail(row) for row in aligned if row["match_status"] == "matched"]
    matched = len(rows)
    full = [row for row in rows if row["judgment_category"] is not None]
    rejections = [row for row in rows if row["rejection_relation"] is not None]
    groups = applicability_groups(rows, threshold, ignore_features)
    issues = [row for row in rows if row["reward_integrity_issues"]]
    result = {
        "matched_coverage": coverage(matched, len(aligned)),
        "full_vector_coverage": coverage(len(full), matched),
        "judgment_agreement": distribution((row["judgment_category"] for row in full), JUDGMENT_CATEGORIES),
        "overall_agreement_with_errors_outcomes": reward_outcomes(
            [row for row in full if row["judgment_category"] == JUDGMENT_CATEGORIES[1]]),
        "disagreement_distribution": distribution((row["criterion_disagreements"] for row in full), range(6)),
        "reward_integrity": {
            "affected_transitions": len(issues),
            "by_source": {source: {
                "inconsistent": sum(source in row["reward_integrity_issues"] for row in issues),
                "coverage": coverage(sum(len(row[f"{source}_scores"]) == len(CRITERIA) for row in rows), matched),
            } for source in ("gt", "llm")},
        },
        "rejection_sets": {
            "coverage": coverage(len(rejections), sum(row["outcome"] == "TN" for row in rows)),
            **distribution((row["rejection_relation"] for row in rejections), REJECTION_RELATIONS),
        },
        "criterion_compensation": criterion_compensation(rows),
        "state_consistency": state_consistency_errors(rows, detailed),
        "initially_inconsistent_state_actions": inconsistent_initial_groups(rows, threshold, detailed),
        "state_action_applicability": {
            "coverage": coverage(matched, len(aligned)),
            "candidate_scope": "matched_subset" if matched < len(aligned) else "all_matched_inputs",
            "threshold": threshold, "ignore_features": list(ignore_features),
            "overall": group_metrics(groups), "by_mdp": metrics_by(groups, "mdp"),
            "by_action": metrics_by(groups, "action"),
            "nonpropagating_groups": {reason: sum(group["preserved_by"] == reason for group in groups)
                                      for reason in ("shared_accepted_successor", "all_successors_rejected")},
        },
    }
    if detailed:
        result["transitions"] = rows
        result["state_action_applicability"]["groups"] = [
            {key: value for key, value in group.items()
             if key != "candidates" and (key != "witnesses" or value)} for group in groups
        ]
    return result

def precondition_witnesses(comparison, groups, worlds):
    """Trace rule discrepancies to applicable states that violate the condition."""
    worlds = {side: {canonical([row["state"], row["action"]]): row for row in entries}
              for side, entries in worlds.items()}
    by_action = defaultdict(list)
    for group in groups:
        by_action[group["action"]].append(group)
    discrepancies = []
    for row in comparison["rows"]:
        gt_types = sorted({entry["type"] for entry in row["gt"]})
        llm_types = sorted({entry["type"] for entry in row["llm"]})
        if gt_types == llm_types:
            continue
        action, variable, value = row["identity"]
        directions = []
        for source, source_types, other, other_types in (
                ("gt", gt_types, "llm", llm_types), ("llm", llm_types, "gt", gt_types)):
            for kind in sorted(set(source_types) - set(other_types)):
                witnesses = []
                for group in by_action[action]:
                    state = group["state"]
                    if variable not in state:
                        continue
                    violates = (state[variable] != value if kind == "NECESSARY" else state[variable] == value)
                    key = canonical([state, action])
                    if not violates or not worlds[other][key]["applicable"]:
                        continue
                    if source == "llm" and worlds["llm"][key]["applicable"]:
                        continue
                    witnesses.append({
                        "group": group["group"], "state": state, "action": action,
                        "gt_applicable": worlds["gt"][key]["applicable"],
                        "llm_applicable": worlds["llm"][key]["applicable"],
                        "accepted_successors": [candidate for candidate in group["candidates"]
                                                if candidate[f"{other}_reward"] == 1],
                    })
                directions.append({
                    "rule_source": source, "classification": kind,
                    "witness_type": "llm_applicable_counterexample" if source == "gt" else
                                    "lost_gt_applicable_counterexample",
                    "status": "witnesses_found" if witnesses else "no_direct_applicability_witness",
                    "witnesses": witnesses,
                })
        discrepancies.append({
            "id": f"precondition-{len(discrepancies) + 1}",
            "action": action, "variable": variable, "value": value,
            "gt_classifications": gt_types, "llm_classifications": llm_types,
            "directions": directions,
        })
    return discrepancies


def causal_witnesses(comparison, preconditions, canonicalizer, subject):
    """Link supporting causal records to discrepancies for their consumer."""
    from extract_causal_rules import normalize_value

    by_consumer_variable = defaultdict(list)
    by_id = {entry["id"]: entry for entry in preconditions}
    for entry in preconditions:
        consumer = canonicalizer.action(entry["action"], subject) or entry["action"]
        by_consumer_variable[canonical([consumer, entry["variable"]])].append(entry)

    records = []
    for row in comparison["rows"]:
        if row["presence"] == "common" and not row["changed"]:
            continue
        producer, consumer, condition = row["identity"]
        key = canonical([consumer, condition["variable"]])
        supporting, strength_related = [], []
        for precondition in by_consumer_variable[key]:
            if normalize_value(precondition["value"]) == condition["value"]:
                supporting.append(precondition["id"])
            elif row["classification_changed"] and any(
                "FORBIDDEN" in precondition[f"{side}_classifications"] for side in ("gt", "llm")
            ):
                strength_related.append(precondition["id"])
        audits = {}
        for reference in (*supporting, *strength_related):
            for direction in by_id[reference]["directions"]:
                for witness in direction["witnesses"]:
                    for candidate in witness["accepted_successors"]:
                        if candidate.get(AUDIT_FIELD):
                            key = (candidate["mdp"], candidate["llm_line"])
                            entry = audits.setdefault(key, {
                                **line_reference(candidate), "action": candidate["action"],
                                AUDIT_FIELD: candidate[AUDIT_FIELD], "precondition_discrepancies": [],
                            })
                            if reference not in entry["precondition_discrepancies"]:
                                entry["precondition_discrepancies"].append(reference)
        records.append({
            **({"epistemic_witnesses": list(audits.values())} if audits else {}),
            "id": f"causal-record-{len(records) + 1}",
            "producer": producer, "consumer": consumer, "precondition": condition,
            "presence": row["presence"], "changed": row["changed"],
            "gt_strengths": sorted({rule["strength"] for rule in row["gt"]}),
            "llm_strengths": sorted({rule["strength"] for rule in row["llm"]}),
            "precondition_discrepancies": supporting, "related_forbidden_discrepancies": strength_related,
        })

    edge_records = defaultdict(list)
    for record in records:
        if record["producer"] is not None:
            edge_records[canonical([record["producer"], record["consumer"]])].append(record["id"])
    edges = [{
        "producer": row["identity"][0], "consumer": row["identity"][1],
        "presence": row["presence"],
        "gt_supporting_records": len(row["gt"]), "llm_supporting_records": len(row["llm"]),
        "discrepant_supporting_records": edge_records[canonical(row["identity"])],
    } for row in comparison["directed_edges"]["rows"]
        if row["presence"] != "common" or row["changed"]]
    return {"supporting_records": records, "directed_edges": edges}


def rule_witness_summary(preconditions, causal):
    return {
        "precondition_discrepancies": len(preconditions),
        "preconditions_with_witnesses": sum(any(direction["witnesses"] for direction in rule["directions"])
                                            for rule in preconditions),
        "causal_supporting_record_discrepancies": len(causal["supporting_records"]),
        "causal_records_linked_to_preconditions": sum(bool(rule["precondition_discrepancies"] or
                                                          rule["related_forbidden_discrepancies"])
                                                     for rule in causal["supporting_records"]),
        "causal_directed_edge_discrepancies": sum(edge["presence"] != "common" for edge in causal["directed_edges"]),
        "retained_edges_with_support_changes": sum(edge["presence"] == "common" for edge in causal["directed_edges"]),
    }


