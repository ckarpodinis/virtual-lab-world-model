"""Offline analysis of optional judge-reported information sufficiency."""

from collections import Counter, defaultdict

from epistemic_diagnostics import (
    AUDIT_FIELD, STATEMENT_FIELDS, SUFFICIENCY_LEVELS, available_audit,
)
from ground_truth_comparison import CRITERIA, ratio
from ground_truth_propagation import COMPENSATION, coverage, distribution, transition_detail

OUTCOMES = ("TP", "TN", "FP", "FN")
ACCURATE = ("TP", "TN")
ERRORS = ("FP", "FN")


def criterion_statistics(records, total):
    levels = distribution((record["sufficiency"] for record in records), SUFFICIENCY_LEVELS)
    table = {}
    for level in SUFFICIENCY_LEVELS:
        subset = [record for record in records if record["sufficiency"] == level]
        counts = Counter(record["criterion_outcome"] for record in subset)
        correct = sum(counts[code] for code in ACCURATE)
        errors = sum(counts[code] for code in ERRORS)
        table[level] = {
            **{code: counts[code] for code in OUTCOMES},
            "compared": correct + errors, "diagnostics": len(subset),
            "accuracy": ratio(correct, correct + errors), "error_rate": ratio(errors, correct + errors),
        }
    return {
        "coverage": coverage(len(records), total), "sufficiency": levels,
        "with_assumptions": sum(bool(record["assumptions"]) for record in records),
        "with_missing_information": sum(bool(record["missing_information"]) for record in records),
        "criterion_outcomes_by_sufficiency": table,
    }


def epistemic_report(rows, *, detailed=False):
    """Use all LLM occurrences for distributions, and paired scores for correctness."""
    judgments = [row for row in rows if row["llm_line"] is not None]
    observations = []
    malformed = 0
    for row in judgments:
        metadata = row["llm_metadata"]
        audit = available_audit(metadata, CRITERIA)
        malformed += AUDIT_FIELD in metadata and (
            not isinstance(metadata[AUDIT_FIELD], dict) or set(metadata[AUDIT_FIELD]) != set(audit)
        )
        compensation = transition_detail(row)["compensation_category"] if audit and row["classification"] == "TN" else None
        for field, entry in audit.items():
            observations.append({
                "mdp": row["mdp"], "llm_line": row["llm_line"], "gt_line": row["gt_line"],
                "criterion": field, "action": row["action"], "state": row["state"],
                "next_state": row["next_state"], "gt_score": row["gt_scores"].get(field),
                "llm_score": row["llm_scores"].get(field),
                "criterion_outcome": row["component_classifications"][field],
                "transition_outcome": row["classification"], "compensation_category": compensation, **entry,
            })

    def breakdown(field):
        counts = Counter(row[field] for row in judgments)
        entries = defaultdict(list)
        for record in observations:
            entries[record[field]].append(record)
        return {key: statistics(entries[key], total) for key, total in sorted(counts.items())}

    def statistics(records, total):
        by_criterion = defaultdict(list)
        for record in records:
            by_criterion[record["criterion"]].append(record)
        return {field: criterion_statistics(by_criterion[field], total) for field in CRITERIA}

    statements = {field: Counter(statement for record in observations for statement in record[field])
                  for field in STATEMENT_FIELDS}
    flagged = {
        "incorrect_with_sufficiency_2": lambda row: row["sufficiency"] == 2 and row["criterion_outcome"] in ERRORS,
        "correct_with_sufficiency_0": lambda row: row["sufficiency"] == 0 and row["criterion_outcome"] in ACCURATE,
        "criterion_fp_with_assumptions": lambda row: row["criterion_outcome"] == "FP" and bool(row["assumptions"]),
        "criterion_fn_with_missing_information": lambda row: row["criterion_outcome"] == "FN" and bool(row["missing_information"]),
        "missed_violation_on_overall_fp": lambda row: row["transition_outcome"] == row["criterion_outcome"] == "FP",
    }
    examples = {key: [row for row in observations if predicate(row)] for key, predicate in flagged.items()}
    fp_rows = [row for row in judgments if row["classification"] == "FP"]
    audited_misses = {(row["mdp"], row["llm_line"], row["criterion"])
                      for row in examples["missed_violation_on_overall_fp"]}
    fp_records = [{
        "mdp": row["mdp"], "llm_line": row["llm_line"], "gt_line": row["gt_line"],
        "action": row["action"], "state": row["state"], "next_state": row["next_state"],
        "missed_violations": {
            field: available_audit(row["llm_metadata"], CRITERIA).get(field)
            for field in CRITERIA if row["component_classifications"][field] == "FP"
        },
        "comparable_criteria": sum(value is not None for value in row["component_classifications"].values()),
    } for row in fp_rows] if detailed else []
    by_outcome = Counter(row["classification"] for row in judgments)
    valid_counts = Counter((row["mdp"], row["llm_line"]) for row in observations)
    result = {
        "coverage": coverage(len(observations), len(judgments) * len(CRITERIA)),
        "judgment_coverage": coverage(len(valid_counts), len(judgments)),
        "complete_audits": sum(count == len(CRITERIA) for count in valid_counts.values()),
        "malformed_records": malformed,
        "overall": statistics(observations, len(judgments)),
        "by_mdp": breakdown("mdp"),
        "by_action": breakdown("action"),
        "by_transition_outcome": {
            outcome: statistics([row for row in observations if row["transition_outcome"] == outcome],
                                by_outcome[outcome]) for outcome in OUTCOMES
        },
        "compensation_sufficiency": {
            field: {category: distribution(
                (row["sufficiency"] for row in observations if row["criterion"] == field and
                 row["criterion_outcome"] == "FP" and row["compensation_category"] == category),
                SUFFICIENCY_LEVELS,
            ) for category in COMPENSATION} for field in CRITERIA
        },
        "case_counts": {key: len(rows) for key, rows in examples.items()},
        "overall_fp_coverage": {
            "overall_fp_transitions": len(fp_rows),
            "audited_missed_criteria": len(audited_misses),
            "observed_missed_criteria": sum(value == "FP" for row in fp_rows
                                            for value in row["component_classifications"].values()),
        },
        "frequent_exact_statements": {
            field: [{"statement": statement, "count": count} for statement, count in
                    sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
            for field, counts in statements.items()
        },
    }
    if detailed:
        result.update(cases=examples, overall_false_positives=fp_records,
                      statements=[record for record in observations if any(record[field] for field in STATEMENT_FIELDS)])
    return result

