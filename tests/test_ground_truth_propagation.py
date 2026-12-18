import pytest

from action_identity import Canonicalizer
from ground_truth_comparison import compare_causal_rules, compare_preconditions, match_transitions
from ground_truth_propagation import (
    ACTION, EFFECTS, FRAME, INITIAL, SUCCESSOR, CRITERIA, applicability_groups, causal_witnesses,
    precondition_witnesses, propagation_diagnostics,
)

ACTION_NAME = "power_button.set(value=on)"


def scores(rejections):
    return {field: int(field not in rejections) for field in CRITERIA}


def transition(start, end, gt=(), llm=(), action=ACTION_NAME, llm_reward=None):
    state = start if isinstance(start, dict) else {"rpm": start}
    fields = {"state": state, "action": action, "next_state": {"rpm": end}}
    return (dict(fields, **scores(llm), reward=int(not llm) if llm_reward is None else llm_reward),
            dict(fields, **scores(gt), ground_truth=int(not gt)))


def matched(*transitions):
    llm, gt = zip(*transitions)
    rows, _, _ = match_transitions(list(enumerate(llm, 1)), list(enumerate(gt, 1)))
    return [dict(row, mdp="stirrer") for row in rows]


def diagnostics(*transitions, **kwargs):
    return propagation_diagnostics(matched(*transitions), 0.7, detailed=True, **kwargs)


def test_reward_agreement_rejection_sets_and_integrity():
    result = diagnostics(
        transition("zero", 1),
        transition("zero", 2, gt=(INITIAL,)),
        transition("zero", 3, llm=(EFFECTS,)),
        transition("zero", 4, gt=(INITIAL, ACTION), llm=(ACTION,)),
        transition("zero", 5, gt=(INITIAL,), llm=(EFFECTS,)),
        transition("zero", 6, gt=(INITIAL,), llm=(INITIAL, ACTION)),
        transition("zero", 7, gt=(INITIAL, ACTION), llm=(ACTION, EFFECTS)),
        transition("zero", 8, gt=(INITIAL,), llm=(INITIAL,)),
        transition("zero", 9, llm=(FRAME,), llm_reward=1),
    )
    details = result["transitions"]
    assert details[0]["correctly_accepted_criteria"] == list(CRITERIA)
    assert details[1]["missed_violations"] == [INITIAL]
    assert details[2]["introduced_violations"] == [EFFECTS]
    assert details[3]["detected_violations"] == [ACTION]
    assert details[-1]["reward_integrity_issues"]["llm"] == {
        "stored": 1, "criterion_minimum": 0, "outcome": "TP",
    }
    assert result["full_vector_coverage"]["available"] == 9
    assert {key: value["count"] for key, value in result["judgment_agreement"]["categories"].items()} == {
        "fully_correct": 2, "overall_agreement_with_criterion_errors": 5, "overall_fp": 1, "overall_fn": 1,
    }
    assert result["overall_agreement_with_errors_outcomes"]["TP"] == 1
    assert result["overall_agreement_with_errors_outcomes"]["TN"] == 4
    assert result["rejection_sets"]["denominator"] == 5
    assert all(value["count"] == 1 for value in result["rejection_sets"]["categories"].values())
    assert result["disagreement_distribution"]["categories"][0]["count"] == 2


def test_compensation_counts_overlap_and_initial_applicability_cases():
    result = diagnostics(
        transition("zero", 1, gt=(INITIAL, SUCCESSOR, ACTION),
                   llm=(ACTION, EFFECTS, FRAME)),
        transition("zero", 2, gt=(INITIAL,), llm=(ACTION,)),
        transition("zero", 3, gt=(INITIAL, ACTION), llm=(ACTION,)),
        transition("zero", 4, gt=(SUCCESSOR,)),
    )
    state = result["state_consistency"]
    assert state["groups"]["either"]["affected"] == 4
    assert state["groups"]["both"]["affected"] == 1
    assert state["groups"]["both"]["multiple_alternatives"] == 1
    assert state["groups"]["both"]["rejection_alternatives"][ACTION]["correctly_detected"] == 1
    cases = state["initial_state_applicability_cases"]
    assert cases["A_genuine_applicability_violation"]["counts"] == {"sole": 1, "multiple": 1, "unknown": 0}
    assert cases["B_incorrect_applicability_violation"]["counts"] == {"sole": 1, "multiple": 0, "unknown": 0}
    compensation = result["criterion_compensation"][SUCCESSOR]
    assert compensation["outcomes"]["TN"] == compensation["outcomes"]["FP"] == 1
    assert compensation["compensating_criteria"][ACTION]["correctly_detected"] == 1
    assert compensation["compensating_criteria"][EFFECTS]["incorrectly_introduced"] == 1
    assert compensation["compensating_criteria"][FRAME]["incorrectly_introduced"] == 1
    assert compensation["rejection_categories"]["categories"]["both"]["count"] == 1


def test_applicability_propagation_and_nonpropagation():
    result = diagnostics(
        transition("ready", "accepted"),
        transition("ready", "false-negative", llm=(EFFECTS,)),
        transition("unsafe", "false-positive", gt=(INITIAL,)),
        transition("unsafe", "rejected", gt=(INITIAL, ACTION), llm=(ACTION,)),
        transition("fragile", "only-valid", llm=(FRAME,)),
        transition("locked", "rejected", gt=(ACTION, INITIAL), llm=(ACTION,)),
        transition("locked", "also-rejected", gt=(ACTION, INITIAL), llm=(ACTION, INITIAL)),
    )
    applicability = result["state_action_applicability"]
    assert [applicability["overall"][key] for key in ("TP", "TN", "FP", "FN")] == [1, 1, 1, 1]
    assert applicability["nonpropagating_groups"] == {
        "shared_accepted_successor": 1, "all_successors_rejected": 1,
    }
    groups = {group["state"]["rpm"]: group for group in applicability["groups"]}
    assert groups["unsafe"]["witnesses"][0]["missed_violations"] == [INITIAL]
    assert groups["fragile"]["witnesses"][0]["llm_line"] == 5
    assert groups["ready"]["gt"]["accepted_candidates"] == 2
    assert groups["ready"]["llm"]["accepted_candidates"] == 1
    inconsistent = result["initially_inconsistent_state_actions"]
    assert inconsistent["overall"]["inconsistent_pairs"] == 2
    assert inconsistent["overall"]["affected_transitions"] == 4
    assert inconsistent["overall"]["outcomes"]["TN"] == inconsistent["overall"]["outcomes"]["FP"] == 1
    assert inconsistent["overall"]["contradictory_pairs"] == 2


def test_feature_filtering_preserves_original_witness_and_action_parameters():
    result = diagnostics(
        transition({"rpm": "zero", "load": "full"}, "a", gt=(INITIAL,)),
        transition({"rpm": "zero", "load": "empty"}, "b", gt=(INITIAL,), llm=(INITIAL,)),
        transition({"rpm": "zero", "load": "empty"}, "b", action="power_button.set(value=off)"),
        ignore_features=("load",),
    )
    groups = result["state_action_applicability"]["groups"]
    assert len(groups) == 2
    faulty, = [group for group in groups if group["outcome"] == "FP"]
    assert faulty["gt"]["candidate_successors"] == 2
    assert faulty["state"] == {"rpm": "zero"}
    assert faulty["witnesses"][0]["state"]["load"] == "full"
    assert result["initially_inconsistent_state_actions"]["overall"]["inconsistent_pairs"] == 2


def test_binary_partial_duplicate_and_conflicting_rows():
    good_llm, good_gt = transition("zero", 1)
    binary_llm = {key: value for key, value in good_llm.items() if key not in CRITERIA}
    incomplete_gt = dict(good_gt)
    del incomplete_gt[FRAME]
    conflict_llm, conflict_gt = transition("other", 2)
    rows, pairs, _ = match_transitions(
        [(1, binary_llm), (2, good_llm), (3, conflict_llm), (4, transition("extra", 3)[0])],
        [(1, good_gt), (2, incomplete_gt), (3, conflict_gt), (4, dict(conflict_gt, ground_truth=0))],
    )
    report = propagation_diagnostics([dict(row, mdp="stirrer") for row in rows], 0.7, detailed=True)
    assert len(pairs) == report["matched_coverage"]["available"] == 2
    assert report["state_action_applicability"]["candidate_scope"] == "matched_subset"
    assert report["full_vector_coverage"]["status"] == "unavailable"
    assert report["disagreement_distribution"]["categories"][0]["fraction"] is None
    assert [row["llm_line"] for row in report["transitions"]] == [1, 2]
    assert report["state_action_applicability"]["groups"][0]["gt"]["candidate_successors"] == 2
    assert report["criterion_compensation"][INITIAL]["coverage"]["available"] == 1
    assert report["criterion_compensation"][FRAME]["coverage"]["available"] == 0


def test_rule_witness_and_multiple_supporting_causal_records():
    groups = applicability_groups(diagnostics(
        transition("nonzero", "accepted", gt=(INITIAL,)),
        transition("zero", "accepted"),
    )["transitions"], 0.7)
    worlds = {side: [{"state": group["state"], "action": group["action"], **group[side]}
                     for group in groups] for side in ("gt", "llm")}
    comparison = compare_preconditions(
        {"actions": []},
        {"actions": [{"action": ACTION_NAME,
                      "preconditions": [{"variable": "rpm", "value": "zero", "type": "NECESSARY"}]}]},
    )
    discrepancies = precondition_witnesses(comparison, groups, worlds)
    discrepancy, = discrepancies
    witness, = discrepancy["directions"][0]["witnesses"]
    assert witness["state"] == {"rpm": "nonzero"}
    assert witness["gt_applicable"] is False
    assert witness["accepted_successors"][0]["missed_violations"] == [INITIAL]
    witness["accepted_successors"][0]["epistemic_diagnostics"] = {
        INITIAL: {"basis": "Mode is ambiguous.", "sufficiency": 0,
                  "assumptions": [], "missing_information": ["The operating mode is undefined."]},
    }
    canonicalizer = Canonicalizer()
    owner = "instrument:magnetic_stirrer"
    lost = {"producer": "rpm_button.select(value=zero)", "action": ACTION_NAME,
            "precondition": {"variable": "rpm", "value": "zero"}, "strength": "STRONG",
            "canonical_consumer": canonicalizer.action(ACTION_NAME, owner)}
    retained = dict(lost, precondition={"variable": "power", "value": "on"})
    causal = causal_witnesses(compare_causal_rules({"rules": [retained]}, {"rules": [lost, retained]}),
                             discrepancies, canonicalizer, owner)
    record, = causal["supporting_records"]
    edge, = causal["directed_edges"]
    assert record["presence"] == "gt_only"
    assert record["precondition_discrepancies"] == [discrepancy["id"]]
    audited, = record["epistemic_witnesses"]
    assert audited["epistemic_diagnostics"][INITIAL]["sufficiency"] == 0
    assert audited["precondition_discrepancies"] == [discrepancy["id"]]
    assert edge["presence"] == "common"
    assert (edge["gt_supporting_records"], edge["llm_supporting_records"]) == (2, 1)
    assert edge["discrepant_supporting_records"] == [record["id"]]


@pytest.mark.parametrize("classification", ["NECESSARY", "FORBIDDEN"])
def test_llm_only_rule_reports_lost_gt_applicability(classification):
    value = "zero" if classification == "NECESSARY" else "nonzero"
    data = diagnostics(transition("nonzero", "valid", llm=(ACTION,)))
    groups = applicability_groups(data["transitions"], 0.7)
    worlds = {side: [{"state": group["state"], "action": group["action"], **group[side]}
                     for group in groups] for side in ("gt", "llm")}
    comparison = compare_preconditions(
        {"actions": [{"action": ACTION_NAME,
                      "preconditions": [{"variable": "rpm", "value": value, "type": classification}]}]},
        {"actions": []},
    )
    rule, = precondition_witnesses(comparison, groups, worlds)
    direction, = rule["directions"]
    witness, = direction["witnesses"]
    assert direction["witness_type"] == "lost_gt_applicable_counterexample"
    assert witness["accepted_successors"][0]["introduced_violations"] == [ACTION]

