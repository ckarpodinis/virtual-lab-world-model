import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import mdp_candidate_generator as judge
import run_pipeline
from build_possibilistic_world_model import build_possibilistic_world_model
from epistemic_diagnostics import AUDIT_FIELD, EpistemicValidationError, audit_token_budget, config_path
from evaluate_ground_truth import judgment_experiment
from ground_truth_comparison import match_transitions
from ground_truth_epistemic import epistemic_report
from ground_truth_propagation import transition_detail
from ground_truth_reports import epistemic_html
from mdp_generator import call_api

CRITERIA = judge.JUDGE_DIMENSIONS
INITIAL, ACTION, EFFECTS, FRAME, SUCCESSOR = CRITERIA
CANDIDATE = {"state": {"mode": "off"}, "action": "switch.turn(value=on)",
             "next_state": {"mode": "on"}}


def audit(sufficiency=2, **fields):
    entry = dict(basis="The required mode is represented.", assumptions=[], missing_information=[],
                 sufficiency=sufficiency)
    return {field: dict(entry, **fields.get(field, {})) for field in CRITERIA}


def judgment(identifier=0, **scores):
    return {"id": identifier, **dict.fromkeys(CRITERIA, 1), **scores}


def response(*rows):
    return json.dumps({"judgments": rows}, separators=(",", ":"))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("representation", ["structured", "verbalized"])
def test_prompt_and_payload_modes(monkeypatch, enabled, representation):
    row = judgment(action_applicability=0)
    if enabled:
        row[AUDIT_FIELD] = audit(0)
    mocked_api = Mock(return_value=response(row))
    monkeypatch.setattr(judge, "call_api", mocked_api)
    monkeypatch.setattr(judge, "make_client", Mock())
    if representation == "verbalized":
        monkeypatch.setattr("mdp_semantics_adapter.make_verbalizer",
                            lambda *args: lambda candidate, index: f"Verbalized {index}")
    experiment = {}
    saved, = judge.judge_candidates({}, [CANDIDATE], "openai", "gpt-5.6-terra",
                                    judge_representation=representation, epistemic_diagnostics=enabled,
                                    experiment=experiment)
    _, _, _, system, user = mocked_api.call_args.args
    baseline = judge.JUDGE_SYSTEM_PROMPT if representation == "structured" else judge.VERBALIZED_JUDGE_SYSTEM_PROMPT
    if enabled:
        assert system.index("EPISTEMIC UNCERTAINTY AUDIT") < system.index("Return all five scores")
        shape = user.split("default judgments):\n")[1].split("\nUse each")[0]
        assert set(json.loads(shape)["judgments"][0][AUDIT_FIELD]) == set(CRITERIA)
        assert experiment["reasoning_effort"] == "medium"
        assert experiment["requests"][0]["status"] == "validated"
        assert saved[AUDIT_FIELD][INITIAL]["assumptions"] == []
        assert saved[AUDIT_FIELD][INITIAL]["missing_information"] == []
    else:
        assert system == baseline
        assert AUDIT_FIELD not in saved and AUDIT_FIELD not in user
        assert experiment == {}
        assert mocked_api.call_args.kwargs == {"max_tokens": 8192, "temperature": 0}
    assert saved["reward"] == 0
    assert saved["reason_code"] == "UNMET_PRECONDITION"
    if representation == "verbalized":
        assert "Verbalized 0" in user and saved["verbalized_transition"] == "Verbalized 0"
    else:
        assert '"mode": "off"' in user


@pytest.mark.parametrize("bad", [
    {"sufficiency": True}, {"sufficiency": 3}, {"sufficiency": -1}, {"sufficiency": "2"},
    {"basis": 3}, {"basis": " "}, {"basis": "x" * 321}, {"unexpected": True},
    {"assumptions": "text"}, {"missing_information": [2]},
])
def test_bad_entry_is_an_epistemic_validation_error(bad):
    row = judgment(epistemic_diagnostics=audit(**{INITIAL: bad}))
    with pytest.raises(EpistemicValidationError, match=INITIAL):
        judge.parse_judgments(response(row), {0}, {0: False}, epistemic_diagnostics=True)


def test_missing_diagnostic_schema_and_fields():
    with pytest.raises(EpistemicValidationError):
        judge.parse_judgments(response(judgment()), {0}, {0: False}, epistemic_diagnostics=True)
    incomplete = audit()
    del incomplete[ACTION]["basis"]
    with pytest.raises(EpistemicValidationError, match=ACTION):
        judge.parse_judgments(response(judgment(epistemic_diagnostics=incomplete)), {0}, {0: False},
                              epistemic_diagnostics=True)
    del incomplete[ACTION]
    with pytest.raises(EpistemicValidationError, match="criterion names"):
        judge.parse_judgments(response(judgment(epistemic_diagnostics=incomplete)), {0}, {0: False},
                              epistemic_diagnostics=True)
    with pytest.raises(ValueError):
        judge.parse_judgments(response(judgment(epistemic_diagnostics=audit())), {0}, {0: False})


def test_retries_and_config_persistence(monkeypatch, tmp_path):
    mocked_api = Mock(side_effect=[response(judgment()), "invalid json",
                                   response(judgment(epistemic_diagnostics=audit()))])
    monkeypatch.setattr(judge, "call_api", mocked_api)
    monkeypatch.setattr(judge, "make_client", Mock())
    monkeypatch.setattr(judge, "load_template", Mock(return_value={}))
    monkeypatch.setattr(judge, "generate_candidates", Mock(return_value=([CANDIDATE], {})))
    monkeypatch.setattr(judge, "print_generation_metrics", Mock())
    output = tmp_path / "test_mdps.jsonl"
    monkeypatch.setattr("sys.argv", ["mdp_candidate_generator.py", "mock.json", "--epistemic-diagnostics",
                                     "--model", "gpt-5.6-terra", "-o", str(output)])
    judge.main()
    provenance = judgment_experiment(output, {"sha256": hashlib.sha256(output.read_bytes()).hexdigest()})
    config = provenance["details"]
    assert provenance["configuration_status"] == "verified"
    assert config["validation_failures"] == {"response": 1, AUDIT_FIELD: 1}
    assert config["diagnostic_coverage"] == {"complete_judgments": 1, "candidates": 1}
    assert [row["status"] for row in config["requests"]] == ["validation_failed", "validation_failed", "validated"]
    assert len({row["user_prompt_sha256"] for row in config["requests"]}) == 3
    assert "Include complete epistemic_diagnostics" in mocked_api.call_args_list[1].args[4]
    assert config_path(output).is_file()
    assert judgment_experiment(output, {"sha256": "stale"})["configuration_status"] == "unverified"


def test_api_telemetry_keeps_response_text_and_settings():
    response_obj = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=40,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=12)),
    )
    client = Mock()
    client.chat.completions.create.return_value = response_obj
    telemetry = {}
    assert call_api(client, "openai", "gpt-5.6-terra", "system", "user", telemetry=telemetry) == "{}"
    assert client.chat.completions.create.call_args.kwargs["reasoning_effort"] == "medium"
    assert telemetry["output_tokens"] == 40 and telemetry["reasoning_tokens"] == 12


def test_pipeline_forwards_opt_in_for_new_judging(monkeypatch, tmp_path):
    run = Mock()
    monkeypatch.setattr(run_pipeline, "run", run)
    template = tmp_path / "test_mdp_template.json"
    template.touch()
    run_pipeline.pipeline_for_template(template, None, 0.7, tmp_path, tmp_path, False, Mock(),
                                       generation_mode="programmatic", epistemic_diagnostics=True)
    assert "--epistemic-diagnostics" in run.call_args_list[0].args[0]
    assert all("--epistemic-diagnostics" not in call.args[0] for call in run.call_args_list[1:])


def test_full_default_batch_fits_expanded_budget(monkeypatch):
    entries = audit()
    for entry in entries.values():
        entry["basis"] = "One value per state variable."
    raw = response(*(judgment(index, epistemic_diagnostics=entries) for index in range(50)))
    mocked_api = Mock(return_value=raw)
    monkeypatch.setattr(judge, "call_api", mocked_api)
    monkeypatch.setattr(judge, "make_client", Mock())
    assert len(judge.judge_candidates({}, [CANDIDATE] * 50, "openai", "gpt-5.6-terra",
                                      epistemic_diagnostics=True)) == 50
    # The ASCII byte count upper-bounds the visible JSON token count for byte-level BPE.
    assert 8192 < len(raw.encode("ascii")) < mocked_api.call_args.kwargs["max_tokens"]
    assert audit_token_budget("openai", "gpt-4o", 50) == 16_384
    assert audit_token_budget("anthropic", "claude-sonnet-4-6", 50) == 21_333


def test_offline_coverage_cross_tabs_statements_and_propagation(tmp_path):
    zero = dict.fromkeys(CRITERIA, 0)
    one = dict.fromkeys(CRITERIA, 1)
    first = dict(CANDIDATE, **one, reward=1, epistemic_diagnostics=audit(
        **{INITIAL: {"assumptions": ["<script>material assumption</script>"]},
           ACTION: {"sufficiency": 0}}))
    second = dict(CANDIDATE, next_state={"mode": "blocked"}, **zero, reward=0,
                  epistemic_diagnostics=audit(1, **{INITIAL: {"missing_information": ["Mode unspecified."]}}))
    legacy = dict(CANDIDATE, next_state={"mode": "legacy"}, **one, reward=1)
    original = [first, second, legacy]
    gt = [
        dict(CANDIDATE, **(one | {INITIAL: 0}), ground_truth=0),
        dict(CANDIDATE, next_state=second["next_state"], **one, ground_truth=1),
        dict(CANDIDATE, next_state=legacy["next_state"], **one, ground_truth=1),
    ]
    rows, _, _ = match_transitions(list(enumerate(original, 1)), list(enumerate(gt, 1)))
    rows = [dict(row, mdp="switch") for row in rows]
    report = epistemic_report(rows, detailed=True)
    assert report["coverage"]["available"] == 10 and report["coverage"]["total"] == 15
    initial = report["overall"][INITIAL]["criterion_outcomes_by_sufficiency"]
    assert initial[2]["FP"] == 1 and initial[2]["error_rate"] == 1
    assert initial[1]["FN"] == 1 and initial[0]["accuracy"] is None
    assert report["case_counts"]["criterion_fp_with_assumptions"] == 1
    assert report["case_counts"]["criterion_fn_with_missing_information"] == 1
    assert report["case_counts"]["correct_with_sufficiency_0"] == 1
    assert report["overall_false_positives"][0]["missed_violations"][INITIAL]["sufficiency"] == 2
    assert transition_detail(rows[0])[AUDIT_FIELD] == {INITIAL: first[AUDIT_FIELD][INITIAL]}
    html = epistemic_html(report)
    assert "&lt;script&gt;material assumption" in html and "<script>material assumption" not in html
    assert 'data-level="2"' in html
    assert epistemic_report(rows[2:])["coverage"]["status"] == "unavailable"

    worlds = []
    for index, records in enumerate((original, [{k: v for k, v in row.items() if k != AUDIT_FIELD}
                                                  for row in original])):
        path = tmp_path / f"{index}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        worlds.append(build_possibilistic_world_model(path, (), 0.7))
    assert worlds[0] == worlds[1]

