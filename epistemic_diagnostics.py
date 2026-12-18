"""Optional judge audit schema and experiment metadata helpers."""

import hashlib
import json
from pathlib import Path

AUDIT_FIELD = "epistemic_diagnostics"
AUDIT_FIELDS = {"basis", "assumptions", "missing_information", "sufficiency"}
STATEMENT_FIELDS = ("assumptions", "missing_information")
SUFFICIENCY_LEVELS = (0, 1, 2)
MAX_BASIS_LENGTH = 320

AUDIT_PROMPT = """
EPISTEMIC UNCERTAINTY AUDIT

For each of the five judgment criteria, independently provide:

- basis: A concise statement of the decisive represented relationship, action requirement, effect or domain knowledge supporting the score.
- assumptions: A list of material unstated assumptions adopted when evaluating this criterion.
- missing_information: A list of missing definitions, context or domain information that could materially affect the criterion's judgment.
- sufficiency: An integer from 0 to 2 indicating whether the available information adequately supports the judgment:

  2 = Sufficient: The supplied representation and established general domain knowledge support the judgment without material unstated assumptions.
  1 = Assumption-dependent: The judgment relies on reasonable unstated assumptions, but no materially different plausible verdict is identified.
  0 = Insufficient or ambiguous: Missing information or alternative plausible interpretations could change the judgment.

Distinguish established general physical, logical, structural, functional and procedural knowledge from assumptions about this particular represented domain.
Do not treat the mere use of general domain knowledge as evidence of insufficient information.
Identify semantic ambiguity when different plausible interpretations of a represented variable, value, object, component or action could lead to different judgments.
When identifying missing information, state specifically what is missing and how it could affect the criterion.
Do not introduce hypothetical missing details that are irrelevant to the represented abstraction.
Do not invent assumptions or missing information merely to populate the diagnostic fields.
Return empty lists when no relevant assumptions or missing information are identified.

The diagnostics must describe the grounds and limitations of the reported judgment concisely. Use a short sentence of at most 320 characters for basis and concise entries in both lists. Do not provide lengthy reasoning traces.

Continue to evaluate all five criteria independently according to the existing binary scoring rules. Sufficiency measures information adequacy, not transition validity or statistical confidence. Do not derive binary scores from sufficiency.
"""


class EpistemicValidationError(ValueError):
    """The judgment response failed validation of its diagnostic metadata."""


def unique_response_fields(items):
    result = {}
    for key, value in items:
        if key in result:
            error = EpistemicValidationError if key in AUDIT_FIELDS or key == AUDIT_FIELD else ValueError
            raise error(f"duplicate judgment field: {key}")
        result[key] = value
    return result


def audit_token_budget(provider, model, batch_count):
    budget = 8192 + 640 * batch_count
    if provider == "anthropic":
        # The synchronous SDK requires streaming above this limit.
        return min(budget, 21_333)
    if model == "gpt-4o":
        return min(budget, 16_384)
    if model.startswith("gpt-5.6"):
        return min(budget, 128_000)
    return budget


def validate_entry(entry, criterion):
    if not isinstance(entry, dict) or set(entry) != AUDIT_FIELDS:
        raise EpistemicValidationError(f"{criterion}: expected basis, assumptions, missing_information and sufficiency")
    if not isinstance(entry["basis"], str) or not entry["basis"].strip():
        raise EpistemicValidationError(f"{criterion}: basis must be a nonempty string")
    if len(entry["basis"]) > MAX_BASIS_LENGTH:
        raise EpistemicValidationError(f"{criterion}: basis must be at most {MAX_BASIS_LENGTH} characters")
    for field in STATEMENT_FIELDS:
        if not isinstance(entry[field], list) or not all(isinstance(value, str) for value in entry[field]):
            raise EpistemicValidationError(f"{criterion}: {field} must be a list of strings")
    if type(entry["sufficiency"]) is not int or entry["sufficiency"] not in SUFFICIENCY_LEVELS:
        raise EpistemicValidationError(f"{criterion}: sufficiency must be integer 0, 1 or 2")


def validate_audit(audit, criteria):
    if not isinstance(audit, dict) or set(audit) != set(criteria):
        raise EpistemicValidationError("epistemic_diagnostics must contain exactly the five criterion names")
    for criterion in criteria:
        validate_entry(audit[criterion], criterion)


def available_audit(metadata, criteria):
    """Keep independently valid entries in saved judgments."""
    raw = metadata.get(AUDIT_FIELD)
    if not isinstance(raw, dict):
        return {}
    result = {}
    for field in criteria:
        if field in raw:
            try:
                validate_entry(raw[field], field)
            except EpistemicValidationError:
                continue
            result[field] = raw[field]
    return result


def audit_output_prompt(criteria):
    entry = {
        "basis": "The represented relationship supports this score.",
        "assumptions": [], "missing_information": [], "sufficiency": 2,
    }
    example = {"judgments": [{"id": 0, **dict.fromkeys(criteria, 1),
                              AUDIT_FIELD: dict.fromkeys(criteria, entry)}]}
    schema_example = json.dumps(example, separators=(",", ":")).replace("{", "{{").replace("}", "}}")
    return (
        "\nReturn only this JSON shape (example values, not default judgments):\n"
        + schema_example
        + "\nUse each supplied ID exactly once. Every dimension must be an integer 0 or 1. "
        "Return exactly id, the five scores and epistemic_diagnostics. Follow the audit schema "
        "for all five entries. Do not return reward, reason_code or extra fields.\n"
    )


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def config_path(judged_path):
    return Path(judged_path).with_suffix(".judgment_config.json")

