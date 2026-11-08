"""Canonical action identity helpers.

Canonicalization normalizes different textual / JSON representations of the
same instantiated action into one deterministic semantic representation.

It normalizes representation only; it does not validate or repair action
semantics. Parameters that distinguish instantiated actions (for example
``value`` on binary controls) are preserved.
"""

import json
import re
from itertools import product


INSTANCE_INDEX_RE = re.compile(r"\[\d+\]")
CALL_RE = re.compile(r"^([^()]+)\((.*)\)$")
BRACKET_RE = re.compile(r"^(.*?)\[([^\[\]]+)\]$")

SEMANTIC_PARAMETER_FIELDS = (
    "value",
    "material",
    "source_object",
    "target_object",
    "movable_object",
    "destination_object",
    "object",
    "target",
    "source_receptor",
    "target_receptor",
    "destination_receptor",
    "receptor",
    "source_location",
    "target_location",
    "destination_location",
)

OBJECT_PARAMETER_FIELDS = {
    "source_object",
    "target_object",
    "movable_object",
    "destination_object",
}


def strip_instance_indices(value):
    if not isinstance(value, str):
        return value
    return INSTANCE_INDEX_RE.sub("", value)


def normalize_object(value):
    if not isinstance(value, str):
        return value
    return strip_instance_indices(value.strip())


def normalize_scalar(value):
    if value is None:
        return None

    if not isinstance(value, str):
        return value

    value = value.strip()

    if value.lower() in {"none", "null"}:
        return None

    if value.startswith("location:"):
        value = value[len("location:"):]

    return strip_instance_indices(value)


def split_qualified_action_name(name):
    """Return (embedded_owner, local_action_name)."""
    if not isinstance(name, str):
        return None, name

    name = name.strip()
    parts = name.split(".")

    if parts and ":" in parts[0]:
        return normalize_object(parts[0]), ".".join(parts[1:])

    return None, strip_instance_indices(name)


def _normalize_parameters(parameters):
    result = {}

    for key, value in (parameters or {}).items():
        key = str(key).strip()
        value = normalize_scalar(value)

        if value is None:
            continue

        result[key] = value

    # Representation aliases. These preserve meaning and do not remove
    # parameters that distinguish instantiated actions.
    if "object" in result and "movable_object" not in result:
        result["movable_object"] = result.pop("object")

    if (
        "destination_object" in result
        and "target_object" not in result
    ):
        result["target_object"] = result.pop(
            "destination_object"
        )

    if (
        "destination_receptor" in result
        and "target_receptor" not in result
    ):
        result["target_receptor"] = result.pop(
            "destination_receptor"
        )

    if (
        "destination_location" in result
        and "target_location" not in result
    ):
        result["target_location"] = result.pop(
            "destination_location"
        )

    for key in (
        OBJECT_PARAMETER_FIELDS
        | {"target_object", "movable_object"}
    ):
        if key in result:
            result[key] = normalize_object(result[key])

    return {
        key: result[key]
        for key in sorted(result)
    }


def _parse_action_notation(action_string):
    """Parse explicit calls and readable ground-truth shorthand.

    Returns:
        (
            name,
            named_parameters,
            positional_parameters,
            bracket_hint
        )

    Examples:

        power_button.set(value=on)
            -> named {"value": "on"}

        power_button.set(on)
            -> positional ["on"]

        tool:spoon.scoop[cuso4]
            -> bracket hint "cuso4"
    """
    if not isinstance(action_string, str):
        return None, {}, [], None

    text = action_string.strip()

    bracket_hint = None

    bracket = BRACKET_RE.fullmatch(text)

    if bracket and "(" not in bracket.group(1):
        text = bracket.group(1).strip()
        bracket_hint = bracket.group(2).strip()

    call = CALL_RE.fullmatch(text)

    if not call:
        return text, {}, [], bracket_hint

    name = call.group(1).strip()
    raw = call.group(2).strip()

    if not raw:
        return name, {}, [], bracket_hint

    named = {}
    positional = []

    for part in raw.split(","):
        part = part.strip()

        if not part:
            continue

        if "=" in part:
            key, value = part.split("=", 1)
            named[key.strip()] = normalize_scalar(
                value.strip()
            )
        else:
            positional.append(
                normalize_scalar(part)
            )

    return (
        name,
        named,
        positional,
        bracket_hint,
    )


def parse_action_string(action_string):
    """Backward-compatible parser returning name + named parameters.

    Positional shorthand is handled by Canonicalizer.action().
    """
    name, named, _, _ = _parse_action_notation(
        action_string
    )

    return name, named


def _json_key(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    )


def _hint_atoms(hint):
    if not hint:
        return []

    # Arrow shorthand such as:
    #
    #     cuso4->aluminum_foil
    #
    # is interpreted as two selectors.
    return [
        part.strip().lower()
        for part in re.split(r"->", hint)
        if part.strip()
    ]


def _atom_matches_value(atom, value):
    if value is None:
        return False

    text = str(
        normalize_scalar(value)
    ).lower()

    atom = atom.lower()

    if atom == text:
        return True

    # Readable aliases such as:
    #
    #   cuso4
    #   nahco3
    #   erlenmeyer_flask
    #
    # are used only as selectors against template metadata.
    return atom in text


class Canonicalizer:
    """Canonicalize action and precedence-edge representations."""

    def __init__(self, templates=None):
        self.templates = templates or []
        self.template_candidates = []

        self._build_template_candidates()

    def _build_template_candidates(self):
        seen = set()

        for template in self.templates:
            template_owner = normalize_object(
                template.get("object")
            )

            for action in template.get("actions", []):
                embedded_owner, local_name = (
                    split_qualified_action_name(
                        action.get("name")
                    )
                )

                owner = (
                    embedded_owner
                    or normalize_object(action.get("owner"))
                    or template_owner
                )

                declared = (
                    action.get("parameters", {})
                    or {}
                )

                keys = list(declared)

                domains = [
                    value
                    if isinstance(value, list)
                    else [value]
                    for value in declared.values()
                ]

                combinations = (
                    product(*domains)
                    if domains
                    else [()]
                )

                for values in combinations:
                    params = dict(
                        zip(keys, values)
                    )

                    # Some semantic information is stored at the top
                    # level rather than inside "parameters".
                    #
                    # Include fixed fields here so equivalent actions
                    # declared in different templates converge to the
                    # same canonical identity.
                    for field in SEMANTIC_PARAMETER_FIELDS:
                        if (
                            field in action
                            and field not in params
                        ):
                            params[field] = action[field]

                    params = _normalize_parameters(
                        params
                    )

                    candidate_owner = owner

                    # For movement-style interactions the semantic
                    # actor is the movable object, not necessarily the
                    # template that declares the interaction.
                    if action.get("subtype") in {
                        "place",
                        "move",
                        "insert",
                        "remove",
                        "retrieve",
                        "load",
                        "unload",
                    }:
                        candidate_owner = (
                            params.get("movable_object")
                            or candidate_owner
                        )

                    canonical = {
                        "owner": normalize_object(
                            candidate_owner
                        ),
                        "action": local_name,
                        "parameters": params,
                    }

                    # Metadata below is used only to resolve shorthand.
                    search_values = list(
                        params.values()
                    )

                    for field in SEMANTIC_PARAMETER_FIELDS:
                        if field in action:
                            search_values.append(
                                action[field]
                            )

                    search_values.extend(values)

                    candidate = {
                        "canonical": canonical,
                        "declared_param_keys": tuple(keys),
                        "search_values": search_values,
                    }

                    dedup = (
                        _json_key(canonical),
                        candidate[
                            "declared_param_keys"
                        ],
                        tuple(
                            str(value)
                            for value in search_values
                        ),
                    )

                    if dedup in seen:
                        continue

                    seen.add(dedup)

                    self.template_candidates.append(
                        candidate
                    )

    def _candidate_matches_identity(
        self,
        candidate,
        owner,
        action_name,
    ):
        canonical = candidate["canonical"]

        if canonical["action"] != action_name:
            return False

        if (
            owner is not None
            and canonical["owner"] != owner
        ):
            return False

        return True

    def _resolve_from_templates(
        self,
        owner,
        action_name,
        supplied_parameters,
        positional=None,
        bracket_hint=None,
        require_resolution=False,
    ):
        candidates = [
            candidate
            for candidate in self.template_candidates
            if self._candidate_matches_identity(
                candidate,
                owner,
                action_name,
            )
        ]

        if not candidates:
            return None

        supplied = _normalize_parameters(
            supplied_parameters
        )

        filtered = []

        for candidate in candidates:
            params = candidate[
                "canonical"
            ]["parameters"]

            if all(
                params.get(key) == value
                for key, value in supplied.items()
            ):
                filtered.append(candidate)

        candidates = filtered

        positional = [
            normalize_scalar(value)
            for value in (positional or [])
            if value is not None
        ]

        # Positional shorthand such as:
        #
        #   set(on)
        #   select(nonzero)
        #
        # is resolved against the declared template parameter order.
        if positional:
            filtered = []

            for candidate in candidates:
                declared_keys = candidate[
                    "declared_param_keys"
                ]

                if (
                    len(positional)
                    != len(declared_keys)
                ):
                    continue

                params = candidate[
                    "canonical"
                ]["parameters"]

                if all(
                    params.get(key) == value
                    for key, value in zip(
                        declared_keys,
                        positional,
                    )
                ):
                    filtered.append(candidate)

            candidates = filtered

        atoms = _hint_atoms(
            bracket_hint
        )

        # Readable GT forms such as:
        #
        #   scoop[cuso4]
        #   pour[cuso4->aluminum_foil]
        #   place[weighing_platform]
        #   insert[erlenmeyer_flask]
        #
        # are selectors for a template-defined semantic action.
        if atoms:
            filtered = []

            for candidate in candidates:
                values = candidate[
                    "search_values"
                ]

                if all(
                    any(
                        _atom_matches_value(
                            atom,
                            value,
                        )
                        for value in values
                    )
                    for atom in atoms
                ):
                    filtered.append(candidate)

            candidates = filtered

        # Multiple declarations may describe the same canonical action.
        unique = {}

        for candidate in candidates:
            canonical = candidate[
                "canonical"
            ]

            unique[
                _json_key(canonical)
            ] = canonical

        if len(unique) == 1:
            return next(
                iter(unique.values())
            )

        if require_resolution:
            if not unique:
                raise ValueError(
                    "Cannot resolve action shorthand "
                    f"'{action_name}' "
                    f"for owner '{owner}'"
                )

            raise ValueError(
                "Ambiguous action shorthand "
                f"'{action_name}' "
                f"for owner '{owner}': "
                f"{len(unique)} canonical matches"
            )

        return None

    def action(
        self,
        action,
        owner=None,
    ):
        if action is None:
            return None

        positional = []
        bracket_hint = None

        if isinstance(action, dict):
            raw_name = (
                action.get("action")
                or action.get("name")
            )

            explicit_owner = (
                action.get("owner")
                or action.get("source")
                or action.get("object")
                or owner
            )

            parameters = dict(
                action.get("parameters")
                or {}
            )

            for field in SEMANTIC_PARAMETER_FIELDS:
                if (
                    field in action
                    and field not in parameters
                ):
                    parameters[field] = (
                        action[field]
                    )

        else:
            (
                raw_name,
                parameters,
                positional,
                bracket_hint,
            ) = _parse_action_notation(
                action
            )

            explicit_owner = owner

        if raw_name is None:
            return None

        (
            embedded_owner,
            local_name,
        ) = split_qualified_action_name(
            raw_name
        )

        action_owner = (
            embedded_owner
            or normalize_object(
                explicit_owner
            )
        )

        action_name = local_name.strip()

        parameters = _normalize_parameters(
            parameters
        )

        # If a textual generated action explicitly identifies a movable
        # object, use that as the semantic owner for movement-style
        # representations.
        if parameters.get("movable_object"):
            action_owner = normalize_object(
                parameters["movable_object"]
            )

        # Template-assisted resolution is used to:
        #
        #   * enrich incomplete but unambiguous representations;
        #   * resolve positional GT shorthand;
        #   * resolve bracket GT shorthand.
        #
        # Supplied named parameters remain authoritative.
        resolved = self._resolve_from_templates(
            action_owner,
            action_name,
            parameters,
            positional=positional,
            bracket_hint=bracket_hint,
            require_resolution=bool(
                positional
                or bracket_hint
            ),
        )

        if resolved is not None:
            return resolved

        # Bare actions may also be enriched when there is exactly one
        # semantic candidate.
        #
        # If several instantiated actions are possible, do NOT invent a
        # value. This is important for controls such as the current
        # cap.open / cap.close templates, where both opened and closed are
        # presently represented as possible values.
        if (
            not parameters
            and not positional
            and not bracket_hint
        ):
            resolved = self._resolve_from_templates(
                action_owner,
                action_name,
                {},
                require_resolution=False,
            )

            if resolved is not None:
                return resolved

        return {
            "owner": action_owner,
            "action": action_name,
            "parameters": parameters,
        }

    def key(
        self,
        action,
        owner=None,
    ):
        canonical = self.action(
            action,
            owner,
        )

        if canonical is None:
            return None

        return _json_key(
            canonical
        )

    def edge(
        self,
        rule,
        owner=None,
    ):
        if not isinstance(rule, dict):
            return None

        consumer_source = (
            rule.get("consumer_source")
            or owner
        )

        producer_source = rule.get(
            "producer_source"
        )

        # Re-canonicalize serialized canonical fields if they already
        # exist. This keeps older generated output compatible with newer
        # canonicalization rules.
        if (
            rule.get("canonical_consumer")
            is not None
        ):
            consumer = self.action(
                rule["canonical_consumer"],
                consumer_source,
            )

        else:
            consumer_raw = rule.get(
                "consumer",
                rule.get("action"),
            )

            if consumer_raw is None:
                return None

            consumer = self.action(
                consumer_raw,
                consumer_source,
            )

        if (
            rule.get("canonical_producer")
            is not None
        ):
            producer = self.action(
                rule["canonical_producer"],
                producer_source,
            )

        else:
            producer_raw = rule.get(
                "producer"
            )

            if producer_raw is None:
                return None

            producer = self.action(
                producer_raw,
                producer_source,
            )

        if (
            producer is None
            or consumer is None
        ):
            return None

        return {
            "producer": producer,
            "consumer": consumer,
        }

    def equivalent(
        self,
        first,
        second,
        first_owner=None,
        second_owner=None,
    ):
        return (
            self.key(
                first,
                first_owner,
            )
            ==
            self.key(
                second,
                second_owner,
            )
        )


def edge_key(
    edge,
    consumer=None,
):
    """Return a deterministic hashable precedence-edge key.

    Preferred usage:

        edge = canonical.edge(rule, owner)
        key = edge_key(edge)

    The two-argument form:

        edge_key(producer, consumer)

    is retained for compatibility.
    """
    if consumer is not None:
        producer = edge

    else:
        if edge is None:
            return None

        if not isinstance(edge, dict):
            raise TypeError(
                "edge_key expects an edge dict "
                "or (producer, consumer)"
            )

        producer = edge.get(
            "producer"
        )

        consumer = edge.get(
            "consumer"
        )

    if (
        producer is None
        or consumer is None
    ):
        return None

    return (
        _json_key(producer),
        _json_key(consumer),
    )
