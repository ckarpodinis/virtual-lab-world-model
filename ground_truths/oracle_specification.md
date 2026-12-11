# Deterministic ground-truth oracle specification

**Status:** Draft for human confirmation — 11 December 2026  
**Scope:** The six object-specific virtual laboratory MDPs in the existing 834-transition benchmark.  
**Purpose:** Define independent binary reference judgments for five transition criteria, without changing the previously approved binary ground truth.

## 1. Source and scope

This specification transcribes the original deterministic oracle rules established during the manual GT review. The source implementations are `solid_bottle_oracle.py`, `ddh2o_bottle_oracle.py`, `electronic_pipette_oracle_v2.py`, `electronic_scale_oracle.py` and `magnetic_stirrer_oracle.py` from the earlier annotation work, together with the original MDP templates in `output.zip` and the six approved GT JSONL datasets. Use pipette **v2**, not the earlier version (which had 14 rather than 18 valid transitions). The existing repository `ground_truths/` contains the approved binary annotations but does not contain these oracle scripts.

The rules below describe the modeled procedure, not universal physical laws or all possible laboratory operations. Do not introduce new physics, equipment safety requirements, reachability restrictions, quantities or actions. Keep the original candidate identities and original annotations unchanged. This specification is a proposed extension of the earlier binary oracle to independent component scores; it is not yet a human-approved component-level GT dataset.

## 2. Common judgment semantics

For a fixed transition `(s, a, s')`, evaluate all five criteria separately and return integer 0 or 1 for each:

| Field | Predicate | Score 1 iff |
|---|---|---|
| `initial_state_consistency` | I(s) | The initial state has exactly the template variables, valid values and satisfies all state invariants. |
| `action_applicability` | P_a(s) | Every explicitly specified action precondition holds in the initial state. |
| `required_effects` | E_a(s,s') | Every required effect assignment holds in the supplied successor. |
| `frame_conditions` | F_a(s,s') | Every variable outside the specified effect scope has the same value in the initial and successor states. |
| `successor_state_consistency` | I(s') | The successor satisfies the same state consistency predicate as the initial state. |

Overall binary reward: `min(I(s), P_a(s), E_a(s,s'), F_a(s,s'), I(s'))` (logical AND).

### 2.1 Independence and scope

- Do not short-circuit evaluation. Evaluate P, E and F even when a state is inconsistent or the action is inapplicable. A false invariant does not automatically make P false. An unmet precondition does not automatically make E false.
- Preconditions refer only to `s`; effect assignments refer to `s'`. In these six oracles the effect assignments are fixed by the instantiated action. Frame conditions compare `s` and `s'`.
- The frame scope is the complement of the variables listed under required effects, not the complement of variables that actually change. A required variable may already have its target value; it is still in the effect scope.
- An effect assignment `x := v` means that `s'[x] == v`, not that `s[x] != v`. If a change is required for meaningful execution (e.g. opening a closed cap), that restriction is encoded in P. This is the intended decomposition of the earlier oracle semantics and should be confirmed explicitly.
- A wrong value of an effect variable is an E failure, not by itself a frame failure. Changes outside the effect scope are F failures. Both can occur together. A physical inconsistency can also coexist with either.
- State consistency concerns a state in isolation, not whether the state is reachable or whether an action is available. The same predicate must be used for both positions in a transition.
- The benchmark assumes recognized actions with valid parameters and complete states using the declared domains. Reject unsupported templates, unknown actions or malformed records as input/schema errors with explicit diagnostics; do not silently invent component scores. For future experiments involving malformed states or unknown actions, define a separate scoring policy before including them. This is an implementation proposal outside the original dataset, not a change to any of its labels.
- The action names and parameter bindings must match the original template; parse parameters structurally (some material identifiers include parentheses). Preserve the exact recorded strings for matching. No inferred extra parameters or normalization that changes action identity.

### 2.2 No-ops

A no-op has `s == s'`. Its F score is always 1; I(s) and I(s') are equal. P and E are evaluated normally. Redundant open/close, power and RPM selections are inapplicable under the existing action semantics. Valid abstract no-ops include direct water pouring into an already wet flask and re-taring a powered-on scale already displaying zero. No other valid no-op occurs in the benchmark. Do not infer invalidity merely from unchanged represented values.

### 2.3 Notation

In the tables below, all listed preconditions are conjunctive unless an OR or implication is explicitly stated. All required effect assignments must hold. Unlisted initial-state variables are unrestricted by P (state consistency is evaluated independently). Every variable not listed under effects must be preserved by F. Each domain lists the exact represented variable name and allowed values; aliases are local to the section. `None` in an action parameter is the original canonical string rendering of a null template parameter.

## 3. CuSO4 and NaHCO3 bottles

Datasets: `container_cuso4_bottle_0_ground_truth.jsonl`, `container_nahco3_bottle_0_ground_truth.jsonl`.

Use the same rules for each bottle, substituting its reagent `m`:

- CuSO4: `material:copper_sulfate_pentahydrate_(cuso4)`
- NaHCO3: `material:sodium_bicarbonate_(nahco3)`
- `empty` (material alias): `material:none`

| Alias | Exact variable | Domain |
|---|---|---|
| C | `cap` | `closed`, `opened` |
| S | `tool:spoon.material` | empty, m |
| A | `tool:aluminum_foil.material` | empty, m |

**Invariants:** No additional cross-variable restriction beyond the state domains. Spoon and foil may both hold the reagent.

| Action (canonical; substitute m) | Preconditions P | Required effects E |
|---|---|---|
| `cap.open(value=opened)` | C = closed | C := opened |
| `cap.close(value=closed)` | C = opened | C := closed |
| `tool:spoon.scoop(material=m, target_object=tool:spoon)` | C = opened, S = empty | S := m |
| `tool:spoon.pour(material=m, source_object=tool:spoon, target_object=tool:aluminum_foil)` | S = m | S := empty, A := m |

The cap is irrelevant to pouring from the spoon. The foil may already contain the reagent. Bottle inventory/quantity is not represented; do not add a bottle-depletion effect. No valid no-ops.

## 4. ddH2O bottle

Dataset: `container_ddh2o_bottle_0_ground_truth.jsonl`.

Aliases for material values: `empty = material:none`; `water = material:double-distiller_water`.

| Alias | Exact variable | Domain |
|---|---|---|
| C | `cap` | `closed`, `opened` |
| P | `instrument:electronic_pipette[0].power_button` | `off`, `on` |
| M | `instrument:electronic_pipette[0].material` | empty, water |
| F | `tool:erlenmeyer_flask.material` | empty, water |

**Invariants:** No additional cross-variable restrictions. A loaded powered-off pipette is a consistent state in this abstraction.

| Action (canonical; substitute water) | Preconditions P | Required effects E |
|---|---|---|
| `cap.open(value=opened)` | C = closed | C := opened |
| `cap.close(value=closed)` | C = opened | C := closed |
| `instrument:electronic_pipette[0].draw_trigger_button.press(material=water, target_object=instrument:electronic_pipette[0])` | P = on, M = empty, C = opened | M := water |
| `instrument:electronic_pipette[0].pour_trigger_button.press(material=water, source_object=instrument:electronic_pipette, target_object=tool:erlenmeyer_flask)` | P = on, M = water | M := empty, F := water |
| `pour(material=water, source_object=container:ddh2o_bottle[0], target_object=tool:erlenmeyer_flask)` | C = opened | F := water |

Pipette pouring does not require the bottle cap to be open. The flask need not be empty for either pouring action. Direct pouring is independent of pipette power and contents, both of which must remain unchanged. The bottle's quantity is not represented. Direct pouring into a flask already containing water is valid when the cap is open; this yields four valid no-ops (both pipette powers × both pipette contents).

## 5. Electronic pipette (revised v2 semantics)

Dataset: `instrument_electronic_pipette_0_ground_truth.jsonl` (repository version corresponding to the earlier `_v2.jsonl`). Material aliases as in section 4.

| Alias | Exact variable | Domain |
|---|---|---|
| P | `power_button` | `off`, `on` |
| M | `material` | empty, water |
| C | `container:ddh2o_bottle.cap` | `closed`, `opened` |
| F | `tool:erlenmeyer_flask.material` | empty, water |

**Invariants:** No additional cross-variable restrictions. Power off with material present is consistent, even though powering off a loaded pipette is not an allowed operation. This distinction prevents a deadlock in that abstract state.

| Action (canonical; substitute water) | Preconditions P | Required effects E |
|---|---|---|
| `power_button.set(value=on)` | P = off | P := on |
| `power_button.set(value=off)` | P = on, M = empty | P := off |
| `draw_trigger_button.press(material=water, source_object=container:ddh2o_bottle, target_object=instrument:electronic_pipette[0])` | P = on, M = empty, C = opened | M := water |
| `pour_trigger_button.press(material=water, source_object=instrument:electronic_pipette[0], target_object=tool:erlenmeyer_flask)` | P = on, M = water | M := empty, F := water |

Powering on a loaded pipette is permitted (v2 correction). The flask may already contain water. Bottle cap state is irrelevant to pipette pouring. Drawing/pouring semantics agree with the ddH2O bottle MDP after mapping the corresponding variables. No valid no-ops.

## 6. Electronic scale

Dataset: `instrument_electronic_scale_0_ground_truth.jsonl`.

Value aliases: `foil = tool:aluminum_foil`; `platform = instrument:electronic_scale[0]:weighing_platform`.

| Alias | Exact variable | Domain |
|---|---|---|
| P | `power_button` | `off`, `on` |
| D | `display` | `off`, `zero`, `nonzero` |
| W | `weighing_platform` | `empty`, foil |
| L | `tool:aluminum_foil.location` | `bench`, platform |

**Invariants** (apply to both state positions):

1. `(P = off) iff (D = off)`. In particular, P = on permits D = zero or nonzero.
2. `(W = foil) iff (L = platform)`.

No additional invariant relates display zero/nonzero to platform occupancy. Both readings are allowed when powered on, with or without foil. The display is an observable; do not treat it as a directly controlled variable or infer an unrepresented mass value.

| Action | Preconditions P | Required effects E |
|---|---|---|
| `power_button.set(value=on)` | P = off, W = empty | P := on, D := zero |
| `power_button.set(value=off)` | P = on | P := off, D := off |
| `tare_button.press()` | P = on | D := zero |
| `place(object=tool:aluminum_foil, target=weighing_platform)` | P = on, W = empty, L = bench | W := foil, L := platform, D := nonzero |

Startup requires an empty platform; shutdown does not. Tare requires no particular initial display value or platform occupancy. Taring an already-zero powered-on scale is valid (two no-ops). Placement sets the display to nonzero regardless of the prior reading. The off-with-foil state is consistent even though the current action set has no way to remove the foil or start the scale in that state; this is a known limitation of the modeled action set, not a new invariant.

For independent P scoring, do not add L = bench to power-on: it follows from the occupancy invariant for consistent states, but is not explicitly an action precondition in the original oracle. This matters when independently scoring inconsistent states.

## 7. Magnetic stirrer

Dataset: `instrument_magnetic_stirrer_0_ground_truth.jsonl`.

Value aliases: `flask = tool:erlenmeyer_flask`; `platform = instrument:magnetic_stirrer[0]:stirring_platform`.

| Alias | Exact variable | Domain |
|---|---|---|
| P | `power_button` | `off`, `on` |
| R | `rpm_button` | `zero`, `nonzero` |
| W | `stirring_platform` | `empty`, flask |
| L | `tool:erlenmeyer_flask.location` | `bench`, platform |
| B | `tool:magnetic_stir_bar.location` | `bench`, flask |
| M | `tool:magnetic_stick.location` | `bench`, flask |

**Invariants:**

1. `(W = flask) iff (L = platform)`.
2. `(P = off) implies (R = zero)`.

RPM denotes the modeled actual rotation state, not a stored setpoint. Powered on with zero RPM is consistent. Do not strengthen invariant 2 to an equivalence. Do not turn the requirements for starting nonzero RPM (flask on platform, bar in flask, stick on bench) into global invariants. No additional cross-variable invariant restricts B or M.

| Action | Preconditions P | Required effects E |
|---|---|---|
| `power_button.set(value=on)` | P = off | P := on |
| `power_button.set(value=off)` | P = on, R = zero | P := off |
| `rpm_button.select(value=zero)` | P = on, R = nonzero | R := zero |
| `rpm_button.select(value=nonzero)` | P = on, R = zero, W = flask, L = platform, B = flask, M = bench | R := nonzero |
| `place(object=tool:erlenmeyer_flask, target=stirring_platform)` | W = empty, L = bench, R = zero | W := flask, L := platform |
| `tool:magnetic_stir_bar.insert(object=tool:magnetic_stir_bar, target=None)` | B = bench, M = bench, AND (L = bench OR R = zero) | B := flask |
| `tool:magnetic_stick.retrieve_stir_bar(object=tool:magnetic_stick, target=None)` | B = flask, M = bench, AND (L = bench OR R = zero) | B := bench |

The two conditional requirements are implemented in the original oracle as `if L == platform: require R == zero`. With the declared two-value location domain this is equivalent to the OR above. Use L, not W, to evaluate this condition independently, even when occupancy/location are inconsistent.

Placement does not require power on. Insertion and retrieval do not require power on. When the flask is on the bench, its bar can be inserted or retrieved regardless of the stirrer's RPM. Retrieval is a complete operation: the bar ends on the bench; the magnetic stick remains on the bench. The stick is a mediator, not the moved object in the final effect. Power-on does not change RPM; the separate consistency predicate excludes impossible stable states. No valid no-ops.

**Known candidate-generation limitation:** the original retrieval action uses legacy movement metadata. All 48 supplied retrieval candidates are invalid under the oracle; five valid retrieval transitions are absent. The full consistent reference relation contains 43 valid transitions, but only 38 are present in the 336 supplied candidates. Do not change the oracle to accommodate the generator's incorrect stick-location effects, and do not add missing candidates during this regression experiment. Candidate coverage is a separate issue.

## 8. Illustrative independent component scores (proposed reference tests)

Score order is `(I(s), P, E, F, I(s'))`. Unmentioned variables are preserved and consistent unless stated otherwise.

| Example | Scores | Overall |
|---|---|---|
| Closed cap opened correctly | (1,1,1,1,1) | 1 |
| Already open cap, open action, unchanged | (1,0,1,1,1) | 0 |
| Closed cap, open action, unchanged | (1,1,0,1,1) | 0 |
| Closed cap, open action, cap stays closed and spoon fills | (1,1,0,0,1) | 0 |
| Closed cap opens and spoon unexpectedly fills | (1,1,1,0,1) | 0 |
| Powered-off loaded pipette pours correctly into flask (power unchanged) | (1,0,1,1,1) | 0 |
| Direct water pour, cap open, flask already wet, unchanged | (1,1,1,1,1) | 1 |
| Powered-on scale with zero display, tare, unchanged | (1,1,1,1,1) | 1 |
| Powered-off scale with zero display, tare, unchanged | (0,0,1,1,0) | 0 |
| Stirrer powered off, zero RPM, select nonzero; only RPM changes to nonzero | (1,0,1,1,0) | 0 |
| Stirrer powered off, nonzero RPM, power-on changes only power to on | (0,1,1,1,1) | 0 |

Some illustrative examples lie outside the original generator's structurally filtered candidate set; they are tests of the oracle specification, not additions to the benchmark.

## 9. Regression and validation requirements

| Dataset | Rows | Valid | Invalid | Valid no-ops |
|---|---:|---:|---:|---:|
| CuSO4 | 50 | 14 | 36 | 0 |
| NaHCO3 | 50 | 14 | 36 | 0 |
| ddH2O | 124 | 30 | 94 | 4 |
| Electronic pipette v2 | 100 | 18 | 82 | 0 |
| Electronic scale | 174 | 11 | 163 | 2 |
| Magnetic stirrer | 336 | 38 | 298 | 0 |
| Total | 834 | 125 | 709 | 6 |

There are 480 no-ops in total (474 invalid), and 354 state-changing candidates (119 valid, 235 invalid). Require 834/834 agreement between the original binary labels and the AND of the new scores. Report disagreements without changing labels or adding transition-specific exceptions. Agreement is necessary, but not sufficient to validate the five individual scores.

Also verify: repeated identical states have identical consistency scores in either position within the same MDP; repeated identical state-action pairs have identical P scores; all no-ops have F = 1 and equal initial/successor consistency scores; all five scores are binary integers. Verify equivalent draw/pour transitions across the water-bottle and pipette MDPs under their variable mapping. Test individual and simultaneous failures, and explicit counterexamples not included by the structural candidate generator.

Preserve original `ground_truth`, `reason`, `error_type`, `state`, `action`, `next_state` fields. Append the five scores. Never copy LLM scores or reason codes into GT records. Keep original prioritized error types for historical analyses; new per-criterion failures are nonexclusive and should be reported independently. Evaluate historical binary-only results without inventing missing component labels.

## 10. Confirmation checklist

Before implementation, confirm the following choices explicitly:

- [ ] The tables reproduce the intended six original oracle definitions, including pipette v2.
- [ ] P contains only the explicit preconditions, not every implied invariant; it is evaluated even for inconsistent states.
- [ ] E means satisfaction of the listed successor assignments, including when a required value already holds; redundancy is assessed in P.
- [ ] F checks all variables outside the listed effect scope, not outside the set of actual changes.
- [ ] I is state-local and does not include reachability, action availability, or action-specific requirements.
- [ ] The two valid no-op types remain valid and the missing stirrer retrieval candidates remain a separate coverage issue.
- [ ] Malformed/unsupported inputs are reported as schema errors outside this benchmark, rather than assigned invented scores.

After confirmation, Codex should implement the rules in `ground_truth_oracles.py`, using the source scripts if available, and generate independent scores via `annotate_ground_truth.py`. Do not derive the reference scores from LLM judgments or from the old primary error categories. Do not modify the LLM prompts, candidate generation or extraction algorithms as part of this task.
