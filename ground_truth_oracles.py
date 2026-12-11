"""Independent offline predicates from ground_truths/oracle_specification.md."""

import re
from dataclasses import dataclass

CRITERIA = (
    "initial_state_consistency", "action_applicability", "required_effects",
    "frame_conditions", "successor_state_consistency",
)

EMPTY = "material:none"
WATER = "material:double-distiller_water"
FLASK = "tool:erlenmeyer_flask"
FOIL = "tool:aluminum_foil"
PIPETTE = "instrument:electronic_pipette[0]"
CAP = "cap"
POWER = "power_button"
RPM = "rpm_button"
DISPLAY = "display"
FLASK_MATERIAL = f"{FLASK}.material"
CAP_VALUES = ("closed", "opened")
POWER_VALUES = ("off", "on")
WATER_VALUES = (EMPTY, WATER)

CALL = re.compile(r"([^()\s]+)\((.*)\)")
PARAMETER = re.compile(r"(\w+)=((?:[^(),=\s]+|\([^(),=\s]+\))+)(?:, |$)")


def parse_action(action):
    call = CALL.fullmatch(action) if isinstance(action, str) else None
    if call is None:
        raise ValueError(f"Malformed action: {action!r}")
    parameters = call[2]
    bindings = []
    position = 0
    while position < len(parameters):
        match = PARAMETER.match(parameters, position)
        if match is None or match[0].endswith(", ") and match.end() == len(parameters):
            raise ValueError(f"Malformed action parameters: {action!r}")
        bindings.append((match[1], match[2]))
        position = match.end()
    if len({key for key, _ in bindings}) != len(bindings):
        raise ValueError(f"Duplicate action parameter: {action!r}")
    return call[1], tuple(bindings)


def matches(state, assignments):
    return all(state[key] == value for key, value in assignments.items())


@dataclass(frozen=True)
class Action:
    preconditions: dict
    effects: dict
    # A conditional requirement applies when its antecedent matches.
    implication: tuple[dict, dict] | None = None


class Oracle:
    def __init__(self, section, domains, actions, invariants=()):
        self.section = section
        self.domains = domains
        self.actions = {parse_action(name): rule for name, rule in actions.items()}
        self.invariants = invariants

    def validate_state(self, state):
        if not isinstance(state, dict):
            raise ValueError("state must be an object")
        if state.keys() != self.domains.keys():
            raise ValueError(f"Invalid state variables: missing {self.domains.keys() - state.keys()!r}, "
                             f"extra {state.keys() - self.domains.keys()!r}")
        for key, values in self.domains.items():
            if state[key] not in values:
                raise ValueError(f"Invalid value for {key}: {state[key]!r}; expected {values!r}")

    def state_consistency(self, state):
        self.validate_state(state)
        return int(all(check(state) for _, check in self.invariants))

    def action_rule(self, action):
        try:
            return self.actions[parse_action(action)]
        except KeyError as error:
            raise ValueError(f"Unsupported action in specification section {self.section}: {action!r}") from error

    def action_applicability(self, state, rule):
        conditional = True
        if rule.implication:
            antecedent, required = rule.implication
            conditional = not matches(state, antecedent) or matches(state, required)
        return int(matches(state, rule.preconditions) and conditional)

    def required_effects(self, successor, rule):
        return int(matches(successor, rule.effects))

    def frame_conditions(self, state, successor, rule):
        return int(all(state[key] == successor[key] for key in self.domains.keys() - rule.effects.keys()))

    def score(self, state, action, successor):
        initial_consistency = self.state_consistency(state)
        successor_consistency = self.state_consistency(successor)
        rule = self.action_rule(action)
        return dict(zip(CRITERIA, (
            initial_consistency,
            self.action_applicability(state, rule),
            self.required_effects(successor, rule),
            self.frame_conditions(state, successor, rule),
            successor_consistency,
        )))

    def describe(self, action):
        rule = self.action_rule(action)
        return {
            "specification_section": self.section,
            "invariants": [description for description, _ in self.invariants],
            "preconditions": rule.preconditions,
            "conditional_precondition": rule.implication,
            "effects": rule.effects,
            "preserved_variables": sorted(self.domains.keys() - rule.effects.keys()),
        }


def cap_actions():
    return {
        "cap.open(value=opened)": Action({CAP: "closed"}, {CAP: "opened"}),
        "cap.close(value=closed)": Action({CAP: "opened"}, {CAP: "closed"}),
    }


def solid_bottle(material):
    spoon = "tool:spoon"
    load, foil_load = f"{spoon}.material", f"{FOIL}.material"
    return Oracle(3, {CAP: CAP_VALUES, load: (EMPTY, material), foil_load: (EMPTY, material)}, {
        **cap_actions(),
        f"{spoon}.scoop(material={material}, target_object={spoon})":
            Action({CAP: "opened", load: EMPTY}, {load: material}),
        f"{spoon}.pour(material={material}, source_object={spoon}, target_object={FOIL})":
            Action({load: material}, {load: EMPTY, foil_load: material}),
    })


def liquid_transfer(power, material, cap):
    return (
        Action({power: "on", material: EMPTY, cap: "opened"}, {material: WATER}),
        Action({power: "on", material: WATER}, {material: EMPTY, FLASK_MATERIAL: WATER}),
    )


def water_bottle():
    power, material = f"{PIPETTE}.power_button", f"{PIPETTE}.material"
    draw, pour = liquid_transfer(power, material, CAP)
    return Oracle(4, {CAP: CAP_VALUES, power: POWER_VALUES, material: WATER_VALUES,
                      FLASK_MATERIAL: WATER_VALUES}, {
        **cap_actions(),
        f"{PIPETTE}.draw_trigger_button.press(material={WATER}, target_object={PIPETTE})": draw,
        f"{PIPETTE}.pour_trigger_button.press(material={WATER}, source_object=instrument:electronic_pipette, "
        f"target_object={FLASK})": pour,
        f"pour(material={WATER}, source_object=container:ddh2o_bottle[0], target_object={FLASK})":
            Action({CAP: "opened"}, {FLASK_MATERIAL: WATER}),
    })


def electronic_pipette():
    cap = "container:ddh2o_bottle.cap"
    draw, pour = liquid_transfer(POWER, "material", cap)
    return Oracle(5, {POWER: POWER_VALUES, "material": WATER_VALUES, cap: CAP_VALUES,
                      FLASK_MATERIAL: WATER_VALUES}, {
        "power_button.set(value=on)": Action({POWER: "off"}, {POWER: "on"}),
        "power_button.set(value=off)": Action({POWER: "on", "material": EMPTY}, {POWER: "off"}),
        f"draw_trigger_button.press(material={WATER}, source_object=container:ddh2o_bottle, "
        f"target_object={PIPETTE})": draw,
        f"pour_trigger_button.press(material={WATER}, source_object={PIPETTE}, target_object={FLASK})": pour,
    })


def electronic_scale():
    weighing = "weighing_platform"
    location = f"{FOIL}.location"
    platform = "instrument:electronic_scale[0]:weighing_platform"
    return Oracle(6, {POWER: POWER_VALUES, DISPLAY: ("off", "zero", "nonzero"),
                      weighing: ("empty", FOIL), location: ("bench", platform)}, {
        "power_button.set(value=on)":
            Action({POWER: "off", weighing: "empty"}, {POWER: "on", DISPLAY: "zero"}),
        "power_button.set(value=off)": Action({POWER: "on"}, {POWER: "off", DISPLAY: "off"}),
        "tare_button.press()": Action({POWER: "on"}, {DISPLAY: "zero"}),
        f"place(object={FOIL}, target={weighing})":
            Action({POWER: "on", weighing: "empty", location: "bench"},
                   {weighing: FOIL, location: platform, DISPLAY: "nonzero"}),
    }, (
        ("Power is off iff display is off", lambda s: (s[POWER] == "off") == (s[DISPLAY] == "off")),
        ("Platform contains foil iff foil is on platform",
         lambda s: (s[weighing] == FOIL) == (s[location] == platform)),
    ))


def magnetic_stirrer():
    stirring = "stirring_platform"
    location = f"{FLASK}.location"
    platform = "instrument:magnetic_stirrer[0]:stirring_platform"
    bar, stick = "tool:magnetic_stir_bar", "tool:magnetic_stick"
    bar_location, stick_location = f"{bar}.location", f"{stick}.location"
    stationary_on_platform = ({location: platform}, {RPM: "zero"})
    return Oracle(7, {POWER: POWER_VALUES, RPM: ("zero", "nonzero"), stirring: ("empty", FLASK),
                      location: ("bench", platform), bar_location: ("bench", FLASK),
                      stick_location: ("bench", FLASK)}, {
        "power_button.set(value=on)": Action({POWER: "off"}, {POWER: "on"}),
        "power_button.set(value=off)": Action({POWER: "on", RPM: "zero"}, {POWER: "off"}),
        "rpm_button.select(value=zero)": Action({POWER: "on", RPM: "nonzero"}, {RPM: "zero"}),
        "rpm_button.select(value=nonzero)":
            Action({POWER: "on", RPM: "zero", stirring: FLASK, location: platform,
                    bar_location: FLASK, stick_location: "bench"}, {RPM: "nonzero"}),
        f"place(object={FLASK}, target={stirring})":
            Action({stirring: "empty", location: "bench", RPM: "zero"},
                   {stirring: FLASK, location: platform}),
        f"{bar}.insert(object={bar}, target=None)":
            Action({bar_location: "bench", stick_location: "bench"}, {bar_location: FLASK},
                   stationary_on_platform),
        f"{stick}.retrieve_stir_bar(object={stick}, target=None)":
            Action({bar_location: FLASK, stick_location: "bench"}, {bar_location: "bench"},
                   stationary_on_platform),
    }, (
        ("Platform contains flask iff flask is on platform",
         lambda s: (s[stirring] == FLASK) == (s[location] == platform)),
        ("Power off implies zero RPM", lambda s: s[POWER] != "off" or s[RPM] == "zero"),
    ))


ORACLES = {
    "container_cuso4_bottle_0": solid_bottle("material:copper_sulfate_pentahydrate_(cuso4)"),
    "container_nahco3_bottle_0": solid_bottle("material:sodium_bicarbonate_(nahco3)"),
    "container_ddh2o_bottle_0": water_bottle(),
    "instrument_electronic_pipette_0": electronic_pipette(),
    "instrument_electronic_scale_0": electronic_scale(),
    "instrument_magnetic_stirrer_0": magnetic_stirrer(),
}


def score_transition(stem, state, action, next_state):
    try:
        oracle = ORACLES[stem]
    except KeyError as error:
        raise ValueError(f"Unsupported MDP: {stem!r}") from error
    return oracle.score(state, action, next_state)


def overall_reward(scores):
    return min(scores[field] for field in CRITERIA)

