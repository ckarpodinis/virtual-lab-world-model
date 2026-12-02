"""Optional adapter to the installed mdp-semantics submodule package."""


def make_verbalizer(template, action_templates_path=None, state_templates_path=None):
    try:
        from mdp_semantics.models import MDPTransition
        from mdp_semantics.frame_builder import build_semantic_frame
        from mdp_semantics.verbalizer import verbalize
        from mdp_semantics.configuration import load_configuration
    except ImportError as error:
        raise RuntimeError(
            "Verbalized judging requires mdp-semantics. Initialize and install "
            "the submodule with: git submodule update --init --recursive; "
            "python -m pip install -e ./mdp_semantics"
        ) from error

    action_templates = (load_configuration(action_templates_path)
                        if action_templates_path is not None else None)
    state_templates = (load_configuration(state_templates_path)
                       if state_templates_path is not None else None)

    def realize(candidate, candidate_index):
        transition = MDPTransition(
            state=candidate["state"], action=candidate["action"],
            next_state=candidate["next_state"],
        )
        frame = build_semantic_frame(
            transition=transition,
            source_file="programmatic_candidates",
            transition_index=candidate_index,
            parent_object_id=template["object"],
            mdp_template=template,
        )
        return verbalize(frame, action_templates, state_templates)

    return realize
