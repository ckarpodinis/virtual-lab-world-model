#!/usr/bin/env python3
"""
run_pipeline.py — Runs the virtual-lab-world-model rule extraction pipeline.

Usage:
    # Run for all *_mdp_template.json files in a specific subdirectory:
    python run_pipeline.py --templates-dir templates/ -n 100

    # Also write output files to a specific directory:
    python run_pipeline.py --templates-dir templates/ -n 500 --out-dir results/

    # Override reward threshold:
    python run_pipeline.py --templates-dir templates/ -n 100 --threshold 0.8

    # Override log file path (default: pipeline.log in --out-dir):
    python run_pipeline.py --templates-dir templates/ -n 100 --log-file my_run.log

    # Skip MDP generation (reuse existing *_mdps.jsonl files):
    python run_pipeline.py --templates-dir templates/ -n 100 --skip-generate

    # Generate constrained candidates locally and use the LLM only as judge:
    python run_pipeline.py --templates-dir templates/ -n 100 --generation-mode programmatic

Steps (per template found in --templates-dir):
    1. mdp_generator.py (llm mode) or mdp_candidate_generator.py (programmatic mode)
    2. build_world_model.py (llm) or build_possibilistic_world_model.py (programmatic)
    3. extract_preconditions.py (llm) or extract_preconditions_possibilistic.py (programmatic)
    4. extract_causal_rules.py  <template> <stem>_preconditions.json -o <stem>_rules.json
"""

import argparse
import datetime
import os
import subprocess
import sys
from io import TextIOWrapper
from pathlib import Path


# ── defaults ────────────────────────────────────────────────────────────────
DEFAULT_THRESHOLD = 0.7


def tee(line: str, log: TextIOWrapper) -> None:
    """Print a line to stdout and write it to the log file."""
    print(line, end="")
    log.write(line)


def run(cmd: list[str], step_name: str, log: TextIOWrapper) -> None:
    """Run a subprocess command, streaming output to stdout and log; abort on failure."""
    header = (
        f"\n{'─' * 60}\n"
        f"▶  {step_name}\n"
        f"   {' '.join(cmd)}\n"
        f"{'─' * 60}\n"
    )
    tee(header, log)

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"

    process = subprocess.Popen(
        cmd,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # merge stderr into stdout
        env=env,
        bufsize=1,  # line-buffered
    )

    while True:
        line = process.stdout.readline()
        if not line:
            break
        tee(line, log)
        log.flush()

    process.wait()

    if process.returncode != 0:
        msg = f"\n✗  {step_name} failed (exit {process.returncode}). Aborting.\n"
        tee(msg, log)
        sys.exit(process.returncode)

    tee(f"✓  {step_name} complete.\n", log)


def pipeline_for_template(
    template: Path,
    n: int | None,
    threshold: float,
    out_dir: Path,
    templates_dir: Path,
    skip_generate: bool,
    log: TextIOWrapper,
    provider: str = "openai",
    model: str | None = None,
    delta: bool = False,
    generation_mode: str = "llm",
    seed: int = 0,
    judge_batch_size: int = 50,
    programmatic_sample_size: int | None = None,
    exclude_noops: bool = False,
    judge_representation: str = "structured",
    semantics_action_templates: str | None = None,
    semantics_state_templates: str | None = None,
    epistemic_diagnostics: bool = False,
) -> None:
    """Run all pipeline steps for a single MDP template file."""
    # Derive stem: "scale_mdp_template.json" → "scale"
    stem = template.name
    for suffix in ("_mdp_template", "_mdp"):
        if stem.endswith(suffix + ".json"):
            stem = stem[: -len(suffix + ".json")]
            break
    else:
        stem = template.stem  # fallback: strip .json only

    mdps_file          = out_dir / f"{stem}_mdps.jsonl"
    candidates_file    = out_dir / f"{stem}_candidates.jsonl"
    world_model_file   = out_dir / f"{stem}_world_model.json"
    preconditions_file = out_dir / f"{stem}_preconditions.json"
    rules_file         = out_dir / f"{stem}_rules.json"

    header = (
        f"\n{'═' * 60}\n"
        f"  Template : {template}\n"
        f"  Stem     : {stem}\n"
        f"  Out dir  : {out_dir}\n"
        f"{'═' * 60}\n"
    )
    tee(header, log)

    # Step 1 — generate MDPs (skipped if --skip-generate)
    if skip_generate:
        if not mdps_file.exists():
            msg = f"✗  --skip-generate set but {mdps_file} not found. Aborting.\n"
            tee(msg, log)
            sys.exit(1)
        tee(f"  [skip] reusing existing {mdps_file.name}\n", log)
    else:
        generator = (
            "mdp_generator.py"
            if generation_mode == "llm"
            else "mdp_candidate_generator.py"
        )
        cmd_gen = [
            sys.executable, "-u", generator,
            str(template),
            "-o", str(mdps_file),
            "--provider", provider,
        ]
        if generation_mode == "llm":
            cmd_gen += ["-n", str(n)]
        if model:
            cmd_gen += ["--model", model]
        if generation_mode == "llm" and delta:
            cmd_gen.append("--delta")
        if generation_mode == "programmatic":
            cmd_gen += [
                "--seed", str(seed),
                "--judge-batch-size", str(judge_batch_size),
                "--judge-representation", judge_representation,
                "--candidates-output", str(candidates_file),
            ]
            if semantics_action_templates is not None:
                cmd_gen += ["--semantics-action-templates", semantics_action_templates]
            if semantics_state_templates is not None:
                cmd_gen += ["--semantics-state-templates", semantics_state_templates]
            if programmatic_sample_size is not None:
                cmd_gen += ["--sample-size", str(programmatic_sample_size)]
            if exclude_noops:
                cmd_gen.append("--exclude-noops")
            if epistemic_diagnostics:
                cmd_gen.append("--epistemic-diagnostics")
        run(
            cmd_gen,
            step_name=(
                f"Generate MDPs ({n}) → {mdps_file.name}"
                if generation_mode == "llm"
                else f"Generate exhaustive MDP candidates → {mdps_file.name}"
            ),
            log=log,
        )

    # Step 2 — build world model
    world_model_builder = (
        "build_world_model.py"
        if generation_mode == "llm"
        else "build_possibilistic_world_model.py"
    )
    world_model_cmd = [
        sys.executable, "-u", world_model_builder,
        str(mdps_file),
        "-o", str(world_model_file),
    ]
    if generation_mode == "programmatic":
        world_model_cmd += ["--threshold", str(threshold)]
    run(
        world_model_cmd,
        step_name=f"Build world model → {world_model_file.name}",
        log=log,
    )

    # Step 3 — extract preconditions (--template writes "object" field to output)
    precondition_extractor = (
        "extract_preconditions.py"
        if generation_mode == "llm"
        else "extract_preconditions_possibilistic.py"
    )
    precondition_cmd = [
        sys.executable, "-u", precondition_extractor,
        str(world_model_file),
        "--template", str(template),
        "-o", str(preconditions_file),
    ]
    if generation_mode == "llm":
        precondition_cmd += ["--threshold", str(threshold)]
    run(
        precondition_cmd,
        step_name=f"Extract preconditions (threshold={threshold})",
        log=log,
    )

    # Step 4 — extract causal rules using all templates in the same dir.
    # The glob pattern is passed as a single string; extract_causal_rules.py
    # expands it internally (works on both Unix and Windows PowerShell).
    all_templates_glob = str(templates_dir / "*_mdp_template.json")
    run(
        [
            sys.executable, "-u", "extract_causal_rules.py",
            all_templates_glob,
            str(preconditions_file),
            "-o", str(rules_file),
        ],
        step_name="Extract causal rules (all templates)",
        log=log,
    )

    tee(f"\n✅  Pipeline complete for '{stem}'.\n", log)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the virtual-lab rule extraction pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--templates-dir",
        required=True,
        metavar="DIR",
        help=(
            "Directory containing *_mdp_template.json files. "
            "All matching files will be processed."
        ),
    )
    parser.add_argument(
        "-n",
        required=False,
        default=None,
        type=int,
        metavar="N",
        help="Number of MDPs generated per template in legacy LLM mode.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        metavar="T",
        help=(
            "Reward threshold for applicability/precondition extraction "
            f"(default: {DEFAULT_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=".",
        metavar="DIR",
        help="Directory where intermediate and output files are written (default: current directory).",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        metavar="FILE",
        help="Path to the log file (default: pipeline.log inside --out-dir).",
    )
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        default=False,
        help="Skip step 1 (mdp_generator.py) and reuse existing *_mdps.jsonl files.",
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic"],
        default="openai",
        help="LLM provider for MDP generation (default: openai).",
    )
    parser.add_argument(
        "--generation-mode",
        choices=["llm", "programmatic"],
        default="llm",
        help=(
            "'llm' preserves the existing workflow; 'programmatic' generates "
            "constrained candidates and uses the LLM only to judge them "
            "(default: llm)."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help="Model name override. Defaults: openai=gpt-4o, anthropic=claude-sonnet-4-6.",
    )
    parser.add_argument(
        "--delta",
        action="store_true",
        default=False,
        help="Ask LLM to output only changed state variables (~40%% fewer output tokens).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Post-generation sampling seed in programmatic mode (default: 0).",
    )
    parser.add_argument(
        "--programmatic-sample-size",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Optional post-generation sample size for programmatic mode. "
            "The exhaustive set is always constructed first."
        ),
    )
    parser.add_argument(
        "--judge-batch-size",
        type=int,
        default=50,
        metavar="N",
        help="Candidates per LLM judgment request in programmatic mode (default: 50).",
    )
    parser.add_argument(
        "--exclude-noops",
        action="store_true",
        default=False,
        help="Exclude no-op candidates in programmatic generation mode.",
    )

    parser.add_argument("--epistemic-diagnostics", action="store_true",
                        help="Request a criterion-level information sufficiency audit in programmatic mode.")
    parser.add_argument("--judge-representation", choices=["structured", "verbalized"],
                        default="structured", help="Programmatic judging representation")
    parser.add_argument("--semantics-action-templates", default=None,
                        help="Optional mdp-semantics action realization configuration")
    parser.add_argument("--semantics-state-templates", default=None,
                        help="Optional mdp-semantics state realization configuration")

    parser.add_argument("--evaluate-ground-truth", action="store_true",
                        help="After programmatic extraction, compare outputs with manual judgments.")
    parser.add_argument("--gt-dir",
                        default=str(Path(__file__).resolve().parent / "ground_truths" / "decomposed"),
                        help="GT annotations directory (default: ground_truths/decomposed).")
    parser.add_argument("--gt-allow-partial", action="store_true",
                        help="Use the same matched subset for both evaluation branches.")

    args = parser.parse_args()

    if args.generation_mode != "programmatic" and (
        args.judge_representation != "structured"
        or args.semantics_action_templates is not None
        or args.semantics_state_templates is not None
    ):
        parser.error("Semantics judging options apply only to --generation-mode programmatic")
    if args.evaluate_ground_truth and args.generation_mode != "programmatic":
        parser.error("--evaluate-ground-truth requires --generation-mode programmatic")
    if args.gt_allow_partial and not args.evaluate_ground_truth:
        parser.error("--gt-allow-partial requires --evaluate-ground-truth")
    if args.epistemic_diagnostics and args.generation_mode != "programmatic":
        parser.error("--epistemic-diagnostics applies only to --generation-mode programmatic")
    if args.delta and args.generation_mode != "llm":
        parser.error("--delta applies only to --generation-mode llm")
    if args.exclude_noops and args.generation_mode != "programmatic":
        parser.error("--exclude-noops applies only to --generation-mode programmatic")
    if not args.skip_generate and args.generation_mode == "llm" and args.n is None:
        parser.error("-n is required for --generation-mode llm")
    if args.n is not None and args.n < 1:
        parser.error("-n must be at least 1")
    if args.programmatic_sample_size is not None and args.programmatic_sample_size < 1:
        parser.error("--programmatic-sample-size must be at least 1")
    if args.judge_batch_size < 1:
        parser.error("--judge-batch-size must be at least 1")

    templates_dir = Path(args.templates_dir)
    if not templates_dir.is_dir():
        sys.exit(f"✗  --templates-dir '{templates_dir}' does not exist or is not a directory.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path(args.log_file) if args.log_file else out_dir / "pipeline.log"

    templates = sorted(templates_dir.glob("*_mdp_template.json"))
    if not templates:
        sys.exit(f"✗  No *_mdp_template.json files found in '{templates_dir}'.")

    with open(log_path, "w", encoding="utf-8", buffering=1) as log:

        # Ensure stdout can handle UTF-8 on Windows (e.g. cp1252 terminals)
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")

        start_msg = (
            f"Pipeline started at {datetime.datetime.now().isoformat(timespec='seconds')}\n"
            f"Templates dir : {templates_dir}\n"
            f"Out dir       : {out_dir}\n"
            f"Log file      : {log_path}\n"
            f"LLM N/template: {args.n if args.n is not None else '(not used)'}\n"
            f"Program sample: {args.programmatic_sample_size or '(exhaustive)'}\n"
            f"Threshold     : {args.threshold}\n"
            f"Provider      : {args.provider}\n"
            f"Model         : {args.model or '(default)'}\n"
            f"Generation    : {args.generation_mode}\n"
            f"Delta         : {args.delta}\n"
            f"Seed          : {args.seed}\n"
            f"Judge batch   : {args.judge_batch_size}\n"
            f"Templates     : {[t.name for t in templates]}\n"
        )
        if args.generation_mode == "programmatic":
            start_msg += (
                f"Judge representation: {args.judge_representation}\n"
                f"Semantics action templates: {args.semantics_action_templates or '(none)'}\n"
                f"Semantics state templates: {args.semantics_state_templates or '(none)'}\n"
            )
        if args.epistemic_diagnostics:
            start_msg += "Epistemic diagnostics requested for new judgments\n"
        tee(start_msg, log)

        for template in templates:
            pipeline_for_template(
                template=template,
                n=args.n,
                threshold=args.threshold,
                out_dir=out_dir,
                templates_dir=templates_dir,
                skip_generate=args.skip_generate,
                log=log,
                provider=args.provider,
                model=args.model,
                delta=args.delta,
                generation_mode=args.generation_mode,
                seed=args.seed,
                judge_batch_size=args.judge_batch_size,
                programmatic_sample_size=args.programmatic_sample_size,
                exclude_noops=args.exclude_noops,
                judge_representation=args.judge_representation,
                semantics_action_templates=args.semantics_action_templates,
                semantics_state_templates=args.semantics_state_templates,
                epistemic_diagnostics=args.epistemic_diagnostics,
            )

        finish_msg = (
            f"\n🎉  All {len(templates)} pipeline(s) finished successfully.\n"
            f"Pipeline ended at {datetime.datetime.now().isoformat(timespec='seconds')}\n"
        )
        tee(finish_msg, log)

        if args.evaluate_ground_truth:
            evaluation_dir = out_dir / "ground_truth_evaluation"
            cmd = [
                sys.executable, "-B", str(Path(__file__).with_name("evaluate_ground_truth.py")),
                "--gt-dir", args.gt_dir, "--llm-dir", str(out_dir),
                "--templates-dir", str(templates_dir), "--out-dir", str(evaluation_dir),
                "--threshold", str(args.threshold),
            ]
            if args.gt_allow_partial:
                cmd.append("--allow-partial")
            run(cmd, "Evaluate ground-truth judgments and extracted rules", log)

    print(f"\nLog saved to: {log_path}")


if __name__ == "__main__":
    main()
