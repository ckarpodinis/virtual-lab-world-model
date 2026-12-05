# virtual-lab-world-model

## Rule Extraction Pipeline

Extracts precondition and causal rules from virtual lab instrument simulations using LLM-generated MDP transitions.

## Pipeline Overview

```
lab_inventory.py
      │
      ▼
*_mdp_template.json  ──────────────────────────────────────────┐
      │                                                         │
      ▼                                                         │
mdp_generator.py → *_mdps.jsonl                                │
      │                                                         │
      ▼                                                         │
build_world_model.py → *_world_model.json                      │
      │                                                         │
      ▼                                                         │
extract_preconditions.py → *_preconditions.json                │
      │                          (includes "object" field) ◄───┘
      ▼
extract_causal_rules.py → *_rules.json
      (uses all *_mdp_template.json files for cross-object resolution)
```

---

## Steps

### 1. Generate MDP template

```bash
python lab_inventory.py
```

Saves an MDP template for a lab instrument to a JSON file, e.g.:

```
instrument_electronic_scale_0_mdp_template.json
```

The template defines the instrument's state variables, their domains, and available actions.

---

### 2. Generate MDPs

```bash
python mdp_generator.py instrument_electronic_scale_0_mdp_template.json -n 100 -o scale_mdps.jsonl
```

| Argument | Description |
|---|---|
| `instrument_electronic_scale_0_mdp_template.json` | Input MDP template |
| `-n 100` | Number of transitions to generate |
| `-o scale_mdps.jsonl` | Output JSONL file |

Calls an LLM to generate realistic and diverse state transitions (valid and invalid) for the instrument. Invalid transitions that hallucinate actions or state variables are automatically discarded.

---

### 3. Build world model

```bash
python build_world_model.py scale_mdps.jsonl -o scale_world_model.json
```

| Argument | Description |
|---|---|
| `scale_mdps.jsonl` | Input JSONL transitions file |
| `-o scale_world_model.json` | Output world model JSON |
| `--ignore-features FEATURE ...` | State features to collapse/ignore |

Aggregates transitions into a tabular MDP: groups by `(state, action)`, computes transition probabilities, counts, and expected rewards.

---

### 4. Extract preconditions

```bash
python extract_preconditions.py scale_world_model.json \
    --threshold 0.7 \
    --template instrument_electronic_scale_0_mdp_template.json \
    -o scale_preconditions.json
```

| Argument | Description |
|---|---|
| `scale_world_model.json` | Input world model |
| `--threshold 0.7` | Reward threshold — actions with expected reward `>= threshold` are VALID (default: `0.7`) |
| `--template` | MDP template for the instrument — **required** to embed the `"object"` field in the output, which is used by step 5 for cross-instrument rule resolution |
| `--epsilon 0.1` | Ambiguity band below threshold (default: `0.1`) |
| `--conf-threshold 0.9` | Minimum weighted confidence for NECESSARY / FORBIDDEN classification (default: `0.9`) |
| `-o scale_preconditions.json` | Output preconditions JSON |

Classifies each state feature value per action as:
- **NECESSARY** — must hold for the action to succeed
- **FORBIDDEN** — always leads to failure
- **NEUTRAL** — not individually informative

---

### 5. Extract causal rules

```bash
python extract_causal_rules.py \
    'output9/*_mdp_template.json' \
    scale_preconditions.json \
    -o scale_rules.json
```

| Argument | Description |
|---|---|
| `*_mdp_template.json` | One or more MDP template files, or a glob pattern — **all** templates in the directory should be provided so cross-instrument preconditions can be resolved |
| `scale_preconditions.json` | Input preconditions JSON (must contain `"object"` field from step 4) |
| `-o scale_rules.json` | Output causal rules JSON |

For each NECESSARY precondition, finds which action produces the required state value (the **producer**). Resolution priority:

1. The instrument's **own** MDP template (matched via `preconditions["object"]`)
2. All **other** MDP templates (for cross-instrument dependencies, e.g. a pipette requiring a bottle's cap to be open)

Rules are classified as **STRONG** (same variable also has a FORBIDDEN value) or **WEAK**.

Multiple templates can be passed explicitly or as a glob:

```bash
# Explicit
python extract_causal_rules.py t1.json t2.json t3.json preconditions.json

# Glob (quote on Unix; PowerShell passes globs literally)
python extract_causal_rules.py 'output9/*_mdp_template.json' preconditions.json
```

---

## Running the full pipeline automatically

```bash
python run_pipeline.py --templates-dir output9/ -n 100 --out-dir output9/results/
```

The legacy LLM mode requires `-n` because the model generates that many
transitions. Programmatic mode is exhaustive by default: it constructs the
full valid Cartesian initial-state space, instantiates every template action,
and generates every structurally permitted action-local outcome before asking
the LLM only for rewards. A top-level `-n` supplied in programmatic mode is
ignored with a log notice; use `--programmatic-sample-size` explicitly if a
post-generation sample is intended.

```bash
python run_pipeline.py \
    --templates-dir output9/ \
    --out-dir output9/programmatic-results/ \
    --generation-mode programmatic
```

To judge only a deterministic, action-balanced sample after exhaustive
construction, use a separate sampling option:

```bash
python run_pipeline.py \
    --templates-dir output9/ \
    --out-dir output9/programmatic-sample/ \
    --generation-mode programmatic \
    --programmatic-sample-size 100 \
    --seed 0
```

In programmatic mode, `*_candidates.jsonl` stores the unjudged candidates and
`*_mdps.jsonl` stores the same transitions with LLM-assigned rewards. The log
reports full Cartesian, invariant-filtering, structural-filtering,
deduplication, no-op, per-action, and per-category counts.

Runs all steps for every `*_mdp_template.json` found in `--templates-dir`.

| Argument | Description |
|---|---|
| `--templates-dir DIR` | Directory containing `*_mdp_template.json` files |
| `-n N` | Number of transitions to generate per template in legacy LLM mode |
| `--generation-mode llm\|programmatic` | Select legacy LLM generation or exhaustive local candidate generation |
| `--programmatic-sample-size N` | Optional post-generation sample size; exhaustive construction still happens first |
| `--seed N` | Seed used for optional programmatic sampling |
| `--threshold T` | Reward threshold (default: `0.7`) |
| `--out-dir DIR` | Directory for all output files (default: current directory) |
| `--log-file FILE` | Log file path (default: `pipeline.log` inside `--out-dir`) |
| `--skip-generate` | Skip step 1 and reuse existing `*_mdps.jsonl` files |

### Examples

```bash
# Full run
python run_pipeline.py --templates-dir output9/ -n 500 --out-dir output9/results/

# Re-run analysis steps only, reusing previously generated MDPs
python run_pipeline.py --templates-dir output9/ -n 500 --out-dir output9/results/ --skip-generate

# Custom threshold and log file
python run_pipeline.py --templates-dir output9/ -n 100 --threshold 0.8 --log-file my_run.log
```

All output is streamed to stdout and saved to the log file simultaneously.


## Ground-truth judgment and oracle rule evaluation

The offline evaluator measures transition judgment accuracy and tracks how
judgment differences propagate into preconditions and causal precedence
records. It runs the existing possibilistic world-model builder, precondition
extractor, and causal extractor for both sources. The paired MDP files preserve
the original records in LLM input order. The GT copy changes only the reward.

### Inputs and matching

Supply directories containing `<stem>_ground_truth.jsonl`,
`<stem>_mdps.jsonl`, and the original `<stem>_mdp_template.json` files.
Each JSONL record contains `state` and `next_state` objects and an `action`
string. Judged files contain integer `reward` or `ground_truth` labels, with
`1` for valid and `0` for invalid. GT `reason` and `error_type` are report
annotations.

Matching uses the complete `(state, action, next_state)` tuple with JSON
object keys sorted recursively. Array order, value types, and the full action
string including parameter spelling and order are significant. The evaluator
pairs identical occurrences by source line order within each identity and
reports their multiplicities. Conflicting GT labels for one identity exclude
that identity from scoring and block extraction for the dataset.

Strict mode requires equal transition multiplicities for each paired
extraction. Judgment diagnostics identify unmatched rows and score unambiguous
matches with coverage shown for both sources. Use `--allow-partial` to extract
from only those matches in both branches. A missing LLM file or subject
template, conflicting GT labels, or an empty match blocks extraction for the
affected dataset and produces a nonzero exit status. Templates without
annotations are listed and excluded from scoring. All supplied templates
participate in the normal causal producer lookup.

### Standalone and integrated commands

Run the standalone command with a report directory of your choice. It uses
existing judgments and requires no credentials or network access.

```bash
python evaluate_ground_truth.py --gt-dir ground_truths --llm-dir output33_programmatic/results --templates-dir output33_programmatic --out-dir output_gt_evaluation
```

| Option | Effect |
|---|---|
| `--gt-dir DIR` | Input annotations directory, default `ground_truths` |
| `--llm-dir DIR` | Input directory for LLM-judged MDPs |
| `--templates-dir DIR` | Template directory used by both extraction branches |
| `--out-dir DIR` | Report directory, reused on subsequent runs |
| `--threshold T` | Existing possibilistic applicability threshold, default `0.7` |
| `--ignore-features FEATURE [FEATURE ...]` | Existing world-model feature filter, empty by default, applied equally to both branches |
| `--allow-partial` | Allow paired rule extraction on the same matched subset |

To run the optional evaluation after the normal programmatic pipeline, use
the following command. `--skip-generate` reuses judged transitions and runs
the normal extraction steps before evaluation. The normal pipeline writes its
usual LLM results. The paired evaluation writes to `ground_truth_evaluation/`
beneath `--out-dir`. Reruns replace the previous evaluation reports at the same path.
`--gt-allow-partial` enables the same subset behavior as the standalone option.
Both evaluation branches use the pipeline's `--threshold`.

Without `--skip-generate`, the programmatic pipeline generates candidates and
requests fresh LLM judgments before evaluation. The evaluator uses those saved
judgments and checks them against the manual annotations. Strict matching
blocks paired rule extraction for any dataset whose transitions differ.

```bash
python run_pipeline.py --generation-mode programmatic --skip-generate --templates-dir output33_programmatic --out-dir output33_programmatic/results --evaluate-ground-truth --gt-dir ground_truths
```

### Reports and metrics

- `summary.html` links to per-MDP judgment and rule reports. `summary.json`
  records inputs, coverage, metrics, errors, and aggregate rule counts.
  `evaluation_config.json` records the threshold, feature filter, source
  hashes, template hashes, and repository revision when available.
- Each subject directory contains the paired judged MDPs, world models, and
  preconditions. `judgment_comparison.json` includes matched and unmatched
  rows, duplicate diagnostics, and confusion counts grouped by action and
  GT error type. `<stem>_judgment_diff.html` offers disagreement, false
  positive, false negative, action, error type, and text filters.
- `preconditions_comparison.json` and `causal_rules_comparison.json` retain
  paired rule records and evidence fields emitted by the extractors. The
  corresponding HTML shows common, one-sided, and changed rules.
  Preconditions are keyed by action, variable, and value. Causal records
  are keyed by directed producer and consumer plus the supporting
  precondition. The causal comparison JSON also groups the supporting
  records for each producer and consumer pair. A missing precondition
  means no rule was emitted. The
  current extractor suppresses neutral rules and omits per-rule support
  counts and contrast types.
- `gt_rules/` and `llm_rules/` contain separate collections in the existing
  causal output format, with their original file naming convention.

Judgment scores cover all matched rows, including no-ops that the rule
extractors handle as auxiliary evidence. The positive class is a valid
transition. TP and TN are matching valid and invalid labels respectively.
FP counts an LLM valid label on a GT-invalid transition, and FN counts an LLM
invalid label on a GT-valid transition. Accuracy is
`(TP + TN) / matched`, precision is `TP / (TP + FP)`, recall is
`TP / (TP + FN)`, and F1 is `2 TP / (2 TP + FP + FN)`. Undefined ratios
are JSON `null` and display as **Undefined** in HTML. Overall metrics sum
counts before calculating rates. Coverage divides the matched count by the
number of labeled transitions on each side.

### Interpreting the results

1. **Judgment-level evaluation** compares individual LLM labels with manual
   transition judgments.
2. **Oracle rule extraction** shows what the existing method infers
   from those manual judgments and how those outputs differ from the
   equivalent LLM-judged experiment. Candidate coverage, structural
   dependencies, and extraction assumptions can still limit rule quality
   even when all labels are correct.
3. **Independent rule-level evaluation** scores extracted precedence
   against separately established precedence definitions. Interpret scores
   in light of which MDPs and transition subsets the experiment covers.

```bash
python evaluate_precedence.py --results-dir output_gt_evaluation/llm_rules --ground-truth ground_truths/ground_truth_virtual_lab.json
python evaluate_precedence.py --results-dir output_gt_evaluation/gt_rules --ground-truth ground_truths/ground_truth_virtual_lab.json
```
