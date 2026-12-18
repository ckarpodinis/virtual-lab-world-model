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

The possibilistic world model takes the maximum reward across all supplied
successors for each state-action pair, including unchanged successors. The
pair is applicable when this maximum meets the threshold. Preconditions use
the aggregated applicability of each pair for direct and coupled contrasts.
The world model retains `is_noop` and `reason_code` as transition diagnostics.
Use `--skip-generate` to rebuild world models and rules from saved judgments
offline. Rebuild any world models produced with the earlier no-op handling
from their original `*_mdps.jsonl` files.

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
| `--exclude-noops` | Exclude unchanged successors during programmatic candidate generation |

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
extractor, and causal extractor for both sources. The paired MDP files follow
LLM input order. The evaluator builds the GT branch from the matched manual
annotation, including its reward, available criterion scores, reason, and error type.

### Reproduce and validate the decomposed benchmark

The approved [oracle specification](ground_truths/oracle_specification.md) defines
the six MDPs and five independent predicates.

| Score | Predicate |
|---|---|
| `initial_state_consistency` | I(s), the state-local invariants of the initial state |
| `action_applicability` | P_a(s), the action's explicit preconditions in the initial state |
| `required_effects` | E_a(s,s'), satisfaction of required successor assignments |
| `frame_conditions` | F_a(s,s'), preservation of variables outside the specified effect scope |
| `successor_state_consistency` | I(s'), the same invariants applied to the successor |

Each predicate produces integer 0 or 1. The minimum of the five scores is
the derived reward. The oracle evaluates all five predicates for every
well-formed supported transition, including no-ops. It operates offline.

```bash
python annotate_ground_truth.py --gt-dir ground_truths --out-dir ground_truths/decomposed
```

The repository includes the enriched benchmark in `ground_truths/decomposed/`.
The utility can reproduce those files while preserving the original fields and
filenames. It checks all 834 binary labels, the per-MDP benchmark counts,
repeat-state and repeat-state-action scores, and the no-op properties.
The benchmark contains 480 no-ops, including four valid direct water pours
and two valid scale tares. The utility writes `annotation_validation.json`
with agreement and positive and negative score counts overall and per MDP.
A regression failure returns a nonzero exit code and records mismatches
with their scores and applicable rules. A failed validation does not publish
new enriched datasets. Run `python -m pytest -q` for component fixtures
and benchmark regression tests.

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
reports their multiplicities. Conflicting GT reward labels or conflicting
values of any supplied GT criterion exclude the identity from scoring and
block extraction for the dataset. Binary-only and partially scored records
can still contribute their available judgments.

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
python evaluate_ground_truth.py --gt-dir ground_truths/decomposed --llm-dir output34_programmatic/results --templates-dir output34_programmatic --out-dir output34_programmatic/results/ground_truth_evaluation_decomposed
python evaluate_ground_truth.py --gt-dir ground_truths/decomposed --llm-dir output34_programmatic_verbalized/results --templates-dir output34_programmatic_verbalized --out-dir output34_programmatic_verbalized/results/ground_truth_evaluation_decomposed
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

With `--evaluate-ground-truth`, the programmatic pipeline reads the fixed
benchmark from `ground_truths/decomposed/`. Use `--gt-dir` to select another
annotation directory, including `ground_truths/` for the original binary labels.
Both fresh-judgment and `--skip-generate` runs use the same GT files.

`--skip-generate` reuses saved judgments. The paired evaluation runs after
the normal extraction steps and writes to `ground_truth_evaluation/` under
`--out-dir`. Reruns replace the previous evaluation reports at the same path.
`--gt-allow-partial` enables the same subset behavior as the standalone option.
Both evaluation branches use the pipeline's `--threshold`.

Without `--skip-generate`, the programmatic pipeline generates candidates and
requests fresh LLM judgments before evaluation. The evaluator uses those saved
judgments and checks them against the manual annotations. Strict matching
blocks paired rule extraction for any dataset whose transitions differ.

```bash
python run_pipeline.py --generation-mode programmatic --skip-generate --templates-dir output34_programmatic --out-dir output34_programmatic/results --evaluate-ground-truth
```

### Reports and metrics

- `summary.html` links to per-MDP judgment and rule reports. `summary.json`
  records inputs, coverage, metrics, errors, and aggregate rule counts.
  `evaluation_config.json` records the threshold, feature filter, source
  hashes, template hashes, oracle specification fingerprint, and repository
  revision when available.
- Each subject directory contains the paired judged MDPs, world models, and
  preconditions. `judgment_comparison.json` includes matched and unmatched
  rows, duplicate diagnostics, and confusion counts grouped by action and
  GT error type. `<stem>_judgment_diff.html` includes the five scores on
  both sides and highlights criterion disagreements even when reward agrees.
  Filter by action, no-op status, overall outcome, criterion, component
  agreement, original GT error type, or text.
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

Judgment scores cover all matched rows, including no-ops. The positive class
is a valid transition. TP and TN are matching valid and invalid labels respectively.
FP counts an LLM valid label on a GT-invalid transition, and FN counts an LLM
invalid label on a GT-valid transition. Accuracy is
`(TP + TN) / matched`, precision is `TP / (TP + FP)`, recall is
`TP / (TP + FN)`, and F1 is `2 TP / (2 TP + FP + FN)`. Undefined ratios
are JSON `null` and display as **Undefined** in HTML. Overall metrics sum
counts before calculating rates. Coverage divides the matched count by the
number of labeled transitions on each side.

Criterion metrics pool confusion counts across MDPs and also break them
down by MDP, exact action, no-op status, and original GT error category.
A criterion contributes to its confusion matrix only where both matched
scores are available. GT support counts the evaluated positives and negatives.
JSON also includes all supplied positive and negative GT scores. Evaluation
coverage divides the number of comparable pairs by the number of aligned
report rows, including unmatched occurrences. A historical binary-only
experiment still provides reward metrics. Its missing component metrics
show as unavailable.

For overall reward false positives, **share of all FP** divides a category's
FP count by all false positives in the selected scope. **FP rate within
category** divides it by the category's matched GT negatives. Both are
reported for all transitions, no-ops, and state-changing transitions.
The original GT categories record one prioritized diagnosis per row.
The independent failure counts include every criterion scored zero, so a
transition can contribute to multiple categories of failure and the shares
can exceed 100% in total.

### Epistemic Uncertainty and Information Sufficiency

Add `--epistemic-diagnostics` to a programmatic run to request an optional
information-adequacy audit alongside the output37 five-criterion judge.
Structured and verbalized judgments use the same schema. The binary scores
still determine the reward, and audit metadata is ignored by extraction.

```powershell
python run_pipeline.py --generation-mode programmatic --provider openai --model gpt-5.6-terra --judge-batch-size 50 --judge-representation structured --epistemic-diagnostics --templates-dir output37_programmatic_gtp5 --out-dir output38_epistemic_structured/results --evaluate-ground-truth
python run_pipeline.py --generation-mode programmatic --provider openai --model gpt-5.6-terra --judge-batch-size 50 --judge-representation verbalized --epistemic-diagnostics --templates-dir output37_programmatic_gtp5_verbalized --out-dir output38_epistemic_verbalized/results --evaluate-ground-truth
```

These commands request fresh judgments. Use `--skip-generate` with an
existing results directory to regenerate the evaluation offline. Historical
judgments without audit metadata show diagnostic coverage as unavailable.

Each judged JSONL record retains its five binary scores. With the audit
enabled, its `epistemic_diagnostics` object has one entry for each existing
criterion. A single entry has this shape.

```json
{
  "basis": "The supplied values support the required effect.",
  "assumptions": [],
  "missing_information": [],
  "sufficiency": 2
}
```

The basis is a short statement of the decisive evidence. Lists capture material
unstated assumptions and missing information in the model's original wording.
Sufficiency 2 means the judgment is adequately supported, 1 means it depends on an
unstated assumption, and 0 means missing information or ambiguity could change
the verdict. Treat these values as self-reported information adequacy. Error
rates by level use criterion judgments paired with GT. Statement counts preserve
exact wording and may include multiple statements from the same judgment.

The report breaks down coverage and sufficiency by criterion, MDP, action, and
overall transition outcome. It shows criterion TP/TN/FP/FN by level, highlights
errors with sufficiency 2 and correct judgments with sufficiency 0, and links
reported assumptions and missing information to their transition and rule
witnesses. The statements table supports filters for MDP, action, criterion,
sufficiency, and outcome. Compensation analyses show the sufficiency of missed
criteria by rejection category. These diagnostics describe associations within
the judged sample.

Audit-enabled judging writes a `*_mdps.judgment_config.json` sidecar with the
model, reasoning configuration, prompt SHA-256 fingerprints, batch size,
validation failures, and provider token usage and timing when available.
The evaluator verifies the sidecar against the judged JSONL and includes its
metadata in `evaluation_config.json`. Audit requests use a larger output budget
with provider limits for the default models and GPT-5.6. If responses hit their
output limit, reduce `--judge-batch-size`. The usual judge budget applies when
the flag is omitted.

### Criterion Error Propagation and Compensation

The standalone evaluator and `run_pipeline.py --evaluate-ground-truth` include
this section in the summary, judgment comparison, precondition comparison,
and causal-rule comparison reports. They use saved judgments and the artifacts
from the paired extraction. Historical binary-only files still support the
reward, applicability, and rule diagnostics.

- **Criterion versus transition.** A criterion FP is a missed GT violation.
  A criterion FN is a rejection of a criterion that GT accepts. The overall
  FP and FN labels compare the stored transition rewards. The disagreement
  distribution and four judgment categories use matched occurrences with all
  five scores on both sides. A separate integrity check flags a stored reward
  that differs from its own criterion minimum. The stored reward drives every
  reward comparison.
- **Rejection sets and compensation.** For overall TNs with complete,
  reward-consistent scores, compare the LLM rejection set with the GT
  rejection set. Identical sets, proper subsets, proper supersets, partial
  overlaps, and disjoint sets are exclusive. When a criterion violation is
  missed, another reported zero can mask the error through a genuine GT
  violation, an incorrectly introduced violation, or both. These categories
  describe reported scores. Compensation matrix counts overlap across missed
  and compensating criteria, so add them only to count criterion pairs.
  The state-consistency tables include genuine and incorrect applicability
  rejections and indicate whether applicability was the sole reported zero.
- **State-action applicability.** Each exact action with its parameters is
  grouped by MDP and initial state after applying `--ignore-features`.
  Each side takes its maximum stored reward and applies the same threshold
  as the world-model builder. This differs from the individual
  `action_applicability` criterion. Applicability FP and FN groups link to
  the accepted or rejected successor witnesses with their original states,
  scores, and source lines. Separate counts describe transitions whose
  errors coexist with a shared accepted successor or universal rejection.
  The inconsistent-initial-state analysis counts original, unfiltered pairs
  and their transition occurrences separately. Contradictory repeated
  observations retain all their observed scores.
- **Rules.** Open a precondition discrepancy to see the LLM-applicable
  states that contradict a GT-derived necessary or forbidden condition,
  or the GT-applicable counterexamples lost on the LLM side. Follow the
  successor links to inspect criterion disagreements. A discrepancy with
  no direct applicability witness is marked explicitly. Coverage and direct
  or coupled contrast requirements can affect the extracted rules. Causal
  supporting records link to precondition discrepancies for their canonical
  consumer. A directed edge can persist after losing an individual supporting
  record. These comparisons use GT-derived rules from paired transition
  annotations. The independent precedence benchmark lives in
  `ground_truths/ground_truth_virtual_lab.json`.
- **Coverage.** A missing score is distinct from zero. The reports show
  observed criterion disagreements and coverage, and reserve full-vector
  and rejection-set statistics for eligible rows. With incomplete scores,
  compensation categories can be indeterminate even when a compensating
  zero is observed. Each matched occurrence contributes separately.
  Unmatched and conflicting identities are excluded. Partial-mode
  applicability and rule witnesses describe the matched successor subset.
  The reported links trace observable associations between judgments,
  applicability, and extracted rules.

### Repeated judgments

Repeated-judgment diagnostics group exact states within an MDP across both
transition positions, and group exact initial-state/action pairs within an
MDP across successors. The group-size histogram counts scored LLM
appearances per group, including each scored position of a no-op in the
state analysis. The contradiction rate is the fraction of groups with
multiple scores that contain both 0 and 1. Unique-group accuracy compares
groups with one distinct LLM score and one distinct GT score. Conflicting
groups appear in the diagnostics and are excluded from that accuracy.
The evaluator does not vote across conflicting scores.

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
