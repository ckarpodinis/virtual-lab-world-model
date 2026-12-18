"""Standalone HTML reports for ground-truth judgment and rule comparisons."""

import json
from epistemic_diagnostics import AUDIT_FIELD, STATEMENT_FIELDS, available_audit
from html import escape
from urllib.parse import quote


STYLE = """
body{font:15px system-ui;color:#17283b;margin:30px auto;max-width:1450px;padding:0 16px}
table{border-collapse:collapse;width:100%;font-size:14px}
td,th{padding:9px 10px;border-bottom:1px solid #dce3e9;text-align:left;vertical-align:top}
th{background:#18354c;color:white;position:sticky;top:0}
tr:nth-child(even){background:#f5f8fa}
tr[data-k="agreement"] td:first-child{border-left:4px solid #17643d}
tr[data-k="FP"] td:first-child{border-left:4px solid #a52a35}
tr[data-k="FN"] td:first-child{border-left:4px solid #946000}
.changed{font-weight:bold;text-decoration:underline}
.component-disagreement{background:#fff3e7;color:#823854;font-weight:bold}
.component{display:block;white-space:nowrap}
.rule-status{font-weight:bold}
tr[data-k="llm_only"] .rule-status{color:#754600}
tr[data-k="gt_only"] .rule-status{color:#175a84}
tr[data-k="changed"] .rule-status{color:#823854}
.matrix-agreement,.matrix-disagreement{padding:7px 10px;border-left:4px solid}
.matrix-agreement{background:#edf7f0;border-color:#17643d}
.matrix-disagreement{background:#fff3e7;border-color:#946000}
small,dt{color:#536578}select,input{font:inherit;padding:5px;margin:6px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:0}td{overflow-wrap:anywhere}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px}
dd{margin:0;font-weight:bold} [hidden]{display:none}
@media print{th{position:static}.controls{display:none}tr{break-inside:avoid}}
"""

FILTER = """
const form = document.querySelector('.controls');
const rows = [...document.querySelectorAll('tr[data-k]')];
const count = document.getElementById('count');
function filter() {
  const values = new FormData(form);
  const kind = values.get('kind');
  const search = (values.get('search') || '').toLowerCase();
  const criterion = values.get('criterion');
  const component = values.get('component');
  let visible = 0;
  for (const row of rows) {
    const matchesKind = !kind || row.dataset.k === kind ||
      (kind === 'disagreement' && ['FP', 'FN'].includes(row.dataset.k));
    const scores = row.dataset.components ? JSON.parse(row.dataset.components) : {};
    const outcomes = criterion ? [scores[criterion]] : Object.values(scores);
    const matchesComponent = outcomes.some(outcome => outcome && (!component ||
      (component === 'agreement' ? ['TP', 'TN'].includes(outcome) : ['FP', 'FN'].includes(outcome))));
    row.hidden = !matchesKind || ((criterion || component) && !matchesComponent) ||
      ['action', 'error', 'transition', 'outcome', 'compensation'].some(
      key => values.get(key) && values.get(key) !== row.dataset[key]
    ) || !row.textContent.toLowerCase().includes(search);
    if (!row.hidden) visible++;
  }
  count.textContent = visible + ' / ' + rows.length + ' shown';
}
function openLinkedDetails() {
  const target = document.getElementById(location.hash.slice(1));
  if (!target) return;
  for (let node = target; node; node = node.parentElement) {
    if (node.tagName === 'DETAILS') node.open = true;
  }
  if (target.hidden) {
    form.reset();
    filter();
  }
  target.scrollIntoView();
}
window.addEventListener('hashchange', openLinkedDetails);
form.addEventListener('input', filter);
form.addEventListener('submit', event => event.preventDefault());
filter();
openLinkedDetails();
"""

STATE_LABELS = {
    "cap": "Cap",
    "tool:spoon.material": "Spoon",
    "tool:aluminum_foil.material": "Foil",
}
STATE_VALUES = {
    "material:none": "empty",
    "material:copper_sulfate_pentahydrate_(cuso4)": "CuSO₄",
    "material:sodium_bicarbonate_(nahco3)": "NaHCO₃",
}


def html(value):
    return escape(str(value), quote=True)


def pretty(value):
    return html(json.dumps(value, ensure_ascii=False, indent=2))


def page(title, body):
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{html(title)}</title><style>{STYLE}</style></head>'
            f'<body><h1>{html(title)}</h1>{body}</body></html>')


def table(headers, rows):
    head = "".join(f"<th scope='col'>{html(label)}</th>" for label in headers)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def cells(values):
    return "".join(f"<td>{value}</td>" for value in values)


def format_metric(key, value):
    if value is None:
        return "Undefined"
    if (key in {"accuracy", "precision", "recall", "f1", "llm_coverage", "gt_coverage",
                "evaluation_coverage"} or key.endswith("_rate") or key.startswith("fraction_")):
        return f"{value:.2%}"
    return str(value)


def metric_cards(metrics):
    labels = {
        "llm_count": "LLM transitions", "gt_count": "GT transitions", "matched": "Matched",
        "unmatched_llm": "Unmatched LLM", "unmatched_gt": "Unmatched GT",
        "agreements": "Agreements", "disagreements": "Disagreements", "llm_coverage": "LLM coverage",
        "gt_coverage": "GT coverage",
    }
    cards = "".join(f"<div><dt>{label}</dt><dd>{format_metric(key, metrics[key])}</dd></div>"
                    for key, label in labels.items())
    def outcome(key, label, explanation, style):
        return (f'<div class="matrix-{style}"><strong>{metrics[key]:,}</strong> '
                f'{label} ({key})<br><small>{explanation}</small></div>')

    matrix = table(["LLM judgment", "Ground truth: valid", "Ground truth: invalid"], [
        '<tr><th scope="row">Valid</th>' + cells([
            outcome("TP", "True positives", "Correctly accepted", "agreement"),
            outcome("FP", "False positives", "Incorrectly accepted", "disagreement"),
        ]) + "</tr>",
        '<tr><th scope="row">Invalid</th>' + cells([
            outcome("FN", "False negatives", "Incorrectly rejected", "disagreement"),
            outcome("TN", "True negatives", "Correctly rejected", "agreement"),
        ]) + "</tr>",
    ])
    return (f"<dl>{cards}</dl><h2>Confusion matrix</h2>"
            "<p>Each matched transition appears once. Rows show the LLM judgment "
            "and columns show the manual ground-truth label.</p>"
            f"{matrix}")


def select(name, label, options):
    values = "".join(f'<option value="{html(key)}">{html(text)}</option>' for key, text in options)
    return f'<label>{label} <select name="{name}"><option value="">All</option>{values}</select></label>'


def controls(options):
    return (f'<form class="controls">{"".join(options)}'
            '<label>Search <input name="search" type="search"></label>'
            '<span id="count" aria-live="polite"></span></form>')


def state_html(state, before=None):
    rows = []
    for key, value in state.items():
        name = STATE_LABELS.get(key, key.replace("_", " "))
        display = STATE_VALUES.get(value, value) if isinstance(value, str) else value
        changed = before is not None and (key not in before or before[key] != value)
        css = ' class="changed"' if changed else ""
        rows.append(f'{html(name)}: <span{css} title="{html(key)} = {html(value)}">{html(display)}</span>')
    if before is not None:
        rows.extend(f'{html(STATE_LABELS.get(key, key))}: <span class="changed">Absent</span>'
                    for key in sorted(before.keys() - state.keys()))
    return "<br>".join(rows)


CRITERION_LABELS = {
    "initial_state_consistency": "Initial state consistency",
    "action_applicability": "Action applicability",
    "required_effects": "Required effects",
    "frame_conditions": "Frame conditions",
    "successor_state_consistency": "Successor state consistency",
}

COMPONENT_COLUMNS = {
    "TP": "TP", "TN": "TN", "FP": "FP", "FN": "FN", "accuracy": "Accuracy",
    "precision": "Precision", "recall": "Recall", "f1": "F1",
    "false_positive_rate": "FP rate", "false_negative_rate": "FN rate",
    "gt_positive_support": "GT positive support", "gt_negative_support": "GT negative support",
    "evaluation_coverage": "Coverage", "status": "Status",
}


def criterion_table(entries):
    rows = []
    for group, scores in entries:
        for field, score in scores.items():
            values = [html(group), html(CRITERION_LABELS[field])]
            values.extend(format_metric(key, score[key]) for key in COMPONENT_COLUMNS)
            rows.append("<tr>" + cells(values) + "</tr>")
    return table(["Scope", "Criterion", *COMPONENT_COLUMNS.values()], rows)


def false_positive_table(analysis):
    entries = []
    for name, result in analysis["original_error_categories"].items():
        entries.append("<tr>" + cells([
            html(name), str(result["fp"]), str(result["matched_gt_negative"]),
            format_metric("fraction_of_all_fp", result["fraction_of_all_fp"]),
            format_metric("within_category_fp_rate", result["within_category_fp_rate"]),
        ]) + "</tr>")
    original = table(["Original GT error category", "FP count", "Matched GT negatives",
                      "Share of all FP", "FP rate within category"], entries)
    entries = []
    for field, result in analysis["overlapping_violations"].items():
        entries.append("<tr>" + cells([
            html(CRITERION_LABELS[field]), str(result["gt_failures"]), str(result["gt_labeled"]),
            format_metric("fraction_of_labeled_gt", result["fraction_of_labeled_gt"]),
            str(result["fp_with_failure"]), str(result["fp_with_gt_score"]),
            format_metric("fraction_of_all_fp", result["fraction_of_all_fp"]),
        ]) + "</tr>")
    return (f"<p>Overall reward false positives: {analysis['total_fp']}</p>" + original
            + "<p>Independent violations can overlap. Their shares can sum to more than 100%.</p>"
            + table(["Criterion", "GT failures", "GT scores available", "GT failure share",
                     "FP with GT failure", "FP with GT score", "Share of all FP"], entries))


def repeated_table(results):
    entries = []
    for name, result in results.items():
        scores = result["unique_group_metrics"]
        group_sizes = ", ".join(f"{size}: {count}" for size, count in result["group_sizes"].items())
        entries.append("<tr>" + cells([
            html(name.replace("_", " ")), str(result["unique_groups"]), str(result["scored_groups"]),
            str(result["repeated_groups"]), str(result["contradictory_groups"]),
            format_metric("contradiction_rate", result["contradiction_rate"]),
            html(group_sizes), str(scores["matched"]), format_metric("accuracy", scores["accuracy"]),
            f"<details><summary>Conflicting groups</summary><pre>{pretty(result['conflicts'])}</pre></details>"
            f"<details><summary>GT conflicts</summary><pre>{pretty(result['gt_conflicts'])}</pre></details>",
        ]) + "</tr>")
    return table(["Grouping", "Unique groups", "Scored groups", "Repeated groups",
                  "Contradictory groups", "Contradiction rate", "Group sizes (size: count)",
                  "Groups compared with GT", "Unique-group accuracy", "Conflict details"], entries)


def diagnostics_html(diagnostics, dataset_entries=()):
    if not diagnostics:
        return ""
    content = "<h2>Independent criterion metrics</h2>"
    content += ("<p>Support counts evaluated pairs. Coverage is the share of aligned report rows "
                "with both scores available. Score 1 is the positive class.</p>")
    content += criterion_table([("Overall", diagnostics["criteria"]), *dataset_entries])
    for key, title in (("by_action", "By action"), ("by_transition_type", "By transition type"),
                       ("by_error_type", "By original GT category")):
        content += (f"<details><summary>{title}</summary>"
                    + criterion_table(diagnostics[key].items()) + "</details>")
    content += "<h2>False-positive distributions and rates</h2>"
    content += false_positive_table(diagnostics["reward_error_analysis"])
    for kind, analysis in diagnostics["reward_by_transition_type"].items():
        content += f"<details><summary>{html(kind.replace('_', ' '))}</summary>"
        content += false_positive_table(analysis) + "</details>"
    content += "<h2>Repeated LLM judgments</h2>"
    content += ("<p>Group sizes count scored appearances. The contradiction rate uses groups "
                "with multiple LLM scores. Unique-group accuracy uses groups with a single "
                "distinct score on each side.</p>")
    return content + repeated_table(diagnostics["repeated_judgments"])


PROPAGATION_TITLE = "Criterion Error Propagation and Compensation"


def diagnostic_label(value):
    return value.replace("_", " ")


def diagnostic_table(headers, rows):
    return table(headers, ["<tr>" + cells([html(value) for value in row]) + "</tr>" for row in rows])


def distribution_table(label, data):
    return diagnostic_table([label, "Count", f"Share of {data['denominator']}"], [
        (diagnostic_label(str(key)), entry["count"], format_metric("accuracy", entry["fraction"]))
        for key, entry in data["categories"].items()
    ])


def detail_block(label, content, anchor=None):
    target = f' id="{html(anchor)}"' if anchor else ""
    return f"<details{target}><summary>{html(label)}</summary>{content}</details>"


def transition_links(rows, page_path=""):
    return " ".join(f'<a href="{quote(page_path)}#transition-{row["llm_line"]}">'
                    f'LLM {row["llm_line"]} / GT {row["gt_line"]}</a>' for row in rows)


def applicability_table(entries):
    fields = ("TP", "TN", "FP", "FN", "accuracy", "precision", "recall", "f1",
              "false_positive_rate", "false_negative_rate")
    return diagnostic_table(["State-action scope", *[diagnostic_label(field) for field in fields]], [
        [label, *[format_metric(field, scores[field]) for field in fields]] for label, scores in entries
    ])


EPISTEMIC_TITLE = "Epistemic Uncertainty and Information Sufficiency"


def audit_entries(audit):
    items = []
    for field, entry in audit.items():
        name = CRITERION_LABELS[field]
        if entry is None:
            items.append(f"<li>{html(name)}: unavailable</li>")
            continue
        assumptions = "".join(f"<li>{html(value)}</li>" for value in entry["assumptions"])
        missing = "".join(f"<li>{html(value)}</li>" for value in entry["missing_information"])
        items.append(f"<li><strong>{html(name)}</strong> (sufficiency {entry['sufficiency']}) "
                     f"{html(entry['basis'])}"
                     + (f"<div>Assumptions<ul>{assumptions}</ul></div>" if assumptions else "")
                     + (f"<div>Missing information<ul>{missing}</ul></div>" if missing else "") + "</li>")
    return "<ul>" + "".join(items) + "</ul>" if items else ""


def audit_witnesses(rows, witness_page=""):
    return "".join(detail_block(f"LLM line {row['llm_line']} criterion audit",
                                transition_links([row], witness_page) + audit_entries(row[AUDIT_FIELD]))
                   for row in rows if row.get(AUDIT_FIELD))


def epistemic_distribution(statistics):
    return diagnostic_table(
        ["Criterion", "Audit coverage", "Sufficiency 0", "Sufficiency 1", "Sufficiency 2",
         "With assumptions", "With missing information"],
        [[CRITERION_LABELS[field], f"{stats['coverage']['available']} / {stats['coverage']['total']}",
          *[f"{level['count']} ({format_metric('accuracy', level['fraction'])})"
            for level in stats["sufficiency"]["categories"].values()],
          stats["with_assumptions"], stats["with_missing_information"]]
         for field, stats in statistics.items()],
    )


EPISTEMIC_FILTER = """
(() => {
  const panel = document.getElementById('epistemic-statements');
  if (!panel) return;
  const form = panel.querySelector('form');
  const rows = [...panel.querySelectorAll('tr[data-criterion]')];
  const count = panel.querySelector('output');
  function filter() {
    const values = [...new FormData(form)];
    let visible = 0;
    for (const row of rows) {
      row.hidden = values.some(([key, value]) => value && row.dataset[key] !== value);
      if (!row.hidden) visible++;
    }
    count.textContent = visible + ' / ' + rows.length + ' shown';
  }
  form.addEventListener('change', filter);
  form.addEventListener('submit', event => event.preventDefault());
  filter();
})();
"""


def epistemic_statement_table(records):
    if not records:
        return ""
    actions = sorted({row["action"] for row in records})
    mdps = sorted({row["mdp"] for row in records})
    filters = "".join([
        select("mdp", "MDP", [(key, key) for key in mdps]),
        select("action", "Action", [(key, key) for key in actions]),
        select("criterion", "Criterion", CRITERION_LABELS.items()),
        select("level", "Sufficiency", [(level, level) for level in range(3)]),
        select("outcome", "Criterion outcome", [(key, key) for key in ("TP", "TN", "FP", "FN", "unpaired")]),
        select("transition", "Overall outcome", [(key, key) for key in ("TP", "TN", "FP", "FN", "unpaired")]),
    ])
    rendered = []
    for row in records:
        attributes = {"mdp": row["mdp"], "action": row["action"], "criterion": row["criterion"],
                      "level": row["sufficiency"], "outcome": row["criterion_outcome"] or "unpaired",
                      "transition": row["transition_outcome"] or "unpaired"}
        attrs = "".join(f' data-{key}="{html(value)}"' for key, value in attributes.items())
        for field in STATEMENT_FIELDS:
            for statement in row[field]:
                values = [diagnostic_label(field), statement, row["mdp"], row["action"],
                          CRITERION_LABELS[row["criterion"]], row["llm_line"]]
                rendered.append(f"<tr{attrs}>" + cells([
                    *map(html, values), f"<pre>{pretty(row['state'])}</pre>", f"<pre>{pretty(row['next_state'])}</pre>",
                    html(row["gt_score"] if row["gt_score"] is not None else "Unavailable"),
                    html(row["llm_score"] if row["llm_score"] is not None else "Unavailable"),
                    html(row["sufficiency"]), html(attributes["outcome"]), html(attributes["transition"]),
                ]) + "</tr>")
    return ('<details id="epistemic-statements"><summary>Filter reported assumptions and missing information</summary>'
            f'<form>{filters}<output aria-live="polite"></output></form>'
            + table(["Statement type", "Statement", "MDP", "Action", "Criterion", "LLM line", "Initial state",
                     "Successor", "GT score", "LLM score", "Sufficiency", "Criterion outcome", "Overall outcome"],
                    rendered)
            + f"</details><script>{EPISTEMIC_FILTER}</script>")


def epistemic_html(report, *, aggregate=False):
    if report is None:
        return ""
    available = report["coverage"]
    body = (f"<h2>{EPISTEMIC_TITLE}</h2><p>{available['available']} of {available['total']} "
            "LLM criterion occurrences have a valid diagnostic. Sufficiency measures reported information "
            "adequacy. Missing audits are unavailable. Accuracy and error rates use paired criterion scores.</p>")
    if not available["available"]:
        return body
    body += epistemic_distribution(report["overall"])
    classifications = ("TP", "TN", "FP", "FN")
    body += diagnostic_table(
        ["Criterion", "Sufficiency", *classifications, "Compared", "Accuracy", "Error rate"],
        [[CRITERION_LABELS[field], level, *[entry[k] for k in classifications], entry["compared"],
          format_metric("accuracy", entry["accuracy"]), format_metric("accuracy", entry["error_rate"])]
         for field, stats in report["overall"].items()
         for level, entry in stats["criterion_outcomes_by_sufficiency"].items()],
    )
    for key in ("by_mdp", "by_action", "by_transition_outcome"):
        body += detail_block(diagnostic_label(key), "".join(
            detail_block(group, epistemic_distribution(stats)) for group, stats in report[key].items()
        ))
    body += detail_block("Sufficiency of missed criteria by compensation category", diagnostic_table(
        ["Missed criterion", "Compensation", "Sufficiency 0", "Sufficiency 1", "Sufficiency 2"],
        [[CRITERION_LABELS[field], diagnostic_label(category),
          *[part["count"] for part in levels["categories"].values()]]
         for field, categories in report["compensation_sufficiency"].items()
         for category, levels in categories.items()],
    ))

    def witness_page(row):
        if aggregate:
            stem = row["mdp"]
            return f"{stem}/{stem}_judgment_diff.html"
        return ""

    body += diagnostic_table(["Diagnostic cases", "Criterion occurrences"], [
        (diagnostic_label(key), count) for key, count in report["case_counts"].items()
    ])
    for key, examples in report.get("cases", {}).items():
        if examples:
            body += detail_block(diagnostic_label(key), "".join(
                f"<p>{html(row['mdp'])} / {html(CRITERION_LABELS[row['criterion']])} / "
                + transition_links([row], witness_page(row)) + "</p>" for row in examples
            ))
    body += detail_block("Missed criteria for overall false positives", "".join(
        detail_block(f"{row['mdp']} / {row['action']} / LLM line {row['llm_line']}",
                     transition_links([row], witness_page(row)) + (
                         audit_entries(row["missed_violations"]) or
                         f"<p>No observed missed violation among {row['comparable_criteria']} paired criteria.</p>"))
        for row in report.get("overall_false_positives", [])
    ))
    body += detail_block("Frequent exact statements", diagnostic_table(
        ["Type", "Statement", "Count"],
        [[diagnostic_label(field), entry["statement"], entry["count"]]
         for field, entries in report["frequent_exact_statements"].items() for entry in entries],
    ))
    return body + epistemic_statement_table(report.get("statements", []))


def propagation_html(report):
    if not report:
        return ""
    vectors = report["full_vector_coverage"]
    integrity = report["reward_integrity"]
    body = (f"<h2>{PROPAGATION_TITLE}</h2><p>Complete criterion vectors: "
            f"{vectors['available']} of {vectors['total']} matched occurrences. "
            f"Stored reward differs from the criterion minimum on {integrity['affected_transitions']} "
            "matched occurrences. Stored rewards define overall outcomes.</p>")
    integrity_rows = [row for row in report.get("transitions", []) if row["reward_integrity_issues"]]
    if integrity_rows:
        body += detail_block("Reward integrity issues", transition_links(integrity_rows))
    body += distribution_table("Overall and criterion agreement", report["judgment_agreement"])
    body += diagnostic_table(["Reward agreement with criterion errors", "Count"],
                             report["overall_agreement_with_errors_outcomes"].items())
    body += distribution_table("Criterion disagreements per transition", report["disagreement_distribution"])
    rejections = report["rejection_sets"]
    body += (f"<h3>Rejection sets among overall true negatives</h3>"
             f"<p>{rejections['coverage']['available']} of {rejections['coverage']['total']} true negatives "
             "have complete, reward-consistent vectors. These sets describe reported judgments.</p>")
    body += distribution_table("LLM rejection set relative to GT", rejections)
    compensation = report["criterion_compensation"]
    body += ("<h3>Missed violations and criterion compensation</h3>"
             "<p>FP and TN refer to the overall reward. Matrix counts overlap across criteria. "
             "An alternative rejection is classified only when both vectors are complete and reward-consistent.</p>")
    body += diagnostic_table(["Missed GT criterion", "Compared / matched", "Missed", "Overall FP",
                              "Overall TN", "Correct only", "Incorrect only", "Both", "Indeterminate"], [
        (CRITERION_LABELS[field], f"{section['coverage']['available']} / {section['coverage']['total']}",
         section["missed_count"], section["outcomes"]["FP"], section["outcomes"]["TN"],
         *[section["rejection_categories"]["categories"][category]["count"]
           for category in ("correct_only", "incorrect_only", "both", "indeterminate")])
        for field, section in compensation.items()
    ])
    body += diagnostic_table(["Missed GT criterion", "Other LLM criterion scored zero",
                              "Correctly detected", "Incorrectly introduced", "Missing GT score"], [
        (CRITERION_LABELS[missed], CRITERION_LABELS[other], values["correctly_detected"],
         values["incorrectly_introduced"], values["gt_score_missing"])
        for missed, section in compensation.items() for other, values in section["compensating_criteria"].items()
    ])
    body += "<h3>State consistency error propagation</h3>"
    state = report["state_consistency"]
    case_coverage = state["initial_state_applicability_case_coverage"]
    body += diagnostic_table(["Missed state criterion", "Compared / matched", "Affected",
                              "Overall FP", "Overall TN", "Multiple reported alternatives"], [
        (name, f"{entry['coverage']['available']} / {entry['coverage']['total']}", entry["affected"],
         entry["outcomes"]["FP"], entry["outcomes"]["TN"], entry["multiple_alternatives"])
        for name, entry in state["groups"].items()
    ])
    body += detail_block("State consistency rejection alternatives and examples",
        diagnostic_table(["Missed state criterion", "Alternative", "Reported", "Genuine", "Incorrect", "Missing GT"], [
            (name, diagnostic_label(criterion), counts["count"], counts["correctly_detected"],
             counts["incorrectly_introduced"], counts["gt_score_missing"])
            for name, entry in state["groups"].items() for criterion, counts in entry["rejection_alternatives"].items()
        ]) + f"<p>Paired applicability scores for {case_coverage['available']} of "
        f"{case_coverage['total']} true negatives with missed initial inconsistency.</p>"
        + diagnostic_table(["Initial consistency and applicability", "Sole", "Multiple", "Unknown"], [
            (diagnostic_label(name), *[case["counts"][key] for key in ("sole", "multiple", "unknown")])
            for name, case in state["initial_state_applicability_cases"].items()
        ]) + "".join(f"<p>{html(diagnostic_label(name))} · {html(kind)} · {transition_links(rows)}</p>"
                     for name, case in state["initial_state_applicability_cases"].items()
                     for kind, rows in case.get("transitions", {}).items()))
    applicability = report["state_action_applicability"]
    scope = ("Matched candidate subset" if applicability["candidate_scope"] == "matched_subset"
             else "All matched inputs")
    body += (f"<h3>State-action applicability</h3><p>{scope}. "
             "These outcomes use maximum stored reward per pair at the evaluation threshold.</p>")
    body += applicability_table([("Overall", applicability["overall"]), *applicability["by_mdp"].items()])
    body += detail_block("Applicability by action", applicability_table(applicability["by_action"].items()))
    body += diagnostic_table(["Applicability preserved", "Groups with transition or criterion errors"],
                             [(diagnostic_label(key), count) for key, count in applicability["nonpropagating_groups"].items()])
    group_details = []
    for group in applicability.get("groups", []):
        witnesses = group.get("witnesses") or group["nonpropagating_errors"]
        if witnesses:
            label = f"{group['outcome']} · {group['action']} · pair {group['group']}"
            group_details.append(detail_block(label, f"<pre>{pretty(group['state'])}</pre>"
                                             + transition_links(witnesses) + audit_witnesses(witnesses)))
    if group_details:
        body += detail_block("Inspect applicability witnesses", "".join(group_details))

    inconsistent = report["initially_inconsistent_state_actions"]
    pair_coverage = inconsistent["coverage"]
    body += ("<h3>GT-inconsistent initial states by original state-action pair</h3>"
             f"<p>GT initial-state scores available for {pair_coverage['available']} of "
             f"{pair_coverage['total']} original pairs. Transition counts retain repeated judgments.</p>")
    body += diagnostic_table(["Scope", "Inconsistent pairs", "Pairs with LLM initial score",
                              "Pairs with a missed violation", "TN pairs",
                              "FP pairs", "Contradictory pairs", "Affected transitions",
                              "Rejected with paired applicability scores",
                              "Rejected with genuine applicability violation",
                              "Rejected with incorrect applicability violation"], [
        (label, entry["inconsistent_pairs"], entry["initial_score_coverage"]["available"],
         entry["pairs_with_initial_acceptance_error"],
         entry["outcomes"]["TN"], entry["outcomes"]["FP"], entry["contradictory_pairs"],
         entry["affected_transitions"], entry["rejected_with_paired_applicability_scores"],
         entry["rejected_with_genuine_applicability_violation"],
         entry["rejected_with_incorrect_applicability_violation"])
        for label, entry in [("Overall", inconsistent["overall"]), *inconsistent["by_action"].items()]
    ])
    if inconsistent.get("groups"):
        body += detail_block("Inspect inconsistent initial state-action pairs", "".join(
            detail_block(group["action"], f"<pre>{pretty(group['state'])}\n{pretty(group['observed_scores'])}</pre>"
                         + transition_links(group["transitions"])) for group in inconsistent["groups"]
        ))
    rules = report.get("rule_witnesses")
    if rules is not None:
        body += "<h3>Precondition and causal precedence witnesses</h3>"
        body += diagnostic_table(["Rule diagnostic", "Count"], [
            (diagnostic_label(key), count) for key, count in rules["overall"].items()
        ])
        body += (f"<p>Paired rule extraction was available for {rules['coverage']['available']} of "
                 f"{rules['coverage']['total']} MDPs. Open each MDP?s rule reports for witnesses.</p>")
    return body


def rule_propagation_html(report, witness_page):
    propagation = report.get("criterion_error_propagation")
    if propagation is None:
        return ""
    content = f"<h2>{PROPAGATION_TITLE}</h2>"
    if "applicability" in report:
        content += "<h3>Precondition discrepancy witnesses</h3>"
        for item in propagation:
            label = f"{item['action']} · {item['variable']} = {item['value']}"
            directions = []
            for direction in item["directions"]:
                direction_label = f"{direction['rule_source'].upper()} {direction['classification']}"
                if not direction["witnesses"]:
                    directions.append(f"<p>{html(direction_label)} · No direct applicability witness.</p>")
                    continue
                directions.append(f"<h4>{html(direction_label)} · {html(diagnostic_label(direction['witness_type']))}</h4>")
                for witness in direction["witnesses"]:
                    directions.append(f"<pre>{pretty(witness['state'])}</pre>"
                                      f"<p>Pair {witness['group']} · GT applicable {witness['gt_applicable']} · "
                                      f"LLM applicable {witness['llm_applicable']}<br>"
                                      + transition_links(witness["accepted_successors"], witness_page) + "</p>"
                                      + audit_witnesses(witness["accepted_successors"], witness_page))
            content += detail_block(label, f"<p>GT {html(item['gt_classifications'])} · LLM "
                                    f"{html(item['llm_classifications'])}</p>" + "".join(directions), item["id"])
    else:
        content += "<h3>Causal supporting records and directed edges</h3>"
        for record in propagation["supporting_records"]:
            references = [*record["precondition_discrepancies"], *record["related_forbidden_discrepancies"]]
            links = " ".join(f'<a href="preconditions_diff.html#{html(ref)}">{html(ref)}</a>' for ref in references)
            content += detail_block(f"{record['id']} · {record['presence']}",
                                    f"<pre>{pretty({key: value for key, value in record.items() if key != 'epistemic_witnesses'})}</pre>"
                                    f"<p>{links or 'No linked precondition discrepancy.'}</p>"
                                    + audit_witnesses(record.get("epistemic_witnesses", []), witness_page),
                                    record["id"])
        for edge in propagation["directed_edges"]:
            refs = " ".join(f'<a href="#{html(ref)}">{html(ref)}</a>' for ref in edge["discrepant_supporting_records"])
            content += detail_block(f"Directed edge · {edge['presence']} · GT {edge['gt_supporting_records']} / "
                                    f"LLM {edge['llm_supporting_records']} supporting records",
                                    f"<pre>{pretty(edge)}</pre><p>{refs}</p>")
    return content


def judgment_html(stem, report):
    rows = report["transitions"]
    kinds = [("disagreement", "Disagreements"), ("agreement", "Agreements"),
             ("FP", "False positives"), ("FN", "False negatives"),
             ("unmatched_llm", "Unmatched LLM"), ("unmatched_gt", "Unmatched GT"),
             ("conflicting_gt", "Conflicting GT")]

    def action_name(row):
        return row["action"]

    actions = sorted({action_name(row) for row in rows})
    errors = sorted({row["error_type"] for row in rows if row["error_type"]})
    filters = controls([select("kind", "Judgment", kinds),
                        select("action", "Action", [(val, val) for val in actions]),
                        select("error", "GT error type", [(val, val) for val in errors]),
                        select("transition", "Transition type",
                               [("no_op", "No-op"), ("state_changing", "State-changing")]),
                        select("outcome", "Overall outcome", [(val, val) for val in ("TP", "TN", "FP", "FN")]),
                        select("criterion", "Criterion with scores on both sides", CRITERION_LABELS.items()),
                        select("compensation", "Compensation", [(key, diagnostic_label(key)) for key in
                               ("correct_only", "incorrect_only", "both", "indeterminate")]),
                        select("component", "Component comparison",
                               [("agreement", "Agreement"), ("disagreement", "Disagreement")])])

    def label(value):
        return {0: "0 — Invalid", 1: "1 — Valid", None: "—"}[value]

    propagation = report.get("criterion_error_propagation")
    propagation_rows = {row["llm_line"]: row for row in (propagation or {}).get("transitions", [])}
    rendered = []
    for row in rows:
        details = propagation_rows.get(row["llm_line"], {})
        compensation = details.get("compensation_category") or ""
        anchor = f' id="transition-{row["llm_line"]}"' if row["llm_line"] is not None else ""
        kind = "agreement" if row["agreement"] else row["classification"] or row["match_status"]
        outcome = ("Agreement" if row["agreement"] else "Disagreement") if row["classification"] else kind
        if row["classification"]:
            outcome += f" ({row['classification']})"
        lines = f"LLM {row['llm_line'] or '—'}<br>GT {row['gt_line'] or '—'}"
        metadata = row["llm_metadata"]
        reason = "<br>".join(html(metadata[key]) for key in
                             ("reason", "explanation", "reason_code", "verbalized_transition")
                             if metadata.get(key))
        components = []
        for field, criterion_label in CRITERION_LABELS.items():
            gt = row["gt_scores"].get(field, "N/A")
            llm = row["llm_scores"].get(field, "N/A")
            classification = row["component_classifications"][field]
            style = " component-disagreement" if classification in ("FP", "FN") else ""
            components.append(f'<span class="component{style}">{criterion_label} '
                              f'· GT {html(gt)} / LLM {html(llm)}</span>')
        values = [lines, html(row["action"]), state_html(row["state"]),
                  state_html(row["next_state"], row["state"]),
                  label(row["reward"]), label(row["ground_truth"]),
                  html(outcome) + (f"<br>{html(diagnostic_label(compensation))}" if compensation else "")
                  + ("<br>Reward integrity issue" if details.get("reward_integrity_issues") else "")
                  + (f"<br>{details['observed_disagreements']} disagreements among "
                     f"{details['paired_criterion_count']} paired scores" if details else ""),
                  "No-op" if row["is_noop"] else "State-changing", "".join(components),
                  html(row["reason"] or "") + f"<br><small>{html(row['error_type'] or '')}</small>",
                  reason + (detail_block("Epistemic diagnostics", audit_entries(
                      available_audit(metadata, CRITERION_LABELS))) if AUDIT_FIELD in metadata else "")]
        rendered.append(f'<tr{anchor} data-compensation="{html(compensation)}" data-k="{html(kind)}" data-action="{html(action_name(row))}" '
                        f'data-error="{html(row["error_type"] or "")}" '
                        f'data-transition="{row["transition_type"]}" '
                        f'data-outcome="{row["classification"] or ""}" '
                        f'data-components="{html(json.dumps(row["component_classifications"]))}">'
                        f'{cells(values)}</tr>')

    diagnostics = ""
    if report["duplicates"]:
        diagnostics = ("<details><summary>Duplicate identities and annotation conflicts</summary>"
                       f"<pre>{pretty(report['duplicates'])}</pre></details>")
    return page(f"{stem} — judgment differences", diagnostics
                + "<p>Line numbers refer to the original JSONL files. Underlined successor values indicate changes.</p>"
                + filters + table(["Line", "Action and parameters", "Initial state", "Successor state",
                                   "LLM judgment", "GT judgment", "Comparison", "Transition type",
                                   "Component scores", "GT reason / error type",
                                   "LLM explanation / reason code"], rendered)
                + epistemic_html(report.get("epistemic_uncertainty"))
                + propagation_html(propagation)
                + diagnostics_html(report.get("diagnostics"))
                + f"<script>{FILTER}</script>")


def rule_action(action):
    if action is None:
        return "Producer unresolved"
    name, separator, parameters = action.partition("(")
    detail = f"<br><small>{html(parameters.removesuffix(')'))}</small>" if separator else ""
    return f"<strong>{html(name)}</strong>{detail}"


def rule_condition(variable, value):
    display = STATE_VALUES.get(value, value) if isinstance(value, str) else value
    return f'<span title="{html(value)}">{html(variable)} = <strong>{html(display)}</strong></span>'


def rule_branch(records, section):
    if not records:
        return "&#8212;"
    values = []
    for record in records:
        if section == "preconditions":
            values.append(f"<strong>{html(record['type'])}</strong>")
        else:
            detail = ""
            if record.get("producer_source"):
                detail += f"<br><small>Producer source: {html(record['producer_source'])}</small>"
            values.append(f"<strong>{html(record['strength'])}</strong>{detail}")
    return "<br><br>".join(values)


def rule_table(section, entries):
    columns = {
        "preconditions": ["Action", "State condition"],
        "causal": ["Producer", "Consumer", "Supporting condition"],
    }
    rows = []
    for row in entries:
        record = (row["llm"] or row["gt"])[0]
        if section == "preconditions":
            values = [rule_action(record["action"]),
                      rule_condition(record["variable"], record["value"])]
        else:
            values = [rule_action(record["producer"]), rule_action(record["action"])]
            condition = record["precondition"]
            values.append(rule_condition(condition["variable"], condition["value"]))
        status = row["presence"]
        kind = "changed" if row["changed"] else status
        result = RULE_STATUS[kind]
        if row["classification_changed"]:
            result = "Classification changed" if section == "preconditions" else "Strength changed"
        values.extend([f'<span class="rule-status">{result}</span>',
                       rule_branch(row["llm"], section), rule_branch(row["gt"], section)])
        rows.append(f'<tr data-k="{kind}">{cells(values)}</tr>')
    if not rows:
        return "<p>No records emitted.</p>"
    return table([*columns[section], "Comparison", "LLM-derived", "GT-derived"], rows)


RULE_STATUS = {"common": "Common", "llm_only": "LLM only", "gt_only": "GT only",
               "changed": "Common, changed"}


def rules_html(title, report, witness_page=""):
    if "applicability" in report:
        heading, section = "Preconditions", "preconditions"
    else:
        heading, section = "Causal rules", "causal"
    filters = controls([select("kind", "Show", [
        ("common", "Common, unchanged"), ("llm_only", "LLM only"), ("gt_only", "GT only"),
        ("changed", "Common, changed"),
    ])])
    counts = " &middot; ".join(f"{label} {report['counts'][key]}"
                               for key, label in RULE_STATUS.items())
    content = f"<h2>{heading}</h2>{rule_table(section, report['rows'])}"
    return page(title, f"<p>{counts}</p><p>A dash indicates no emitted record.</p>"
                + filters + content + rule_propagation_html(report, witness_page)
                + f"<script>{FILTER}</script>")


def metric_breakdown(metrics):
    tp, fp, fn = (metrics[key] for key in ("TP", "FP", "FN"))
    agreements, matched = metrics["agreements"], metrics["matched"]
    predicted_valid, actual_valid = tp + fp, tp + fn
    f1_denominator = 2 * tp + fp + fn
    rows = [
        ("accuracy", "Accuracy", f"{agreements:,} / {matched:,}",
         f"The LLM agreed with ground truth on {agreements:,} of {matched:,} matched transitions."
         if matched else "There are no matched transitions to compare."),
        ("precision", "Precision", f"{tp:,} / {predicted_valid:,}",
         f"Of the {predicted_valid:,} matched transitions the LLM judged valid, "
         f"{tp:,} were valid according to ground truth."
         if predicted_valid else "The LLM judged no matched transitions as valid."),
        ("recall", "Recall", f"{tp:,} / {actual_valid:,}",
         f"The LLM identified {tp:,} of the {actual_valid:,} matched transitions "
         "that ground truth labeled valid."
         if actual_valid else "Ground truth labeled no matched transitions as valid."),
        ("f1", "F1",
         f"(2 &times; {tp:,}) / (2 &times; {tp:,} + {fp:,} + {fn:,}) "
         f"= {2 * tp:,} / {f1_denominator:,}",
         f"Combines precision and recall using {tp:,} true positives, "
         f"{fp:,} false positives, and {fn:,} false negatives."
         if f1_denominator else "Neither source labeled any matched transitions as valid."),
    ]
    content = ["<tr>" + cells([f"<strong>{label}</strong>",
                               format_metric(key, metrics[key]), formula, explanation]) + "</tr>"
               for key, label, formula, explanation in rows]
    return ("<h2>Overall judgment metrics</h2>"
            "<p>Counts are pooled across MDPs. The positive class is a valid transition.</p>"
            + table(["Metric", "Result", "Calculation", "What it means"], content))


def summary_html(summary):
    rows = []
    for stem, item in summary["datasets"].items():
        links = []
        for title, filename in item["reports"].items():
            links.append(f'<a href="{quote(stem)}/{quote(filename)}">{html(title)}</a>')
        status = html(item["status"])
        if item.get("error"):
            status += f"<br><small>{html(item['error'])}</small>"
        values = [html(stem), status, " · ".join(links)]
        values.extend(format_metric(key, item["metrics"][key]) for key in
                      ("llm_count", "gt_count", "matched", "unmatched_llm", "unmatched_gt",
                       "agreements", "disagreements", "accuracy", "precision", "recall", "f1"))
        rows.append("<tr>" + cells(values) + "</tr>")
    missing = ", ".join(summary["templates_without_gt"]) or "None"
    rule_labels = {"preconditions": "Preconditions", "causal_rules": "Causal records"}
    rule_counts = table(["Record", "Common", "LLM only", "GT only", "Changed within common",
                         "Classification or strength changed"], [
        "<tr>" + cells([rule_labels[name], *[str(counts.get(key, 0)) for key in
            ("common", "llm_only", "gt_only", "changed", "classification_changed")]]) + "</tr>"
        for name, counts in summary["rules"].items() if name in rule_labels
    ])
    overall = summary["overall"]
    dataset_entries = [(stem, item["criteria"]) for stem, item in summary["datasets"].items()
                       if "criteria" in item]
    return page("Ground-truth evaluation", metric_cards(overall)
                + metric_breakdown(overall)
                + f"<p>Templates without GT annotations · {html(missing)}</p>"
                + table(["MDP", "Extraction status", "Reports", "LLM", "GT", "Matched",
                         "Unmatched LLM", "Unmatched GT", "Agreements", "Disagreements",
                         "Accuracy", "Precision", "Recall", "F1"], rows)
                + epistemic_html(summary.get("epistemic_uncertainty"), aggregate=True)
                + propagation_html(summary.get("criterion_error_propagation"))
                + diagnostics_html(summary.get("diagnostics"), dataset_entries)
                + f"<h2>Rule comparison totals</h2>{rule_counts}")

