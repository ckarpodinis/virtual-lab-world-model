"""Standalone HTML reports for ground-truth judgment and rule comparisons."""

import json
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
  let visible = 0;
  for (const row of rows) {
    const matchesKind = !kind || row.dataset.k === kind ||
      (kind === 'disagreement' && ['FP', 'FN'].includes(row.dataset.k));
    row.hidden = !matchesKind || ['action', 'error'].some(
      key => values.get(key) && values.get(key) !== row.dataset[key]
    ) || !row.textContent.toLowerCase().includes(search);
    if (!row.hidden) visible++;
  }
  count.textContent = visible + ' / ' + rows.length + ' shown';
}
form.addEventListener('input', filter);
form.addEventListener('submit', event => event.preventDefault());
filter();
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
    if key in {"accuracy", "precision", "recall", "f1", "llm_coverage", "gt_coverage"}:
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


def judgment_html(stem, report):
    rows = report["transitions"]
    kinds = [("disagreement", "Disagreements"), ("agreement", "Agreements"),
             ("FP", "False positives"), ("FN", "False negatives"),
             ("unmatched_llm", "Unmatched LLM"), ("unmatched_gt", "Unmatched GT"),
             ("conflicting_gt", "Conflicting GT")]

    def action_name(row):
        return row["action"].split("(", 1)[0].removeprefix("tool:")

    actions = sorted({action_name(row) for row in rows})
    errors = sorted({row["error_type"] for row in rows if row["error_type"]})
    filters = controls([select("kind", "Judgment", kinds),
                        select("action", "Action", [(val, val) for val in actions]),
                        select("error", "GT error type", [(val, val) for val in errors])])

    def label(value):
        return {0: "0 — Invalid", 1: "1 — Valid", None: "—"}[value]

    rendered = []
    for row in rows:
        kind = "agreement" if row["agreement"] else row["classification"] or row["match_status"]
        outcome = ("Agreement" if row["agreement"] else "Disagreement") if row["classification"] else kind
        if row["classification"]:
            outcome += f" ({row['classification']})"
        lines = f"LLM {row['llm_line'] or '—'}<br>GT {row['gt_line'] or '—'}"
        metadata = row["llm_metadata"]
        reason = "<br>".join(html(metadata[key]) for key in
                             ("reason", "explanation", "reason_code", "verbalized_transition")
                             if metadata.get(key))
        values = [lines, html(row["action"]), state_html(row["state"]),
                  state_html(row["next_state"], row["state"]),
                  label(row["reward"]), label(row["ground_truth"]), html(outcome),
                  html(row["reason"] or "") + f"<br><small>{html(row['error_type'] or '')}</small>",
                  reason]
        rendered.append(f'<tr data-k="{html(kind)}" data-action="{html(action_name(row))}" '
                        f'data-error="{html(row["error_type"] or "")}">{cells(values)}</tr>')

    diagnostics = ""
    if report["duplicates"]:
        diagnostics = ("<details><summary>Duplicate identities and annotation conflicts</summary>"
                       f"<pre>{pretty(report['duplicates'])}</pre></details>")
    return page(f"{stem} — judgment differences", diagnostics
                + "<p>Line numbers refer to the original JSONL files. Underlined successor values indicate changes.</p>"
                + filters + table(["Line", "Action and parameters", "Initial state", "Successor state",
                                   "LLM judgment", "GT judgment", "Comparison", "GT reason / error type",
                                   "LLM explanation / reason code"], rendered)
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


def rules_html(title, report):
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
                + filters + content + f"<script>{FILTER}</script>")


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
    return page("Ground-truth evaluation", metric_cards(overall)
                + metric_breakdown(overall)
                + f"<p>Templates without GT annotations · {html(missing)}</p>"
                + table(["MDP", "Extraction status", "Reports", "LLM", "GT", "Matched",
                         "Unmatched LLM", "Unmatched GT", "Agreements", "Disagreements",
                         "Accuracy", "Precision", "Recall", "F1"], rows)
                + f"<h2>Rule comparison totals</h2>{rule_counts}")

