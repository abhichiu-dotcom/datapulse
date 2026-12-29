"""The built-in analyst: used when no LLM is configured or the LLM call fails.

It is a rules engine, and the UI says so. It matches a question to tools, runs them, and
writes up what came back. If it can't match a question it says what it can do.
"""

import re
from typing import Any

from ...errors import AppError
from .tools import Context, call, likely_target

LABEL = {
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R²",
    "roc_auc": "ROC AUC",
    "f1_macro": "macro F1",
    "mase": "MASE",
    "silhouette": "silhouette",
    "flagged": "rows flagged",
}
MODEL = {
    "linear": "Linear regression",
    "logistic": "Logistic regression",
    "tree": "Decision tree",
    "forest": "Random forest",
    "boosting": "Gradient boosting",
    "baseline": "Baseline",
    "kmeans": "K-means",
    "isolation_forest": "Isolation forest",
    "seasonal_naive": "Seasonal naive",
    "holt_winters": "Holt-Winters",
    "lag_regression": "Lag regression",
}


def num(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if float(v).is_integer() and abs(v) < 1e15:
        return f"{int(v):,}"
    return f"{v:,.1f}" if abs(v) >= 100 else f"{v:.2f}" if abs(v) >= 0.01 else f"{v:.2g}"


def pc(v: float) -> str:
    """A percentage already on the 0-100 scale."""
    return f"{v:.1f}%"


def pval(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def mentioned(question: str, c: Context) -> list[str]:
    q = " " + re.sub(r"[^a-z0-9]+", " ", question.lower()) + " "
    hits = []
    for col in c.profile["columns"]:
        name = re.sub(r"[^a-z0-9]+", " ", col["name"].lower()).strip()
        if name and f" {name} " in q or (len(name) > 4 and f" {name.rstrip('s')}" in q):
            hits.append((q.find(name.rstrip("s")), col["name"]))
    return [h for _, h in sorted(hits)]


def describe(i: dict[str, Any]) -> str:
    if i["kind"] == "numeric-numeric":
        return f"**{i['a']}** and **{i['b']}** move {'together' if i['direction'] == 'positive' else 'in opposite directions'} ({i['strength']}, ρ = {num(i['statistic'])})"
    if i["kind"] == "numeric-categorical":
        return (
            f"**{i['a']}** differs by **{i['b']}** ({i['strength']}): the {i['measure']} is {num(i['highest']['value'])} for {i['highest']['group']} "
            f"and {num(i['lowest']['value'])} for {i['lowest']['group']}"
        )
    return f"**{i['a']}** and **{i['b']}** are linked ({i['strength']}, Cramér's V = {num(i['effect'])})"


def bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


INTENTS: list[tuple[str, str]] = [
    (
        "models",
        r"which (machine|ml|model|algorithm)|what model|recommend.*model|model should|should i (try|train|use)",
    ),
    ("next", r"next|additional|further|what else|should i (do|perform|look)|plan"),
    (
        "results",
        r"explain (these|the|my) (result|model|score)|result|how (good|accurate|well)|accuracy|auc|rmse|r2|f1|experiment|perform",
    ),
    ("unusual", r"unusual|outlier|anomal|odd|weird|strange|suspicious|extreme"),
    ("drivers", r"influenc|driv|affect|predict|factor|cause|impact|important feature|why do|why are"),
    ("correlation", r"correlat|related|relationship|associat|connect"),
    ("quality", r"quality|clean|missing|duplicat|dirty|problem|issue"),
    (
        "patterns",
        r"pattern|insight|interesting|important|stand out|summar|overview|tell me about|describe|what is this|key",
    ),
]


def answer(question: str, c: Context) -> dict[str, Any]:
    evidence: list[dict[str, Any]] = []

    def use(tool: str, **args: str) -> dict[str, Any]:
        r = call(c, tool, args)
        evidence.append({"tool": tool, "args": args, "result": r})
        return r

    cols = mentioned(question, c)
    kinds = {k["name"]: k["type"] for k in c.profile["columns"]}
    intent = next((k for k, pat in INTENTS if re.search(pat, question.lower())), None)
    try:
        groups = [x for x in cols if kinds[x] in ("categorical", "boolean")]
        wants_split = re.search(r"\b(by|per|across|between|each|compare|versus|vs)\b", question.lower())
        if len(cols) >= 2 and groups and (wants_split or intent is None):
            by = groups[-1] if wants_split else groups[0]
            text = _compare(use, next(x for x in cols if x != by), by)
        elif cols and intent in (None, "patterns"):
            text = _column(use, cols[0])
        elif intent is None:
            text = (
                "I couldn't match that to an analysis I can run. Without an AI model connected, I can answer questions about patterns, "
                "correlations, unusual rows, data quality, what influences a column, model choice, model results and next steps. "
                f"You can also name a column, such as **{c.profile['columns'][min(1, len(kinds) - 1)]['name']}**, or compare one column by another."
            )
        else:
            text = globals()[f"_{intent}"](use, c, cols)
    except AppError as exc:
        text = f"I couldn't work that out: {exc.message}"
    return {"content": text, "evidence": evidence}


def _compare(use, value: str, by: str) -> str:
    r = use("compare_groups", value=value, by=by)
    g = r["groups"]
    percent = r["measure"].startswith("%")
    show = pc if percent else num
    what = r["measure"].removeprefix("% with ") if percent else r["measure"]
    lines = [f"{x['group']}: **{show(x['mean'])}** ({x['n']:,} rows)" for x in g]
    return (
        f"**{g[0]['group']}** is highest for {what} at {show(g[0]['mean'])}, and **{g[-1]['group']}** is lowest at {show(g[-1]['mean'])}. "
        f"The overall figure is {show(r['overall'])}.\n\n{bullets(lines)}\n\nThis is a difference between groups, not proof that {by} causes it."
    )


def _column(use, col: str) -> str:
    d = use("column_details", column=col)
    s = d["stats"]
    miss = f" {pc(d['missing_pct'])} of values are missing." if d["missing"] else " Nothing is missing."
    if d["type"] == "numeric":
        shape = (
            "roughly symmetric"
            if abs(s["skew"] or 0) < 0.5
            else "skewed towards high values"
            if s["skew"] > 0
            else "skewed towards low values"
        )
        return (
            f"**{col}** has a median of {num(s['median'])} and a mean of {num(s['mean'])}. The middle half of rows falls between {num(s['q1'])} and "
            f"{num(s['q3'])}, and the full range is {num(s['min'])} to {num(s['max'])}. It is {shape}, with {s['outliers']:,} outliers.{miss}"
        )
    if s.get("top"):
        n = sum(t["count"] for t in s["top"])
        return f"**{col}** has {d['unique']:,} distinct values.{miss}\n\n" + bullets(
            [f"{t['value']}: {t['count']:,} rows ({t['count'] / n * 100:.1f}%)" for t in s["top"][:6]]
        )
    if d["type"] == "datetime":
        return f"**{col}** runs from {s['min']} to {s['max']}, which is {s['span_days']:,} days.{miss}"
    return f"**{col}** is a {d['type']} column with {d['unique']:,} distinct values.{miss}"


def _patterns(use, c: Context, cols) -> str:
    r, o = use("top_relationships"), use("dataset_overview")
    if not r["items"]:
        return f"I tested {r['tested']} pairs of columns and none showed a reliable link. That can be a real finding, or a sign that the dataset is small."
    return (
        f"The strongest patterns, out of {r['tested']} pairs tested and {r['significant']} that held up after correcting for multiple tests:\n\n"
        f"{bullets([describe(i) for i in r['items'][:5]])}\n\nThe data scores {o['quality']['score']}/100 for quality. "
        "These are associations. They don't show which column drives the other."
    )


def _correlation(use, c: Context, cols) -> str:
    if cols:
        r = use("top_relationships", target=cols[0])
        if not r["items"]:
            return f"Nothing has a reliable link with **{cols[0]}** after correcting for multiple tests."
        return f"Columns most strongly linked with **{cols[0]}**:\n\n{bullets([describe(i) for i in r['items'][:6]])}"
    r = use("strongest_correlations")
    shown = [p for p in r["pairs"] if abs(p["r"]) >= 0.1][:5]
    if r["pairs"] and not shown:
        return (
            "None of the numeric columns are meaningfully correlated. The largest is only r = "
            + num(r["pairs"][0]["r"])
            + "."
        )
    if not shown:
        return "There need to be at least two numeric columns to measure correlation."
    return "The strongest numeric correlations (Pearson):\n\n" + bullets(
        [
            f"**{p['a']}** and **{p['b']}**: r = {num(p['r'])}, {pval(p['p_adjusted'])}{'' if p['significant'] else ', not significant'}"
            for p in shown
        ]
    )


def _unusual(use, c: Context, cols) -> str:
    r = use("unusual_rows")
    rows = [
        f"Row {u['row']:,}: "
        + (
            "; ".join(f"{w['feature']} is {num(w['value'])} ({w['text']})" for w in u["reasons"][:2])
            or "an unusual combination of ordinary values"
        )
        for u in r["most_unusual"]
    ]
    tail = ", ".join(f"{o['column']} ({o['outliers']:,})" for o in r["columns_with_outliers"][:4])
    return (
        f"I ranked every row by how easily it separates from the rest and looked at the top 1% ({r['flagged']:,} rows). The most unusual:\n\n{bullets(rows)}"
        + (f"\n\nColumns with the most single-value outliers: {tail}." if tail else "")
        + "\n\nUnusual isn't the same as wrong, so check these before removing them."
    )


def _target(c: Context, cols) -> str | None:
    kinds = {k["name"]: k["type"] for k in c.profile["columns"]}
    ok = [x for x in cols if kinds[x] in ("numeric", "boolean", "categorical")]
    return ok[0] if ok else likely_target(c)


def _drivers(use, c: Context, cols) -> str:
    t = _target(c, cols)
    if not t:
        return "Which column do you want explained? Name it in your question, for example “what influences price?”"
    r = use("target_drivers", target=t)
    lead = "" if cols else f"I took **{t}** as the outcome you care about. "
    out = f"{lead}Columns that carry the most information about **{t}**:\n\n" + bullets(
        [
            f"**{f['feature']}** (relative strength {num(f['relevance'])}, {r['alone_metric']} of {num(f['alone'])} by itself)"
            + (" – possible leakage" if f["leak_risk"] else "")
            for f in r["features"][:5]
        ]
    )
    if m := r["trained_model"]:
        out += f"\n\nYour trained {MODEL.get(m['best'], m['best']).lower()} leans most on {', '.join('**' + i['feature'] + '**' for i in m['importance'][:3])}."
    return (
        out
        + "\n\nThese help predict it. Showing that they cause it would take an experiment or a causal design."
    )


def _models(use, c: Context, cols) -> str:
    t = _target(c, cols)
    if not t:
        return "Which column do you want to predict? Name it and I'll suggest models."
    r = use("recommend_models", target=t)
    out = f"To predict **{t}** ({r['task']}, {r['rows']:,} rows):\n\n" + bullets(
        [f"**{m['model']}**: {m['why']}" for m in r["models"]]
    )
    if r.get("smallest_class_pct") is not None and r["smallest_class_pct"] < 30:
        out += f"\n\nOnly {pc(r['smallest_class_pct'])} of rows are {r['smallest_class']}, so judge models by ROC AUC, precision and recall. Accuracy will look better than it is."
    return out + "\n\nTrain them together in ML Studio, so that they're scored on the same folds."


def _results(use, c: Context, cols) -> str:
    r = use("model_results")
    if not r["experiments"]:
        return "No models have been trained on this dataset yet. Train one in ML Studio and I can explain how it did."
    e = r["experiments"][0]
    name, best, t = LABEL.get(e["primary"], e["primary"]), MODEL.get(e["best"], e["best"]), e["test"] or {}
    if e["kind"] == "regression":
        plain = (
            f"Predictions of **{e['target']}** are off by about {num(t['mae'])} on average, and the model explains {pc(t['r2'] * 100)} of the variation. "
            f"Always guessing the average would give an RMSE of {num(e['baseline'])}; this model's is {num(t['rmse'])}."
        )
    elif e["kind"] == "binary":
        plain = (
            f"Shown one row where {e['target']} is {e['positive']} and one where it isn't, it ranks them correctly {pc(t['roc_auc'] * 100)} of the time; guessing gets 50%. "
            f"At a 0.5 cut-off it finds {pc(t['recall'] * 100)} of the rows where {e['target']} is {e['positive']}, and when it says {e['positive']} it's right {pc(t['precision'] * 100)} of the time."
        )
    elif e["kind"] == "multiclass":
        plain = f"It gets {pc(t['accuracy'] * 100)} of held-out rows right, with a macro F1 of {num(t['f1_macro'])} against {num(e['baseline'])} for simple guessing."
    elif e["kind"] == "forecast":
        plain = f"Its error is {num(t['mase'])} times that of repeating last season one step ahead (MASE), and typical misses are {num(t['mae'])}."
    else:
        plain = f"{name}: {num(t.get(e['primary']))}."
    out = f"In **{e['experiment']}**, the best model was **{best}**. {plain}"
    if e.get("importance"):
        out += f"\n\nIt relies most on {', '.join('**' + i['feature'] + '**' for i in e['importance'][:3])}."
    if e.get("warnings"):
        out += "\n\nWorth knowing:\n\n" + bullets(e["warnings"][:3])
    return out


def _quality(use, c: Context, cols) -> str:
    o = use("dataset_overview")
    q = o["quality"]
    out = f"The quality score is **{q['score']}/100** ({q['grade'].lower()}).\n\n" + bullets(
        [f"{p['name']}: {num(p['score'])}/100, {p['detail']}" for p in q["components"]]
    )
    if o["recommendations"]:
        out += "\n\nWhat I'd fix first:\n\n" + bullets(
            [f"{r['title']}. {r['why']}" for r in o["recommendations"][:3]]
        )
    return out


def _next(use, c: Context, cols) -> str:
    o, r = use("dataset_overview"), use("model_results")
    steps = [f"{x['title']} in the Explorer." for x in o["recommendations"] if x["severity"] == "high"][:2]
    t = _target(c, cols)
    done = [e for e in r["experiments"] if e["kind"] in ("regression", "binary", "multiclass")]
    if t and not done:
        steps.append(
            f"Train a simple model and a random forest to predict **{t}**, and check both against the baseline."
        )
    if done:
        steps.append(
            f"Look at where the best model for **{done[0]['target']}** goes wrong, then try a new feature aimed at those rows."
        )
    if any(k["type"] == "datetime" for k in o["columns"]):
        steps.append(
            "Check whether the numbers change over time. If they do, use a time-ordered split when training."
        )
    if not any(e["kind"] == "clustering" for e in r["experiments"]):
        steps.append("Run K-means to see whether the rows fall into natural groups.")
    return "In this order:\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
