"""AI layer: Claude ko dataset ka *summary* (profile) bhejta hai, poora data nahi."""
import json

DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM_PROMPT = """You are AutoClean's data-quality assistant inside a CSV cleaning tool.
You are given a JSON profile of the user's dataset (shape, per-column statistics, detected issues,
and the cleaning steps already applied). Use ONLY this profile; never invent numbers or columns.
Be concrete and short. Explain WHY a fix is recommended in simple words, using a real-life example
when it helps. Reply in the same language the user writes in (English, Urdu or Roman Urdu)."""


def build_context(df, report, issues, log, include_sample=False) -> str:
    cols = []
    for c in report["columns"][:60]:
        cols.append({
            "name": str(c["column"]), "dtype": c["dtype"], "kind": c["kind"],
            "missing_pct": c["missing_pct"], "unique": c["unique"], "skew": c["skew"],
            "outliers": c["outliers"], "hidden_missing": c["disguised"],
            "extra_space_values": c["whitespace"], "spelling_variants": len(c["variants"]),
        })
    ctx = {
        "rows": report["rows"], "columns": report["cols"], "quality_score_out_of_100": report["score"],
        "duplicate_rows": report["duplicates"], "column_profiles": cols,
        "open_issues": [i["title"] for i in issues][:30], "cleaning_steps_already_applied": log,
    }
    if include_sample:
        ctx["first_5_rows"] = df.head(5).astype(str).to_dict("records")
    return json.dumps(ctx, default=str)


def ask(api_key: str, model: str, system: str, messages: list, max_tokens: int = 900) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(model=model, max_tokens=max_tokens, system=system, messages=messages)
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


def summary_prompt() -> str:
    return ("Give a short 'data doctor' report: (1) overall health in 2 sentences, "
            "(2) the 3 most important problems in priority order with the reason, "
            "(3) one risk to watch out for if the user cleans this blindly. Use short bullet points.")


def offline_summary(report: dict, issues: list) -> str:
    """API key na ho tab bhi tool kuch na kuch samjha sake."""
    s = report["score"]
    health = "excellent" if s >= 90 else "good" if s >= 75 else "average" if s >= 50 else "poor"
    lines = [f"**Overall health: {health} ({s}/100).** {report['rows']} rows × {report['cols']} columns."]
    if not issues:
        lines.append("No issues detected, the data looks clean.")
        return "\n\n".join(lines)
    order = {"High": 0, "Medium": 1, "Low": 2}
    top = sorted(issues, key=lambda i: order.get(i["severity"], 3))[:3]
    lines.append("**Top problems to fix first:**")
    lines += [f"- {i['icon']} {i['title']}. {i['reason']}" for i in top]
    lines.append("_(Rule-based summary. Add an Anthropic API key in the sidebar for the full AI analysis.)_")
    return "\n\n".join(lines)
