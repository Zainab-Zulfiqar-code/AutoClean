"""Downloadable cleaning report (Markdown)."""
from datetime import datetime


def build_report(name: str, before: dict, after: dict, log: list, remaining: list) -> str:
    lines = [
        "# AutoClean – Cleaning Report", "",
        f"- Dataset: **{name}**",
        f"- Generated: {datetime.now():%Y-%m-%d %H:%M}", "",
        "## Before vs After", "",
        "| Metric | Before | After |", "|---|---|---|",
        f"| Quality score | {before['score']} | {after['score']} |",
        f"| Rows | {before['rows']} | {after['rows']} |",
        f"| Columns | {before['cols']} | {after['cols']} |",
        f"| Duplicate rows | {before['duplicates']} | {after['duplicates']} |",
        f"| Missing cells | {sum(c['missing'] for c in before['columns'])} | "
        f"{sum(c['missing'] for c in after['columns'])} |", "",
        "## Steps applied", "",
    ]
    lines += [f"{i}. {e}" for i, e in enumerate(log, 1)] or ["_No steps applied._"]
    lines += ["", "## Issues still open", ""]
    lines += [f"- {i['title']}" for i in remaining] or ["_None._"]
    return "\n".join(lines) + "\n"
