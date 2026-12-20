"""Cleaning: issues dhoondna aur har issue ka fix apply karna."""
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

from core.profiler import (
    MISSING_TOKENS, normalize_text, profile_dataframe, to_datetime_text, to_numeric_text,
)

FRIENDLY = {
    "mean": "Fill with mean", "median": "Fill with median", "mode": "Fill with most common (mode)",
    "knn": "Fill with KNN (smart)", "unknown": "Fill with 'Unknown'", "drop_rows": "Drop those rows",
    "cap": "Cap at IQR limits", "remove": "Remove outlier rows",
}

# apply_all isi tarteeb se chalta hai (pehle safai, phir duplicates, phir missing, akhir mein outliers)
STAGE_ORDER = ["disguised_missing", "whitespace", "numeric_text", "datetime_text",
               "variants", "duplicates", "missing", "outliers"]


def recommend_method(col_info: dict):
    """Column ke liye behtareen imputation method aur uski wajah."""
    if col_info["kind"] != "numeric" or col_info["skew"] is None:
        return "mode", "Category/text column hai, is liye sab se common value (mode) behtar hai."
    if abs(col_info["skew"]) > 1:
        return "median", f"Data skewed hai (skew {col_info['skew']}), is liye median mean se behtar hai."
    return "mean", f"Data lagbhag symmetric hai (skew {col_info['skew']}), is liye mean theek hai."


def _issue(kind, column, method, icon, title, reason, severity, options=None, **extra):
    issue = {"kind": kind, "column": column, "method": method, "icon": icon, "title": title,
             "reason": reason, "severity": severity, "options": options or [method]}
    issue.update(extra)
    issue["label"] = issue_label(issue, method)
    return issue


def issue_label(issue: dict, method: str) -> str:
    c, k = issue["column"], issue["kind"]
    if k == "duplicates":
        return "Removed duplicate rows"
    if k == "disguised_missing":
        return f"Converted placeholder text (N/A, null, -) to real missing in '{c}'"
    if k == "whitespace":
        return f"Trimmed extra spaces in '{c}'"
    if k == "numeric_text":
        return f"Converted '{c}' from text to numbers"
    if k == "datetime_text":
        return f"Converted '{c}' from text to dates"
    if k == "variants":
        return f"Merged spelling variants in '{c}'"
    if k == "drop_column":
        return f"Dropped column '{c}'"
    if k == "missing":
        return (f"Dropped rows with missing '{c}'" if method == "drop_rows"
                else f"Filled missing in '{c}' using {method}")
    if k == "outliers":
        return f"Removed outlier rows in '{c}'" if method == "remove" else f"Capped outliers in '{c}'"
    return f"Fixed {c}"


def get_issues(report: dict) -> list:
    """Profile report se issue cards ki list banata hai."""
    issues = []
    n_num = sum(1 for c in report["columns"] if c["kind"] == "numeric")
    if report["duplicates"] > 0:
        issues.append(_issue(
            "duplicates", None, "drop", "♻️", f"{report['duplicates']} duplicate rows",
            "Ye rows doosri rows ki exact copy hain, hatana safe hai.", "High"))
    for c in report["columns"]:
        name = c["column"]
        if c["disguised"] > 0:
            issues.append(_issue(
                "disguised_missing", name, "to_nan", "🕵️",
                f"{name}: {c['disguised']} hidden missing values (N/A, null, -)",
                "Ye values text ki shakal mein missing hain, inhein asli missing (NaN) banana zaroori hai.", "Medium"))
        if c["whitespace"] > 0:
            issues.append(_issue(
                "whitespace", name, "trim", "✂️", f"{name}: {c['whitespace']} values with extra spaces",
                "Aage/peeche ke faltu spaces se 'Lahore' aur 'Lahore ' alag category ban jati hain.", "Low"))
        if c["numeric_text"]:
            issues.append(_issue(
                "numeric_text", name, "convert", "🔢", f"{name}: numbers text ki tarah store hain",
                "Is column mein numbers hain lekin type text hai, isliye mean/chart kaam nahi karte.", "High"))
        if c["datetime_text"]:
            issues.append(_issue(
                "datetime_text", name, "convert", "📅", f"{name}: dates text ki tarah store hain",
                "Dates ko asli date type mein badalne se sorting aur time analysis possible hota hai.", "Medium"))
        if c["variants"]:
            sample = ", ".join(f"'{a}' → '{b}'" for a, b in list(c["variants"].items())[:3])
            issues.append(_issue(
                "variants", name, "merge", "🔤", f"{name}: {len(c['variants'])} spelling/case variants",
                f"Ek hi cheez ke alag spellings ek kiye jayenge, e.g. {sample}.", "Medium",
                mapping=dict(c["variants"])))
        if c["missing_pct"] > 60:
            issues.append(_issue(
                "drop_column", name, "drop", "🗑️", f"{name}: {c['missing_pct']}% missing",
                "Column mein bohat zyada data missing hai, bharna reliable nahi. Ise hatana behtar hai "
                "(ye 'Apply all' mein automatic nahi hota).", "High"))
        elif c["missing"] > 0:
            method, reason = recommend_method(c)
            if c["kind"] == "numeric":
                opts = [method] + [m for m in ("mean", "median") if m != method]
                if n_num >= 2:
                    opts.append("knn")
            else:
                opts = [method, "unknown"]
            opts.append("drop_rows")
            sev = "High" if c["missing_pct"] > 20 else "Medium"
            issues.append(_issue(
                "missing", name, method, "⚠️",
                f"{name}: {c['missing_pct']}% missing ({c['missing']} values)", reason, sev, options=opts))
        if c["outliers"] > 0:
            issues.append(_issue(
                "outliers", name, "cap", "📈", f"{name}: {c['outliers']} outliers (IQR rule)",
                "Extreme values ko IQR limits tak cap kiya jata hai, rows delete nahi hoti.", "Medium",
                options=["cap", "remove"]))
    return issues


# ---------------------------------------------------------------- fixes

def fix_disguised(df, col):
    out = df.copy()
    out[col] = out[col].astype("object").map(
        lambda x: pd.NA if isinstance(x, str) and normalize_text(x).lower() in MISSING_TOKENS else x)
    return out


def fix_whitespace(df, col):
    out = df.copy()
    out[col] = out[col].astype("object").map(lambda x: normalize_text(x) if isinstance(x, str) else x)
    return out


def fix_numeric_text(df, col):
    out = df.copy()
    out[col] = to_numeric_text(out[col])
    return out


def fix_datetime_text(df, col):
    out = df.copy()
    out[col] = to_datetime_text(out[col])
    return out


def merge_variants(df, col, mapping):
    out = df.copy()
    out[col] = out[col].astype("object").map(lambda x: mapping.get(x, x) if isinstance(x, str) else x)
    return out


def _knn_fill(out, col):
    num = [c for c in out.select_dtypes("number").columns if out[c].notna().any()]
    if col not in num or len(num) < 2:
        return out[col].fillna(out[col].median())
    scaler = StandardScaler()  # scale karna zaroori hai warna salary jaisa bara column sab par ghalib aa jata hai
    scaled = scaler.fit_transform(out[num])
    filled = scaler.inverse_transform(KNNImputer(n_neighbors=5).fit_transform(scaled))
    return pd.Series(filled[:, num.index(col)], index=out.index)


def fill_missing(df, col, method):
    out = df.copy()
    s = out[col]
    if method == "drop_rows":
        return out[s.notna()].reset_index(drop=True)
    if method == "median":
        out[col] = s.fillna(s.median())
    elif method == "mean":
        out[col] = s.fillna(s.mean())
    elif method == "mode":
        if not s.mode().empty:
            out[col] = s.fillna(s.mode().iloc[0])
    elif method == "unknown":
        out[col] = s.astype("object").fillna("Unknown")
    elif method == "knn":
        out[col] = _knn_fill(out, col)
    return out


def drop_duplicates(df):
    return df.drop_duplicates().reset_index(drop=True)


def handle_outliers(df, col, method="cap"):
    out = df.copy()
    q1, q3 = out[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    if method == "cap":
        out[col] = out[col].clip(low, high)
    else:
        out = out[(out[col].isna()) | ((out[col] >= low) & (out[col] <= high))].reset_index(drop=True)
    return out


def apply_fix(df, issue, method=None):
    method = method or issue["method"]
    k, c = issue["kind"], issue["column"]
    if k == "duplicates":
        return drop_duplicates(df)
    if k == "disguised_missing":
        return fix_disguised(df, c)
    if k == "whitespace":
        return fix_whitespace(df, c)
    if k == "numeric_text":
        return fix_numeric_text(df, c)
    if k == "datetime_text":
        return fix_datetime_text(df, c)
    if k == "variants":
        return merge_variants(df, c, issue["mapping"])
    if k == "drop_column":
        return df.drop(columns=[c])
    if k == "missing":
        return fill_missing(df, c, method)
    if k == "outliers":
        return handle_outliers(df, c, method)
    return df


def apply_all(df, issues=None):
    """Recommended fixes ek-ek stage mein lagata hai. Har stage ke baad data dobara scan hota hai,
    taake (maslan) text se number bane column ka missing/outlier sahi tareeqe se handle ho."""
    applied = []
    for kind in STAGE_ORDER:
        for issue in [i for i in get_issues(profile_dataframe(df)) if i["kind"] == kind]:
            df = apply_fix(df, issue)
            applied.append(issue["label"])
    return df, applied
