"""Profiling: har column ko scan karke problems (missing, outliers, wrong type, messy text) dhoondta hai."""
import re
import warnings

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

# Aise values jo asal mein "missing" hain lekin NaN ki jagah text likhe hote hain
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "missing"}


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def is_text(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def normalize_text(x: str) -> str:
    return re.sub(r"\s+", " ", x.strip())


def _clean_number_text(strs: pd.Series) -> pd.Series:
    """'Rs. 1,200' / '$50' / '12%' jaisi strings se symbols hata deta hai."""
    return strs.str.replace(r"[,\$€£%]|\bRs\.?", "", regex=True).str.strip()


def to_numeric_text(s: pd.Series) -> pd.Series:
    strs = s.astype("object").map(lambda x: normalize_text(x) if isinstance(x, str) else x)
    strs = strs.map(lambda x: np.nan if isinstance(x, str) and x.lower() in MISSING_TOKENS else x)
    as_str = strs.dropna().astype(str)
    cleaned = _clean_number_text(as_str)
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    out.loc[as_str.index] = pd.to_numeric(cleaned, errors="coerce")
    return out


def to_datetime_text(s: pd.Series) -> pd.Series:
    strs = s.astype("object").map(lambda x: normalize_text(x) if isinstance(x, str) else x)
    strs = strs.map(lambda x: np.nan if isinstance(x, str) and x.lower() in MISSING_TOKENS else x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(strs, errors="coerce", format="mixed", dayfirst=True)
        except (TypeError, ValueError):
            return pd.to_datetime(strs, errors="coerce", dayfirst=True)


def find_variants(strs: pd.Series, max_unique: int = 60) -> dict:
    """Category ke alag-alag spellings (lahore / Lahore / LAHORE / Lahor) ko ek canonical value par map karta hai."""
    vc = strs.value_counts()
    if len(vc) < 2 or len(vc) > max_unique or len(vc) / vc.sum() > 0.5:
        return {}
    groups: dict = {}
    for val, cnt in vc.items():
        groups.setdefault(normalize_text(val).lower(), []).append((val, int(cnt)))
    keys = sorted(groups, key=lambda k: -sum(c for _, c in groups[k]))
    roots: list = []
    root_of: dict = {}
    for k in keys:
        match = None
        # fuzzy match sirf letters wali values par (warna "customer 1" aur "customer 12" mil jayenge)
        if len(k) >= 4 and not any(ch.isdigit() for ch in k):
            for r in roots:
                if fuzz.ratio(k, r) >= 88:
                    match = r
                    break
        if match is None:
            roots.append(k)
            match = k
        root_of[k] = match
    members: dict = {}
    for k, r in root_of.items():
        members.setdefault(r, []).extend(groups[k])
    mapping = {}
    for r, vals in members.items():
        canonical = max(vals, key=lambda t: t[1])[0]
        canonical = normalize_text(canonical)
        for val, _ in vals:
            if val != canonical:
                mapping[val] = canonical
    return mapping


def profile_column(s: pd.Series) -> dict:
    nn = s.dropna()
    info = {
        "column": s.name,
        "dtype": str(s.dtype),
        "kind": "other",
        "missing": int(s.isna().sum()),
        "missing_pct": round(float(s.isna().mean() * 100), 2) if len(s) else 0.0,
        "unique": int(s.nunique(dropna=True)),
        "skew": None,
        "outliers": 0,
        "disguised": 0,
        "whitespace": 0,
        "numeric_text": False,
        "datetime_text": False,
        "variants": {},
        "variant_cells": 0,
        "numeric_text_cells": 0,
    }
    if is_numeric(s):
        info["kind"] = "numeric"
        if nn.shape[0] > 3:
            info["skew"] = round(float(nn.skew()), 2)
            q1, q3 = nn.quantile([0.25, 0.75])
            iqr = q3 - q1
            mask = (nn < q1 - 1.5 * iqr) | (nn > q3 + 1.5 * iqr)
            info["outliers"] = int(mask.sum())
    elif pd.api.types.is_bool_dtype(s):
        info["kind"] = "boolean"
    elif pd.api.types.is_datetime64_any_dtype(s):
        info["kind"] = "datetime"
    elif is_text(s):
        info["kind"] = "text"
        strs = nn.astype(str)
        norm = strs.map(normalize_text)
        info["whitespace"] = int((strs != norm).sum())
        is_token = norm.str.lower().isin(MISSING_TOKENS)
        info["disguised"] = int(is_token.sum())
        real_raw = strs[~is_token]
        real = norm[~is_token]
        if len(real) >= 3:
            nums = pd.to_numeric(_clean_number_text(real), errors="coerce")
            if nums.notna().mean() >= 0.8:
                info["kind"] = "numeric_text"
                info["numeric_text"] = True
                info["numeric_text_cells"] = int(len(real))
            elif real.str.contains(r"\d").mean() > 0.9 and real.str.contains(r"[-/.: ]").mean() > 0.9:
                parsed = to_datetime_text(real)
                if parsed.notna().mean() >= 0.8:
                    info["kind"] = "datetime_text"
                    info["datetime_text"] = True
                    info["numeric_text_cells"] = int(len(real))
            if info["kind"] == "text":
                mapping = find_variants(real_raw)
                info["variants"] = mapping
                info["variant_cells"] = int(real_raw.isin(list(mapping)).sum())
    return info


def quality_score(df: pd.DataFrame, columns_info: list) -> float:
    """0-100 score. Penalty: missing, duplicates, outliers, messy formatting."""
    total_cells = df.shape[0] * df.shape[1]
    if total_cells == 0:
        return 0.0
    missing_pct = df.isna().sum().sum() / total_cells * 100
    dup_pct = df.duplicated().sum() / len(df) * 100
    num_cells = sum(int(df[c["column"]].notna().sum()) for c in columns_info if c["kind"] == "numeric")
    out_pct = (sum(c["outliers"] for c in columns_info) / num_cells * 100) if num_cells else 0
    fmt_cells = sum(c["disguised"] + c["whitespace"] + c["variant_cells"] + c["numeric_text_cells"]
                    for c in columns_info)
    fmt_pct = fmt_cells / total_cells * 100
    score = 100 - (missing_pct * 1.5 + dup_pct * 1.0 + out_pct * 1.0 + fmt_pct * 0.8)
    return round(max(0.0, min(100.0, score)), 1)


def profile_dataframe(df: pd.DataFrame) -> dict:
    cols = [profile_column(df[c]) for c in df.columns]
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "columns": cols,
        "score": quality_score(df, cols),
    }
