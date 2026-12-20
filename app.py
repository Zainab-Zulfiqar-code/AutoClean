import inspect
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ai
from core.cleaner import FRIENDLY, apply_all, apply_fix, get_issues, issue_label
from core.profiler import profile_dataframe
from core.report import build_report

st.set_page_config(page_title="AutoClean", page_icon="🧹", layout="wide")

# Streamlit ke naye/purane versions dono par chale
_STRETCH = ({"width": "stretch"} if "width" in inspect.signature(st.button).parameters
            else {"use_container_width": True})

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.hero {padding: 1.6rem 1.8rem; border-radius: 18px; color: #fff; margin-bottom: 1.2rem;
       background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);}
.hero h1 {margin: 0; font-size: 2.1rem; color: #fff;}
.hero p {margin: .3rem 0 0 0; opacity: .92; font-size: 1.02rem;}
.feat {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 1rem 1.1rem; height: 100%;}
.feat b {font-size: 1.02rem;}
.pill {display:inline-block; padding: 1px 10px; border-radius: 999px; font-size: .72rem; font-weight: 600; margin-left: 8px;}
.pill-High {background: rgba(239,68,68,.18); color: #ef4444;}
.pill-Medium {background: rgba(245,158,11,.20); color: #d97706;}
.pill-Low {background: rgba(59,130,246,.18); color: #3b82f6;}
div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: .7rem 1rem;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def sample_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 300
    city = rng.choice(["Lahore", "Karachi", "Sialkot", "Islamabad"], n).astype(object)
    for idx, val in zip(rng.choice(n, 12, replace=False),
                        ["lahore", "LAHORE", " Karachi ", "karachi", "Islamabd", "Sialkot ",
                         "islamabad", "LAHORE", "Karchi", "lahore", "Lahore ", "KARACHI"]):
        city[idx] = val
    df = pd.DataFrame({
        "customer": [f"Customer {i % 250}" for i in range(n)],
        "age": rng.normal(35, 10, n).round(),
        "salary": rng.lognormal(10.5, 0.5, n).round(),
        "city": city,
        "experience_years": rng.integers(0, 20, n).astype(str),
        "signup_date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%d/%m/%Y"),
    })
    df.loc[rng.choice(n, 40, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "salary"] = np.nan
    df.loc[5, "salary"] = 9_000_000  # outlier
    df.loc[rng.choice(n, 10, replace=False), "experience_years"] = "N/A"
    df = pd.concat([df, df.iloc[:15]]).reset_index(drop=True)  # duplicates
    return df


def load(df: pd.DataFrame, name: str = "dataset"):
    st.session_state.update(df=df, original=df.copy(), history=[], log=[], name=name,
                            chat=[], ai_summary=None)


def apply(fn, label):
    st.session_state["history"].append((st.session_state["df"].copy(), list(st.session_state["log"])))
    st.session_state["df"] = fn(st.session_state["df"])
    st.session_state["log"].append(label)
    st.rerun()


def get_api_key(typed: str) -> str:
    if typed:
        return typed
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    try:
        return st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:
        return ""


def gauge(score: float, start: float):
    color = "#22c55e" if score >= 80 else "#f59e0b" if score >= 50 else "#ef4444"
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=score, delta={"reference": start, "valueformat": ".1f"},
        title={"text": "Data quality score"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, 50], "color": "rgba(239,68,68,.20)"},
                         {"range": [50, 80], "color": "rgba(245,158,11,.20)"},
                         {"range": [80, 100], "color": "rgba(34,197,94,.20)"}]}))
    fig.update_layout(height=290, margin=dict(l=20, r=20, t=60, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def clean_layout(fig, height=330):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


# ------------------------------------------------------------------ header + upload
st.markdown("""
<div class="hero"><h1>🧹 AutoClean</h1>
<p>AI-powered CSV cleaning assistant. Upload your data, see what is wrong, and fix it in one click.</p></div>
""", unsafe_allow_html=True)

col_a, col_b = st.columns([3, 1])
with col_a:
    file = st.file_uploader("Drag and drop a CSV file", type=["csv"], label_visibility="collapsed")
with col_b:
    if st.button("✨ Try sample data", **_STRETCH):
        load(sample_data(), "sample_data.csv")

if file is not None:
    fid = f"{file.name}-{file.size}"
    if st.session_state.get("file_id") != fid:
        try:
            raw = pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            raw = pd.read_csv(file, encoding="latin-1")
        except Exception as e:
            st.error(f"Could not read this file as CSV: {e}")
            st.stop()
        st.session_state["file_id"] = fid
        load(raw, file.name)

if "df" not in st.session_state:
    f1, f2, f3, f4 = st.columns(4)
    for col, title, text in [
        (f1, "🔍 Smart profiling", "Missing values, outliers, duplicates, wrong types and messy text, all detected automatically."),
        (f2, "🛠️ One-click fixes", "Every issue comes with a recommended fix and the reason behind it. Undo anytime."),
        (f3, "📊 Live charts", "Compare distributions before and after cleaning and watch the quality score rise."),
        (f4, "🤖 AI assistant", "Ask Claude about your data in plain language. Only a summary leaves your computer."),
    ]:
        col.markdown(f'<div class="feat"><b>{title}</b><br><span style="opacity:.8">{text}</span></div>',
                     unsafe_allow_html=True)
    st.info("Upload a CSV or press **Try sample data** to begin.")
    st.stop()

# ------------------------------------------------------------------ analysis
df = st.session_state["df"]
orig = st.session_state["original"]
report = profile_dataframe(df)
before = profile_dataframe(orig)
start_score = before["score"]
issues = get_issues(report)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Cleaning log")
    if st.session_state["log"]:
        for i, entry in enumerate(st.session_state["log"], 1):
            st.write(f"{i}. {entry}")
    else:
        st.caption("No fixes applied yet.")
    if st.button("↩️ Undo last step", disabled=not st.session_state["history"], **_STRETCH):
        prev_df, prev_log = st.session_state["history"].pop()
        st.session_state["df"], st.session_state["log"] = prev_df, prev_log
        st.rerun()
    if st.button("🔄 Reset to original", **_STRETCH):
        load(st.session_state["original"].copy(), st.session_state["name"])
        st.rerun()
    st.divider()
    st.download_button("⬇️ Download cleaned CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_data.csv", mime="text/csv", **_STRETCH)
    st.download_button("📝 Download cleaning report",
                       build_report(st.session_state["name"], before, report, st.session_state["log"], issues),
                       file_name="cleaning_report.md", mime="text/markdown", **_STRETCH)
    st.divider()
    with st.expander("🤖 AI settings"):
        typed_key = st.text_input("Anthropic API key", type="password",
                                  help="Or set the ANTHROPIC_API_KEY environment variable.")
        model = st.text_input("Model", value=ai.DEFAULT_MODEL)
        include_sample = st.checkbox("Also send first 5 rows to Claude", value=False,
                                     help="Off by default: only column statistics are sent.")
api_key = get_api_key(typed_key)

# ------------------------------------------------------------------ metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Quality Score", f"{report['score']}/100", delta=round(report["score"] - start_score, 1))
m2.metric("Rows", f"{report['rows']:,}", delta=report["rows"] - before["rows"] or None)
m3.metric("Columns", report["cols"])
m4.metric("Duplicate rows", report["duplicates"])

tab_over, tab_fix, tab_viz, tab_ai, tab_data = st.tabs(
    ["📋 Overview", f"🛠️ Fix issues ({len(issues)})", "📊 Visualize", "🤖 AI assistant", "🗂️ Data"])

# ------------------------------------------------------------------ overview
with tab_over:
    g1, g2 = st.columns([1, 1.3])
    g1.plotly_chart(gauge(report["score"], start_score), **_STRETCH)
    miss = pd.DataFrame(report["columns"])
    miss = miss[miss["missing"] > 0].sort_values("missing_pct")
    with g2:
        if miss.empty:
            st.success("No missing values in any column. ✅")
        else:
            fig = px.bar(miss, x="missing_pct", y="column", orientation="h", text="missing_pct",
                         title="Missing values by column (%)", labels={"missing_pct": "% missing", "column": ""})
            fig.update_traces(marker_color="#7c3aed", texttemplate="%{text}%")
            st.plotly_chart(clean_layout(fig, 290), **_STRETCH)
    st.subheader("Column profile")
    prof = pd.DataFrame(report["columns"])[
        ["column", "dtype", "kind", "missing", "missing_pct", "unique", "skew", "outliers"]]
    st.dataframe(prof, hide_index=True, **_STRETCH)

# ------------------------------------------------------------------ fix issues
with tab_fix:
    if not issues:
        st.success("No issues found. Your data is clean!")
    else:
        top = st.columns([3, 2])
        top[0].caption("Each card shows what is wrong, why the fix is recommended, and lets you pick a method.")
        if top[1].button("✨ Apply all recommended fixes", type="primary", **_STRETCH):
            def _all(d):
                cleaned, _ = apply_all(d)
                return cleaned
            _, applied = apply_all(df)
            if applied:
               apply(_all, f"Applied all recommended fixes ({len(applied)} steps)")
            else:
               st.toast("Nothing left to apply automatically. Remaining items need a manual decision.")
        for i, issue in enumerate(issues):
            with st.container(border=True):
                c1, c2, c3 = st.columns([5, 2.2, 1.1])
                c1.markdown(f"**{issue['icon']} {issue['title']}** "
                            f"<span class='pill pill-{issue['severity']}'>{issue['severity']}</span>",
                            unsafe_allow_html=True)
                c1.caption(issue["reason"])
                method = issue["method"]
                opts = issue["options"]
                if len(opts) > 1:
                    method = c2.selectbox(
                        "Method", opts, index=opts.index(issue["method"]), format_func=lambda m: FRIENDLY.get(m, m),
                        key=f"m_{issue['kind']}_{issue['column']}_{'-'.join(opts)}", label_visibility="collapsed")
                if issue["kind"] == "variants":
                    with c2.popover("See changes"):
                        for a, b in list(issue["mapping"].items())[:15]:
                            st.write(f"`{a}` → `{b}`")
                if c3.button("Apply", key=f"apply_{i}", **_STRETCH):
                    apply(lambda d, iss=issue, m=method: apply_fix(d, iss, m), issue_label(issue, method))

# ------------------------------------------------------------------ visualize
with tab_viz:
    pick = st.selectbox("Choose a column", list(df.columns))
    s = df[pick]
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        fig = go.Figure()
        if pick in orig.columns and pd.api.types.is_numeric_dtype(orig[pick]):
            fig.add_histogram(x=orig[pick], name="Original", opacity=0.55, nbinsx=40, marker_color="#ef4444")
        fig.add_histogram(x=s, name="Cleaned", opacity=0.55, nbinsx=40, marker_color="#22c55e")
        fig.update_layout(barmode="overlay", title=f"Distribution of {pick}: original vs cleaned")
        st.plotly_chart(clean_layout(fig, 360), **_STRETCH)
        st.plotly_chart(clean_layout(px.box(df, x=pick, points="outliers", title=f"Box plot of {pick}"), 200),
                        **_STRETCH)
    elif pd.api.types.is_datetime64_any_dtype(s):
        daily = s.dropna().dt.to_period("M").astype(str).value_counts().sort_index().reset_index()
        daily.columns = [pick, "count"]
        st.plotly_chart(clean_layout(px.bar(daily, x=pick, y="count", title=f"Records per month: {pick}")),
                        **_STRETCH)
    else:
        vc = s.astype(str).value_counts().head(15).reset_index()
        vc.columns = [pick, "count"]
        fig = px.bar(vc, x="count", y=pick, orientation="h", title=f"Top values in {pick}")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(clean_layout(fig, 380), **_STRETCH)
    num = df.select_dtypes("number")
    if num.shape[1] >= 2:
        fig = px.imshow(num.corr(), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                        title="Correlation between numeric columns")
        st.plotly_chart(clean_layout(fig, 380), **_STRETCH)

# ------------------------------------------------------------------ AI assistant
with tab_ai:
    if not api_key:
        st.info("No API key found, so you get the built-in rule-based summary. "
                "Paste an Anthropic API key in the sidebar (🤖 AI settings) to unlock the full Claude assistant.")
    ctx = ai.build_context(df, report, issues, st.session_state["log"], include_sample)
    system = f"{ai.SYSTEM_PROMPT}\n\nDATASET PROFILE (JSON):\n{ctx}"

    st.subheader("Data doctor")
    if st.button("🩺 Analyse my dataset", type="primary"):
        if api_key:
            try:
                with st.spinner("Claude is reading your data profile..."):
                    st.session_state["ai_summary"] = ai.ask(
                        api_key, model, system, [{"role": "user", "content": ai.summary_prompt()}])
            except Exception as e:
                st.session_state["ai_summary"] = None
                st.error(f"AI request failed: {e}")
        else:
            st.session_state["ai_summary"] = ai.offline_summary(report, issues)
    if st.session_state.get("ai_summary"):
        with st.container(border=True):
            st.markdown(st.session_state["ai_summary"])

    st.subheader("Ask about your data")
    for m in st.session_state["chat"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    question = st.chat_input("e.g. Why median and not mean for salary? / Is this data ready for ML?")
    if question:
        st.session_state["chat"].append({"role": "user", "content": question})
        if api_key:
            try:
                with st.spinner("Thinking..."):
                    answer = ai.ask(api_key, model, system, st.session_state["chat"])
            except Exception as e:
                answer = f"AI request failed: {e}"
        else:
            answer = "Add an Anthropic API key in the sidebar (🤖 AI settings) to chat with Claude about your data."
        st.session_state["chat"].append({"role": "assistant", "content": answer})
        st.rerun()

# ------------------------------------------------------------------ data
with tab_data:
    view = st.radio("Show", ["Cleaned data", "Original data"], horizontal=True)
    rows = st.slider("Rows to preview", 5, 200, 20)
    st.dataframe((df if view == "Cleaned data" else orig).head(rows), **_STRETCH)
