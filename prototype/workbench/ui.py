"""Shared styling and small chart/table helpers for the workbench."""
from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

NAVY, SLATE, LINE = "#1F3A5F", "#475569", "#D5DCE6"
CSS = f"""
<style>
.block-container {{ max-width: 1180px; padding-top: 1.6rem; padding-bottom: 3rem; }}
.mt-hero {{ background: linear-gradient(135deg, {NAVY} 0%, #2F5D8A 100%); color: #FFFFFF; padding: 26px 30px; border-radius: 12px; }}
.mt-hero h1 {{ color: #FFFFFF; font-size: 2rem; margin: 0 0 2px 0; padding: 0; letter-spacing: -0.01em; }}
.mt-hero .sub {{ font-size: 1.02rem; font-weight: 600; color: #DCE8F5; margin-bottom: 10px; }}
.mt-hero p {{ color: #EEF3F9; margin: 0; font-size: 0.96rem; line-height: 1.5; max-width: 900px; }}
.mt-bar {{ background: #FFF7E6; color: #5B3A00; border: 1px solid #F0D9A8; border-radius: 8px; padding: 7px 14px; margin: 0 0 14px 0; font-size: 0.86rem; }}
.mt-flow {{ display: flex; flex-wrap: wrap; align-items: stretch; gap: 6px; margin: 8px 0 4px 0; }}
.mt-step {{ flex: 1 1 130px; background: #F4F7FB; border: 1px solid {LINE}; border-radius: 10px; padding: 9px 12px; color: #1E293B; font-size: 0.86rem; }}
.mt-step b {{ color: {NAVY}; display: block; font-size: 0.88rem; }}
.mt-arrow {{ align-self: center; color: {SLATE}; font-weight: 700; }}
.mt-alert {{ background: #FDECEC; border: 2px solid #B42318; border-left: 8px solid #B42318; color: #5F1111; border-radius: 10px; padding: 14px 18px; }}
.mt-alert h3 {{ color: #8A1111; margin: 0 0 6px 0; font-size: 1.1rem; }}
.mt-calm {{ background: #F1F5F9; border: 1px solid {LINE}; border-left: 8px solid #64748B; color: #1E293B; border-radius: 10px; padding: 14px 18px; }}
.mt-calm h3 {{ color: {NAVY}; margin: 0 0 6px 0; font-size: 1.05rem; }}
.mt-alert p, .mt-calm p {{ margin: 4px 0; line-height: 1.5; }}
.mt-big {{ font-size: 1.7rem; font-weight: 700; color: {NAVY}; line-height: 1.15; }}
.mt-muted {{ color: {SLATE}; font-size: 0.86rem; }}
.mt-chip {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; border: 1px solid; white-space: nowrap; }}
.chip-ml {{ background: #E8F1FB; color: #17406B; border-color: #B7D0EA; }}
.chip-rule {{ background: #FFF4E0; color: #7A4B00; border-color: #F0D29A; }}
.chip-off {{ background: #F1F5F9; color: #475569; border-color: #CBD5E1; }}
.chip-warn {{ background: #FDECEC; color: #8A1111; border-color: #F0B4B4; }}
.chip-ok {{ background: #E7F6EC; color: #11592B; border-color: #A9DDBA; }}
.mt-card {{ background: #FFFFFF; border: 1px solid {LINE}; border-radius: 10px; padding: 12px 14px; height: 100%; }}
.mt-card .v {{ font-size: 1.55rem; font-weight: 700; color: {NAVY}; line-height: 1.15; }}
.mt-card .l {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: {SLATE}; font-weight: 600; }}
.mt-card .n {{ font-size: 0.8rem; color: {SLATE}; margin-top: 2px; }}
.mt-stage {{ background: #F4F7FB; border: 1px solid {LINE}; border-radius: 8px; padding: 8px 12px; margin: 4px 0; color: #1E293B; font-size: 0.9rem; }}
.mt-stage code {{ background: #E5EBF3; }}
table.mt-status {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; color: #1E293B; }}
table.mt-status td, table.mt-status th {{ border-bottom: 1px solid {LINE}; padding: 9px 8px; text-align: left; vertical-align: top; }}
table.mt-status th {{ color: {SLATE}; font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }}
</style>
"""

CHIPS = {"ml": ("chip-ml", "trained ML model"), "rule": ("chip-rule", "rules, not trained"), "off": ("chip-off", "not available"),
         "warn": ("chip-warn", "warning"), "ok": ("chip-ok", "available")}


def chip(kind: str, text: str | None = None) -> str:
    cls, default = CHIPS[kind]
    return f"<span class='mt-chip {cls}'>{html.escape(text or default)}</span>"


def cards(items: list[tuple[str, str, str]]):
    """items: (label, value, note). One column each."""
    cols = st.columns(len(items))
    for col, (label, value, note) in zip(cols, items):
        size = "1.55rem" if len(str(value)) <= 10 else "1.1rem"
        col.markdown(f"<div class='mt-card'><div class='l'>{html.escape(label)}</div><div class='v' style='font-size:{size}'>{html.escape(str(value))}</div>"
                     f"<div class='n'>{html.escape(note)}</div></div>", unsafe_allow_html=True)


def table(rows: list[dict], key_col: str | None = None):
    df = pd.DataFrame(rows)
    if len(df) <= 8 and len(df.columns) <= 9:
        st.table(df.style.hide(axis="index"))  # short tables: fully visible, text wraps
    else:
        st.dataframe(df, hide_index=True, width="stretch")


def bar(data: dict[str, dict], order: list[str] | None = None, title: str = "", color_title: str = "Partition", height: int = 260):
    """Grouped bar chart. data = {series: {category: value}}."""
    rows = [{"category": c, "value": v, "series": s} for s, d in data.items() for c, v in d.items()]
    df = pd.DataFrame(rows)
    ch = alt.Chart(df, title=title).mark_bar().encode(
        x=alt.X("category:N", sort=order, title=None, axis=alt.Axis(labelAngle=-35, labelOverlap=False, labelLimit=120)),
        y=alt.Y("value:Q", title="documents"),
        xOffset=alt.XOffset("series:N", sort=["train", "dev", "eval"]),
        color=alt.Color("series:N", title=color_title, sort=["train", "dev", "eval"], scale=alt.Scale(domain=["train", "dev", "eval"], range=["#B7C9DC", "#5B8DB8", "#1F3A5F"])),
        tooltip=["series", "category", "value"]).properties(height=height)
    st.altair_chart(ch, width="stretch")


def confusion(labels: list[str], matrix: list[list[int]], normalise: bool = True, height: int = 330):
    """Heatmap of a real confusion matrix (rows = true, columns = predicted)."""
    rows = []
    for i, t in enumerate(labels):
        tot = sum(matrix[i]) or 1
        for j, p in enumerate(labels):
            rows.append({"true": t, "predicted": p, "count": matrix[i][j], "share": matrix[i][j] / tot})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(x=alt.X("predicted:N", sort=labels, title="predicted", axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("true:N", sort=labels, title="true"))
    heat = base.mark_rect().encode(color=alt.Color("share:Q" if normalise else "count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                                   tooltip=["true", "predicted", "count", alt.Tooltip("share:Q", format=".1%")])
    txt = base.mark_text(fontSize=11).encode(text=alt.Text("count:Q"), color=alt.condition(
        alt.datum.share > 0.5, alt.value("white"), alt.value("#1E293B")))
    st.altair_chart((heat + txt).properties(height=height), width="stretch")


def pct(x, nd=1):
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def unavailable(what: str, how: str = ""):
    st.warning(f"**{what}: unavailable in this copy of the repository.** " + how)
