"""Customer Segmentation Dashboard (Streamlit) - connected to the trained K-Means model.

Run:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config as cfg
import segmentation as seg

st.set_page_config(page_title="Customer Segmentation", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Styling helpers
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
[data-testid="stSidebar"] {background: #f4f6f9;}
div[data-testid="stMetric"] {background:#fff; border:1px solid #e7e7e7; border-radius:12px;
    padding:14px 18px; box-shadow:0 1px 2px rgba(0,0,0,.04);}
div[data-testid="stMetricLabel"] p {color:#666; font-size:.85rem;}
.chip {display:inline-block; padding:2px 11px; border-radius:999px; font-size:.8rem; font-weight:600;}
.card {border:1px solid #e7e7e7; border-radius:12px; padding:16px 20px; background:#fff;}
.card h3 {margin:0 0 6px 0;}
.muted {color:#666; font-size:.9rem;}
h1, h2, h3 {letter-spacing:-.01em;}
</style>
""", unsafe_allow_html=True)

SLATE = ["#3b4a63", "#8392ad", "#c9d1de", "#5d6f8f"]        # neutral ramp for composition charts
RISK_ICON = {"High": "▲", "Medium": "●", "Low": "▼"}
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def cluster_color(cid: int) -> str:
    return cfg.CLUSTER_COLORS[int(cid) % len(cfg.CLUSTER_COLORS)]


def risk_chip(tier: str) -> str:
    fg = "#0b0b0b" if tier == "Medium" else "#ffffff"
    return (f'<span class="chip" style="background:{cfg.RISK_COLORS[tier]};color:{fg}">'
            f'{RISK_ICON[tier]} {tier} risk</span>')


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=cfg.INK, size=12),
        title=dict(x=0, xanchor="left", font=dict(size=15)),
        legend=dict(title=None, font=dict(color=cfg.INK_SECONDARY)),
        hoverlabel=dict(font_family=FONT),
    )
    fig.update_xaxes(showgrid=False, linecolor=cfg.AXIS, tickfont=dict(color=cfg.INK_SECONDARY),
                     title_font=dict(color=cfg.INK_SECONDARY))
    fig.update_yaxes(gridcolor=cfg.GRID, zeroline=False, tickfont=dict(color=cfg.INK_SECONDARY),
                     title_font=dict(color=cfg.INK_SECONDARY))
    return fig


def plot(fig: go.Figure) -> None:
    """st.plotly_chart across Streamlit versions (width API changed in 1.50)."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def money(v: float) -> str:
    return f"{v:,.0f}"


# --------------------------------------------------------------------------- #
# Model + data loading (cached; refreshed automatically when artifacts change)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_bundle(_stamp):
    return seg.load_bundle(cfg.BUNDLE_PATH)


@st.cache_data(show_spinner=False)
def get_customers(_stamp) -> pd.DataFrame:
    """Customers with cluster labels *recomputed by the trained model*."""
    bundle = get_bundle(_stamp)
    return seg.segment_frame(bundle, pd.read_csv(cfg.SEGMENTED_PATH))


def render_setup() -> None:
    st.title("📊 Customer Segmentation")
    st.warning("No trained model found yet.")
    st.markdown(
        "Create it with **either** of these:\n\n"
        "1. Run the notebook `customer_segmentation_kmeans.ipynb` (last cell saves the model), or\n"
        "2. Run `python train_model.py` in this folder."
    )
    if cfg.DATA_PATH.exists():
        if st.button("Train the model now from data/Churn_Modelling.csv", type="primary"):
            with st.spinner("Training K-Means (choosing k with elbow + silhouette)..."):
                bundle, segmented = seg.run_training(pd.read_csv(cfg.DATA_PATH))
                seg.save_artifacts(bundle, segmented)
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()
    else:
        st.info(f"Put your churn CSV at `{cfg.DATA_PATH.relative_to(cfg.ROOT)}` to enable one-click training.")


if not (cfg.BUNDLE_PATH.exists() and cfg.SEGMENTED_PATH.exists()):
    render_setup()
    st.stop()

STAMP = (cfg.BUNDLE_PATH.stat().st_mtime, cfg.SEGMENTED_PATH.stat().st_mtime)
bundle = get_bundle(STAMP)
df = get_customers(STAMP)

NAMES: dict[int, str] = {int(k): v for k, v in bundle["cluster_names"].items()}
TRAITS: dict[int, list] = {int(k): v for k, v in bundle["cluster_traits"].items()}
CMAP = {NAMES[c]: cluster_color(c) for c in NAMES}
ORDER = [NAMES[c] for c in sorted(NAMES)]
TARGET = bundle["target"]
NUM, BIN, CAT = bundle["num_cols"], bundle["bin_cols"], bundle["cat_cols"]
K = bundle["k"]

# --------------------------------------------------------------------------- #
# Sidebar: navigation + global filters
# --------------------------------------------------------------------------- #
PAGES = ["Overview", "Cluster Explorer", "Churn Risk", "Customer Explorer",
         "Segment Predictor", "Model Insights"]
with st.sidebar:
    st.markdown("## 📊 Segmentation")
    st.caption("K-Means customer segments & churn risk")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown("**Filters**")
    age_lo, age_hi = int(df["Age"].min()), int(df["Age"].max())
    age_range = st.slider("Age", age_lo, age_hi, (age_lo, age_hi))
    geos = sorted(df["Geography"].unique())
    sel_geo = st.multiselect("Geography", geos, default=geos)
    genders = sorted(df["Gender"].unique())
    sel_gender = st.multiselect("Gender", genders, default=genders)
    sel_clusters = st.multiselect("Cluster", ORDER, default=ORDER)
    if page == "Segment Predictor":
        st.caption("Filters apply to the dashboard pages, not to the predictor.")
    st.divider()
    st.caption(f"Model: k = {K} · silhouette {bundle['silhouette']:.2f}  \n"
               f"Trained {bundle['trained_at'].replace('T', ' ')}")

mask = (df["Age"].between(*age_range) & df["Geography"].isin(sel_geo)
        & df["Gender"].isin(sel_gender) & df["ClusterName"].isin(sel_clusters))
fdf = df[mask]
FILTERED_PAGES = {"Overview", "Cluster Explorer", "Churn Risk", "Customer Explorer"}
if page in FILTERED_PAGES and fdf.empty:
    st.title(page)
    st.warning("No customers match the current filters. Widen the filters in the sidebar.")
    st.stop()


# --------------------------------------------------------------------------- #
# Shared chart builders
# --------------------------------------------------------------------------- #
def pca_figure(points: pd.DataFrame, new_point=None, height=500, title="Customer segments (PCA, 2-D)"):
    fig = go.Figure()
    for cid in sorted(points["Cluster"].unique()):
        sub = points[points["Cluster"] == cid]
        fig.add_trace(go.Scattergl(
            x=sub["PC1"], y=sub["PC2"], mode="markers", name=NAMES[cid],
            marker=dict(size=5, color=cluster_color(cid), opacity=0.45),
            customdata=np.c_[sub["Age"], sub["Balance"].round(0), sub["Geography"]],
            hovertemplate="<b>" + NAMES[cid] + "</b><br>Age %{customdata[0]}"
                          "<br>Balance %{customdata[1]:,.0f}<br>%{customdata[2]}<extra></extra>"))
    centers = bundle["pca"].transform(bundle["kmeans"].cluster_centers_)
    shown = sorted(points["Cluster"].unique())
    fig.add_trace(go.Scatter(
        x=centers[shown, 0], y=centers[shown, 1], mode="markers+text", name="Centroids",
        text=[f"C{c}" for c in shown], textposition="top right", textfont=dict(color=cfg.INK, size=13),
        marker=dict(symbol="star", size=18, color="white", line=dict(color=cfg.INK, width=1.5)),
        hovertemplate="Centroid %{text}<extra></extra>"))
    if new_point is not None:
        fig.add_trace(go.Scatter(
            x=[new_point[0]], y=[new_point[1]], mode="markers", name="This customer",
            marker=dict(symbol="diamond", size=17, color=cfg.INK, line=dict(color="white", width=2.5))))
    ev = bundle["pca_variance"]
    fig.update_layout(title=title, xaxis_title=f"PC1 ({ev[0]:.1%} of variance)",
                      yaxis_title=f"PC2 ({ev[1]:.1%} of variance)")
    fig.update_xaxes(showgrid=True, gridcolor=cfg.GRID, zeroline=False)
    return style(fig, height)


def sample_points(frame: pd.DataFrame, n: int = 4000) -> pd.DataFrame:
    return frame.sample(n, random_state=1) if len(frame) > n else frame


def composition_chart(frame: pd.DataFrame, col: str) -> go.Figure:
    ct = (pd.crosstab(frame["ClusterName"], frame[col], normalize="index") * 100).reset_index()
    long = ct.melt(id_vars="ClusterName", var_name=col, value_name="pct")
    fig = px.bar(long, x="ClusterName", y="pct", color=col, text=long["pct"].round(0).astype(int).astype(str) + "%",
                 category_orders={"ClusterName": [n for n in ORDER if n in set(long["ClusterName"])]},
                 color_discrete_sequence=SLATE, title=f"{col} mix per cluster",
                 labels={"pct": "% of cluster", "ClusterName": ""})
    fig.update_traces(textposition="inside", marker_line_color="white", marker_line_width=2,
                      textfont=dict(color="white", size=11))
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.25))
    return style(fig, 360)


# =========================================================================== #
# PAGES
# =========================================================================== #
def page_overview() -> None:
    st.title("Customer Segmentation Overview")
    st.caption(f"{len(fdf):,} of {len(df):,} customers match the current filters")

    overall = fdf[TARGET].mean()
    prof = seg.build_profile(fdf, fdf["Cluster"], NUM, BIN, CAT, TARGET)
    riskiest = prof["Churn rate"].idxmax()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{len(fdf):,}")
    shown_k = fdf["Cluster"].nunique()
    c2.metric("Number of clusters", f"{shown_k}" if shown_k == K else f"{shown_k} of {K}")
    c3.metric("Overall churn rate", f"{overall:.1%}")
    c4.metric("Highest-risk segment", f"C{riskiest}", help=NAMES[riskiest])
    c4.caption(f"{prof.loc[riskiest, 'Churn rate']:.1%} churn")

    left, right = st.columns([1.1, 1])
    with left:
        counts = fdf.groupby("ClusterName").size().reindex([n for n in ORDER if n in set(fdf["ClusterName"])])
        tab_bar, tab_donut = st.tabs(["Bar", "Donut"])
        with tab_bar:
            fig = px.bar(x=counts.values, y=counts.index, orientation="h", color=counts.index,
                         color_discrete_map=CMAP, text=[f"{v:,} ({v / len(fdf):.0%})" for v in counts.values],
                         title="Customers per cluster", labels={"x": "Customers", "y": ""})
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(showlegend=False, yaxis=dict(autorange="reversed"))
            plot(style(fig, 360))
        with tab_donut:
            fig = px.pie(names=counts.index, values=counts.values, hole=0.55, color=counts.index,
                         color_discrete_map=CMAP, title="Customer share by cluster")
            fig.update_traces(textinfo="percent", marker_line_color="white", marker_line_width=2)
            plot(style(fig, 360))
    with right:
        geo = composition_chart(fdf, "Geography")
        plot(geo)

    left, right = st.columns(2)
    with left:
        fig = px.box(fdf, x="ClusterName", y="Age", color="ClusterName", color_discrete_map=CMAP,
                     category_orders={"ClusterName": [n for n in ORDER if n in set(fdf["ClusterName"])]},
                     title="Age distribution by cluster", labels={"ClusterName": ""})
        fig.update_layout(showlegend=False)
        plot(style(fig, 400))
    with right:
        plot(pca_figure(sample_points(fdf), height=400))


def page_explorer() -> None:
    st.title("Cluster Explorer")
    present = [n for n in ORDER if n in set(fdf["ClusterName"])]
    choice = st.selectbox("Choose a cluster", present)
    cid = next(c for c, n in NAMES.items() if n == choice)
    sub = fdf[fdf["Cluster"] == cid]
    overall = fdf[TARGET].mean()
    rate = sub[TARGET].mean()
    tier = seg.risk_tier(rate, overall)

    st.markdown(
        f'<div class="card"><h3 style="color:{cluster_color(cid)}">{choice}</h3>'
        f'{risk_chip(tier)} &nbsp; <span class="muted">{len(sub):,} customers · '
        f'{len(sub) / len(fdf):.1%} of the current selection</span></div>', unsafe_allow_html=True)
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(sub):,}")
    c2.metric("Churn rate", f"{rate:.1%}", delta=f"{(rate - overall) * 100:+.1f} pp vs all", delta_color="inverse")
    c3.metric("Avg age", f"{sub['Age'].mean():.1f}", delta=f"{sub['Age'].mean() - fdf['Age'].mean():+.1f} yrs vs all", delta_color="off")
    c4.metric("Avg balance", money(sub["Balance"].mean()),
              delta=f"{sub['Balance'].mean() - fdf['Balance'].mean():+,.0f} vs all", delta_color="off")

    left, right = st.columns([1.15, 1])
    with left:
        z = seg.standardized_profile(fdf, fdf["Cluster"], NUM, BIN, CAT).loc[cid].dropna()
        z = z.sort_values()
        fig = go.Figure(go.Bar(
            x=z.values, y=[i.replace("=", ": ") for i in z.index], orientation="h",
            marker_color=[cfg.CLUSTER_COLORS[0] if v >= 0 else cfg.CLUSTER_COLORS[7] for v in z.values],
            text=[f"{v:+.1f}" for v in z.values], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:+.2f} σ<extra></extra>"))
        fig.update_layout(title="How this cluster differs from all customers",
                          xaxis_title="Standard deviations vs overall (blue = above, red = below)")
        fig.add_vline(x=0, line_color=cfg.AXIS)
        plot(style(fig, 440))
    with right:
        rows = []
        for col in NUM + BIN:
            a, b = sub[col].mean(), fdf[col].mean()
            fmt = (lambda v: f"{v:.0%}") if col in BIN else (money if col in ("Balance", "EstimatedSalary") else (lambda v: f"{v:.1f}"))
            rows.append({"Feature": col, "This cluster": fmt(a), "All customers": fmt(b),
                         "Difference": f"{(a - b) / b:+.0%}" if b else "-"})
        st.markdown("**Averages vs all customers**")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown("**Suggested actions**")
        for a in seg.recommend_actions(TRAITS[cid], tier):
            st.markdown(f"- {a}")

    cols = st.columns(len(CAT))
    for col_st, cat in zip(cols, CAT):
        mix = pd.DataFrame({
            "This cluster": sub[cat].value_counts(normalize=True),
            "All customers": fdf[cat].value_counts(normalize=True)}).fillna(0).reset_index()
        mix = mix.rename(columns={mix.columns[0]: cat}).melt(id_vars=cat, var_name="Group", value_name="share")
        fig = px.bar(mix, x=cat, y="share", color="Group", barmode="group",
                     color_discrete_map={"This cluster": cluster_color(cid), "All customers": cfg.NEUTRAL},
                     title=f"{cat} composition", labels={"share": "Share"})
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(legend=dict(orientation="h", y=-0.25))
        with col_st:
            plot(style(fig, 330))

    with st.expander("Compare all clusters side by side"):
        prof = seg.build_profile(fdf, fdf["Cluster"], NUM, BIN, CAT, TARGET)
        view = prof.copy()
        view.insert(0, "Cluster", [NAMES[c] for c in view.index])
        view["Churn rate"] = (view["Churn rate"] * 100).round(1)
        view["Share %"] = view["Share %"].round(1)
        st.dataframe(view.drop(columns=[c for c in view.columns if c.endswith(" %") and c != "Share %"]).round(2),
                     hide_index=True)


def page_churn() -> None:
    st.title("Churn Risk by Segment")
    overall = fdf[TARGET].mean()
    prof = seg.build_profile(fdf, fdf["Cluster"], NUM, BIN, CAT, TARGET)
    prof = prof.sort_values("Churn rate", ascending=False)
    st.caption(f"Risk tiers are relative to the current selection's churn rate ({overall:.1%}): "
               "High ≥ 1.25x, Low ≤ 0.75x.")

    left, right = st.columns(2)
    with left:
        labels = [NAMES[c] for c in prof.index]
        fig = go.Figure(go.Bar(
            x=labels, y=prof["Churn rate"], marker_color=[cluster_color(c) for c in prof.index],
            text=[f"{r:.1%}" for r in prof["Churn rate"]], textposition="outside", cliponaxis=False,
            customdata=np.c_[prof["Customers"], prof["Churners"]],
            hovertemplate="<b>%{x}</b><br>Churn %{y:.1%}<br>%{customdata[0]:,} customers · "
                          "%{customdata[1]:,} churned<extra></extra>"))
        fig.add_hline(y=overall, line_dash="dash", line_color=cfg.INK_SECONDARY,
                      annotation_text=f"overall {overall:.1%}", annotation_position="top right")
        fig.update_yaxes(tickformat=".0%", range=[0, prof["Churn rate"].max() * 1.25])
        fig.update_layout(title="Churn rate per cluster", showlegend=False)
        plot(style(fig, 400))
    with right:
        share_c = prof["Share %"]
        share_ch = prof["Churners"] / max(prof["Churners"].sum(), 1) * 100
        fig = go.Figure()
        fig.add_bar(name="% of customers", x=[NAMES[c] for c in prof.index], y=share_c, marker_color=cfg.NEUTRAL)
        fig.add_bar(name="% of churners", x=[NAMES[c] for c in prof.index], y=share_ch, marker_color=cfg.CLUSTER_COLORS[7])
        fig.update_layout(barmode="group", title="Where do the churners come from?", yaxis_title="%",
                          legend=dict(orientation="h", y=-0.3))
        plot(style(fig, 400))

    st.markdown("#### Segment risk table")
    tbl = pd.DataFrame({
        "Segment": [NAMES[c] for c in prof.index],
        "Customers": prof["Customers"].values,
        "Churners": prof["Churners"].astype(int).values,
        "Churn rate (%)": (prof["Churn rate"] * 100).round(1).values,
        "Lift (x avg)": prof["Lift"].round(2).values,
        "Risk": [f"{RISK_ICON[t]} {t}" for t in prof["Risk tier"]],
    })
    st.dataframe(tbl, hide_index=True, column_config={
        "Churn rate (%)": st.column_config.ProgressColumn(
            "Churn rate (%)", format="%.1f", min_value=0.0, max_value=float(max(tbl["Churn rate (%)"].max() * 1.1, 1)))})

    st.markdown("#### Drill-down")
    dim = st.selectbox("Break churn down by", ["Geography", "Gender", "Age group", "Number of products", "Active member"])
    work = fdf.copy()
    work["Age group"] = pd.cut(work["Age"], [0, 30, 40, 50, 60, 200], labels=["<30", "30-39", "40-49", "50-59", "60+"])
    work["Number of products"] = work["NumOfProducts"].astype(str)
    work["Active member"] = work["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    piv = work.pivot_table(index="ClusterName", columns=dim, values=TARGET, aggfunc="mean", observed=True)
    cnt = work.pivot_table(index="ClusterName", columns=dim, values=TARGET, aggfunc="count", observed=True)
    piv = piv.where(cnt >= 30)                                  # hide cells with too few customers
    piv = piv.reindex([n for n in ORDER if n in piv.index])
    fig = px.imshow(piv, text_auto=".0%", aspect="auto", color_continuous_scale="Blues", zmin=0,
                    labels=dict(color="Churn rate", x=dim, y=""), title=f"Churn rate by cluster and {dim.lower()}")
    fig.update_layout(coloraxis_colorbar=dict(tickformat=".0%"))
    plot(style(fig, 120 + 60 * len(piv)))
    st.caption("Cells with fewer than 30 customers are left blank.")

    st.markdown("#### Key insights")
    if len(prof) < 2:
        st.info("Select at least two clusters to compare segments.")
    else:
        for line in seg.generate_insights(prof, NAMES, overall):
            st.markdown(f"- {line}")
        high = [c for c in prof.index if prof.loc[c, "Risk tier"] == "High"]
        if high:
            st.markdown("#### High-risk segments - recommended actions")
            for c in high:
                with st.expander(f"{NAMES[c]} · churn {prof.loc[c, 'Churn rate']:.1%}", expanded=True):
                    for a in seg.recommend_actions(TRAITS[c], "High"):
                        st.markdown(f"- {a}")


def page_customers() -> None:
    st.title("Customer Explorer")
    st.caption(f"{len(fdf):,} customers match the filters. Showing the first 1,000 rows.")
    cols = ["ClusterName", "Age", "Geography", "Gender", "CreditScore", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary", TARGET]
    st.dataframe(fdf[cols].head(1000), hide_index=True)
    st.download_button("Download filtered customers (CSV)", fdf[cols + ["Cluster"]].to_csv(index=False).encode(),
                       "filtered_customers.csv", "text/csv")


def page_predict() -> None:
    st.title("Segment Predictor")
    st.caption("Enter a customer's details to see which cluster the trained K-Means model assigns.")
    r, cats = bundle["ranges"], bundle["categories"]

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        credit = c1.number_input("Credit score", int(r["CreditScore"][0]), int(r["CreditScore"][1]), int(r["CreditScore"][2]))
        age = c2.slider("Age", int(r["Age"][0]), int(r["Age"][1]), int(r["Age"][2]))
        tenure = c3.slider("Tenure (years)", int(r["Tenure"][0]), int(r["Tenure"][1]), int(r["Tenure"][2]))
        c1, c2, c3 = st.columns(3)
        balance = c1.number_input("Balance", 0.0, float(r["Balance"][1]) * 2, float(round(r["Balance"][2])), step=1000.0)
        products = c2.selectbox("Number of products", list(range(int(r["NumOfProducts"][0]), int(r["NumOfProducts"][1]) + 1)))
        salary = c3.number_input("Estimated salary", 0.0, float(r["EstimatedSalary"][1]) * 2, float(round(r["EstimatedSalary"][2])), step=1000.0)
        c1, c2, c3, c4 = st.columns(4)
        geography = c1.selectbox("Geography", cats["Geography"])
        gender = c2.selectbox("Gender", cats["Gender"])
        card = c3.selectbox("Has credit card", ["Yes", "No"])
        active = c4.selectbox("Active member", ["Yes", "No"])
        submitted = st.form_submit_button("Predict segment", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "CreditScore": credit, "Age": age, "Tenure": tenure, "Balance": balance,
            "NumOfProducts": products, "EstimatedSalary": salary,
            "HasCrCard": int(card == "Yes"), "IsActiveMember": int(active == "Yes"),
            "Geography": geography, "Gender": gender}])
        labels, dist, coords = seg.predict_segments(bundle, row)
        cid = int(labels[0])
        sims = seg.similarity_scores(dist)[0]
        prow = bundle["profile"].loc[cid]
        tier = prow["Risk tier"]

        left, right = st.columns([1, 1.2])
        with left:
            st.markdown(
                f'<div class="card"><div class="muted">Assigned segment</div>'
                f'<h3 style="color:{cluster_color(cid)};font-size:1.5rem">{NAMES[cid]}</h3>'
                f'{risk_chip(tier)}</div>', unsafe_allow_html=True)
            st.write("")
            m1, m2 = st.columns(2)
            m1.metric("Segment churn rate", f"{prow['Churn rate']:.1%}",
                      delta=f"{(prow['Churn rate'] - bundle['overall_churn']) * 100:+.1f} pp vs all", delta_color="inverse")
            m2.metric("Match strength", f"{sims[cid]:.0%}", help="Inverse-distance share to the assigned centroid.")
            st.markdown("**Suggested actions**")
            for a in seg.recommend_actions(TRAITS[cid], tier):
                st.markdown(f"- {a}")
        with right:
            fig = go.Figure(go.Bar(
                x=[f"C{c}" for c in range(K)], y=sims,
                marker_color=[cluster_color(c) if c == cid else cfg.GRID for c in range(K)],
                marker_line_color=[cluster_color(c) for c in range(K)], marker_line_width=1.5,
                text=[f"{s:.0%}" for s in sims], textposition="outside", cliponaxis=False,
                hovertext=[NAMES[c] for c in range(K)], hovertemplate="%{hovertext}<br>%{y:.1%}<extra></extra>"))
            fig.update_yaxes(tickformat=".0%", range=[0, max(sims) * 1.25])
            fig.update_layout(title="Similarity to each cluster", showlegend=False)
            plot(style(fig, 300))

        pts = sample_points(df)
        plot(pca_figure(pts, new_point=coords[0], height=460, title="Where this customer sits among all customers"))

        cmp_rows = []
        for col in NUM + BIN:
            v, a = float(row[col].iloc[0]), float(prow[col])
            show = (lambda x: f"{x:.0%}") if col in BIN else (money if col in ("Balance", "EstimatedSalary") else (lambda x: f"{x:.1f}"))
            cmp_rows.append({"Feature": col, "This customer": (("Yes" if v else "No") if col in BIN else show(v)),
                             "Segment average": show(a)})
        for col in CAT:
            cmp_rows.append({"Feature": col, "This customer": str(row[col].iloc[0]),
                             "Segment average": f"{prow[f'Top {col}']} ({prow[f'Top {col} %']:.0%})"})
        st.markdown("**This customer vs the segment**")
        st.dataframe(pd.DataFrame(cmp_rows), hide_index=True)

    with st.expander("Batch scoring - upload a CSV of customers"):
        need = NUM + BIN + CAT
        st.caption("Required columns: " + ", ".join(need))
        up = st.file_uploader("CSV file", type="csv")
        if up is not None:
            batch = pd.read_csv(up)
            missing = [c for c in need if c not in batch.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                labels, _, _ = seg.predict_segments(bundle, batch.dropna(subset=need))
                out = batch.dropna(subset=need).copy()
                out["Cluster"] = labels
                out["ClusterName"] = out["Cluster"].map(NAMES)
                out["SegmentRisk"] = out["Cluster"].map(bundle["profile"]["Risk tier"])
                st.dataframe(out.head(500), hide_index=True)
                st.download_button("Download scored customers", out.to_csv(index=False).encode(),
                                   "scored_customers.csv", "text/csv")


def page_model() -> None:
    st.title("Model Insights")
    m = bundle["metrics"]
    rec = bundle["recommendation"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clusters (k)", K)
    c2.metric("Silhouette score", f"{bundle['silhouette']:.3f}")
    c3.metric("Elbow suggests", rec["elbow_k"])
    c4.metric("PCA variance shown", f"{bundle['pca_variance'].sum():.0%}")

    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Scatter(x=m["k"], y=m["inertia"], mode="lines+markers",
                                   line=dict(color=cfg.CLUSTER_COLORS[0], width=2), marker=dict(size=8)))
        fig.add_vline(x=rec["elbow_k"], line_dash="dash", line_color=cfg.INK_SECONDARY,
                      annotation_text=f"elbow k={rec['elbow_k']}")
        fig.update_layout(title="Elbow Method", xaxis_title="Number of clusters (k)", yaxis_title="Inertia")
        plot(style(fig, 360))
    with right:
        fig = go.Figure(go.Scatter(x=m["k"], y=m["silhouette"], mode="lines+markers",
                                   line=dict(color=cfg.CLUSTER_COLORS[1], width=2), marker=dict(size=8)))
        fig.add_vline(x=K, line_dash="dash", line_color=cfg.INK_SECONDARY, annotation_text=f"chosen k={K}")
        fig.update_layout(title="Silhouette Score", xaxis_title="Number of clusters (k)", yaxis_title="Mean silhouette")
        plot(style(fig, 360))

    if bundle["silhouette"] < 0.25:
        st.info("The silhouette score is low (< 0.25): customers overlap heavily in feature space, which is common "
                "for mixed behavioural data. The segments are still useful because their churn rates differ "
                "strongly - judge them by that, not by cluster separation alone.")
    plot(pca_figure(sample_points(df, 6000), height=520))
    st.markdown("**Features used for clustering** (target excluded): "
                f"numerical - {', '.join(NUM)}; binary - {', '.join(BIN)}; categorical - {', '.join(CAT)}.")
    st.dataframe(m.round(3), hide_index=True)


{"Overview": page_overview, "Cluster Explorer": page_explorer, "Churn Risk": page_churn,
 "Customer Explorer": page_customers, "Segment Predictor": page_predict,
 "Model Insights": page_model}[page]()
