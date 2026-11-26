"""Core customer-segmentation logic (K-Means) shared by the CLI trainer and the app.

The functions that take explicit column arguments (no hidden globals) are also
embedded verbatim in the notebook, so notebook and app always agree.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as cfg


# =========================================================================== #
# 1. Data preparation
# =========================================================================== #
def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean frame with human-readable categoricals and no ID columns.

    Handles the common case where an earlier notebook step already encoded
    Geography / Gender (one-hot or label-encoded) by restoring readable labels.
    """
    df = df.copy()
    df = df.drop(columns=[c for c in cfg.DROP_COLS if c in df.columns])

    # --- Geography -------------------------------------------------------- #
    geo_dummies = [c for c in df.columns if c.startswith("Geography_")]
    if "Geography" not in df.columns and geo_dummies:
        names = [c.split("_", 1)[1] for c in geo_dummies]
        baseline = "France" if set(names) == {"Germany", "Spain"} else "Other"
        dummies = df[geo_dummies].astype(int)
        label = dummies.idxmax(axis=1).str.split("_", n=1).str[1]
        df["Geography"] = label.where(dummies.sum(axis=1) > 0, baseline)
        df = df.drop(columns=geo_dummies)
    elif "Geography" in df.columns and pd.api.types.is_numeric_dtype(df["Geography"]):
        df["Geography"] = df["Geography"].map({0: "France", 1: "Germany", 2: "Spain"})

    # --- Gender ----------------------------------------------------------- #
    if "Gender" not in df.columns and "Gender_Male" in df.columns:
        df["Gender"] = np.where(df["Gender_Male"].astype(int) == 1, "Male", "Female")
        df = df.drop(columns=["Gender_Male"])
    elif "Gender" in df.columns and pd.api.types.is_numeric_dtype(df["Gender"]):
        df["Gender"] = df["Gender"].map({0: "Female", 1: "Male"})

    required = cfg.NUM_COLS + cfg.BIN_COLS + cfg.CAT_COLS + [cfg.TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}. "
                       f"Edit NUM_COLS / BIN_COLS / CAT_COLS in config.py.")
    return df.dropna(subset=required).reset_index(drop=True)


# =========================================================================== #
# 2. Preprocessing and choosing k
# =========================================================================== #
def build_preprocessor(num_cols, bin_cols, cat_cols) -> ColumnTransformer:
    """Scale numeric features, pass binary flags through, one-hot encode categoricals."""
    return ColumnTransformer([
        ("num", StandardScaler(), list(num_cols)),
        ("bin", "passthrough", list(bin_cols)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat_cols)),
    ])


def evaluate_k(X, k_range=range(2, 11), random_state=42, sample_size=5000) -> pd.DataFrame:
    """Inertia (elbow) and silhouette score for every candidate k."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=min(sample_size, len(X)),
                               random_state=random_state)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


def find_elbow(ks, inertias) -> int:
    """Elbow = point furthest from the straight line joining the first and last points."""
    x = np.asarray(ks, dtype=float)
    y = np.asarray(inertias, dtype=float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    dx, dy = xn[-1] - xn[0], yn[-1] - yn[0]
    dist = np.abs(dy * xn - dx * yn + xn[-1] * yn[0] - yn[-1] * xn[0]) / np.hypot(dx, dy)
    return int(x[np.argmax(dist)])


def recommend_k(metrics: pd.DataFrame, k_min=3, k_max=8) -> dict:
    """Elbow k, best-silhouette k, and the chosen k (best silhouette within [k_min, k_max])."""
    elbow_k = find_elbow(metrics["k"], metrics["inertia"])
    window = metrics[(metrics["k"] >= k_min) & (metrics["k"] <= k_max)]
    sil_k = int(window.loc[window["silhouette"].idxmax(), "k"])
    best_overall = int(metrics.loc[metrics["silhouette"].idxmax(), "k"])
    return {"elbow_k": elbow_k, "silhouette_k": sil_k,
            "best_silhouette_any_k": best_overall, "chosen_k": sil_k}


# =========================================================================== #
# 3. Cluster interpretation (explicit arguments – embedded in the notebook)
# =========================================================================== #
def risk_tier(rate, overall):
    """High: >= 1.25x the overall churn rate; Low: <= 0.75x; otherwise Medium."""
    if rate >= 1.25 * overall:
        return "High"
    if rate <= 0.75 * overall:
        return "Low"
    return "Medium"


def standardized_profile(df, labels, num_cols, bin_cols, cat_cols):
    """Cluster mean minus overall mean, in overall-std units, for every feature.

    Categorical columns are expanded to one indicator per category value
    (e.g. 'Geography=Germany'), so every feature is on the same z-score scale.
    """
    ind = df[list(num_cols) + list(bin_cols)].astype(float).copy()
    for col in cat_cols:
        for value in sorted(df[col].dropna().unique()):
            ind[f"{col}={value}"] = (df[col] == value).astype(float)
    sd = ind.std(ddof=0).replace(0, np.nan)
    cluster_means = ind.groupby(np.asarray(labels)).mean()
    z = (cluster_means - ind.mean()) / sd
    z.index.name = "Cluster"
    return z


def name_clusters(df, labels, num_cols, bin_cols, cat_cols, min_z=0.5, max_traits=2):
    """Auto-generate readable names from the strongest deviations of each cluster.

    Returns (names, traits): names[c] like 'C2 · Older · Inactive'; traits[c] is the
    list of trait labels. A cluster with no deviation >= min_z is 'Mixed profile'.
    """
    pos_neg = {
        "Age": ("Older", "Younger"),
        "Balance": ("High-Balance", "Low-Balance"),
        "CreditScore": ("High-Credit", "Low-Credit"),
        "Tenure": ("Long-Tenure", "Short-Tenure"),
        "NumOfProducts": ("More-Products", "Fewer-Products"),
        "EstimatedSalary": ("High-Salary", "Low-Salary"),
        "HasCrCard": ("Card-Holders", "No-Card"),
        "IsActiveMember": ("Active", "Inactive"),
    }
    z = standardized_profile(df, labels, num_cols, bin_cols, cat_cols)
    names, traits = {}, {}
    for c in z.index:
        candidates = []
        for feat, val in z.loc[c].dropna().items():
            if "=" in feat:                       # categorical indicator: only "over-represented"
                col, value = feat.split("=", 1)
                if val >= min_z:
                    label = (f"{value}-based" if col == "Geography"
                             else f"{value}-majority" if col == "Gender"
                             else f"{col}: {value}")
                    candidates.append((val, label))
            elif abs(val) >= min_z:
                pos, neg = pos_neg.get(feat, (f"High {feat}", f"Low {feat}"))
                candidates.append((abs(val), pos if val > 0 else neg))
        candidates.sort(key=lambda t: -t[0])
        chosen = [label for _, label in candidates[:max_traits]]
        traits[int(c)] = chosen
        names[int(c)] = f"C{int(c)} · " + (" · ".join(chosen) if chosen else "Mixed profile")
    return names, traits


def build_profile(df, labels, num_cols, bin_cols, cat_cols, target):
    """One row per cluster: size, feature means/rates, dominant categories, churn, lift, risk."""
    tmp = df.copy()
    tmp["Cluster"] = np.asarray(labels)
    g = tmp.groupby("Cluster")
    prof = g[list(num_cols)].mean()
    for col in bin_cols:
        prof[col] = g[col].mean()
    for col in cat_cols:
        prof[f"Top {col}"] = g[col].agg(lambda s: s.mode().iat[0])
        prof[f"Top {col} %"] = g[col].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    overall = tmp[target].mean()
    prof.insert(0, "Customers", g.size())
    prof.insert(1, "Share %", prof["Customers"] / len(tmp) * 100)
    prof["Churners"] = g[target].sum()
    prof["Churn rate"] = g[target].mean()
    prof["Lift"] = prof["Churn rate"] / overall if overall > 0 else np.nan
    prof["Risk tier"] = [risk_tier(r, overall) for r in prof["Churn rate"]]
    return prof


def recommend_actions(traits, tier):
    """Rule-based retention actions from a cluster's trait labels and risk tier."""
    t = " ".join(traits).lower()
    actions = []
    if tier == "High":
        actions.append("Priority retention target - assign an owner and track monthly churn.")
    if "inactive" in t:
        actions.append("Run a re-engagement campaign (personalised offers, usage nudges, check-in calls).")
    if "older" in t:
        actions.append("Offer relationship-manager outreach and loyalty / long-term savings benefits.")
    if "high-balance" in t:
        actions.append("Protect high balances: proactive banker contact, premium or rate-match offers.")
    if "more-products" in t and tier != "Low":
        actions.append("Check satisfaction among customers holding more products; simplify bundles and review pricing.")
    if "fewer-products" in t:
        actions.append("Cross-sell a second product to deepen engagement.")
    if "short-tenure" in t:
        actions.append("Strengthen onboarding during the first year.")
    if "-based" in t:
        actions.append("Investigate region-specific drivers (competition, service quality, pricing) and run a local campaign.")
    if not actions:
        actions.append("Maintain satisfaction; good candidates for referral and cross-sell programmes."
                       if tier == "Low" else
                       "Monitor this segment and test light-touch retention offers.")
    return actions


def generate_insights(profile, names, overall):
    """Plain-language business insights from a cluster profile table."""
    p = profile.sort_values("Churn rate", ascending=False)
    top, bottom = p.index[0], p.index[-1]
    total_churners = p["Churners"].sum()
    out = [
        f"Overall churn is {overall:.1%}. Segment churn ranges from "
        f"{p.loc[bottom, 'Churn rate']:.1%} ({names[bottom]}) to "
        f"{p.loc[top, 'Churn rate']:.1%} ({names[top]}), a gap of "
        f"{(p.loc[top, 'Churn rate'] - p.loc[bottom, 'Churn rate']) * 100:.1f} percentage points.",
        f"{names[top]} is the riskiest segment: {p.loc[top, 'Lift']:.1f}x the average churn rate, "
        f"with {p.loc[top, 'Share %']:.1f}% of customers but "
        f"{p.loc[top, 'Churners'] / total_churners:.1%} of all churners.",
    ]
    high = p[p["Risk tier"] == "High"]
    if len(high) > 1:
        out.append(f"{len(high)} high-risk segments together hold {high['Share %'].sum():.1f}% of customers "
                   f"but {high['Churners'].sum() / total_churners:.1%} of churners - focus retention budget here.")
    out.append(f"{names[bottom]} is the most loyal segment ({p.loc[bottom, 'Churn rate']:.1%} churn) - "
               f"protect it and use it as the benchmark for what 'healthy' looks like.")
    return out


# =========================================================================== #
# 4. Training, scoring, persistence
# =========================================================================== #
def run_training(df: pd.DataFrame, k: int | None = None) -> tuple[dict, pd.DataFrame]:
    """Fit preprocessing + K-Means + PCA. Returns (bundle, segmented dataframe)."""
    data = prepare_dataframe(df)
    num, bin_, cat = cfg.NUM_COLS, cfg.BIN_COLS, cfg.CAT_COLS
    features = num + bin_ + cat

    pre = build_preprocessor(num, bin_, cat)
    X = pre.fit_transform(data[features])

    metrics = evaluate_k(X, cfg.K_RANGE, cfg.RANDOM_STATE)
    rec = recommend_k(metrics, cfg.MIN_K_FOR_SEGMENTS, cfg.MAX_K_FOR_SEGMENTS)
    k = int(k or rec["chosen_k"])

    km = KMeans(n_clusters=k, n_init=20, random_state=cfg.RANDOM_STATE).fit(X)
    labels = km.labels_
    pca = PCA(n_components=2, random_state=cfg.RANDOM_STATE).fit(X)

    names, traits = name_clusters(data, labels, num, bin_, cat)
    profile = build_profile(data, labels, num, bin_, cat, cfg.TARGET)
    overall = float(data[cfg.TARGET].mean())

    bundle = {
        "preprocessor": pre, "kmeans": km, "pca": pca, "k": k,
        "num_cols": num, "bin_cols": bin_, "cat_cols": cat, "target": cfg.TARGET,
        "metrics": metrics, "recommendation": rec,
        "cluster_names": names, "cluster_traits": traits,
        "profile": profile, "overall_churn": overall,
        "silhouette": float(silhouette_score(X, labels, sample_size=min(5000, len(X)),
                                             random_state=cfg.RANDOM_STATE)),
        "feature_names": list(pre.get_feature_names_out()),
        "categories": {c: sorted(data[c].dropna().unique().tolist()) for c in cat},
        "ranges": {c: (float(data[c].min()), float(data[c].max()), float(data[c].median()))
                   for c in num},
        "pca_variance": pca.explained_variance_ratio_,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    return bundle, segment_frame(bundle, data)


def predict_segments(bundle: dict, df: pd.DataFrame):
    """Return (labels, distances to every centroid, 2-D PCA coordinates) for new rows."""
    feats = bundle["num_cols"] + bundle["bin_cols"] + bundle["cat_cols"]
    Xt = bundle["preprocessor"].transform(df[feats])
    return bundle["kmeans"].predict(Xt), bundle["kmeans"].transform(Xt), bundle["pca"].transform(Xt)


def segment_frame(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Attach Cluster, ClusterName, PC1, PC2 (computed by the trained model) to df."""
    out = df.drop(columns=["Cluster", "ClusterName", "PC1", "PC2"], errors="ignore").copy()
    labels, _, coords = predict_segments(bundle, out)
    out["Cluster"] = labels
    out["ClusterName"] = out["Cluster"].map(bundle["cluster_names"])
    out["PC1"], out["PC2"] = coords[:, 0], coords[:, 1]
    return out


def similarity_scores(distances: np.ndarray) -> np.ndarray:
    """Inverse-distance share per cluster (rows sum to 1) - how close a customer is to each."""
    inv = 1.0 / (distances + 1e-9)
    return inv / inv.sum(axis=1, keepdims=True)


def save_artifacts(bundle: dict, segmented: pd.DataFrame, out_dir: Path = cfg.ARTIFACT_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "kmeans_bundle.joblib")
    segmented.to_csv(out_dir / "segmented_customers.csv", index=False)


def load_bundle(path: Path = cfg.BUNDLE_PATH) -> dict:
    return joblib.load(path)
