"""
SAMRIDH Startup Success Prediction
====================================
Predicts how Sector and Technology Used affect startup success
using a Random Forest Classifier with a composite success score.

Requirements:
    pip install pandas numpy scikit-learn openpyxl matplotlib seaborn

Usage:
    python samridh_startup_analysis.py
"""

import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from openpyxl import load_workbook
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PATHS  (edit if your files are elsewhere)
# ─────────────────────────────────────────────
COH1_PATH = "SAMRIDH Coh1.xlsx"
COH2_PATH = "SAMRIDH Coh2(2).xlsx"
COH1_SHEET = "Main Details "  # note trailing space in actual file
COH2_SHEET = "Main Sheet"


# ══════════════════════════════════════════════
#  SECTION 1 – DATA LOADING & CLEANING
# ══════════════════════════════════════════════

def parse_inr_value(val):
    """
    Convert messy Indian currency strings to a single float (in Crores).
    Returns np.nan for anything that cannot be sensibly parsed.
    
    Examples handled:
        "33.0"          → 33.0
        "Rs. 58 cr"     → 58.0
        "40L" / "40 L"  → 0.4
        "1.1 Cr."       → 1.1
        "3.8E7"         → 0.38   (rupees → crores)
        "1,60,90,00,000"→ 160.9  (raw rupees → crores)
        "NA" / ""       → np.nan
    """
    if val is None:
        return np.nan
    val = str(val).strip()

    # Explicit missing markers
    junk = {"na", "n/a", "", "-", "nil", "startup not responding",
            "not applicable", "none", "nan"}
    if val.lower() in junk:
        return np.nan

    # Remove currency symbols & commas
    val = re.sub(r"[₹$,]", "", val)
    val = val.strip()

    # If there's any text, try to detect unit
    lower = val.lower()

    # Scientific notation like 3.8E7 → assume raw rupees → crores
    sci = re.fullmatch(r"([+-]?\d+\.?\d*)[eE]([+-]?\d+)", val)
    if sci:
        num = float(sci.group(1)) * (10 ** float(sci.group(2)))
        # If > 1_00_000 assume rupees, convert to crores
        return num / 1e7 if num > 1e5 else num

    # Extract numeric part and optional suffix
    m = re.search(r"([+-]?\d[\d,]*\.?\d*)\s*([a-zA-Z.]*)", val)
    if not m:
        return np.nan

    num_str = m.group(1).replace(",", "")
    suffix = m.group(2).lower().rstrip(".")

    try:
        num = float(num_str)
    except ValueError:
        return np.nan

    # Unit conversion → Crores
    if suffix in ("cr", "crore", "crores", "c"):
        return num
    if suffix in ("l", "lac", "lacs", "lakh", "lakhs"):
        return num / 100        # lakhs → crores
    if suffix in ("k",):
        return num / 1e5        # thousands → crores (rupees)
    if suffix == "":
        # Large bare number → assume rupees
        return num / 1e7 if num > 1e5 else num

    return np.nan


def clean_numeric(series):
    """Apply parse_inr_value to a pandas Series."""
    return series.apply(parse_inr_value)


def standardise_text(series):
    """Lowercase, strip, collapse spaces."""
    return (
        series.astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


# ── Technology normalisation map ──────────────────────────────────────────────
# Cohort 1 has very noisy tech labels; map to canonical categories.
TECH_MAP = {
    # AI / ML variants
    "ai": "AI/ML",
    "artificial intelligence": "AI/ML",
    "ml": "AI/ML",
    "ai/ml": "AI/ML",
    "machine learning": "AI/ML",
    "ai & analytics": "AI/ML",
    "genai": "AI/ML",
    "generative ai": "AI/ML",
    "computer vision": "AI/ML",
    "deep learning": "AI/ML",
    # IoT
    "iot": "IoT",
    "internet of things": "IoT",
    "iot/al/ml, blockchain": "IoT",
    "iot enabled": "IoT",
    # DeepTech
    "deeptech": "DeepTech",
    "deep tech": "DeepTech",
    # Blockchain
    "blockchain": "Blockchain",
    "block chain": "Blockchain",
    # Robotics
    "robotics": "Robotics",
    # Semiconductor
    "semiconductor": "Semiconductor",
    # Electronics
    "electronics": "Electronics",
    "electronics manufacturing": "Electronics",
    # Drone
    "drone technology": "DroneTech",
    "dronetech": "DroneTech",
    # Cloud / SaaS
    "cloud computing": "Cloud/SaaS",
    "saas": "Cloud/SaaS",
    "b2b saas": "Cloud/SaaS",
    # AR/VR
    "ar/vr": "AR/VR",
    "ar/vr/xr": "AR/VR",
    # Nanotechnology
    "nanotechnology": "Nanotechnology",
    # Manufacturing
    "manufacturing": "Manufacturing",
    # Automation
    "automation": "Automation",
    # Telecom
    "telecom": "Telecom",
    # Others
    "": "Other",
    "nan": "Other",
    "none": "Other",
}


def normalise_tech(val):
    """Map raw technology string to canonical category."""
    v = str(val).lower().strip()
    if v in TECH_MAP:
        return TECH_MAP[v]
    # partial matches
    for key, canonical in TECH_MAP.items():
        if key and key in v:
            return canonical
    return "Other"


# ── Sector normalisation map ──────────────────────────────────────────────────
SECTOR_MAP = {
    # Healthcare
    "healthcare": "HealthTech",
    "health tech": "HealthTech",
    "healthtech": "HealthTech",
    "health care": "HealthTech",
    "medtech": "HealthTech",
    "medical": "HealthTech",
    "pharma": "HealthTech",
    "pharmacology": "HealthTech",
    # AgriTech
    "agritech": "AgriTech",
    "agri tech": "AgriTech",
    "agri-tech": "AgriTech",
    "agri irrigation e-commerce b2b": "AgriTech",
    "aqua tech": "AgriTech",
    "agritech/ sustainability": "AgriTech",
    # FinTech
    "fintech": "FinTech",
    "fin tech": "FinTech",
    "fintech/": "FinTech",
    # EdTech
    "edtech": "EdTech",
    "ed tech": "EdTech",
    "education": "EdTech",
    # Logistics
    "logistics": "Logistics",
    "logistic-tech": "Logistics",
    "logistics / supply chain / mobility": "Logistics",
    "supply chain": "Logistics",
    # CleanTech
    "cleantech": "CleanTech",
    "cleantech, sustainability": "CleanTech",
    "cleantech/ sustainability": "CleanTech",
    "sustainability": "CleanTech",
    "energy": "CleanTech",
    "energy/ battery/ sustainbility": "CleanTech",
    "energy/ cleantech/ sustainbility": "CleanTech",
    "energy, smart metering": "CleanTech",
    # IT / SaaS / Enterprise
    "it sector": "EnterpriseTech",
    "b2b saas": "EnterpriseTech",
    "saas": "EnterpriseTech",
    "enterprisetech": "EnterpriseTech",
    "it service": "EnterpriseTech",
    "services": "EnterpriseTech",
    "b2b enterprise saas": "EnterpriseTech",
    "vertical saas, pharma": "EnterpriseTech",
    "saas, creator economy": "EnterpriseTech",
    # Semiconductor / Electronics
    "semiconductor": "Semiconductor",
    "electronics": "Electronics",
    # Aerospace & Defense
    "defense": "Aerospace & Defense",
    "defence": "Aerospace & Defense",
    "aerospace & defense": "Aerospace & Defense",
    "aerospace": "Aerospace & Defense",
    # Consumer
    "consumertech": "ConsumerTech",
    "d2c brand, iot": "ConsumerTech",
    # Other
    "": "Other",
    "nan": "Other",
}


def normalise_sector(val):
    """Map raw sector string to canonical category."""
    v = str(val).lower().strip()
    if v in SECTOR_MAP:
        return SECTOR_MAP[v]
    for key, canonical in SECTOR_MAP.items():
        if key and key in v:
            return canonical
    return "Other"


# ─────────────────────────────────────────────────────────────────────────────
def load_cohort1(path, sheet):
    """
    Load Cohort 1 'Main Details' sheet.
    The sheet has duplicated columns (same data repeated side-by-side);
    we take only the first occurrence of each column.
    """
    print(f"\n[Cohort 1] Reading '{sheet}' from {path} …")
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]

    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        raise ValueError("Sheet is empty!")

    # Row 0 is the header; columns are duplicated in second half
    header_raw = list(rows[0])

    # Find the first duplicate to determine the split point
    seen = {}
    split_idx = len(header_raw)
    for i, h in enumerate(header_raw):
        if h in seen:
            split_idx = i
            break
        seen[h] = i

    header = [str(h).strip() if h is not None else f"col_{i}"
              for i, h in enumerate(header_raw[:split_idx])]

    data = [list(row[:split_idx]) for row in rows[1:]]
    df = pd.DataFrame(data, columns=header)

    # Drop rows where startup name is empty
    df = df[df["Name of startup"].notna() &
            (df["Name of startup"].astype(str).str.strip() != "")]
    df = df[df["Name of startup"].astype(str).str.strip() != "nan"]

    print(f"  Raw rows loaded: {len(df)}")

    # ── Rename to unified schema ──────────────────────────────────────────
    df = df.rename(columns={
        "Name of startup": "startup_name",
        "Core Tech Used": "tech_raw",
        "Sector": "sector_raw",
        "Current Valuation (as per latest valuation report in Cr.)": "valuation_raw",
        "Total Number of Customers": "customers_raw",
        "Total Employment Generated (Till Date)": "employment_raw",
        "Total Funds Raised (in INR Cr.)": "funds_raised_raw",
        "Revenue in FY 2025-26 (as per provisional balance sheet & GST Returns": "revenue_raw",
        "Number of International Clients (if any)": "intl_clients_raw",
        "Number of Women Co-Founders": "women_cofounders_raw",
        "Total Number of Patents Published": "patents_published_raw",
        "Total Number of Patents Granted": "patents_granted_raw",
    })

    # Fill missing tech/sector from description if blank
    if "tech_raw" not in df.columns:
        df["tech_raw"] = "Other"
    if "sector_raw" not in df.columns:
        df["sector_raw"] = "Other"

    # ── Parse numeric columns ─────────────────────────────────────────────
    for col in ["valuation_raw", "funds_raised_raw", "revenue_raw"]:
        if col in df.columns:
            df[col.replace("_raw", "")] = clean_numeric(df[col])
        else:
            df[col.replace("_raw", "")] = np.nan

    def safe_numeric(series):
        """Convert to float, treating junk strings as NaN."""
        def _try(v):
            v = str(v).strip().lower()
            if v in {"na", "n/a", "", "-", "nan", "startup not responding",
                     "none", "nil"}:
                return np.nan
            # Remove commas, +, non-numeric suffixes
            v = re.sub(r"[,+]", "", v)
            m = re.search(r"[\d.]+", v)
            return float(m.group()) if m else np.nan
        return series.apply(_try)

    for col, out in [
        ("customers_raw", "customers"),
        ("employment_raw", "employment"),
        ("intl_clients_raw", "intl_clients"),
        ("women_cofounders_raw", "women_cofounders"),
        ("patents_published_raw", "patents_published"),
        ("patents_granted_raw", "patents_granted"),
    ]:
        if col in df.columns:
            df[out] = safe_numeric(df[col])
        else:
            df[out] = np.nan

    df["cohort"] = 1
    return df


# ─────────────────────────────────────────────────────────────────────────────
def load_cohort2(path, sheet):
    """Load Cohort 2 'Main Sheet' — already clean and numeric."""
    print(f"\n[Cohort 2] Reading '{sheet}' from {path} …")
    df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    print(f"  Raw rows loaded: {len(df)}")

    # Drop completely empty rows
    df = df.dropna(how="all")

    # Rename to unified schema
    df = df.rename(columns={
        "Startup Name": "startup_name",
        "Technology Used": "tech_raw",
        "Startup Sector": "sector_raw",
        "Current Valuation of the Company (In Cr.)": "valuation",
        "Total no. of customers (Current)": "customers",
        "Employment Generated": "employment",
        "Total Funds Raised": "funds_raised",
        "Revenue in FY 24-25 (In Cr.)": "revenue",
        "Women Co-founder": "women_cofounders",
        "Total no. of Patents Published (Current)": "patents_published",
        "Total no. of Patents Granted (Current)": "patents_granted",
    })

    # "Funded/ Not funded" → binary
    if "Funded/ Not funded" in df.columns:
        df["is_funded"] = df["Funded/ Not funded"].apply(
            lambda x: 1 if str(x).lower().startswith("funded") else 0
        )
    else:
        df["is_funded"] = np.nan

    # intl_clients is not present in cohort 2 — will be NaN
    df["intl_clients"] = np.nan

    # Ensure numeric
    for col in ["valuation", "customers", "employment",
                "funds_raised", "revenue",
                "women_cofounders", "patents_published", "patents_granted"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    df["cohort"] = 2
    return df


# ══════════════════════════════════════════════
#  SECTION 2 – COMBINE & FEATURE ENGINEERING
# ══════════════════════════════════════════════

def build_success_score(df):
    """
    Derive a composite success score from outcome metrics.
    
    We avoid imputing 0 for missing values.  Instead:
      - Each metric is scored relative to the observed distribution
        (percentile rank among startups that have that metric).
      - Missing metrics are simply excluded from a startup's average
        (the average is computed over available metrics only).
      - Startups with fewer than 2 available metrics are dropped —
        we cannot reliably score them.
    
    Metrics used (all from columns already parsed to float):
        1. valuation       – current valuation (Cr)
        2. revenue         – revenue (Cr)
        3. customers       – customer count
        4. employment      – jobs created
        5. funds_raised    – total funds raised (Cr)
        6. patents_granted – granted patents
    
    Each metric is percentile-ranked (0–1). The composite score is the
    mean of available metric scores. Startups are then labelled:
        1 = "Successful"   (composite score ≥ 0.5  → top 50%)
        0 = "Struggling"   (composite score  < 0.5)
    """
    metrics = ["valuation", "revenue", "customers",
               "employment", "funds_raised", "patents_granted"]

    # Percentile rank each metric (NaNs remain NaN)
    for m in metrics:
        col = df[m].copy()
        mask = col.notna() & (col > 0)   # treat 0 as missing for ranking
        ranks = col[mask].rank(pct=True)
        score_col = f"{m}_score"
        df[score_col] = np.nan
        df.loc[mask, score_col] = ranks

    score_cols = [f"{m}_score" for m in metrics]

    # Count how many metrics are available per startup
    df["n_metrics"] = df[score_cols].notna().sum(axis=1)

    # Composite = mean of available scores
    df["composite_score"] = df[score_cols].mean(axis=1)

    # Label (only for startups with ≥ 2 metrics)
    df["success_label"] = np.nan
    valid = df["n_metrics"] >= 2
    df.loc[valid, "success_label"] = (
        df.loc[valid, "composite_score"] >= 0.5
    ).astype(int)

    n_valid = valid.sum()
    n_dropped = (~valid).sum()
    print(f"\n[Success Score]")
    print(f"  Startups with ≥ 2 metrics (usable):  {n_valid}")
    print(f"  Startups with < 2 metrics (dropped):  {n_dropped}")
    print(f"  Successful (label=1): "
          f"{df.loc[valid,'success_label'].sum():.0f}")
    print(f"  Struggling (label=0): "
          f"{(df.loc[valid,'success_label']==0).sum():.0f}")
    return df


def prepare_features(df):
    """
    Final feature preparation:
      - Normalise sector and technology strings
      - One-hot encode them
      - Return feature matrix X and label vector y
    """
    df = df.copy()
    df["sector"] = df["sector_raw"].apply(normalise_sector)
    df["tech"] = df["tech_raw"].apply(normalise_tech)

    # Drop rows without a valid label
    df = df[df["success_label"].notna()].copy()
    df["success_label"] = df["success_label"].astype(int)

    print(f"\n[Feature Prep] Usable rows after dropping unlabelled: {len(df)}")
    print(f"  Unique sectors: {sorted(df['sector'].unique())}")
    print(f"  Unique technologies: {sorted(df['tech'].unique())}")

    # One-hot encode sector and technology
    sector_dummies = pd.get_dummies(df["sector"], prefix="sector")
    tech_dummies = pd.get_dummies(df["tech"], prefix="tech")

    X = pd.concat([sector_dummies, tech_dummies], axis=1)
    y = df["success_label"]

    return X, y, df


# ══════════════════════════════════════════════
#  SECTION 3 – MODEL: RANDOM FOREST
# ══════════════════════════════════════════════
"""
WHY RANDOM FOREST?
─────────────────────────────────────────────────────────────────────────────
Our features (Sector, Technology) are entirely categorical after one-hot
encoding. Random Forest is the best choice here because:

1. HANDLES CATEGORICAL DATA WELL
   Decision trees split on binary feature presence (is sector HealthTech?),
   which is exactly what one-hot encoded categories produce.

2. ROBUST TO SMALL DATASETS
   With ~200–300 usable samples, over-fitting is a real risk. Random Forest
   mitigates this by averaging across many trees trained on random subsets
   (bagging + feature subsampling).

3. FEATURE IMPORTANCE BUILT-IN
   It directly computes how much each sector/technology contributed to
   predictive accuracy, which is the core question you are asking.

4. NO DISTRIBUTIONAL ASSUMPTIONS
   Unlike logistic regression, it makes no assumption about how features
   relate to the outcome — useful when the relationship is non-linear.

5. INTERPRETABLE ENOUGH
   Feature importances can be visualised and explained to stakeholders
   without requiring ML expertise.

HOW IT WORKS:
─────────────────────────────────────────────────────────────────────────────
  Step 1 – Bootstrap: Draw N random samples (with replacement) from the data.
  Step 2 – Build a decision tree on that bootstrap sample.
           At each split, consider only a random subset of features (√p).
  Step 3 – Repeat Steps 1–2 to grow T=200 trees.
  Step 4 – Predict: Each tree votes for Successful/Struggling.
           Final prediction = majority vote.
  Step 5 – Feature importance = average reduction in Gini impurity
           each feature causes across all trees and all splits.

The result is a prediction for each startup AND a ranked list of which
sectors/technologies most strongly predict success.
"""


def train_and_evaluate(X, y):
    """Train Random Forest and evaluate with stratified 5-fold CV."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,       # trees grow until pure leaves
        min_samples_leaf=2,   # prevents tiny overfitted leaves
        max_features="sqrt",  # classic RF setting
        class_weight="balanced",  # handles class imbalance
        random_state=42,
    )

    # Stratified K-Fold keeps class ratio in each fold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv,
                                scoring="f1_weighted", n_jobs=-1)

    print("\n[Model] 5-Fold Stratified CV Results")
    print(f"  F1 (weighted) per fold: "
          f"{[f'{s:.3f}' for s in cv_scores]}")
    print(f"  Mean F1: {cv_scores.mean():.3f}  ±  {cv_scores.std():.3f}")

    # Final fit on all data (for feature importance)
    model.fit(X, y)
    y_pred = model.predict(X)

    print("\n[Model] Classification Report (full-data fit)")
    print(classification_report(y, y_pred,
                                target_names=["Struggling", "Successful"]))
    return model, y_pred, cv_scores


# ══════════════════════════════════════════════
#  SECTION 4 – VISUALISATIONS
# ══════════════════════════════════════════════

def plot_results(model, X, y, y_pred, df_clean, cv_scores):
    """Generate a 2×3 summary figure."""
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        "SAMRIDH Startup Success Prediction\n"
        "How Sector & Technology Affect Startup Outcomes",
        fontsize=16, fontweight="bold", y=0.98,
    )
    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.45, wspace=0.4)

    palette = {"Successful": "#2ecc71", "Struggling": "#e74c3c"}

    # ── 1. Feature Importances ────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=True)
    # Colour by type
    colors = [
        "#3498db" if c.startswith("sector_") else "#e67e22"
        for c in importances.index
    ]
    labels = [c.replace("sector_", "").replace("tech_", "")
              for c in importances.index]
    bars = ax1.barh(labels, importances.values, color=colors)
    ax1.set_xlabel("Feature Importance (Mean Gini Decrease)", fontsize=11)
    ax1.set_title("Feature Importances: Sector (blue) vs Technology (orange)",
                  fontsize=12, fontweight="bold")
    ax1.set_xlim(0, importances.max() * 1.15)
    for bar, val in zip(bars, importances.values):
        ax1.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=8)

    # ── 2. Confusion Matrix ───────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    cm = confusion_matrix(y, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Struggling", "Successful"],
    )
    disp.plot(ax=ax2, colorbar=False, cmap="Blues")
    ax2.set_title("Confusion Matrix\n(Full-data fit)", fontsize=12,
                  fontweight="bold")

    # ── 3. Success rate by Sector ─────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    sector_df = df_clean[df_clean["success_label"].notna()].copy()
    sector_df["label_str"] = sector_df["success_label"].map(
        {1: "Successful", 0: "Struggling"}
    )
    sector_success = (
        sector_df.groupby("sector")["success_label"]
        .agg(["sum", "count"])
        .assign(success_rate=lambda d: d["sum"] / d["count"] * 100)
        .sort_values("success_rate", ascending=False)
    )
    colors3 = plt.cm.RdYlGn(
        np.linspace(0.2, 0.85, len(sector_success))
    )[::-1]
    bars3 = ax3.bar(sector_success.index, sector_success["success_rate"],
                    color=colors3, edgecolor="white")
    ax3.set_title("Success Rate by Sector (%)", fontsize=12,
                  fontweight="bold")
    ax3.set_ylabel("% Successful")
    ax3.set_ylim(0, 115)
    ax3.tick_params(axis="x", rotation=45)
    for bar, (_, row) in zip(bars3, sector_success.iterrows()):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 2,
                 f"{row['success_rate']:.0f}%\n(n={int(row['count'])})",
                 ha="center", va="bottom", fontsize=7.5)

    # ── 4. Success rate by Technology ────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    tech_success = (
        sector_df.groupby("tech")["success_label"]
        .agg(["sum", "count"])
        .assign(success_rate=lambda d: d["sum"] / d["count"] * 100)
        .sort_values("success_rate", ascending=False)
    )
    colors4 = plt.cm.RdYlGn(
        np.linspace(0.2, 0.85, len(tech_success))
    )[::-1]
    bars4 = ax4.bar(tech_success.index, tech_success["success_rate"],
                    color=colors4, edgecolor="white")
    ax4.set_title("Success Rate by Technology (%)", fontsize=12,
                  fontweight="bold")
    ax4.set_ylabel("% Successful")
    ax4.set_ylim(0, 115)
    ax4.tick_params(axis="x", rotation=45)
    for bar, (_, row) in zip(bars4, tech_success.iterrows()):
        ax4.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 2,
                 f"{row['success_rate']:.0f}%\n(n={int(row['count'])})",
                 ha="center", va="bottom", fontsize=7.5)

    # ── 5. CV Score Distribution ──────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    fold_labels = [f"Fold {i+1}" for i in range(len(cv_scores))]
    bar_colors = [
        "#2ecc71" if s >= 0.6 else "#e67e22" if s >= 0.5 else "#e74c3c"
        for s in cv_scores
    ]
    ax5.bar(fold_labels, cv_scores, color=bar_colors, edgecolor="white")
    ax5.axhline(cv_scores.mean(), color="navy", linestyle="--", linewidth=1.5,
                label=f"Mean = {cv_scores.mean():.3f}")
    ax5.set_ylim(0, 1)
    ax5.set_title("Cross-Validation F1 Scores\n(5-Fold Stratified)",
                  fontsize=12, fontweight="bold")
    ax5.set_ylabel("Weighted F1 Score")
    ax5.legend(fontsize=10)
    for bar, score in zip(ax5.patches, cv_scores):
        ax5.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.02,
                 f"{score:.3f}", ha="center", va="bottom", fontsize=10)

    plt.savefig("samridh_results.png", dpi=150, bbox_inches="tight")
    print("\n[Plot] Saved → samridh_results.png")
    plt.show()


def print_summary_table(model, X, df_clean):
    """Print ranked feature importance table."""
    importances = pd.Series(
        model.feature_importances_, index=X.columns
    ).sort_values(ascending=False)

    print("\n" + "═" * 60)
    print(" FEATURE IMPORTANCE RANKING")
    print("═" * 60)
    print(f"{'Rank':<5} {'Feature':<35} {'Importance':>12}")
    print("-" * 60)
    for rank, (feat, imp) in enumerate(importances.items(), 1):
        ftype = "Sector" if feat.startswith("sector_") else "Technology"
        name = feat.replace("sector_", "").replace("tech_", "")
        print(f"{rank:<5} {ftype}: {name:<28} {imp:>12.4f}")
    print("═" * 60)

    print("\n" + "═" * 60)
    print(" SUCCESS RATE BY SECTOR")
    print("═" * 60)
    valid = df_clean[df_clean["success_label"].notna()].copy()
    for sector, grp in valid.groupby("sector"):
        rate = grp["success_label"].mean() * 100
        n = len(grp)
        bar = "█" * int(rate / 5)
        print(f"  {sector:<25} {bar:<20} {rate:5.1f}%  (n={n})")

    print("\n" + "═" * 60)
    print(" SUCCESS RATE BY TECHNOLOGY")
    print("═" * 60)
    for tech, grp in valid.groupby("tech"):
        rate = grp["success_label"].mean() * 100
        n = len(grp)
        bar = "█" * int(rate / 5)
        print(f"  {tech:<25} {bar:<20} {rate:5.1f}%  (n={n})")


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  SAMRIDH STARTUP SUCCESS PREDICTION PIPELINE")
    print("=" * 60)

    # 1. Load data
    df1 = load_cohort1(COH1_PATH, COH1_SHEET)
    df2 = load_cohort2(COH2_PATH, COH2_SHEET)

    # 2. Align columns and combine
    shared_cols = [
        "startup_name", "tech_raw", "sector_raw",
        "valuation", "customers", "employment",
        "funds_raised", "revenue",
        "women_cofounders", "patents_published", "patents_granted",
        "intl_clients", "cohort",
    ]
    # Add is_funded to cohort 1 (unknown)
    df1["is_funded"] = np.nan

    df_all = pd.concat(
        [df1[shared_cols + ["is_funded"]],
         df2[shared_cols + ["is_funded"]]],
        ignore_index=True,
    )
    print(f"\n[Combined] Total startups: {len(df_all)}")

    # 3. Build success score (no zero-imputation)
    df_all = build_success_score(df_all)

    # 4. Prepare features
    X, y, df_clean = prepare_features(df_all)

    # 5. Train and evaluate Random Forest
    model, y_pred, cv_scores = train_and_evaluate(X, y)

    # 6. Visualise
    plot_results(model, X, y, y_pred, df_clean, cv_scores)

    # 7. Print summary tables
    print_summary_table(model, X, df_clean)

    # 8. Save cleaned data + predictions
    df_clean["predicted_label"] = model.predict(X)
    df_clean["predicted_prob_success"] = model.predict_proba(X)[:, 1].round(3)
    out_cols = [
        "startup_name", "cohort", "sector", "tech",
        "composite_score", "success_label",
        "predicted_label", "predicted_prob_success",
        "valuation", "revenue", "customers", "employment", "funds_raised",
    ]
    df_clean[out_cols].to_csv("samridh_predictions.csv", index=False)
    print("\n[Output] Predictions saved → samridh_predictions.csv")
    print("\nDone! ✓")


if __name__ == "__main__":
    main()
