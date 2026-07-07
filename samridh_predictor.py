"""
SAMRIDH Startup Success Predictor
===================================
Trains the Random Forest on the SAMRIDH dataset, then lets you interactively
enter a Sector + Technology and get a predicted success probability.

Usage:
    python samridh_predictor.py

Requirements:
    pip install pandas numpy scikit-learn openpyxl
"""

import re, sys, warnings
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# ── File paths ────────────────────────────────────────────────────────────────
COH1_PATH  = "SAMRIDH Coh1.xlsx"
COH2_PATH  = "SAMRIDH Coh2(2).xlsx"
COH1_SHEET = "Main Details "
COH2_SHEET = "Main Sheet"

# ── Canonical labels (displayed to user) ─────────────────────────────────────
SECTORS = [
    "Aerospace & Defense",
    "AgriTech",
    "CleanTech",
    "ConsumerTech",
    "Electronics",
    "EnterpriseTech",
    "FinTech",
    "HealthTech",
    "Logistics",
    "Other",
]

TECHNOLOGIES = [
    "AI/ML",
    "AR/VR",
    "Blockchain",
    "DeepTech",
    "DroneTech",
    "Electronics",
    "IoT",
    "Manufacturing",
    "Robotics",
    "Semiconductor",
    "Other",
]

# ═════════════════════════════════════════════════════════════════════════════
#  DATA LOADING & CLEANING  (identical to samridh_startup_analysis.py)
# ═════════════════════════════════════════════════════════════════════════════

def parse_inr_value(val):
    if val is None:
        return np.nan
    val = str(val).strip()
    junk = {"na","n/a","","- ","nil","startup not responding","not applicable","none","nan"}
    if val.lower() in junk:
        return np.nan
    val = re.sub(r"[₹$,]", "", val).strip()
    sci = re.fullmatch(r"([+-]?\d+\.?\d*)[eE]([+-]?\d+)", val)
    if sci:
        num = float(sci.group(1)) * (10 ** float(sci.group(2)))
        return num / 1e7 if num > 1e5 else num
    m = re.search(r"([+-]?\d[\d,]*\.?\d*)\s*([a-zA-Z.]*)", val)
    if not m:
        return np.nan
    num_str = m.group(1).replace(",","")
    suffix  = m.group(2).lower().rstrip(".")
    try:
        num = float(num_str)
    except ValueError:
        return np.nan
    if suffix in ("cr","crore","crores","c"):  return num
    if suffix in ("l","lac","lacs","lakh","lakhs"): return num / 100
    if suffix in ("k",):                       return num / 1e5
    return num / 1e7 if num > 1e5 else num

def clean_numeric(series):
    return series.apply(parse_inr_value)

def safe_numeric(series):
    def _try(v):
        v = str(v).strip().lower()
        if v in {"na","n/a","","- ","nan","startup not responding","none","nil"}:
            return np.nan
        v = re.sub(r"[,+]", "", v)
        m = re.search(r"[\d.]+", v)
        return float(m.group()) if m else np.nan
    return series.apply(_try)

TECH_MAP = {
    "ai":"AI/ML","artificial intelligence":"AI/ML","ml":"AI/ML","ai/ml":"AI/ML",
    "machine learning":"AI/ML","ai & analytics":"AI/ML","genai":"AI/ML",
    "generative ai":"AI/ML","computer vision":"AI/ML","deep learning":"AI/ML",
    "iot":"IoT","internet of things":"IoT","iot/al/ml, blockchain":"IoT",
    "deeptech":"DeepTech","deep tech":"DeepTech",
    "blockchain":"Blockchain","block chain":"Blockchain",
    "robotics":"Robotics","semiconductor":"Semiconductor",
    "electronics":"Electronics","electronics manufacturing":"Electronics",
    "drone technology":"DroneTech","dronetech":"DroneTech",
    "cloud computing":"Cloud/SaaS","saas":"Cloud/SaaS","b2b saas":"Cloud/SaaS",
    "ar/vr":"AR/VR","ar/vr/xr":"AR/VR",
    "nanotechnology":"Nanotechnology","manufacturing":"Manufacturing",
    "automation":"Automation","telecom":"Telecom","":"Other","nan":"Other","none":"Other",
}

SECTOR_MAP = {
    "healthcare":"HealthTech","health tech":"HealthTech","healthtech":"HealthTech",
    "health care":"HealthTech","medtech":"HealthTech","medical":"HealthTech",
    "pharma":"HealthTech","pharmacology":"HealthTech",
    "agritech":"AgriTech","agri tech":"AgriTech","agri-tech":"AgriTech",
    "agri irrigation e-commerce b2b":"AgriTech","aqua tech":"AgriTech",
    "agritech/ sustainability":"AgriTech",
    "fintech":"FinTech","fin tech":"FinTech",
    "edtech":"EdTech","ed tech":"EdTech","education":"EdTech",
    "logistics":"Logistics","logistic-tech":"Logistics",
    "logistics / supply chain / mobility":"Logistics","supply chain":"Logistics",
    "cleantech":"CleanTech","cleantech, sustainability":"CleanTech",
    "cleantech/ sustainability":"CleanTech","sustainability":"CleanTech",
    "energy":"CleanTech","energy/ battery/ sustainbility":"CleanTech",
    "energy/ cleantech/ sustainbility":"CleanTech","energy, smart metering":"CleanTech",
    "it sector":"EnterpriseTech","b2b saas":"EnterpriseTech","saas":"EnterpriseTech",
    "enterprisetech":"EnterpriseTech","it service":"EnterpriseTech",
    "services":"EnterpriseTech","b2b enterprise saas":"EnterpriseTech",
    "vertical saas, pharma":"EnterpriseTech","saas, creator economy":"EnterpriseTech",
    "semiconductor":"Semiconductor","electronics":"Electronics",
    "defense":"Aerospace & Defense","defence":"Aerospace & Defense",
    "aerospace & defense":"Aerospace & Defense","aerospace":"Aerospace & Defense",
    "consumertech":"ConsumerTech","d2c brand, iot":"ConsumerTech",
    "":"Other","nan":"Other",
}

def normalise_tech(val):
    v = str(val).lower().strip()
    if v in TECH_MAP: return TECH_MAP[v]
    for key, canon in TECH_MAP.items():
        if key and key in v: return canon
    return "Other"

def normalise_sector(val):
    v = str(val).lower().strip()
    if v in SECTOR_MAP: return SECTOR_MAP[v]
    for key, canon in SECTOR_MAP.items():
        if key and key in v: return canon
    return "Other"

def load_cohort1(path, sheet):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))
    header_raw = list(rows[0])
    seen, split_idx = {}, len(header_raw)
    for i, h in enumerate(header_raw):
        if h in seen: split_idx = i; break
        seen[h] = i
    header = [str(h).strip() if h is not None else f"col_{i}"
              for i, h in enumerate(header_raw[:split_idx])]
    data = [list(row[:split_idx]) for row in rows[1:]]
    df = pd.DataFrame(data, columns=header)
    df = df[df["Name of startup"].notna() &
            (df["Name of startup"].astype(str).str.strip() != "") &
            (df["Name of startup"].astype(str).str.strip() != "nan")]
    df = df.rename(columns={
        "Name of startup":"startup_name","Core Tech Used":"tech_raw","Sector":"sector_raw",
        "Current Valuation (as per latest valuation report in Cr.)":"valuation_raw",
        "Total Number of Customers":"customers_raw",
        "Total Employment Generated (Till Date)":"employment_raw",
        "Total Funds Raised (in INR Cr.)":"funds_raised_raw",
        "Revenue in FY 2025-26 (as per provisional balance sheet & GST Returns":"revenue_raw",
        "Number of International Clients (if any)":"intl_clients_raw",
        "Number of Women Co-Founders":"women_cofounders_raw",
        "Total Number of Patents Published":"patents_published_raw",
        "Total Number of Patents Granted":"patents_granted_raw",
    })
    for col in ["valuation_raw","funds_raised_raw","revenue_raw"]:
        if col in df.columns:
            df[col.replace("_raw","")] = clean_numeric(df[col])
        else:
            df[col.replace("_raw","")] = np.nan
    for col, out in [("customers_raw","customers"),("employment_raw","employment"),
                     ("intl_clients_raw","intl_clients"),("women_cofounders_raw","women_cofounders"),
                     ("patents_published_raw","patents_published"),("patents_granted_raw","patents_granted")]:
        df[out] = safe_numeric(df[col]) if col in df.columns else np.nan
    df["is_funded"] = np.nan
    df["cohort"] = 1
    return df

def load_cohort2(path, sheet):
    df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    df = df.dropna(how="all")
    df = df.rename(columns={
        "Startup Name":"startup_name","Technology Used":"tech_raw","Startup Sector":"sector_raw",
        "Current Valuation of the Company (In Cr.)":"valuation",
        "Total no. of customers (Current)":"customers",
        "Employment Generated":"employment",
        "Total Funds Raised":"funds_raised",
        "Revenue in FY 24-25 (In Cr.)":"revenue",
        "Women Co-founder":"women_cofounders",
        "Total no. of Patents Published (Current)":"patents_published",
        "Total no. of Patents Granted (Current)":"patents_granted",
    })
    if "Funded/ Not funded" in df.columns:
        df["is_funded"] = df["Funded/ Not funded"].apply(
            lambda x: 1 if str(x).lower().startswith("funded") else 0)
    else:
        df["is_funded"] = np.nan
    df["intl_clients"] = np.nan
    for col in ["valuation","customers","employment","funds_raised","revenue",
                "women_cofounders","patents_published","patents_granted"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df["cohort"] = 2
    return df

def build_success_score(df):
    metrics = ["valuation","revenue","customers","employment","funds_raised","patents_granted"]
    for m in metrics:
        col = df[m].copy()
        mask = col.notna() & (col > 0)
        ranks = col[mask].rank(pct=True)
        df[f"{m}_score"] = np.nan
        df.loc[mask, f"{m}_score"] = ranks
    score_cols = [f"{m}_score" for m in metrics]
    df["n_metrics"] = df[score_cols].notna().sum(axis=1)
    df["composite_score"] = df[score_cols].mean(axis=1)
    df["success_label"] = np.nan
    valid = df["n_metrics"] >= 2
    df.loc[valid,"success_label"] = (df.loc[valid,"composite_score"] >= 0.5).astype(int)
    return df

def prepare_features(df):
    df = df.copy()
    df["sector"] = df["sector_raw"].apply(normalise_sector)
    df["tech"]   = df["tech_raw"].apply(normalise_tech)
    df = df[df["success_label"].notna()].copy()
    df["success_label"] = df["success_label"].astype(int)
    sector_dummies = pd.get_dummies(df["sector"], prefix="sector")
    tech_dummies   = pd.get_dummies(df["tech"],   prefix="tech")
    X = pd.concat([sector_dummies, tech_dummies], axis=1)
    y = df["success_label"]
    return X, y, df

# ═════════════════════════════════════════════════════════════════════════════
#  MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════════════

def train_model():
    """Load data, build features, train RF, return (model, feature_columns)."""
    print("  Loading Cohort 1 …", end="", flush=True)
    df1 = load_cohort1(COH1_PATH, COH1_SHEET)
    print(f" {len(df1)} startups")

    print("  Loading Cohort 2 …", end="", flush=True)
    df2 = load_cohort2(COH2_PATH, COH2_SHEET)
    print(f" {len(df2)} startups")

    shared = ["startup_name","tech_raw","sector_raw","valuation","customers",
              "employment","funds_raised","revenue","women_cofounders",
              "patents_published","patents_granted","intl_clients","cohort","is_funded"]
    df_all = pd.concat([df1[shared], df2[shared]], ignore_index=True)

    df_all = build_success_score(df_all)
    X, y, df_clean = prepare_features(df_all)

    model = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced", random_state=42,
    )
    model.fit(X, y)

    # Store sector/tech success stats for context
    stats = {}
    for sector, grp in df_clean.groupby("sector"):
        stats[("sector", sector)] = {
            "rate": grp["success_label"].mean(),
            "n": len(grp),
        }
    for tech, grp in df_clean.groupby("tech"):
        stats[("tech", tech)] = {
            "rate": grp["success_label"].mean(),
            "n": len(grp),
        }

    return model, list(X.columns), stats

# ═════════════════════════════════════════════════════════════════════════════
#  PREDICTION FUNCTION  (importable / callable programmatically)
# ═════════════════════════════════════════════════════════════════════════════

def predict(sector: str, technology: str, model, feature_cols: list, stats: dict) -> dict:
    """
    Given a sector and technology string, return a prediction dictionary:
        {
            "sector":            canonical sector name,
            "technology":        canonical technology name,
            "success_prob":      float 0-1 (probability of success),
            "success_score_pct": int   0-100,
            "label":             "Successful" | "Struggling",
            "confidence":        "High" | "Moderate" | "Low",
            "sector_base_rate":  historical success rate for that sector,
            "tech_base_rate":    historical success rate for that technology,
            "sector_n":          number of startups in that sector,
            "tech_n":            number of startups with that technology,
        }
    """
    canon_sector = normalise_sector(sector)
    canon_tech   = normalise_tech(technology)

    # Build a one-row feature vector (all zeros, then set the two flags)
    row = {col: 0 for col in feature_cols}
    s_col = f"sector_{canon_sector}"
    t_col = f"tech_{canon_tech}"
    if s_col in row: row[s_col] = 1
    if t_col in row: row[t_col] = 1

    X_input = pd.DataFrame([row])
    prob = model.predict_proba(X_input)[0]

    # predict_proba returns [P(class=0), P(class=1)]
    prob_success  = float(prob[model.classes_ == 1][0])
    prob_struggle = float(prob[model.classes_ == 0][0])

    label = "Successful" if prob_success >= 0.5 else "Struggling"

    # Confidence based on margin
    margin = abs(prob_success - 0.5)
    if margin >= 0.2:   confidence = "High"
    elif margin >= 0.1: confidence = "Moderate"
    else:               confidence = "Low"

    sector_stat = stats.get(("sector", canon_sector), {"rate": None, "n": 0})
    tech_stat   = stats.get(("tech",   canon_tech),   {"rate": None, "n": 0})

    return {
        "sector":            canon_sector,
        "technology":        canon_tech,
        "success_prob":      round(prob_success, 4),
        "success_score_pct": round(prob_success * 100, 1),
        "label":             label,
        "confidence":        confidence,
        "sector_base_rate":  round(sector_stat["rate"] * 100, 1) if sector_stat["rate"] is not None else "N/A",
        "tech_base_rate":    round(tech_stat["rate"]   * 100, 1) if tech_stat["rate"]   is not None else "N/A",
        "sector_n":          sector_stat["n"],
        "tech_n":            tech_stat["n"],
    }

# ═════════════════════════════════════════════════════════════════════════════
#  PRETTY PRINT
# ═════════════════════════════════════════════════════════════════════════════

def _bar(pct, width=30):
    filled = int(pct / 100 * width)
    return "█" * filled + "░" * (width - filled)

def print_result(r):
    label_color = "✅" if r["label"] == "Successful" else "⚠️"
    print()
    print("┌" + "─" * 54 + "┐")
    print(f"│{'  PREDICTION RESULT':^54}│")
    print("├" + "─" * 54 + "┤")
    print(f"│  Sector      : {r['sector']:<38}│")
    print(f"│  Technology  : {r['technology']:<38}│")
    print("├" + "─" * 54 + "┤")
    score_str = f"{r['success_score_pct']}%"
    print(f"│  Success Score : {score_str:<36}│")
    bar = _bar(r['success_score_pct'])
    print(f"│  {bar}  │")
    print(f"│  Prediction  : {label_color}  {r['label']:<34}│")
    print(f"│  Confidence  : {r['confidence']:<38}│")
    print("├" + "─" * 54 + "┤")
    sr  = f"{r['sector_base_rate']}%  (from {r['sector_n']} startups)" if r['sector_n'] else "N/A"
    tr  = f"{r['tech_base_rate']}%  (from {r['tech_n']} startups)"    if r['tech_n']   else "N/A"
    print(f"│  Sector  base rate  : {sr:<32}│")
    print(f"│  Tech    base rate  : {tr:<32}│")
    print("└" + "─" * 54 + "┘")
    print()

# ═════════════════════════════════════════════════════════════════════════════
#  INTERACTIVE CLI
# ═════════════════════════════════════════════════════════════════════════════

def pick_from_list(prompt, options):
    """Show numbered list and let user pick by number or type the name."""
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        print(f"  {i:>2}. {opt}")
    while True:
        choice = input("\nEnter number or name: ").strip()
        # Try as integer index
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(options):
                return options[idx]
        # Try fuzzy match on name
        lower_choice = choice.lower()
        matches = [o for o in options if lower_choice in o.lower()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print(f"  Ambiguous — did you mean one of: {matches}?")
            continue
        print(f"  Not recognised. Please enter a number (1–{len(options)}) or part of the name.")

def interactive_loop(model, feature_cols, stats):
    print("\n" + "═" * 56)
    print("  SAMRIDH Startup Success Predictor")
    print("  Enter a Sector + Technology → get a Success Score")
    print("═" * 56)
    print("\nType 'quit' at any prompt to exit.\n")

    while True:
        try:
            sector = pick_from_list("Select SECTOR:", SECTORS)
            if sector.lower() == "quit": break

            tech = pick_from_list("Select TECHNOLOGY:", TECHNOLOGIES)
            if tech.lower() == "quit": break

            result = predict(sector, tech, model, feature_cols, stats)
            print_result(result)

            again = input("Predict another? (y/n): ").strip().lower()
            if again not in ("y", "yes"):
                break

        except (KeyboardInterrupt, EOFError):
            break

    print("\nGoodbye!")

# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\nTraining model on SAMRIDH data …")
    model, feature_cols, stats = train_model()
    print("  Model ready.\n")
    interactive_loop(model, feature_cols, stats)
