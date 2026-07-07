# SAMRIDH Startup Success Prediction

A machine learning project that analyses how **sector** and **technology** affect the success of startups funded by MeitY (Ministry of Electronics and Information Technology, Government of India) through the SAMRIDH accelerator programme.

---

## Overview

The SAMRIDH (Startup Accelerators of MeitY for Product Innovation, Development and Growth) programme funds startups across two cohorts. This project:

1. Cleans and standardises raw startup data from both cohorts (373 startups total)
2. Derives a **composite success score** from 6 outcome metrics without imputing missing values
3. Trains a **Random Forest Classifier** to predict startup success based on sector and technology
4. Optimises metric weights to improve model performance by **33.4%** over equal weighting
5. Provides an **interactive predictor** — input any sector + technology, get a success probability

---

## Project Structure

```
SAMRIDH/
│
├── samridh_startup_analysis.py   # Full ML pipeline: cleaning, training, evaluation, plots
├── samridh_predictor.py          # Interactive success predictor (input sector + tech)
│
├── SAMRIDH_Coh1.xlsx             # Raw Cohort 1 data (not included — add your own)
├── SAMRIDH_Coh2_2_.xlsx          # Raw Cohort 2 data (not included — add your own)
│
├── outputs/
│   ├── SAMRIDH_Cohort1_Cleaned.xlsx        # Cleaned Cohort 1 (175 startups)
│   ├── SAMRIDH_Cohort2_Cleaned.xlsx        # Cleaned Cohort 2 (198 startups)
│   ├── SAMRIDH_Combined_Cleaned.xlsx       # All 373 startups merged
│   ├── SAMRIDH_Model_Training_Data.xlsx    # Exact 197 rows used to train the model
│   └── samridh_predictions.csv            # Per-startup predictions and scores
│
├── requirements.txt
└── README.md
```

---

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/samridh-startup-prediction.git
cd samridh-startup-prediction
```

**2. (Recommended) Create a virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add your data files**

Place the raw Excel files in the project root:
```
SAMRIDH_Coh1.xlsx
SAMRIDH_Coh2_2_.xlsx
```

---

## Usage

### Full Analysis (cleaning + training + plots)
```bash
python samridh_startup_analysis.py
```
Outputs:
- `samridh_results.png` — feature importance chart, confusion matrix, success rates by sector/tech, CV scores
- `samridh_predictions.csv` — every startup with its predicted label and success probability

### Interactive Predictor
```bash
python samridh_predictor.py
```
Select a sector and technology from the menu — the model returns a success score, prediction, confidence level, and historical base rates.

### Use the predictor programmatically
```python
from samridh_predictor import train_model, predict

model, feature_cols, stats = train_model()

result = predict("AgriTech", "IoT", model, feature_cols, stats)
print(result["success_score_pct"])   # e.g. 74.7
print(result["label"])               # "Successful"
print(result["confidence"])          # "High"
```

---

## Methodology

### Data Cleaning
- Cohort 1 had heavily messy data: duplicate columns, mixed INR formats (`₹3.8E7`, `40L`, `1.1 Cr`), and non-standard missing value markers (`"Startup not responding"`, `"NA"`, `"-"`)
- All currency values normalised to **INR Crores**
- Sector and technology strings normalised to canonical categories via lookup maps
- **Missing values are left as NaN — zero is never imputed**

### Success Score
A composite success score is derived from 6 outcome metrics:

| Metric | Optimal Weight |
|---|---|
| Revenue | **53.0%** |
| Total Customers | **20.9%** |
| Patents Granted | **12.3%** |
| Valuation | 9.5% |
| Employment Generated | 2.4% |
| Funds Raised | 1.8% |

Each metric is **percentile-ranked** among startups that reported it. The composite is the weighted average of available metric scores. Startups with fewer than 2 reported metrics are excluded from training (176 of 373 dropped).

Startups scoring ≥ 50th percentile → **Successful (1)**; below → **Struggling (0)**

### Model: Random Forest Classifier
- 200 decision trees, bootstrap aggregation (bagging)
- Feature subsampling: √p features per split
- Class-balanced weighting to handle slight class imbalance
- Evaluated with **5-Fold Stratified Cross-Validation**

### Why Random Forest?
- One-hot encoded categorical features (sector, technology) are natively handled by decision trees
- Robust to small datasets (~197 usable samples) via bagging
- Built-in feature importance directly answers the research question
- No distributional assumptions

---

## Results

| Metric | Value |
|---|---|
| Total startups | 373 |
| Usable for training | 197 |
| CV F1 (equal weights) | 0.507 |
| **CV F1 (optimal weights)** | **0.677** |
| Improvement | +33.4% |
| Full-data accuracy | 69% |

### Top sectors by success rate
ConsumerTech → AgriTech → CleanTech → HealthTech → Logistics

### Top technologies by success rate
Blockchain → IoT → AR/VR → DeepTech → AI/ML

### Most important features (Random Forest)
AgriTech sector, Logistics sector, DeepTech technology, AI/ML technology, HealthTech sector

---

## Available Sectors & Technologies

**Sectors:**
`Aerospace & Defense` · `AgriTech` · `CleanTech` · `ConsumerTech` · `Electronics` · `EnterpriseTech` · `FinTech` · `HealthTech` · `Logistics` · `Other`

**Technologies:**
`AI/ML` · `AR/VR` · `Blockchain` · `DeepTech` · `DroneTech` · `Electronics` · `IoT` · `Manufacturing` · `Robotics` · `Semiconductor` · `Other`

---

## Limitations

- With only 197 training samples and 2 categorical features, the model captures general patterns but cannot be treated as a definitive predictor
- The success label is relative (peer percentile), not absolute — it will shift if the dataset changes
- Adding features like founder background, city tier, team size, or cohort year would significantly improve accuracy
- Funds Raised and Employment Generated were found to have near-zero predictive weight in this dataset

---

## Requirements

- Python 3.9+
- See `requirements.txt` for package versions

---

## Data Source

Startup performance data from the **SAMRIDH Programme**, Ministry of Electronics and Information Technology (MeitY), Government of India.

---

## License

This project is for research and educational purposes.
