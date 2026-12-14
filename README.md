# Telco Customer Churn Analysis & Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Pipeline-2C7BB6?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-0F766E?style=flat-square)

An end-to-end customer churn analytics, segmentation, predictive modeling, and retention ROI simulation project built on the Telco Customer Churn dataset (**7,043 customers**, **21 columns**), complete with an interactive Streamlit web application.

**Live Application:** [Customer Churn Predictor on Streamlit](https://customer-churn-357vipygniwormduk8berk.streamlit.app/)

---

## Workflow Architecture

```mermaid
flowchart LR
    A["Raw Dataset (7,043 rows)"] --> B["1. Data Preparation\n(Clean TotalCharges & Stratified 80/20 Split)"]
    B --> C["2. Exploratory Data Analysis\n(Statistical Tests & Drivers)"]
    C --> D["3. Customer Segmentation\n(K-Means & High-Value Watchlist)"]
    D --> E["4. Model Training\n(LR, DT, RF, GBR + GridSearchCV)"]
    E --> F["5. Test Evaluation\n(ROC-AUC, Threshold & Deciles)"]
    F --> G["6. Business Impact\n(Retention ROI Scenarios & Streamlit App)"]
```

---

## Pipeline Modules

| Task | Script | Description |
| :--- | :--- | :--- |
| **1. Data Preparation** | [`task1_data_preparation.py`](task1_data_preparation.py) | Cleans 11 blank `TotalCharges` records, encodes categoricals, and creates a stratified 80/20 split (`data/train.csv`, `data/test.csv`). |
| **2. Exploratory Analysis** | [`task2_eda.py`](task2_eda.py) | Quantifies churn across demographics, tenure, contract type, internet service, and payment method with statistical significance tests. |
| **3. Segmentation** | [`task3_segmentation.py`](task3_segmentation.py) | Analyzes tenure × charges × contract cohorts, builds K-Means clusters, and generates a high-value at-risk watch-list. |
| **4. Modeling & Tuning** | [`task4_churn_model.py`](task4_churn_model.py) | Trains and tunes Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting inside leak-free 5-fold CV pipelines. |
| **5. Model Evaluation** | [`task5_model_evaluation.py`](task5_model_evaluation.py) | Computes test ROC-AUC, confusion matrix, feature/permutation importances, threshold tradeoffs, and risk deciles. |
| **6. Recommendations** | [`task6_business_recommendations.py`](task6_business_recommendations.py) | Simulates retention intervention scenarios and generates [`outputs/Business_Recommendations.md`](outputs/Business_Recommendations.md). |

---

## Key Analytical Findings & Model Performance

- **Overall Churn Rate:** **26.5%** (1,869 of 7,043 customers).
- **Primary Churn Drivers:** Month-to-month contracts (42.7% churn vs. 2.8% on two-year contracts), early tenure (53% churn within the first 6 months), electronic-check payments (45%), fiber-optic internet (42%), and absence of Tech Support / Online Security. Gender shows no statistically significant difference.
- **Highest-Risk Segment:** New, high-charge, month-to-month customers (**75% churn**).
- **High-Value Watch-List:** **394 active customers** (~$466K annual revenue) flagged in [`outputs/tables/high_value_at_risk_watchlist.csv`](outputs/tables/high_value_at_risk_watchlist.csv).

### Held-Out Test Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (Tuned Champion)** | **0.760** | **0.533** | **0.781** | **0.633** | **0.847** |
| Gradient Boosting (Tuned) | 0.801 | 0.661 | 0.511 | 0.576 | 0.844 |
| Logistic Regression (Tuned) | 0.743 | 0.511 | 0.778 | 0.617 | 0.838 |
| Decision Tree (Tuned) | 0.732 | 0.497 | 0.797 | 0.613 | 0.826 |
| Majority-Class Baseline | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |

> **Design Note:** Class-weighting (`balanced`) intentionally prioritizes **recall (0.781)** over raw accuracy because missing an active churner costs significantly more than extending a retention offer. All scaling and feature selection occur strictly inside cross-validation folds to prevent data leakage.

---

## Visual Analytics

| Overall Churn Rate | Model Comparison |
| :---: | :---: |
| ![Overall Churn Rate](outputs/figures/01_overall_churn_rate.png) | ![Model Comparison](outputs/figures/15_model_comparison.png) |

| ROC Curves | Feature Importance |
| :---: | :---: |
| ![ROC Curves](outputs/figures/17_roc_curves.png) | ![Feature Importance](outputs/figures/18_feature_importance.png) |

---

## Repository Structure

```text
Customer-Churn/
├── data/
│   ├── Telco_Customer_Churn_Dataset.csv
│   ├── train.csv
│   └── test.csv
├── outputs/
│   ├── figures/                          # 22 generated analytical & evaluation plots
│   ├── models/                           # Serialized joblib models & metadata
│   ├── tables/                           # CSV summaries, deciles, and watchlist
│   └── Business_Recommendations.md
├── app.py                                # Streamlit single-customer & batch predictor
├── common.py                             # Shared utilities and plotting helpers
├── run_all.py                            # End-to-end orchestrator
├── task1_data_preparation.py
├── task2_eda.py
├── task3_segmentation.py
├── task4_churn_model.py
├── task5_model_evaluation.py
├── task6_business_recommendations.py
├── DEPLOY.md                             # Streamlit Community Cloud deployment guide
├── requirements.txt
└── LICENSE
```

---

## Getting Started

### 1. Install Dependencies

```bash
git clone https://github.com/padmajaghute339-svg/Customer-Churn.git
cd Customer-Churn
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
python run_all.py
```

*Note: Task 4 grid search takes roughly 3–4 minutes depending on CPU cores. Outputs are written to `outputs/figures/`, `outputs/tables/`, and `outputs/models/`.*

### 3. Launch the Streamlit Web App

```bash
streamlit run app.py
```

For cloud deployment steps, see [`DEPLOY.md`](DEPLOY.md).

---

## License

This project is licensed under the [MIT License](LICENSE).
