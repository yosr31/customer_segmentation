# Customer Segmentation (K-Means) + Streamlit Dashboard

Segments bank customers from the Churn dataset with K-Means, explains each segment, ranks them by churn risk, and serves everything in an interactive dashboard that scores new customers with the **same trained model**.

## Project layout

```
customer_segmentation/
├── customer_segmentation_kmeans.ipynb   # the analysis (add these cells after your EDA)
├── app.py                               # Streamlit dashboard
├── segmentation.py                      # shared ML logic (used by the app and train_model.py)
├── train_model.py                       # headless training: python train_model.py
├── config.py                            # column names, paths, colours, k range
├── requirements.txt
├── .streamlit/config.toml               # theme
├── data/Churn_Modelling.csv             # your dataset
└── artifacts/                           # created by the notebook / train_model.py
    ├── kmeans_bundle.joblib             #   fitted encoder+scaler, K-Means, PCA, cluster metadata
    └── segmented_customers.csv          #   customers with their cluster
```

## 1. Install

Python 3.10+ is recommended.

```bash
cd customer_segmentation
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Train the model (pick one)

**A. In your notebook** - open `customer_segmentation_kmeans.ipynb`, or copy its cells into your existing EDA notebook after the EDA. The cells reuse your cleaned `df` (and fall back to `data/Churn_Modelling.csv`). The last cell saves the model into `artifacts/`.

> If your notebook is not in this folder, change `ARTIFACT_DIR` in the config cell to this project's `artifacts` folder.

**B. From the terminal**

```bash
python train_model.py              # or: python train_model.py --k 4
```

The app can also train itself: if no model exists it shows a **Train the model now** button.

## 3. Run the dashboard

```bash
streamlit run app.py
```

It opens at http://localhost:8501.

| Page | What it does |
|---|---|
| Overview | Total customers, number of clusters, overall churn, cluster distribution (bar/donut), geography mix, age by cluster, PCA map |
| Cluster Explorer | Pick a cluster: profile vs all customers, composition, suggested actions |
| Churn Risk | Churn rate per cluster, where churners come from, risk table, drill-down heat-map, insights |
| Customer Explorer | Filtered customer table + CSV download |
| Segment Predictor | Enter customer details → cluster, risk tier, similarity to every cluster, position on the PCA map; plus batch CSV scoring |
| Model Insights | Elbow and silhouette charts, PCA, model summary |

The sidebar filters (Age, Geography, Gender, Cluster) apply to every dashboard page. Cluster labels are recomputed by the trained model each time the data loads, so the dashboard is always consistent with the saved model.

## How the model works

* **Features:** `CreditScore, Age, Tenure, Balance, NumOfProducts, EstimatedSalary` (scaled), `HasCrCard, IsActiveMember` (0/1), `Geography, Gender` (one-hot). `Exited` is **not** used for clustering - it is only used afterwards to evaluate churn per segment.
* **Choosing k:** elbow (point furthest from the inertia chord) and silhouette for k = 2…10. The final k is the best silhouette within 3…8.
* **Risk tiers:** High ≥ 1.25x the overall churn rate, Low ≤ 0.75x, otherwise Medium.
* **Cluster names** are generated automatically from each cluster's strongest deviations from the average customer.
* **Match strength** in the predictor is the inverse-distance share to each centroid - a measure of how clearly the customer belongs to one segment.

## Using different columns

Edit `NUM_COLS`, `BIN_COLS`, `CAT_COLS`, `TARGET` in `config.py` (and in the notebook's config cell). The predictor form in `app.py` is written for the standard churn columns, so adjust its inputs if you change them.
