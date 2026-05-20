# 🚀 Pathfinder — Supply Chain AI Intelligence Platform

![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)
![XAI](https://img.shields.io/badge/Explainable_AI-SHAP%20%26%20Anchors-orange?style=for-the-badge)

**Pathfinder** is an analytics platform for monitoring, comparing, and explaining supply chain decisions. It combines a **multi-part supplier dashboard**, **geospatial routing**, and **Explainable AI (XAI)** to make automated Scout & Judge recommendations transparent and auditable.

Built as a bachelor thesis prototype — optimized for evaluation and demo, not production hardening.

---

## 🌟 Key Modules

### 1. Pathfinder Dashboard
Interactive supply chain builder across five material parts (screw, case, board, seal, fan).
* **Supplier Grid:** Top-5 Scout candidates per part, ranked by model score and effective cost.
* **User vs. AI:** Compare your selection against the AI-optimized chain — cost and stability side by side.
* **Live Evaluation:** POST-based chain scoring with instant KPI updates (cost, CO₂, lead time, risk).
* **Route View:** Open any supplier on the map for logistics context (integrated from the dashboard cards).

### 2. Interactive Localization & Logistics
Geographic visualization of global supplier networks.
* **Smart Routing:** Distance and estimated travel time between the hub (**RPTU Kaiserslautern**) and selected suppliers via OSRM (Leaflet Routing Machine).
* **Risk Overlay:** Country coloring based on GPI (Global Peace Index) data; route corridor highlights countries along the path (Turf.js buffer).
* **Geospatial Context:** Leaflet map with dark-mode tiles, GeoJSON world layer, and supplier markers.

### 3. Decision Logic (XAI Deep-Dive)
Transparency over the Scout model through multiple explanation views.
* **SHAP Waterfall:** Feature-level positive/negative impact on the prediction.
* **Anchor Explanations:** Stable local rules (Alibi AnchorTabular) with confidence and coverage.
* **Surrogate Decision Tree:** Interactive path visualization via **React Flow**, synced with the model's active split path.

### 4. Model Insights & Performance
Statistical validation across Scout (per part) and Judge (chain-level) models.
* **Feature Importance:** Global ranking of input parameters.
* **Confusion Matrix:** True/False Positives and Negatives with derived metrics.
* **Performance Metrics:** Accuracy, Precision, Recall, and F1-Score.
* **Drill-Down Analysis:** ALE plots (numeric features) and categorical probability charts (Recharts).

### 5. Settings & Data Pipeline
Configuration and dataset management from the UI.
* **Synthetic Data Generation:** Builds `supply_chain_data.csv` from GPI, world cities, and supplier name lists.
* **CSV Upload:** Replace the local dataset with a custom file.
* **Model Training:** Retrain all Scout models (per `part_id`) and the Judge model.
* **Order Quantities:** Part-specific order volumes (affects cost calculation and Scout features).
* **Compliance Rules (Expert Mode):** YAML editor for global/part-specific constraints (country risk, reliability, CO₂, norms).

---

## 🛠 Tech Stack

| Domain | Technologies |
| :--- | :--- |
| **Frontend** | React 19, Vite, Tailwind CSS v4, TanStack Query, Lucide Icons |
| **Charts & Graphs** | Recharts, React Flow (`@xyflow/react`) |
| **Mapping** | Leaflet, React-Leaflet, Leaflet-Routing-Machine, Turf.js |
| **Backend** | FastAPI, Uvicorn, Pydantic, PyYAML |
| **ML / XAI** | scikit-learn (Scout RF), LightGBM (Judge), SHAP, Alibi (Anchors & ALE) |
| **Data** | pandas, numpy, joblib, synthetic CSV generation |

---

## 🚀 Installation & Setup

### Prerequisites
* **Node.js** v18+ and **npm**
* **Python** 3.10+
* **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/TheBlackPulsar/Pathfinder.git
cd Pathfinder
```

### 2. Backend Setup
```bash
cd backend

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
pip install lightgbm

python main.py
```

The API runs at **http://127.0.0.1:8000** (`/api/v1`).

> **First start:** On boot, the backend automatically creates `settings.yaml` (from defaults), generates `supply_chain_data.csv` if missing, and trains all models if no pickles are found. This can take several minutes — subsequent starts are fast.

### 3. Frontend Setup
Open a second terminal:
```bash
cd frontend

npm install
npm run dev
```

The UI runs at **http://localhost:5173** and connects to the backend at `http://localhost:8000/api/v1`.

---

## 📁 Generated Files (not in Git)

These are created locally and listed in `.gitignore`:

| Path | Description |
| :--- | :--- |
| `backend/supply_chain_data.csv` | Synthetic or uploaded supplier dataset |
| `backend/models/*.pkl` | Trained Scout, Judge, and metrics artifacts |
| `backend/app/core/settings.yaml` | Local runtime configuration |
| `frontend/node_modules/`, `frontend/dist/` | Frontend build artifacts |

Reference data **is** tracked: `supplier_name.csv`, `global_peace_index_2023.csv`, `worldcities/`, and `settings_default.yaml`.

---

## 🧠 AI Methodology

Hybrid two-stage architecture for supplier selection and chain evaluation:

* **Scout Level (per part):** Random Forest classifiers — one model per `part_id`. Candidates are filtered by **compliance rules** (YAML), scored by approval probability, and ranked against effective total cost (including volume discounts).
* **Judge Level (chain):** LightGBM classifier on aggregated chain features (tech diversity, norm mismatch, cost/CO₂ interactions, etc.). Evaluates the full five-part selection for overall risk.
* **Optimizer:** Greedy coordinate-wise search over Scout shortlists to recommend a low-risk, cost-efficient AI chain.
* **XAI Layer:** SHAP (TreeExplainer), Alibi Anchors, surrogate decision trees, and ALE/categorical analysis for interpretability in the thesis evaluation.

---

## 📸 Screenshots

<!-- Add screenshots of Dashboard, Decision Logic, Model Insights, and Localization here -->

---

## 📄 License

See repository license file (if applicable).
