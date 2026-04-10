# 🚀 Supply Chain AI Intelligence Platform

![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)
![XAI](https://img.shields.io/badge/Explainable_AI-SHAP%20%26%20Anchors-orange?style=for-the-badge)

A high-performance analytics platform for monitoring and evaluating supply chain risks. This application combines **Geospatial Visualizations** with **Explainable AI (XAI)** to make automated AI decisions (Scouting & Judging) transparent and auditable for the end user.

---

## 🌟 Key Modules

### 1. Interactive Localization & Logistics
Geographic visualization of global supplier networks based on real-time data.
* **Smart Routing:** Automatic calculation of distance and estimated logistics duration (in days/hours) between the hub (**RPTU Kaiserslautern**) and the suppliers.
* **Geospatial Context:** Integration of Leaflet maps with dynamic popups, dark-mode tiles, and real-time route overlays via OSRM.

### 2. Decision Logic (XAI Deep-Dive)
Transparency over the "Black Box" of AI through state-of-the-art explanation models.
* **SHAP Waterfall Plots:** Visualization of the positive or negative impact of each feature (e.g., CO2, price, reliability) on the final result.
* **Anchor Explanations:** Identification of stable "anchor conditions" that locally secure a specific model decision.
* **Logic Tree:** Interactive visualization of the decision path using **ReactFlow**.

### 3. Model Insights & Performance
Statistical validation of model quality across different hierarchy levels.
* **Performance Metrics:** Live calculation of Accuracy, Precision, Recall, and F1-Score.
* **Confusion Matrix:** Visual breakdown of True/False Positives and Negatives to identify bias or misclassifications.
* **Feature Importance:** Global analysis of the weighting of all input parameters.

---

## 🛠 Tech Stack

| Domain | Technologies |
| :--- | :--- |
| **Frontend** | React 18, Tailwind CSS, Lucide Icons, Framer Motion |
| **Mapping** | Leaflet, React-Leaflet, Leaflet-Routing-Machine |
| **Graphing** | ReactFlow, Custom SVG Charting |
| **Backend** | FastAPI (Python), OSRM Routing Engine |
| **AI Frameworks** | Scikit-learn, SHAP, Alibi (Anchors) |

---

## 🚀 Installation & Setup

### Prerequisites
* **Node.js** (v18+) & **npm**
* **Python** 3.10+

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/supply-chain-ai.git](https://github.com/your-username/supply-chain-ai.git)
cd supply-chain-ai
```

### 2. Frontend-Setup

#### Navigate to the frontend directory
cd frontend

#### Install dependencies
npm install

#### Start the development server
npm run dev

### 3. Backend-Setup

#### Navigate to the backend directory (from root)
cd backend

#### Create a virtual environment (optional)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

#### Install requirements
pip install -r requirements.txt

#### Start the API server
uvicorn main:app --reload

## 🧠 AI Methodology
The project utilizes a hybrid approach for risk assessment:

* **Scout Level:** Rapid pre-selection of supplier clusters based on hard constraints and basic metrics.
* **Judge Level:** In-depth risk evaluation through an optimized model, with logic processed by **SHAP** and **Anchors** to provide graphical and interpretable insights for the user.

---

## 📸 Screenshots
