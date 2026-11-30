# Pathfinder

![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)
![XAI](https://img.shields.io/badge/Explainable_AI-SHAP%20%26%20Anchors-orange?style=for-the-badge)

**Pathfinder** is a bachelor thesis prototype for comparing and explaining supply-chain decisions. A dashboard builds a five-part chain (screw, case, board, seal, fan). Scout models rank suppliers for each part, a Judge model scores the whole chain, and plain-language pages explain why one supplier was chosen over another.

It is built for evaluation and demos, not as a production system.

## Views

### Dashboard

Top-5 Scout candidates per material. The highlighted cards are the current selection. Cost and stability of that selection sit next to the AI chain. A supplier card can open the route view.

![Dashboard](docs/screenshots/Mainview.png)

**Edit your chain** slides in over the dashboard and keeps the same shortlists. My Chain and Decision Logic follow the selection.

![Edit your chain](docs/screenshots/Dashboard_Slider.png)

### My Chain

Plain-language explanation of the selected chain.

* **What if?** compares the chosen supplier with the recommended one. The chosen name is marked with a star. The difference column is the right-hand supplier minus the left-hand one.
* **Local Drivers** shows which properties of that supplier push the Scout score up or down.

![What if?](docs/screenshots/What_If.png)

![Local Drivers](docs/screenshots/Local_Drivers.png)

### Decision Patterns

How the Judge behaves across materials, for one part or for the full chain.

* **Global Drivers** — which chain properties move the recommendation.
* **Common rules** — short rules that show up often.
* **Typical cases** / **Typical Chain** — a representative example.

![Global Drivers, one part](docs/screenshots/Global_Drivers_Single.png)

![Global Drivers, full chain](docs/screenshots/Global_Drivers_Full_Chain.png)

![Common rules, one part](docs/screenshots/Common_Rules_Single.png)

![Common rules, full chain](docs/screenshots/Common_Rules_Full_Chain.png)

![Typical cases, one part](docs/screenshots/Typical_Cases_Single.png)

![Typical Chain](docs/screenshots/Typical_Cases_Full_Chain.png)

### Route view

Opens from a supplier card. Leaflet draws the route from RPTU Kaiserslautern to that supplier (OSRM) and colors countries with the Global Peace Index. The basemap is CARTO `light_all`. Since September 2026 those tiles need an API key; see [Map key](#map-key) below.

### Model Insights and Decision Logic

These two pages appear only while **Expert** mode is on (the switch at the bottom of the sidebar).

**Model Insights** shows feature importance, the confusion matrix, accuracy, precision, recall, F1, ALE curves, and categorical probability charts for the Scout models and the Judge.

![Model Insights](docs/screenshots/ModelInsights.png)

**Decision Logic** explains one listed supplier with a SHAP waterfall, Anchors, and a surrogate decision tree.

![Decision Logic](docs/screenshots/DecisionLogic.png)

### Settings

* **Order quantities.** Pieces ordered for each material. They change the price and the volume discount.
* **Generate Dataset.** Builds a new synthetic CSV and replaces the current one.
* **Upload CSV.** Replaces the local table with your own file.
* **Train.** Retrains every Scout model and the Judge.
* **Compliance rules** (Expert mode). YAML for country risk, reliability, CO₂, lead time, and norms. Saving starts training again.

The map key is not part of this editor. The route view loads it separately, so saving settings does not copy the key into `settings.yaml`.

## Tech stack

| Domain | Technologies |
| :--- | :--- |
| Frontend | React 19, Vite, Tailwind CSS v4, TanStack Query |
| Charts | Recharts, React Flow (`@xyflow/react`) |
| Map | Leaflet, React-Leaflet, Leaflet Routing Machine, Turf.js, CARTO basemap |
| Backend | FastAPI, Uvicorn, Pydantic, PyYAML |
| ML / XAI | scikit-learn (Scout, Random Forest), LightGBM (Judge), SHAP, Alibi (Anchors and ALE) |
| Data | pandas, NumPy, joblib |

## Installation and setup

### Prerequisites

* **Python 3.12, 64-bit.** Other 3.x versions are not the version this project is set up for.
* **Node.js 20.19 or newer, or 22.12 or newer.** Vite does not run on Node 18, and not on every 20.x or 22.x release.
* **Git**
* **npm**

### 1. Clone the repository

```bash
git clone https://github.com/TheBlackPulsar/Pathfinder.git
cd Pathfinder
```

### 2. Backend

```bash
cd backend

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt

python main.py
```

The API listens at **http://127.0.0.1:8000** (`/api/v1`).

On the first start the backend creates `settings.yaml` from the defaults, generates `supply_chain_data.csv` if it is missing, and trains the models if no saved models are found. That first run can take several minutes. Later starts are fast.

### 3. Frontend

In a second terminal:

```bash
cd frontend

npm install
npm run dev
```

The UI is at **http://localhost:5173** and talks to the API at `http://localhost:8000/api/v1`.

### Optional Windows launcher

[`pathfinder.py`](pathfinder.py) is a helper for this machine. From the repository root:

```bash
python pathfinder.py
```

On Windows it looks for Python 3.12 (64-bit) and a usable Node.js, offers to install them if they are missing, installs backend and frontend dependencies when they are not there yet, then opens the API and the UI in two consoles. Ctrl+C in the launcher window stops both.

This script is a convenience, not the supported setup. It uses Windows-only commands. There is **no guarantee** that it runs on another computer. Use the manual steps above in that case.

### Map key

The route view (opened from a supplier card) draws its background from CARTO `light_all` tiles. Those tiles need a key.

Get a free non-commercial key at [carto.com/basemaps](https://carto.com/basemaps/apikey/).

Put it in `backend/app/core/settings.local.yaml` under `map.carto_api_key`. That file is gitignored. Create it if it is not there yet:

```yaml
map:
  carto_api_key: "YOUR_CARTO_API_KEY"
```

The same field in `backend/app/core/settings.yaml` wins when it is not empty and not one of the placeholders `YOUR_CARTO_API_KEY`, `YOUR_KEY`, or `changeme`. An empty value counts as unset.

Open the route view again after saving the file so the tile address reloads. The backend does not need a restart. Without a key the map keeps the address without `key`, and CARTO shows a notice instead of the basemap.

## Files that are not in Git

Created locally and listed in `.gitignore`:

| Path | Description |
| :--- | :--- |
| `backend/supply_chain_data.csv` | Generated or uploaded supplier table |
| `backend/models/*.pkl` | Trained Scout, Judge, and metrics files |
| `backend/app/core/settings.yaml` | Local settings, including quantities and compliance rules |
| `backend/app/core/settings.local.yaml` | Optional local CARTO key |
| `frontend/node_modules/`, `frontend/dist/` | Frontend install and build output |

Tracked reference data: `backend/supplier_name.csv`, `backend/global_peace_index_2023.csv`, `backend/worldcities/`, and `backend/app/core/settings_default.yaml`.

## Sources

These outside datasets and the icon set are part of the prototype.

| Used for | Source |
| :--- | :--- |
| Country shapes on the route map (`frontend/public/ne_50m_admin_0_countries.json`) | [Natural Earth](https://www.naturalearthdata.com/) |
| City coordinates when the synthetic dataset is generated (`backend/worldcities/`) | [Simplemaps World Cities](https://simplemaps.com/data/world-cities), Basic database, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Supplier names in that generated dataset (`backend/supplier_name.csv`) | [Leireg](https://www.leireg.de/de/) |
| Country risk coloring and the peace-index column (`backend/global_peace_index_2023.csv`) | [Vision of Humanity, Global Peace Index 2023](https://www.visionofhumanity.org/) |
| Interface icons | [Lucide](https://lucide.dev/icons/) |

## How the recommendation works

* **Scout (one model per part).** A Random Forest scores listed suppliers after the compliance rules filter them. The dashboard keeps the top five, ranked with the model score and the effective cost (including volume discounts).
* **Judge (one model for the chain).** LightGBM scores the five-part selection from aggregated chain features.
* **Optimizer.** Searches the Scout shortlists for a chain that balances that risk and cost. The dashboard compares your selection with this chain.
* **Explanations.** My Chain and Decision Patterns stay in plain language. Model Insights and Decision Logic add SHAP, Anchors, a surrogate tree, and ALE or categorical charts.
