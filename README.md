# 🏗️ AI-Based 3D Point Cloud Analysis & BIM Model Deviation Detection

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**An end-to-end Scan-vs-BIM quality inspection pipeline and interactive 3D web app that detects construction deviations between as-built laser/HoloLens point clouds and as-designed IFC BIM models.**

---

## 📸 Visual Preview

| 3D Alignment (ICP Registration) | Scan-vs-BIM Deviation Heatmap |
|---|---|
| ![Registration Overlay](reports/figures/phase3_registration_overlay.png) | ![Deviation Heatmap](reports/figures/phase4_deviation_heatmap.png) |

---

## 1. Problem Statement
In construction, **as-built** site conditions often differ from the **as-designed** Revit/BIM model—walls shift by 15–30 mm, slabs settle, or openings are misaligned. Checking these deviations manually on site or in desktop CAD tools takes hours and misses subtle defects. This project automates **Scan-vs-BIM quality checking** using 3D geometry processing and Machine Learning.

## 2. Business Impact
- **Reduce Rework Costs:** Catching a 25+ mm wall or slab deviation early prevents expensive demolition and MEP clashes later (construction rework typically costs 5–15% of total project value).
- **Faster QA/QC:** Turns hours of manual section-cutting in Revit/Navisworks into an automated pipeline and interactive 3D heatmap.
- **Objective Progress Tracking:** Measures **surface coverage %** per BIM element and flags under-scanned elements as `"Insufficient data"` instead of guessing.

## 3. Dataset Description
- **As-Built Point Cloud:** 7 room-level binary `.ply` HoloLens 2 scans (`bathRoom1`, `bathRoom2`, `bedRoom1`, `bedRoom2`, `corridor`, `kitchenRoom`, `livingRoom`), totalling **351,155 raw points** (~9.8 MB) in **metres (`m`)** with surface normals (`nx, ny, nz`).
- **As-Designed BIM:** `apartmentC_HL2_reference.ifc` (`IFC4X3`, 415 KB) containing **66 `IfcProduct` entries** (**37 elements with 3D geometry**: 29 walls, 6 doors, 5 windows, 2 slabs, 1 roof across 2 levels).
- **Privacy & Public Demo:** A lightweight, anonymised **25,000-point sample** (`data/sample/`) is included for the public Streamlit demo; raw client files remain excluded via `.gitignore`.

## 4. Project Workflow Diagram
![System Architecture](docs/architecture.png)

## 5. Methodology
1. **EDA (`src/data_loading.py`, Notebook 01):** Auto-detects units (`m` vs `mm`), checks duplicates/NaNs (`0` found), and measures point spacing (median `39.2 mm`).
2. **Preprocessing (`src/preprocessing.py`, Notebook 02):** Applies a `20 mm` voxel grid and statistical outlier removal (`351,155` → `288,214` points, removing `7,070` stray noise points), estimates normals, and converts all 37 IFC elements into triangle meshes.
3. **3D Alignment (`src/registration.py`, Notebook 03):** Coarse centroid + FPFH/RANSAC alignment followed by fine **Point-to-Plane ICP** (`fitness = 0.255` at 50 mm, `RMSE = 31.97 mm`).
4. **Deviation Ground Truth (`src/deviation.py`, Notebook 04):** Computes signed cloud-to-mesh distance (mm) per point and aggregates per BIM element:
   - **Within tolerance:** `≤ 10 mm`
   - **Minor deviation:** `10–25 mm`
   - **Major deviation:** `> 25 mm`
   - Elements with `< 10%` scan coverage (`6` walls) are flagged as **`Insufficient data`**.
5. **Feature Engineering (`src/features.py`, Notebook 05):** Extracts 13 non-redundant local 3D geometry features (`planarity`, `linearity`, `sphericity`, `local_density`, normals, coordinates, element type). **Zero Data Leakage:** The measured distance is strictly excluded from input features.
6. **ML Training (`src/train.py`, Notebook 06):** Splits data **by BIM element** (`70%` train / `15%` val / `15%` test) with `GroupShuffleSplit` so neighbouring points never leak across sets, using class weights for imbalance.

## 6. Features Used
| Feature | Plain-English Meaning |
|---|---|
| `x, y, z` | Aligned 3D position in the apartment (metres) |
| `nx, ny, nz, abs_nz` | Surface orientation (horizontal slab vs vertical wall) |
| `planarity` | How flat the local 20-point neighbourhood is |
| `linearity` | How edge/corner-like the local neighbourhood is |
| `sphericity` | How 3D-scattered/bumpy the local surface is (e.g., clutter/roughness) |
| `local_density` | Point density around the scan point |
| `type_IfcDoor`, `type_IfcSlab` | BIM element category indicators |

## 7. Models Compared (Held-Out Test Set)
### Task 1: Point-Level Tolerance Classification (`50,231` unseen test points)
| Model | Accuracy | Macro-F1 | Major Deviation Recall |
|---|---|---|---|
| `DummyClassifier` | 89.46% | 0.3148 | 100.0% *(predicts all Major)* |
| `LogisticRegression` | 68.03% | 0.3548 | 73.44% |
| `RandomForest` | 88.08% | 0.4990 | 95.36% |
| **`XGBoost` (Selected)** | **89.48%** | **0.5093** | **97.11%** |

### Task 2: Element-Level Mean Deviation Regression (`31` covered BIM elements)
| Model | MAE (mm) | RMSE (mm) | R² |
|---|---|---|---|
| `DummyRegressor` | 37.47 | 46.46 | -0.3030 |
| **`Ridge` (Selected)** | **28.17** | **30.90** | **0.4236** |
| `RandomForestRegressor` | 30.61 | 34.23 | 0.2930 |
| `XGBRegressor` | 41.23 | 51.14 | -0.5785 |

## 8. Results & Explainability (SHAP)
- **Prioritising Major Deviation Recall (`97.11%`):** Missing a major structural defect (>25 mm) on site causes costly rework, so the model is tuned to catch major deviations reliably (`ROC-AUC = 0.8294`).
- **Top SHAP Drivers:** `type_IfcSlab`, `z`, `y`, `ny`, and `nz`—reflecting that floor/ceiling slabs capture interior furniture offsets and room-to-room HoloLens drift.

| Confusion Matrix | SHAP Summary |
|---|---|
| ![Confusion Matrix](reports/figures/phase7_confusion_matrix.png) | ![SHAP Summary](reports/figures/phase7_shap_summary.png) |

## 9. Limitations & Future Work
- **Limitations:** HoloLens 2 scans include furniture/clutter not present in the empty IFC model and exhibit ~20–40 mm SLAM drift; only 31 covered elements were available for element-level regression.
- **Future Work:** Semantic segmentation to filter out furniture before deviation checks, direct Revit API plugin integration, multi-building training datasets, and 4D construction progress tracking.

## 10. Folder Structure
```text
bim-pointcloud-deviation/
├── app/app.py                 # 4-tab Streamlit web application
├── config.yaml                # Centralised paths, tolerances, random seed
├── data/
│   ├── raw/                   # Original .ply & .ifc files (untouched)
│   ├── interim/               # Cleaned cloud, aligned cloud, BIM meshes
│   ├── processed/             # Feature tables (Parquet/CSV)
│   └── sample/                # Lightweight anonymised demo dataset
├── docs/                      # Architecture diagram & user guide
├── models/                    # Saved XGBoost & Ridge bundles (.joblib)
├── notebooks/                 # Step-by-step notebooks (01 to 06)
├── reports/figures/           # Evaluation & heatmap plots
├── src/                       # Modular Python pipeline
├── tests/                     # Automated pytest suite (incl. 15mm wall test)
├── requirements.txt           # Pinned dependencies
└── run.bat                    # Windows one-command runner
```

## 11. Installation (Windows)
```powershell
git clone https://github.com/your-username/bim-pointcloud-deviation.git
cd bim-pointcloud-deviation
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 12. How to Run
```powershell
# Run full data & ML pipeline
run.bat process
run.bat train

# Run automated tests & linter
run.bat test
run.bat lint

# Launch interactive web app
run.bat app
```

## 13. How to Use the App
See [docs/user_guide.md](docs/user_guide.md) for a step-by-step walkthrough of all 4 tabs (`Home`, `Upload & Process`, `Deviation Viewer`, `Model & Report`).

## 14. Live Demo
- **Streamlit Community Cloud:** *(Link will be added in Phase 11 deployment)*
- https://bim-point-cloud-deviation-rxhnrqyqijxz5cw932n2oo.streamlit.app/

## 15. Tech Stack
- **3D & BIM:** `open3d`, `ifcopenshell`, `trimesh`, `laspy`, `scipy`
- **ML & Explainability:** `scikit-learn`, `xgboost`, `shap`, `joblib`
- **App & Visualisation:** `streamlit`, `plotly`, `matplotlib`, `fpdf2`, `openpyxl`
- **Quality:** `pytest`, `ruff`, `pyyaml`

## 16. Author
**Hari Sri Ram** — BE Civil Engineering | MBA (Operations) | Revit Architecture BIM Modeler transitioning into Data Science & Construction AI.
- LinkedIn: `https://www.linkedin.com/in/srharisriramtnv
- GitHub: `https://github.com/srharisriram`

## 17. License
Licensed under the [MIT License](LICENSE).
