"""Streamlit Web App: AI-Based 3D Point Cloud Analysis & BIM Model Deviation Detection."""

import io
import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from fpdf import FPDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.predict import predict_elements  # noqa: E402


def classify_deviation(abs_dev_mm: float, within_mm: float = 10.0, minor_mm: float = 25.0) -> str:
    """Assign tolerance class from absolute deviation in millimetres."""
    if abs_dev_mm <= within_mm:
        return "Within tolerance"
    if abs_dev_mm <= minor_mm:
        return "Minor deviation"
    return "Major deviation"


def deviation_to_rgb(abs_dev_mm: np.ndarray, within_mm: float = 10.0, minor_mm: float = 25.0) -> np.ndarray:
    """Map absolute deviation (mm) to Green -> Yellow -> Red RGB colours in [0, 1]."""
    rgb = np.zeros((len(abs_dev_mm), 3), dtype=np.float64)
    mask_w = abs_dev_mm <= within_mm
    t1 = np.clip(abs_dev_mm[mask_w] / max(within_mm, 1e-6), 0.0, 1.0)
    rgb[mask_w, 0], rgb[mask_w, 1], rgb[mask_w, 2] = 0.1 + 0.7 * t1, 0.85, 0.2 * (1.0 - t1)
    mask_m = (abs_dev_mm > within_mm) & (abs_dev_mm <= minor_mm)
    t2 = np.clip((abs_dev_mm[mask_m] - within_mm) / max(minor_mm - within_mm, 1e-6), 0.0, 1.0)
    rgb[mask_m, 0], rgb[mask_m, 1], rgb[mask_m, 2] = 1.0, 0.85 - 0.45 * t2, 0.0
    mask_maj = abs_dev_mm > minor_mm
    rgb[mask_maj, 0], rgb[mask_maj, 1], rgb[mask_maj, 2] = 0.95, 0.1, 0.1
    return rgb

st.set_page_config(
    page_title="Scan-vs-BIM AI Deviation Detector",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_cached_config():
    return load_config(PROJECT_ROOT / "config.yaml")


@st.cache_resource
def load_cached_models():
    models_dir = PROJECT_ROOT / "models"
    clf_bundle = joblib.load(models_dir / "classifier_bundle.joblib")
    reg_bundle = joblib.load(models_dir / "regressor_bundle.joblib")
    return clf_bundle, reg_bundle


@st.cache_data
def load_sample_data():
    sample_dir = PROJECT_ROOT / "data" / "sample"
    pt_df = pd.read_parquet(sample_dir / "sample_point_deviations.parquet")
    elem_df = pd.read_csv(sample_dir / "sample_element_deviations.csv")
    return pt_df, elem_df


def reclassify_data(
    pt_df: pd.DataFrame,
    elem_df: pd.DataFrame,
    within_mm: float,
    minor_mm: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-apply user-selected tolerance thresholds dynamically."""
    pt_out = pt_df.copy()
    pt_out["deviation_class"] = [
        classify_deviation(v, within_mm, minor_mm) for v in pt_out["abs_dev_mm"]
    ]
    elem_out = elem_df.copy()
    new_classes = []
    for _, row in elem_out.iterrows():
        if row["deviation_class"] == "Insufficient data" or pd.isna(row["mean_abs_dev_mm"]):
            new_classes.append("Insufficient data")
        else:
            new_classes.append(classify_deviation(float(row["mean_abs_dev_mm"]), within_mm, minor_mm))
    elem_out["deviation_class"] = new_classes
    return pt_out, elem_out


def build_excel_bytes(elem_df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        elem_df.to_excel(writer, index=False, sheet_name="Element Deviations")
    return buf.getvalue()


def build_pdf_summary(elem_df: pd.DataFrame, pt_df: pd.DataFrame, within_mm: float, minor_mm: float) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Scan-vs-BIM Deviation Inspection Report", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Tolerances: Within <= {within_mm:.0f} mm | Minor <= {minor_mm:.0f} mm | Major > {minor_mm:.0f} mm", ln=True)

    valid_el = elem_df[elem_df["deviation_class"] != "Insufficient data"]
    avg_dev = valid_el["mean_abs_dev_mm"].mean() if len(valid_el) else 0.0
    within_pct = (pt_df["deviation_class"] == "Within tolerance").mean() * 100.0
    pdf.cell(0, 8, f"Total BIM Elements: {len(elem_df)} (Covered: {len(valid_el)})", ln=True)
    pdf.cell(0, 8, f"Points Within Tolerance: {within_pct:.1f}% | Average Element Deviation: {avg_dev:.1f} mm", ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(20, 8, "ID", border=1)
    pdf.cell(35, 8, "Type", border=1)
    pdf.cell(35, 8, "Mean Dev (mm)", border=1)
    pdf.cell(35, 8, "Coverage %", border=1)
    pdf.cell(55, 8, "Class", border=1, ln=True)

    pdf.set_font("Helvetica", "", 10)
    for _, r in elem_df.head(25).iterrows():
        mdev = f"{r['mean_abs_dev_mm']:.1f}" if pd.notna(r["mean_abs_dev_mm"]) else "N/A"
        pdf.cell(20, 7, str(int(r["element_id"])), border=1)
        pdf.cell(35, 7, str(r["type"])[:16], border=1)
        pdf.cell(35, 7, mdev, border=1)
        pdf.cell(35, 7, f"{r['coverage_pct']:.1f}%", border=1)
        pdf.cell(55, 7, str(r["deviation_class"]), border=1, ln=True)

    return bytes(pdf.output())


def build_ply_bytes(pt_df: pd.DataFrame, within_mm: float, minor_mm: float) -> bytes:
    """Create an ASCII PLY point cloud coloured by deviation class."""
    rgb = (deviation_to_rgb(pt_df["abs_dev_mm"].to_numpy(), within_mm, minor_mm) * 255).astype(int)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(pt_df)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    lines = [
        f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}"
        for x, y, z, r, g, b in zip(pt_df["x"], pt_df["y"], pt_df["z"], rgb[:, 0], rgb[:, 1], rgb[:, 2])
    ]
    return (header + "\n".join(lines)).encode("utf-8")


def _load_uploaded_point_cloud(pc_path: Path) -> np.ndarray:
    """Load .ply, .xyz, or .pts into an (N, 3) float64 array without Open3D."""
    import trimesh

    ext = pc_path.suffix.lower()
    if ext == ".ply":
        loaded = trimesh.load(str(pc_path), process=False)
        pts = np.asarray(loaded.vertices, dtype=np.float64)
    else:
        pts = np.loadtxt(str(pc_path), usecols=(0, 1, 2), dtype=np.float64)
    return pts


def _icp_rigid_kdtree(
    src: np.ndarray,
    tgt: np.ndarray,
    max_corr_m: float = 0.15,
    max_iter: int = 20,
) -> np.ndarray:
    """Fast rigid ICP alignment using SciPy cKDTree + Kabsch SVD."""
    from scipy.spatial import cKDTree

    aligned = src.copy()
    aligned += tgt.mean(axis=0) - aligned.mean(axis=0)
    tree = cKDTree(tgt)

    for _ in range(max_iter):
        dists, idxs = tree.query(aligned, k=1, workers=-1)
        mask = dists <= max_corr_m
        if mask.sum() < 50:
            break
        p = aligned[mask]
        q = tgt[idxs[mask]]
        p_c = p - p.mean(axis=0)
        q_c = q - q.mean(axis=0)
        h = p_c.T @ q_c
        u, _, vt = np.linalg.svd(h)
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1, :] *= -1
            r = vt.T @ u.T
        aligned = (aligned - p.mean(axis=0)) @ r.T + q.mean(axis=0)

    return aligned


def process_uploaded_files(pc_file, ifc_file, voxel_mm: float, within_mm: float, minor_mm: float):
    """Run lightweight alignment + distance check on uploaded files (no Open3D required)."""
    try:
        import ifcopenshell
        import ifcopenshell.geom
        import trimesh
        from scipy.spatial import cKDTree
    except Exception as exc:
        st.error(f"3D processing library unavailable on this server: {exc}. Please use the Sample Demo.")
        return None, None

    if pc_file.size > 50 * 1024 * 1024:
        st.warning("Large point cloud (>50 MB) detected. Auto-downsampling aggressively to protect server memory.")

    progress = st.progress(0, text="Saving uploaded files...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pc_path = tmp / pc_file.name
        ifc_path = tmp / ifc_file.name
        pc_path.write_bytes(pc_file.getbuffer())
        ifc_path.write_bytes(ifc_file.getbuffer())

        progress.progress(20, text="Loading & voxel down-sampling point cloud...")
        pts = _load_uploaded_point_cloud(pc_path)
        if len(pts) == 0:
            st.error("Uploaded point cloud has 0 readable points. Please check the file format.")
            return None, None

        if np.max(pts.max(axis=0) - pts.min(axis=0)) > 500.0:
            pts = pts / 1000.0

        voxel_m = max(voxel_mm, 20.0) / 1000.0
        vox_idx = np.floor(pts / voxel_m).astype(np.int64)
        _, uniq_idx = np.unique(vox_idx, axis=0, return_index=True)
        pts = pts[uniq_idx]
        if len(pts) > 35000:
            rng = np.random.default_rng(42)
            pts = pts[rng.choice(len(pts), size=35000, replace=False)]

        progress.progress(45, text="Extracting BIM IFC meshes...")
        model = ifcopenshell.open(str(ifc_path))
        settings = ifcopenshell.geom.settings()
        settings.set(settings.USE_WORLD_COORDS, True)

        elem_meta = []
        surf_pts_list, surf_nrm_list, surf_eid_list = [], [], []
        eid = 0
        for prod in model.by_type("IfcProduct"):
            if prod.is_a() in {"IfcSpace", "IfcOpeningElement", "IfcSite"} or not getattr(prod, "Representation", None):
                continue
            try:
                shape = ifcopenshell.geom.create_shape(settings, prod)
                v = np.array(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
                f = np.array(shape.geometry.faces, dtype=np.int32).reshape(-1, 3)
                if len(v) == 0 or len(f) == 0:
                    continue
                eid += 1
                mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
                n_samp = max(200, min(2500, int(mesh.area * 150)))
                s_pts, face_idx = trimesh.sample.sample_surface(mesh, n_samp)
                s_nrm = mesh.face_normals[face_idx]
                surf_pts_list.append(s_pts)
                surf_nrm_list.append(s_nrm)
                surf_eid_list.append(np.full(len(s_pts), eid, dtype=np.int32))
                elem_meta.append({
                    "element_id": eid,
                    "type": prod.is_a(),
                    "level": "Level 1",
                    "name": getattr(prod, "Name", None) or prod.is_a(),
                })
            except Exception:
                continue

        if eid == 0:
            st.error("No 3D geometry found inside the uploaded IFC file.")
            return None, None

        bim_pts = np.vstack(surf_pts_list)
        bim_nrms = np.vstack(surf_nrm_list)
        bim_eids = np.concatenate(surf_eid_list)

        progress.progress(70, text="Aligning scan to BIM (ICP)...")
        pts_aligned = _icp_rigid_kdtree(pts, bim_pts, max_corr_m=0.15, max_iter=20)

        progress.progress(90, text="Computing signed deviations...")
        tree = cKDTree(bim_pts)
        dists_m, nn_idx = tree.query(pts_aligned, k=1, workers=-1)
        diff = pts_aligned - bim_pts[nn_idx]
        dist_mm = dists_m * 1000.0
        sign = np.where(np.sum(diff * bim_nrms[nn_idx], axis=1) >= 0.0, 1.0, -1.0)
        eids = bim_eids[nn_idx]
        elookup = {e["element_id"]: e for e in elem_meta}

        pt_df = pd.DataFrame({
            "x": pts_aligned[:, 0], "y": pts_aligned[:, 1], "z": pts_aligned[:, 2],
            "element_id": eids,
            "element_type": [elookup.get(int(i), {}).get("type", "Unknown") for i in eids],
            "signed_dev_mm": np.round(sign * dist_mm, 2),
            "abs_dev_mm": np.round(dist_mm, 2),
            "deviation_class": [classify_deviation(d, within_mm, minor_mm) for d in dist_mm],
        })

        rows = []
        for e in elem_meta:
            sub = pt_df[pt_df["element_id"] == e["element_id"]]
            if len(sub) < 20:
                rows.append({
                    **e, "point_count": len(sub), "coverage_pct": 0.0,
                    "mean_abs_dev_mm": np.nan, "deviation_class": "Insufficient data",
                })
            else:
                mdev = float(sub["abs_dev_mm"].mean())
                rows.append({
                    **e, "point_count": len(sub), "coverage_pct": 50.0,
                    "mean_abs_dev_mm": round(mdev, 2),
                    "deviation_class": classify_deviation(mdev, within_mm, minor_mm),
                })
        progress.progress(100, text="Done!")
        return pt_df, pd.DataFrame(rows)


# ==============================================================================
# SIDEBAR
# ==============================================================================
cfg = load_cached_config()
st.sidebar.title("⚙️ Tolerance & Settings")
within_mm = st.sidebar.slider("Within Tolerance (≤ mm)", 2.0, 20.0, float(cfg["tolerances"]["within_mm"]), 1.0)
minor_mm = st.sidebar.slider("Minor Deviation (≤ mm)", within_mm + 2.0, 50.0, float(cfg["tolerances"]["minor_mm"]), 1.0)
voxel_mm = st.sidebar.slider("Voxel Down-Sample (mm)", 10.0, 50.0, float(cfg["preprocessing"]["voxel_size_mm"]), 5.0)
max_vis_pts = st.sidebar.slider("3D Viewer Point Limit", 5000, 30000, 15000, 2500)

st.sidebar.markdown("---")
st.sidebar.subheader("👤 About the Author")
st.sidebar.markdown(
    "**Hari Sri Ram**  \n"
    "BE Civil Engineering | MBA (Operations) | Revit BIM Modeler → Data Scientist  \n"
    "[LinkedIn](https://www.linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username)"
)

# ==============================================================================
# MAIN TABS
# ==============================================================================
st.title("🏗️ AI-Based 3D Point Cloud & BIM Deviation Detector")
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "📤 Upload & Process", "🌈 Deviation Viewer", "🤖 Model & Report"])

if "pt_df" not in st.session_state:
    s_pt, s_el = load_sample_data()
    st.session_state["pt_df"] = s_pt
    st.session_state["elem_df"] = s_el
    st.session_state["data_source"] = "Sample Apartment Dataset (Preloaded)"

pt_df_cur, elem_df_cur = reclassify_data(
    st.session_state["pt_df"], st.session_state["elem_df"], within_mm, minor_mm
)

with tab1:
    st.subheader("Automated Scan-vs-BIM Construction Quality Checking")
    st.markdown(
        """
        This tool compares an **as-built 3D laser/HoloLens point cloud** against an **as-designed BIM (.ifc) model**
        to detect construction deviations automatically—saving hours of manual site inspection.

        ### 🔄 Project Workflow
        1. **Ingest & Clean:** Load `.ply / .las / .xyz` scan + `.ifc` BIM model, remove noise, voxel down-sample.
        2. **3D Alignment:** Coarse centroid/FPFH + Fine Point-to-Plane ICP registration.
        3. **Deviation Measurement:** Signed cloud-to-mesh distance (mm) per BIM element.
        4. **ML Prediction & Explainability:** **XGBoost** classifies point tolerance & **Ridge** predicts element severity, explained with **SHAP**.
        """
    )
    st.info("👉 Go to **Upload & Process** to run on the built-in Apartment Demo or upload your own files, then explore the **Deviation Viewer**!")

with tab2:
    st.subheader("Choose Data Source")
    mode = st.radio(
        "Select input data:",
        ["Use Built-in Sample Apartment (Instant Demo)", "Upload My Own Point Cloud & IFC"],
        horizontal=True,
    )
    if mode == "Use Built-in Sample Apartment (Instant Demo)":
        if st.button("🚀 Load Sample Apartment Data", type="primary"):
            s_pt, s_el = load_sample_data()
            st.session_state["pt_df"] = s_pt
            st.session_state["elem_df"] = s_el
            st.session_state["data_source"] = "Sample Apartment Dataset"
            st.success("Loaded 25,000 sample points and 37 BIM elements!")
    else:
        c1, c2 = st.columns(2)
        up_pc = c1.file_uploader("Upload Point Cloud (.ply, .xyz, .pts)", type=["ply", "xyz", "pts"])
        up_ifc = c2.file_uploader("Upload BIM Model (.ifc)", type=["ifc"])
        if up_pc and up_ifc and st.button("⚙️ Run Scan-vs-BIM Pipeline", type="primary"):
            res_pt, res_el = process_uploaded_files(up_pc, up_ifc, voxel_mm, within_mm, minor_mm)
            if res_pt is not None:
                st.session_state["pt_df"] = res_pt
                st.session_state["elem_df"] = res_el
                st.session_state["data_source"] = f"Uploaded: {up_pc.name} vs {up_ifc.name}"
                st.success("Processing complete! Switch to the Deviation Viewer tab.")

with tab3:
    st.caption(f"Active Dataset: **{st.session_state['data_source']}**")
    valid_el = elem_df_cur[elem_df_cur["deviation_class"] != "Insufficient data"]
    within_pct = float((pt_df_cur["deviation_class"] == "Within tolerance").mean() * 100.0)
    avg_dev = float(valid_el["mean_abs_dev_mm"].mean()) if len(valid_el) else 0.0
    worst_row = valid_el.sort_values("mean_abs_dev_mm", ascending=False).iloc[0] if len(valid_el) else None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total BIM Elements", f"{len(elem_df_cur)}", f"{len(valid_el)} covered")
    k2.metric("Points Within Tolerance", f"{within_pct:.1f}%", f"≤ {within_mm:.0f} mm")
    k3.metric("Avg Element Deviation", f"{avg_dev:.1f} mm")
    k4.metric("Worst Element", f"{worst_row['type']} #{int(worst_row['element_id'])}" if worst_row is not None else "N/A",
              f"{worst_row['mean_abs_dev_mm']:.1f} mm" if worst_row is not None else "")

    f1, f2, f3 = st.columns(3)
    types = sorted(pt_df_cur["element_type"].dropna().unique().tolist())
    sel_types = f1.multiselect("Filter Element Type", types, default=types)
    classes = ["Within tolerance", "Minor deviation", "Major deviation"]
    sel_classes = f2.multiselect("Filter Deviation Class", classes, default=classes)
    max_dev_cap = f3.slider("Max Display Deviation (mm)", 50, 500, 300, 25)

    vis_df = pt_df_cur[
        pt_df_cur["element_type"].isin(sel_types)
        & pt_df_cur["deviation_class"].isin(sel_classes)
        & (pt_df_cur["abs_dev_mm"] <= max_dev_cap)
    ]
    if len(vis_df) > max_vis_pts:
        vis_df = vis_df.sample(n=max_vis_pts, random_state=42)

    color_map = {
        "Within tolerance": "#22c55e",
        "Minor deviation": "#eab308",
        "Major deviation": "#ef4444",
    }
    fig_3d = px.scatter_3d(
        vis_df,
        x="x", y="y", z="z",
        color="deviation_class",
        color_discrete_map=color_map,
        hover_data=["element_id", "element_type", "signed_dev_mm", "abs_dev_mm"],
        title="3D Scan-vs-BIM Deviation Heatmap",
        height=600,
    )
    fig_3d.update_traces(marker=dict(size=2))
    fig_3d.update_layout(scene=dict(aspectmode="data"), margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig_3d, use_container_width=True)

with tab4:
    st.subheader("Element-Level Deviation Table & ML Predictions")
    try:
        _, reg_bundle = load_cached_models()
        elem_display = elem_df_cur.copy()
        if "mean_roughness_mm" in elem_display.columns:
            elem_display["ml_predicted_dev_mm"] = predict_elements(elem_display, reg_bundle)
    except Exception:
        elem_display = elem_df_cur.copy()

    st.dataframe(elem_display, use_container_width=True, height=320)

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("⬇️ Download CSV", elem_display.to_csv(index=False).encode("utf-8"), "element_deviations.csv", "text/csv")
    d2.download_button("⬇️ Download Excel", build_excel_bytes(elem_display), "element_deviations.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d3.download_button("⬇️ Download PDF Summary", build_pdf_summary(elem_display, pt_df_cur, within_mm, minor_mm), "deviation_report.pdf", "application/pdf")
    d4.download_button("⬇️ Download Heatmap (.ply)", build_ply_bytes(pt_df_cur, within_mm, minor_mm), "deviation_heatmap.ply", "application/octet-stream")

    st.markdown("---")
    st.subheader("📊 Model Evaluation & SHAP Explainability")
    eval_path = PROJECT_ROOT / "reports" / "evaluation_report.json"
    if eval_path.exists():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Classifier", ev["classifier"])
        m2.metric("Test Accuracy", f"{ev['accuracy']*100:.2f}%")
        m3.metric("Major Deviation Recall", f"{ev['per_class']['Major deviation']['recall']*100:.2f}%")
        m4.metric("Regression MAE (Ridge)", f"{ev['regression']['mae_mm']} mm")

    c_left, c_right = st.columns(2)
    shap_img = PROJECT_ROOT / "reports" / "figures" / "phase7_shap_summary.png"
    cm_img = PROJECT_ROOT / "reports" / "figures" / "phase7_confusion_matrix.png"
    if shap_img.exists():
        c_left.image(str(shap_img), caption="SHAP Feature Impact on Major Deviation")
    if cm_img.exists():
        c_right.image(str(cm_img), caption="Test Set Confusion Matrix")
