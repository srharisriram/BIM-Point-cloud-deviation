# User Guide — Scan-vs-BIM AI Deviation Detector

## Quick Start (Sample Demo)
1. Launch the app (`run.bat app` or open the live Streamlit URL).
2. In the **Sidebar**, adjust your construction tolerances:
   - **Within Tolerance (≤ mm):** Default `10 mm`
   - **Minor Deviation (≤ mm):** Default `25 mm`
3. Open **Tab 3 (`Deviation Viewer`)** to inspect the interactive 3D heatmap:
   - **Green:** Within tolerance
   - **Yellow:** Minor deviation
   - **Red:** Major deviation
   - Use the **Element Type** and **Deviation Class** filters to isolate specific walls, slabs, or doors.
4. Open **Tab 4 (`Model & Report`)** to view per-element statistics, ML predictions, SHAP feature explanations, and download **CSV**, **Excel**, **PDF Summary**, or **Coloured `.ply`** files.

## Uploading Your Own Revit & Point Cloud Files
1. **Exporting from Revit to IFC:**
   - In Revit: `File → Export → IFC`
   - Choose `IFC4` (or `IFC2x3`), ensure **Export 3D geometry** is enabled, and save as `.ifc`.
2. **Preparing Your Point Cloud:**
   - Supported in the web uploader: `.ply`, `.xyz`, `.pts` (keep under ~50 MB for fast cloud processing).
   - For `.las` / `.laz` files or large scans (>5M points), run the offline pipeline locally via `run.bat process`.
3. Go to **Tab 2 (`Upload & Process`)**, select **"Upload My Own Point Cloud & IFC"**, upload both files, and click **Run Scan-vs-BIM Pipeline**.
