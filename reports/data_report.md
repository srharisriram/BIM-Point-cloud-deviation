# Data Report — Scan-vs-BIM Apartment Dataset

## 1. Point Cloud Summary (As-Built Scan)
- **Format:** 7 room-level binary `.ply` files (`apartmentC_HL2_labelled/`)
- **Total Points:** **351,155 points** (~9.8 MB total)
- **Rooms Covered:**
  - `livingRoom.ply`: 87,015 pts
  - `bedRoom1.ply`: 68,345 pts
  - `corridor.ply`: 58,355 pts
  - `bedRoom2.ply`: 42,875 pts
  - `kitchenRoom.ply`: 41,635 pts
  - `bathRoom2.ply`: 27,925 pts
  - `bathRoom1.ply`: 25,005 pts
- **Attributes Available:** `x, y, z` coordinates, surface normals (`nx, ny, nz`), and `scalar_collection`. No RGB colour channels.
- **Coordinate Units:** **Metres (`m`)** — bounding box extent is `10.64 m × 11.55 m × 2.71 m`.
- **Point Density / Spacing:** Median nearest-neighbour distance is **39.2 mm** (mean **42.0 mm**, 99th percentile **103.4 mm**).
- **Data Quality:** `0` duplicate points, `0` NaN values, `0` infinite coordinates.

## 2. BIM Model Summary (As-Designed IFC)
- **File:** `apartmentC_HL2_reference.ifc` (415 KB)
- **Schema:** `IFC4X3`
- **Native Units:** `mm` (`unit_scale_to_m = 0.001`; `ifcopenshell` exports 3D geometry in **metres**).
- **Storeys:** `Level 1`, `Level 2`
- **Element Counts (66 total `IfcProduct`, 37 with 3D geometry):**
  - `IfcWall`: 29
  - `IfcDoor`: 6
  - `IfcWindow`: 5
  - `IfcSlab`: 2
  - `IfcRoof`: 1
- **Geometry Extent:** `10.53 m × 11.55 m × 2.85 m`
- **Total Surface Area:** `755.32 m²` | **Closed Volume:** `45.27 m³`

## 3. Key Alignment & Quality Findings
1. **Matching Dimensions, Offset Origins:** Both the point cloud (`10.64 × 11.55 × 2.71 m`) and the IFC model (`10.53 × 11.55 × 2.85 m`) represent the same apartment in **metres**, but their coordinate origins differ by ~6 m in X and Y (`[0.21, 0.60, 0.00]` vs `[-5.79, -6.01, -0.20]`). **Phase 3 (Registration)** will align them.
2. **Unit Standardisation:** We will convert all coordinates to **millimetres (`mm`)** (or compute distances in `m` and multiply by `1000.0`) so all deviation reports match construction tolerances (`±10 mm`, `25 mm`).
3. **Scan Shadows & Occlusion:** Because this is a HoloLens 2 interior scan, exterior wall faces and occluded corners behind fixtures will naturally have low or zero point coverage—Phase 4 will flag low-coverage elements as `"Insufficient data"` instead of guessing.
