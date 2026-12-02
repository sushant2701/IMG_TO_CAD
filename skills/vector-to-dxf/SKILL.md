---
name: vector-to-dxf
description: Extracts vector paths, fills, and rawdict text from vector PDFs, translating directly to DXF entities with layer, lineweight, and linetype mappings.
---

# Vector to DXF Conversion Protocol

## When to Use
Use when `pdf-classify` detects native vector paths (`VECTOR` route). Target runtime is under 2 minutes per drawing.

## Inputs & Outputs
- **Input**: Vector PDF file path.
- **Output**: Native AutoCAD DXF (R2013+ `AC1027`) with units in Millimeters (`$INSUNITS = 4`).

## Geometry & Entity Mapping
- **Lines & Rectangles**: `LINE`, `LWPOLYLINE`
- **Curves & Arcs**: `SPLINE` with fit points
- **Fills**: `HATCH` solid boundary paths
- **Text**: `TEXT` from `get_text("rawdict")` preserving exact string, origin, rotation, and font size.
- **Layers**: Mapped by stroke/fill color (`BLACK`, `RED`, `GREEN`, `BLUE`, `YELLOW`, `TEXT`, `HATCH`).
- **Lineweight**: Calculated from stroke width in pt to 1/100 mm.
- **Linetypes**: Mapped from dash arrays (`CONTINUOUS`, `DASHED`, `DASHDOT`).

## Coordinate Space Transformation
- Origin flip: $Y_{\text{dxf}} = (H_{\text{page}} - Y_{\text{pdf}}) \times \frac{25.4}{72.0}$
- Scale: $X_{\text{dxf}} = X_{\text{pdf}} \times \frac{25.4}{72.0}$ (mm)

## Failure Modes
- Non-standard fonts: Rendered with standard TrueType CAD fonts; original text string never modified.
- Non-invertible transform matrices: Revert to standard page coordinate bounds.
