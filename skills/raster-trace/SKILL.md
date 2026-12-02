---
name: raster-trace
description: High-speed parallel traced extraction of raster railway scans with color separation, line merging, endpoint snapping, and OCR.
---

# Raster to CAD Traced Path Protocol

## When to Use
Use when a drawing is scanned or flattened into raster imagery (`RASTER` route). Target runtime is under 6 minutes.

## Inputs & Outputs
- **Input**: High-resolution raster scan or raster PDF.
- **Output**: DXF file with layered tracks, signalling lines, text labels, and symbol blocks.

## Execution Pipeline
1. **Parallel Tiling**: Divide long yard drawings along length with 10% overlap (e.g. 3000px height with 250px overlap).
2. **Color Separation**:
   - RED: HSV hue [0-12] & [168-180], Sat > 50, Val > 40.
   - BLACK: Grayscale adaptive Gaussian thresholding, minus red mask.
3. **OCR & Text Masking**:
   - RapidOCR in parallel worker processes.
   - Extract bounding box, string, confidence, and rotation angle.
   - Mask out text bounding boxes from linework masks to prevent fragmented line artifacts.
   - Flag strings with confidence < 0.70 for human review.
4. **Line Extraction & Merging**:
   - HoughLinesP / morphological thinning.
   - $O(N \log N)$ collinear line merging within 3px perpendicular distance and 25px gap.
   - Snap endpoints within 4px radius.
5. **Tile Stitching & Scaling**:
   - Re-map tile coordinates to global CAD millimeters with Y-axis flip.

## Failure Modes
- Low scan contrast: Adaptive thresholding dynamically balances local contrast variations.
- Overlapping text and tracks: Text boxes are masked before vectorization, preserving both track continuity and text readability.
