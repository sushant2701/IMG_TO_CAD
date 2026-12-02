---
name: lightbox-verify
description: Fast light-box verification comparing reconstructed CAD entities against source drawing ink with tolerance dilation, coverage scoring, and heatmap overlays.
---

# Light-Box Verification Protocol

## When to Use
Mandatory verification step executed immediately after CAD generation. Target runtime under 1 minute.

## Verification Methodology
1. **Source Ink Extraction**: Extract total dark and colored ink pixels from source drawing tile.
2. **CAD Rasterization**: Render reconstructed lines, text polygons, and symbols into matching binary mask.
3. **Tolerance Dilation**: Apply a 2 px dilation kernel ($5 \times 5$ structuring element) to accommodate raster digitization jitter.
4. **Metrics Computation**:
   - $\text{Coverage} = \frac{|\text{Source Ink} \cap \text{CAD Dilated}|}{|\text{Source Ink}|}$
   - $\text{Missing Ink} = 1.0 - \text{Coverage}$
   - $\text{Extra Ink} = \frac{|\text{CAD Ink} \cap \text{Source Dilated}^c|}{|\text{CAD Ink}|}$
5. **Heatmap Generation**:
   - **Green**: Matched ink (CAD captures source drawing)
   - **Red**: Missing source ink
   - **Blue**: Extra CAD ink

## Thresholds & Iteration
- Target Coverage: $\ge 98.0\%$
- Maximum retry iterations: 2
- Stop condition: If time budget expires or coverage reaches target, report tile scores without infinite loops.
