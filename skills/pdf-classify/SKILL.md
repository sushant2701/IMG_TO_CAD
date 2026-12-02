---
name: pdf-classify
description: Automatically inspects railway drawing PDFs to classify pages into VECTOR vs RASTER routes based on vector paths, text spans, images, and fonts.
---

# PDF Classification Protocol

## When to Use
Execute on raw input PDF drawings prior to any CAD recreation step to determine whether the document contains native vector linework or raster-scanned imagery.

## Inputs & Outputs
- **Input**: Path to `.pdf` drawing file.
- **Output**: JSON report and route decision:
  - `VECTOR`: >100 vector paths or >50 text spans with zero dominant raster imagery.
  - `RASTER`: High-resolution embedded scan or flattened raster imagery.
  - `MIXED`: Vector drawings containing raster stamps or logos.

## Parameters
- `path_threshold`: 100 paths
- `span_threshold`: 50 text spans
- `raster_area_ratio`: 0.85

## Failure Modes & Fallbacks
- **Corrupted PDF / DRM Encryption**: Check file headers; log error and fail fast without guessing.
- **Micro-vector raster artifacts**: Scans with vectorized dithering may inflate path counts; verify path length distribution and font presence.
