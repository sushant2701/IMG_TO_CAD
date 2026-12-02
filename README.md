# IMG_TO_CAD — Railway PDF & Scan Drawing to CAD Replica Converter

> **Safety-critical railway drawing. Output must be verified by a human against the original before use.**

Engineering pipeline that converts Indian Railways signalling layout plans, OHE layout sheets, station yard diagrams, and scanned technical drawings (**PDF** and **high-resolution raster images**) into clean, layered, editable **AutoCAD DXF (R2013 / AC1027)** and optional **DWG** replicas.

---

## Key Capabilities

1. **Automatic Route Detection ([inspect_pdf.py](inspect_pdf.py))**
   - Supports **PDF** documents as well as direct raster images (`.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp`) using streaming header inspection (no RAM spikes on wide multi-meter scans).
   - Inspects embedded vector paths, curves, text spans, and images to route cleanly between:
     - **VECTOR Route** ([vector_to_dxf.py](vector_to_dxf.py)): Direct PyMuPDF geometry/text extraction to DXF entities.
     - **RASTER Route** ([raster_to_dxf.py](raster_to_dxf.py)): Parallel 2D tiled tracing, deskewing, color separation, OCR, symbol detection, and global collinear reconstruction.

2. **Clean Geometry, Line Straightness & Noise Rejection ([raster_to_dxf.py](raster_to_dxf.py))**
   - **Wide-sheet deskew & margin cleanup**: Straightens scanner bow along long sheets and cleans outer roller streaks while preserving table borders and title blocks.
   - **Global cross-tile collinear merge & bounded orthogonal snapping**: Reconnects long straight rails, table grids, and borders across tile boundaries without distorting shallow yard turnouts.
   - **Hollow ring & arc fidelity**: Recovers circular signal/marker rings (`RETR_CCOMP`) into native CAD `CIRCLE` entities while keeping connected stems/bars intact.
   - **Noise filtering**: Prunes unpaired short crease/speck fragments (`prune_unpaired_short_lines`), scanner fold creases, white platen edges, and sub-`11 px` speckles across both white and aged tan/cream paper.

3. **Standard & Strict Highlighted-Only Modes ([lightbox.py](lightbox.py), [convert.py](convert.py))**
   - **Default mode**: Preserves thin low-contrast table grid rulings and fine engineering linework alongside bold lines and colored annotations.
   - **Strict Highlighted-Only mode (`--highlighted-only`)**: Extracts only bold dark ink, colored markings (`TRACK_RED`), and text while clearing faint gray background rulings, roller smudges, and wash stains.

4. **Zoomed Dual-Orientation OCR & Reuse ([raster_to_dxf.py](raster_to_dxf.py))**
   - Crops active-ink bounding boxes before **RapidOCR** (`onnxruntime` / optional CUDA GPU acceleration), applies paper white-normalization on aged scans, and dynamically upscales low-DPI (`<= 220 DPI`) crowd regions.
   - Preserves CAD scale, cap height, `width_factor`, and color separation (`TEXT` vs `TEXT_RED` vs `TEXT_FLAGGED` for low-confidence detections).
   - Supports `--reuse-ocr-dxf <existing.dxf>` to reuse verified text detections cleanly when regenerating geometry variants (such as `--highlighted-only`).

5. **Light-Box Verification & Engineering Review ([lightbox.py](lightbox.py), [review_report.py](review_report.py))**
   - Pixel-level comparison of rendered DXF geometry against original source ink (`coverage`, `missing_ink`, `extra_ink`), supporting 2D tiled verification on wide multi-meter drawings.
   - Generates per-drawing deliverables:
     - `<name>.dxf` (DXF R2013 in millimeters, `$INSUNITS = 4`)
     - `review.html` (interactive side-by-side comparison & flagged OCR audit table)
     - `heatmap_thumb.jpg` (Matched = green, Missing source ink = red, Extra CAD ink = blue)
     - `report.json` (stage timings, entity counts, coverage metrics, safety notice)
   - Optional DWG compilation via [export_dwg.py](export_dwg.py) when Open Design Alliance (`ODAFileConverter.exe`) is installed.

---

## CAD Layer Structure

| Layer | Purpose |
| :--- | :--- |
| `TRACK_BLACK` | Primary tracks, borders, frames, tables, and black/neutral linework |
| `TRACK_RED` | Signalling cables, track circuits, and red/magenta engineering highlights |
| `SIGNALS` | Detected railway signal/marker block `INSERT`s and circular rings |
| `EQUIPMENT` | Equipment / yard symbol entities |
| `TRACK_CIRCUITS` | Track circuit annotations / entities |
| `TEXT` | Verified black/neutral OCR text labels |
| `TEXT_RED` | Red-ink OCR notes and callouts |
| `TEXT_FLAGGED` | Low-confidence OCR items queued for human verification |

---

## Setup

Install Python dependencies (Python 3.10+ recommended):

```bash
pip install -r requirements.txt
```

> **Optional DWG export**: Install Open Design Alliance File Converter (`ODAFileConverter.exe`) to produce `.dwg` files automatically, or convert `.dxf` files afterward using ODA CLI:
> ```powershell
> "C:\Program Files\ODA\ODAFileConverter.exe" "<out_dir>" "<out_dir>" "ACAD2018" "DWG" "0" "1"
> ```

---

## Usage

### Inspect Route (Vector vs Raster)

```bash
python inspect_pdf.py path/to/drawing.pdf
python inspect_pdf.py path/to/scan.jpg
```

### Convert Single Drawing (Full Linework + Text)

```bash
python convert.py "path/to/drawing.pdf" --out out/ --workers 16 --target 0.90 --budget-min 10
```

### Convert Strict Highlighted-Only Variant (Clears Faint Rulings & Noise)

```bash
# Standalone
python convert.py "path/to/scan.jpg" --out out/highlighted/ --highlighted-only --workers 16 --budget-min 10

# Fast rebuild reusing OCR text from an existing DXF
python convert.py "path/to/scan.jpg" --out out/highlighted/ --highlighted-only --reuse-ocr-dxf "out/<name>/<name>.dxf" --workers 16 --budget-min 10
```

### Batch Convert Everything in `input/`

```bash
python convert.py --all --out out/ --fast
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `files` | `[]` | One or more PDF or image paths |
| `--all` | `False` | Process all `.pdf`, `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff` files in `input/` |
| `--out` | `out/` | Output root directory |
| `--fast` | `True` | Prioritizes wall-clock budget completion |
| `--dpi` | `300` | Raster render DPI for PDFs |
| `--tile` | `3000` | Tile height in pixels |
| `--target` | `0.98` | Target Light-Box coverage (`0.0–1.0`) |
| `--workers` | `auto` | Parallel worker process count |
| `--budget-min` | `10.0` | Time budget in minutes |
| `--highlighted-only` | `False` | Keep only bold dark/colored lines & text; clear faint rulings & smudge noise |
| `--reuse-ocr-dxf` | `None` | Path to an existing DXF to reuse extracted text detections cleanly |

---

## Running Tests

Run the unit and regression test suite (`tests/test_pipeline.py`):

```bash
python -m unittest -v tests/test_pipeline.py
```

---

## Repository Structure

```text
├── convert.py            # Master CLI pipeline orchestrator & final summary table
├── inspect_pdf.py        # PDF & raster image classifier (VECTOR vs RASTER route)
├── vector_to_dxf.py        # Direct PDF vector-to-DXF extractor (PyMuPDF -> ezdxf)
├── raster_to_dxf.py      # Tiled raster vectorizer, deskewer, OCR, & collinear reconstructor
├── symbol_blocks.py      # Railway signalling block definitions & template/contour detection
├── lightbox.py           # Ink extraction (standard & highlighted-only) + Light-Box verifier
├── export_dwg.py         # DXF validation & ODA File Converter DWG export
├── review_report.py      # Side-by-side review.html & audit report.json generator
├── test_tile.py          # Quick single-tile extraction diagnostic script
├── requirements.txt      # Pinned Python dependencies
├── AGENTS.md             # Workspace engineering, verification & reporting standards
├── skills/               # Modular engineering workflow specifications
└── tests/
    └── test_pipeline.py  # Unit & regression test suite (19 tests)
```
