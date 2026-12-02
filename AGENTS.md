# Railway PDF-to-CAD Conversion Rules (`scan` Workspace)

Follow these standards on every task in this workspace:

## 1. Geometry, Line, Text & Noise Standards
- **Zero-overlap & true-scale text**: Preserve exact CAD scale and aspect (`width_factor`, cap height measured from ink glyphs), normalize fullwidth/smart Unicode punctuation to clean CAD ASCII, and deduplicate overlapping sub-window detections keeping complete interior reads over seam-clipped fragments.
- **No broken lines**: Straight borders, tracks, tables, and orthogonal rules must remain straight continuous CAD `LINE` entities (cross-tile collinear merge + bounded orthogonal snapping without distorting shallow angled yard turnouts).
- **Exact shapes & symbols**: Recover hollow circular signal/marker rings via enclosed `RETR_CCOMP` contours onto native CAD `CIRCLE` entities while keeping connected stems/bars intact, and preserve small curved signal arcs with tight approximation tolerances. Do not let `[QO0]` keyhole circle prefixes corrupt `CH##` labels.
- **Noise-free output**: Reject scanner fold creases, white platen borders/tape tabs, Devanagari/cursive signature OCR hallucinations, and isolated sub-`11 px` speckles while protecting black/red inks on both white and aged cream/tan scans.
- **Color separation accuracy**: Only assign `TEXT_RED` when red ink clearly dominates black ink (do not flip black notes next to red underlines/strikethroughs).

## 2. Verification & Performance Workflow
- **Tests first**: Run `python -m unittest -v tests/test_pipeline.py` after any code change and add unit tests for every regression fixed.
- **Visual crop verification mandatory**: Never rely on coverage numbers alone. Always render and visually inspect zoomed verification crops (signals/circles, crank-handle/table labels, notes/bottom margins, title block) against the source PDF before declaring completion.
- **Performance**: Prefer active-ink cropping before RapidOCR, parallelize retries across all workers for native-DPI `< 350` scans, and prefer GPU acceleration (`onnxruntime-gpu` / PyTorch CUDA) when available.
- **Windows shell**: Use PowerShell-compatible syntax (use `;` instead of `&&`).

## 3. Deliverables & Reporting
- Always report only directly observed file paths, entity counts, test counts, and Light-Box verification scores from the final run.
- Provide clickable `file:///` links to the `.dxf`, `review.html`, `heatmap_thumb.jpg`, and `report.json` deliverables (plus the `ODAFileConverter.exe` manual DWG command if ODA is not installed).
- Always include the safety notice:
  > Safety-critical railway drawing. Output must be verified by a human against the original before use.
