#!/usr/bin/env python3
"""
inspect_pdf.py
Analyze PDF characteristics: vector paths, text spans, images, fonts, colors.
Automatically decides route: VECTOR vs RASTER vs MIXED.
"""

import sys
import os
import json
import argparse
from pathlib import Path
import pymupdf as fitz  # PyMuPDF


def inspect_page(doc, page_num):
    page = doc[page_num]
    rect = page.rect
    width, height = rect.width, rect.height

    # 1. Vector Drawings
    drawings = page.get_drawings()
    path_count = len(drawings)
    curve_count = 0
    line_count = 0
    colors_stroke = set()
    colors_fill = set()

    for d in drawings:
        for item in d.get("items", []):
            item_type = item[0]
            if item_type == "l":
                line_count += 1
            elif item_type in ("c", "qu"):
                curve_count += 1
        
        # Color extraction
        sc = d.get("color")
        if sc:
            colors_stroke.add(tuple(round(c, 2) for c in sc))
        fc = d.get("fill")
        if fc:
            colors_fill.add(tuple(round(c, 2) for c in fc))

    # 2. Text Spans
    text_dict = page.get_text("rawdict")
    span_count = 0
    char_count = 0
    fonts = set()
    font_sizes = set()
    text_colors = set()

    for block in text_dict.get("blocks", []):
        if block.get("type") == 0:  # text block
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    span_count += 1
                    span_text = span.get("text", "")
                    char_count += len(span_text)
                    if "font" in span:
                        fonts.add(span["font"])
                    if "size" in span:
                        font_sizes.add(round(span["size"], 1))
                    if "color" in span:
                        c = span["color"]
                        # rawdict color can be int (sRGB)
                        if isinstance(c, int):
                            r = (c >> 16) & 255
                            g = (c >> 8) & 255
                            b = c & 255
                            text_colors.add((r, g, b))

    # 3. Images
    images = page.get_images(full=True)
    img_details = []
    total_img_area = 0
    for img in images:
        xref = img[0]
        base_img = doc.extract_image(xref)
        w, h = base_img["width"], base_img["height"]
        bpc = base_img["bpc"]
        cs = base_img["colorspace"]
        img_details.append({"xref": xref, "width": w, "height": h, "bpc": bpc, "colorspace": cs})
        total_img_area += (w * h)

    # 4. Decision Logic
    # Thresholds:
    page_area_pt = width * height
    is_vector_heavy = (path_count > 100 or span_count > 50)
    has_images = len(images) > 0

    if is_vector_heavy and not has_images:
        route = "VECTOR"
        reason = f"Pure vector drawing: {path_count} paths, {span_count} text spans, 0 embedded images."
    elif is_vector_heavy and has_images:
        # Check if images are small logos/stamps or full background raster
        route = "VECTOR"  # Primary linework is vector
        reason = f"Vector dominant: {path_count} paths, {span_count} text spans, with {len(images)} auxiliary image(s)."
    elif not is_vector_heavy and has_images:
        route = "RASTER"
        reason = f"Raster scan: {len(images)} images detected, only {path_count} paths and {span_count} text spans."
    else:
        route = "VECTOR" if path_count > 10 else "RASTER"
        reason = f"Low entity count ({path_count} paths, {span_count} spans, {len(images)} images). Defaulting to {route}."

    return {
        "page_number": page_num + 1,
        "dimensions_pt": {"width": round(width, 2), "height": round(height, 2)},
        "dimensions_mm": {"width": round(width * 25.4 / 72.0, 1), "height": round(height * 25.4 / 72.0, 1)},
        "vector_paths": path_count,
        "line_segments": line_count,
        "curve_segments": curve_count,
        "text_spans": span_count,
        "char_count": char_count,
        "fonts": sorted(list(fonts)),
        "font_sizes_sample": sorted(list(font_sizes))[:10],
        "stroke_colors_rgb": [list(c) for c in colors_stroke],
        "fill_colors_rgb": [list(c) for c in colors_fill],
        "text_colors_rgb": [list(c) for c in text_colors],
        "image_count": len(images),
        "images": img_details,
        "decision": route,
        "evidence": reason
    }


def inspect_pdf(pdf_path):
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        return {"error": f"File not found: {pdf_path}"}

    if pdf_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(str(pdf_path)) as im:
            dpi_info = im.info.get("dpi", (200, 200))
            dpi_val = float(dpi_info[0]) if isinstance(dpi_info, tuple) and dpi_info[0] > 10 else 200.0
            orient = im.getexif().get(0x0112, 1)
            w, h = (im.height, im.width) if orient in (5, 6, 7, 8) else im.size
        width_pt = w * 72.0 / dpi_val
        height_pt = h * 72.0 / dpi_val
        return {
            "file": str(pdf_path),
            "page_count": 1,
            "overall_route": "RASTER",
            "pages": [{
                "page_number": 1,
                "dimensions_pt": {"width": round(width_pt, 2), "height": round(height_pt, 2)},
                "dimensions_mm": {"width": round(width_pt * 25.4 / 72.0, 1), "height": round(height_pt * 25.4 / 72.0, 1)},
                "vector_paths": 0,
                "line_segments": 0,
                "curve_segments": 0,
                "text_spans": 0,
                "char_count": 0,
                "fonts": [],
                "font_sizes_sample": [],
                "stroke_colors_rgb": [],
                "fill_colors_rgb": [],
                "text_colors_rgb": [],
                "image_count": 1,
                "images": [{"xref": 0, "width": w, "height": h, "bpc": 8, "colorspace": "RGB"}],
                "decision": "RASTER",
                "evidence": f"Direct raster image ({w}x{h} px @ {dpi_val:.0f} DPI).",
            }],
        }

    doc = fitz.open(str(pdf_path))
    pages_summary = []
    overall_route = "VECTOR"

    for p in range(len(doc)):
        p_info = inspect_page(doc, p)
        pages_summary.append(p_info)
        if p_info["decision"] == "RASTER":
            overall_route = "RASTER"
        elif p_info["decision"] == "MIXED" and overall_route != "RASTER":
            overall_route = "MIXED"

    doc.close()

    return {
        "file": str(pdf_path),
        "page_count": len(pages_summary),
        "overall_route": overall_route,
        "pages": pages_summary
    }


def main():
    parser = argparse.ArgumentParser(description="Inspect railway PDF drawing characteristics and determine route.")
    parser.add_argument("files", nargs="*", help="PDF file paths to inspect")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    args = parser.parse_args()

    files = args.files
    if not files:
        # Default scan input directory
        input_dir = Path("input")
        if input_dir.exists():
            files = [str(f) for f in input_dir.glob("*.pdf")]
        else:
            files = [str(f) for f in Path(".").glob("*.pdf")]

    if not files:
        print("No PDF files found to inspect.")
        sys.exit(1)

    results = []
    for f in files:
        # Skip duplicate symlinks if point to same base name
        info = inspect_pdf(f)
        results.append(info)

    if args.json:
        print(json.dumps(results, indent=2))
        return

    print("=" * 80)
    print("PDF INSPECTION & ROUTE DECISION REPORT")
    print("=" * 80)
    for res in results:
        if "error" in res:
            print(f"[-] ERROR: {res['error']}")
            continue
        print(f"\nFile: {res['file']}")
        print(f"Total Pages: {res['page_count']}")
        print(f"DECISION: >>> {res['overall_route']} ROUTE <<<")
        for p in res["pages"]:
            print(f"  Page {p['page_number']}:")
            print(f"    Dimensions: {p['dimensions_pt']['width']} x {p['dimensions_pt']['height']} pt "
                  f"({p['dimensions_mm']['width']} x {p['dimensions_mm']['height']} mm)")
            print(f"    Vector Paths: {p['vector_paths']} (lines: {p['line_segments']}, curves: {p['curve_segments']})")
            print(f"    Text Spans:   {p['text_spans']} ({p['char_count']} chars, {len(p['fonts'])} fonts: {', '.join(p['fonts'][:5])})")
            print(f"    Images:       {p['image_count']}")
            print(f"    Colors:       {len(p['stroke_colors_rgb'])} stroke, {len(p['fill_colors_rgb'])} fill")
            print(f"    Route:        {p['decision']}")
            print(f"    Evidence:     {p['evidence']}")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
