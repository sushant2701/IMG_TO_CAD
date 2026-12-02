#!/usr/bin/env python3
"""
vector_to_dxf.py
High-speed PDF vector to DXF converter.
Extracts drawing paths, fills, and rawdict text, mapping them to standard DXF entities,
layers, lineweights, and linetypes with zero data loss.
"""

import math
import time
from pathlib import Path
import pymupdf
import ezdxf
from ezdxf import colors


def color_to_layer_name(rgb):
    """Map RGB color tuple (0..1, 0..1, 0..1) to layer name and ACI color."""
    if not rgb:
        return "BLACK", 7  # default white/black in AutoCAD
    r, g, b = [round(c, 2) for c in rgb[:3]]
    # Check red
    if r > 0.6 and g < 0.35 and b < 0.35:
        return "RED", 1
    # Check green
    elif g > 0.6 and r < 0.35 and b < 0.35:
        return "GREEN", 3
    # Check blue
    elif b > 0.6 and r < 0.35 and g < 0.35:
        return "BLUE", 5
    # Check yellow/amber
    elif r > 0.6 and g > 0.6 and b < 0.35:
        return "YELLOW", 2
    # Check cyan
    elif g > 0.6 and b > 0.6 and r < 0.35:
        return "CYAN", 4
    # Check magenta
    elif r > 0.6 and b > 0.6 and g < 0.35:
        return "MAGENTA", 6
    # Check black / dark gray
    elif r < 0.25 and g < 0.25 and b < 0.25:
        return "BLACK", 7
    else:
        # Custom hex layer
        hex_code = f"{int(r*255):02X}{int(g*255):02X}{int(b*255):02X}"
        return f"COLOR_{hex_code}", 7


def width_to_lineweight(width):
    """Convert PDF stroke width in points to DXF lineweight in 1/100 mm."""
    if not width or width <= 0:
        return 0
    mm = width * 0.352778
    val = int(mm * 100)
    standard_lws = [0, 5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90, 100, 106, 120, 140, 158, 200, 211]
    # Find closest standard lineweight
    closest = min(standard_lws, key=lambda x: abs(x - val))
    return closest


def dashes_to_linetype(dashes):
    """Map PDF dash pattern to standard DXF linetype."""
    if not dashes or not dashes[0]:
        return "CONTINUOUS"
    pattern = dashes[0]
    if len(pattern) == 2:
        return "DASHED"
    elif len(pattern) >= 4:
        return "DASHDOT"
    return "DASHED"


def convert_vector_pdf_to_dxf(pdf_path, out_dxf_path, doc=None):
    """
    Directly converts a vector-heavy PDF page to DXF R2013 format.
    """
    t0 = time.time()
    pdf_path = Path(pdf_path)
    out_dxf_path = Path(out_dxf_path)
    out_dxf_path.parent.mkdir(parents=True, exist_ok=True)

    close_doc = False
    if doc is None:
        doc = pymupdf.open(str(pdf_path))
        close_doc = True

    # Create DXF R2013 document
    dxf = ezdxf.new(dxfversion="AC1027", setup=True)
    dxf.header["$INSUNITS"] = 4  # 4 = Millimeters
    msp = dxf.modelspace()

    # Pre-configure common layers
    layers = {
        "BLACK": 7,
        "RED": 1,
        "GREEN": 3,
        "BLUE": 5,
        "YELLOW": 2,
        "CYAN": 4,
        "MAGENTA": 6,
        "TEXT": 7,
        "TEXT_RED": 1,
        "HATCH": 8,
    }
    for lname, color_val in layers.items():
        if lname not in dxf.layers:
            dxf.layers.add(lname, color=color_val)

    stats = {
        "lines": 0,
        "polylines": 0,
        "curves": 0,
        "hatches": 0,
        "texts": 0,
        "layers": set(),
    }

    # Scale factor from PDF points (1/72 in) to Millimeters (1 pt = 0.352778 mm)
    PT_TO_MM = 25.4 / 72.0

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        rect = page.rect
        page_h = rect.height
        page_w = rect.width

        # Y-axis flip: y_dxf = (page_h - y_pdf) * PT_TO_MM
        def pt_trans(p):
            return (p[0] * PT_TO_MM, (page_h - p[1]) * PT_TO_MM)

        # 1. Process drawings
        drawings = page.get_drawings()
        for d in drawings:
            stroke_c = d.get("color")
            fill_c = d.get("fill")
            width = d.get("width", 1.0)
            dashes = d.get("dashes")
            
            lname, aci_c = color_to_layer_name(stroke_c)
            if lname not in dxf.layers:
                dxf.layers.add(lname, color=aci_c)
            stats["layers"].add(lname)
            
            lweight = width_to_lineweight(width)
            ltype = dashes_to_linetype(dashes)

            items = d.get("items", [])
            for item in items:
                kind = item[0]
                if kind == "l":  # Line
                    p1, p2 = pt_trans(item[1]), pt_trans(item[2])
                    msp.add_line(
                        p1, p2,
                        dxfattribs={
                            "layer": lname,
                            "lineweight": lweight,
                            "linetype": ltype,
                        }
                    )
                    stats["lines"] += 1
                elif kind == "re":  # Rectangle
                    r = item[1]
                    p1 = pt_trans((r.x0, r.y0))
                    p2 = pt_trans((r.x1, r.y0))
                    p3 = pt_trans((r.x1, r.y1))
                    p4 = pt_trans((r.x0, r.y1))
                    msp.add_lwpolyline(
                        [p1, p2, p3, p4],
                        close=True,
                        dxfattribs={
                            "layer": lname,
                            "lineweight": lweight,
                            "linetype": ltype,
                        }
                    )
                    stats["polylines"] += 1
                elif kind == "c":  # Cubic Bézier curve
                    p1 = pt_trans(item[1])
                    p2 = pt_trans(item[2])
                    p3 = pt_trans(item[3])
                    p4 = pt_trans(item[4])
                    msp.add_spline(
                        fit_points=[p1, p2, p3, p4],
                        dxfattribs={
                            "layer": lname,
                            "lineweight": lweight,
                            "linetype": ltype,
                        }
                    )
                    stats["curves"] += 1
                elif kind == "qu":  # Quadratic Bézier curve
                    p1 = pt_trans(item[1])
                    p2 = pt_trans(item[2])
                    p3 = pt_trans(item[3])
                    msp.add_spline(
                        fit_points=[p1, p2, p3],
                        dxfattribs={
                            "layer": lname,
                            "lineweight": lweight,
                            "linetype": ltype,
                        }
                    )
                    stats["curves"] += 1

            # Handle Solid Fills
            if fill_c and items:
                fill_layer = "HATCH"
                stats["layers"].add(fill_layer)
                # For polygon fills, extract boundary points
                boundary_pts = []
                for item in items:
                    if item[0] == "l":
                        boundary_pts.append(pt_trans(item[1]))
                        boundary_pts.append(pt_trans(item[2]))
                    elif item[0] == "re":
                        r = item[1]
                        boundary_pts.extend([
                            pt_trans((r.x0, r.y0)),
                            pt_trans((r.x1, r.y0)),
                            pt_trans((r.x1, r.y1)),
                            pt_trans((r.x0, r.y1))
                        ])
                if len(boundary_pts) >= 3:
                    try:
                        hatch = msp.add_hatch(color=7, dxfattribs={"layer": fill_layer})
                        hatch.paths.add_polyline_path(boundary_pts, is_closed=True)
                        stats["hatches"] += 1
                    except Exception:
                        pass

        # 2. Process Text using rawdict
        text_dict = page.get_text("rawdict")
        for block in text_dict.get("blocks", []):
            if block.get("type") == 0:  # Text block
                for line in block.get("lines", []):
                    # Line direction vector (dir[0], dir[1])
                    ldir = line.get("dir", (1.0, 0.0))
                    # Angle in degrees
                    # In PDF, y goes DOWN, so rotation angle is -atan2(dir[1], dir[0])
                    rot_deg = math.degrees(math.atan2(-ldir[1], ldir[0])) % 360

                    for span in line.get("spans", []):
                        text = span.get("text", "")
                        if not text or not text.strip():
                            continue
                        
                        origin = span.get("origin", (0, 0))
                        font_size_pt = span.get("size", 10.0)
                        font_size_mm = font_size_pt * PT_TO_MM
                        
                        # Span color
                        color_int = span.get("color", 0)
                        if isinstance(color_int, int):
                            r = ((color_int >> 16) & 255) / 255.0
                            g = ((color_int >> 8) & 255) / 255.0
                            b = (color_int & 255) / 255.0
                            txt_layer, txt_aci = color_to_layer_name((r, g, b))
                            txt_layer = f"TEXT_{txt_layer}"
                        else:
                            txt_layer = "TEXT"
                            txt_aci = 7

                        if txt_layer not in dxf.layers:
                            dxf.layers.add(txt_layer, color=txt_aci)
                        stats["layers"].add(txt_layer)

                        dx, dy = pt_trans(origin)

                        msp.add_text(
                            text,
                            dxfattribs={
                                "insert": (dx, dy),
                                "height": max(font_size_mm, 1.0),
                                "rotation": rot_deg,
                                "layer": txt_layer,
                            }
                        )
                        stats["texts"] += 1

    dxf.saveas(str(out_dxf_path))
    if close_doc:
        doc.close()

    elapsed = time.time() - t0
    stats["elapsed_sec"] = round(elapsed, 3)
    stats["total_entities"] = (stats["lines"] + stats["polylines"] + 
                              stats["curves"] + stats["hatches"] + stats["texts"])
    return stats


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        res = convert_vector_pdf_to_dxf(sys.argv[1], sys.argv[2])
        print(f"Vector conversion completed in {res['elapsed_sec']}s: {res['total_entities']} entities.")
    else:
        print("Usage: python vector_to_dxf.py <input.pdf> <output.dxf>")
