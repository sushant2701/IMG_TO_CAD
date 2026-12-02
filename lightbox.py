#!/usr/bin/env python3
"""
lightbox.py
Fast Light-Box verification comparing exported DXF CAD entities against source drawing ink.
Supports both per-tile screening and authoritative 150 DPI DXF back-rendering verification.
Computes per-tile and global:
  - coverage: percentage of source ink captured by CAD entities
  - missing_ink: source ink missed by CAD entities
  - extra_ink: spurious CAD ink with no source counterpart
Produces a heatmap overlay PNG (Green=Match, Red=Missing, Blue=Extra).
"""

import math
from pathlib import Path
import numpy as np
import cv2
import ezdxf


def extract_ink_masks(img_bgr, adaptive_c=18, highlighted_only=False):
    """
    Shared color separation and crease/noise despeckling helper.
    When highlighted_only=True, suppresses all faint gray background rulings/smudges
    and extracts only bold dark lines, colored signalling/OHE lines, and clear text.
    Returns (clean_black, mask_red) uint8 masks (0 or 255).
    """
    _, g, r = cv2.split(img_bgr)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Estimate smooth paper background per channel so both white and aged cream/tan/gray scans normalize identically
    h, w = gray.shape[:2]
    small_bgr = cv2.resize(img_bgr, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    bg_bgr = cv2.resize(cv2.medianBlur(small_bgr, 7), (w, h), interpolation=cv2.INTER_LINEAR)
    bg25 = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)
    bg9 = cv2.medianBlur(gray, 9)
    diff25 = bg25.astype(np.int16) - gray.astype(np.int16)
    diff9 = bg9.astype(np.int16) - gray.astype(np.int16)
    ch_drop = np.max(bg_bgr.astype(np.int16) - img_bgr.astype(np.int16), axis=2)

    _, bg_g, bg_r = cv2.split(bg_bgr)
    rg_excess = (r.astype(np.int16) - g.astype(np.int16)) - (bg_r.astype(np.int16) - bg_g.astype(np.int16))
    g_drop = np.maximum(bg_g.astype(np.int16) - g.astype(np.int16), diff9)

    # Catch red, pink, magenta, and warm orange-red signalling ink relative to local paper tint
    red_hue = (hsv[:, :, 0] <= 20) | (hsv[:, :, 0] >= 148)
    red_val = hsv[:, :, 2] >= 40
    rg_req = 16 if highlighted_only else 13
    gd_req = 9 if highlighted_only else 7
    mask_red_seed = (red_hue & red_val & (rg_excess >= rg_req) & (g_drop >= gd_req)).astype(np.uint8) * 255

    # Weak red/pink ink (e.g. 1px anti-aliased pink box/arrow edges) connected to strong red seeds
    weak_red = (rg_excess >= (10 if highlighted_only else 7)) & ((diff9 >= 11) | (diff25 >= 11) | (ch_drop >= 20)) & (gray <= 204)
    red_union = ((mask_red_seed > 0) | weak_red).astype(np.uint8) * 255
    # Bridge 1-2px anti-aliased corner gaps only for connectivity check to red seeds
    red_bridged = cv2.dilate(red_union, np.ones((5, 5), dtype=np.uint8))
    num_ru, lbl_ru, st_ru, _ = cv2.connectedComponentsWithStats(red_bridged)
    if num_ru > 1:
        seed_hits = np.bincount(lbl_ru.ravel(), weights=(mask_red_seed > 0).astype(np.int32).ravel(), minlength=num_ru)
        keep_r = seed_hits >= (4 if highlighted_only else 3)
        keep_r[0] = False
        mask_red = np.where(keep_r[lbl_ru] & (red_union > 0), 255, 0).astype(np.uint8)
    else:
        mask_red = np.zeros_like(mask_red_seed)

    diff_thresh = max(16, 10 + int(adaptive_c))
    on_white = bg25 >= 222
    on_aged = (bg25 >= 165) & (bg25 < 222)

    if highlighted_only:
        # Strict mode: ignore faint low-contrast background rulings/streaks, keep bold dark & colored lines/text
        mask_dark = (
            (on_white & (((diff25 >= diff_thresh + 6) & (gray <= 165)) | ((diff9 >= diff_thresh + 8) & (gray <= 168))))
            | (on_aged & (((diff25 >= max(28, diff_thresh + 8)) & (diff9 >= 15) & (gray <= 156)) | ((ch_drop >= max(34, diff_thresh + 12)) & (diff9 >= 15) & (gray <= 168))))
            | (gray <= 95)
        )
        hv_line = np.zeros_like(on_aged)
    else:
        # Zero-halo directional thin-line detector on aged paper (catches faint 1px tracks/table grids down to diff~7)
        if np.any(on_aged):
            gf = gray.astype(np.float32)
            px_h = np.maximum(
                np.minimum(cv2.blur(np.roll(gf, 3, 0), (5, 1)), cv2.blur(np.roll(gf, -3, 0), (5, 1))) - gf,
                np.minimum(cv2.blur(np.roll(gf, 5, 0), (5, 1)), cv2.blur(np.roll(gf, -5, 0), (5, 1))) - gf,
            )
            h_supp = cv2.blur((px_h >= 6.5).astype(np.float32), (31, 1))
            h_mean_d = cv2.blur(px_h, (35, 1))
            h_line = (px_h >= 6.5) & (h_supp >= 0.78) & (h_mean_d >= 8.2) & (gf <= 186)

            px_v = np.maximum(
                np.minimum(cv2.blur(np.roll(gf, 3, 1), (1, 5)), cv2.blur(np.roll(gf, -3, 1), (1, 5))) - gf,
                np.minimum(cv2.blur(np.roll(gf, 5, 1), (1, 5)), cv2.blur(np.roll(gf, -5, 1), (1, 5))) - gf,
            )
            v_supp = cv2.blur((px_v >= 6.5).astype(np.float32), (1, 31))
            v_mean_d = cv2.blur(px_v, (1, 35))
            v_line = (px_v >= 6.5) & (v_supp >= 0.78) & (v_mean_d >= 8.4) & (gf <= 186)
            hv_line = h_line | v_line
        else:
            hv_line = np.zeros_like(on_aged)

        mask_dark = (
            (on_white & (((diff25 >= diff_thresh) & (gray <= 178)) | ((diff9 >= diff_thresh + 4) & (gray <= 182))))
            | (on_aged & (((diff25 >= max(18, diff_thresh - 4)) & (diff9 >= 13)) | ((ch_drop >= max(24, diff_thresh + 2)) & (diff9 >= 13)) | hv_line) & (gray <= 186))
            | (gray <= 95)
        )
    mask_black_raw = np.where(mask_dark & (mask_red == 0), 255, 0).astype(np.uint8)

    num_b, lbl_b, st_b, _ = cv2.connectedComponentsWithStats(mask_black_raw)
    if num_b > 1:
        areas = st_b[:, cv2.CC_STAT_AREA]
        bw_cc = st_b[:, cv2.CC_STAT_WIDTH]
        bh_cc = st_b[:, cv2.CC_STAT_HEIGHT]
        is_line_shape = (np.maximum(bw_cc, bh_cc) >= 16) & (np.maximum(bw_cc, bh_cc) >= 2.5 * np.maximum(1, np.minimum(bw_cc, bh_cc)))
        dark_core = np.where(
            on_aged,
            (gray <= 122) | (ch_drop >= 30) | hv_line,
            gray <= 102,
        ).astype(np.int32)
        dark_counts = np.bincount(lbl_b.ravel(), weights=dark_core.ravel(), minlength=num_b)
        min_dark = np.where(areas >= 12, np.maximum(2, (areas * (0.20 if highlighted_only else 0.14)).astype(np.int32)), 1)
        strong_core = np.where(on_aged, (gray <= 112) | (ch_drop >= 36) | hv_line, True).astype(np.int32)
        strong_counts = np.bincount(lbl_b.ravel(), weights=strong_core.ravel(), minlength=num_b)
        min_area = 8 if highlighted_only else 6
        min_strong = 3 if highlighted_only else 2
        if highlighted_only:
            keep_b = (areas >= min_area) & (dark_counts >= min_dark) & (strong_counts >= min_strong)
        else:
            keep_b = (areas >= min_area) & ((dark_counts >= min_dark) | is_line_shape) & ((strong_counts >= min_strong) | is_line_shape)
        keep_b[0] = False
        clean_black = keep_b[lbl_b].astype(np.uint8) * 255
    else:
        clean_black = np.zeros_like(mask_black_raw)

    return clean_black, mask_red


def _rasterize_text_roi(cad_mask, text_entry, w, h):
    """Render a tile-space text entry into cad_mask using CAD origin/height/angle when present."""
    txt = str(text_entry.get("text", "")).strip()
    if not txt:
        return
    if "origin" in text_entry and "height" in text_entry and "angle" in text_entry:
        ox, oy = text_entry["origin"]
        _rasterize_dxf_text_local(
            cad_mask, txt, float(ox), float(oy),
            float(text_entry["height"]), float(text_entry["angle"]),
            w, h, width_factor=float(text_entry.get("width_factor", 1.0)),
        )
        return
    if "box" not in text_entry:
        return
    box = np.array(text_entry["box"], dtype=np.float32)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(txt, font, 1.0, 2)
    if tw < 1 or th < 1:
        return

    patch = np.zeros((th + baseline + 4, tw + 4), dtype=np.uint8)
    cv2.putText(patch, txt, (2, th + 2), font, 1.0, 255, 2)
    pw, ph = patch.shape[1], patch.shape[0]

    bw = math.hypot(box[1][0] - box[0][0], box[1][1] - box[0][1])
    bh = math.hypot(box[3][0] - box[0][0], box[3][1] - box[0][1])
    box_is_tall = bh > bw * 1.3 and len(txt) > 1

    dst_pts = np.array([box[1], box[2], box[3]] if box_is_tall else [box[0], box[1], box[2]], dtype=np.float32)

    x0 = max(0, int(np.floor(box[:, 0].min())) - 2)
    y0 = max(0, int(np.floor(box[:, 1].min())) - 2)
    x1 = min(w, int(np.ceil(box[:, 0].max())) + 2)
    y1 = min(h, int(np.ceil(box[:, 1].max())) + 2)
    if x1 <= x0 or y1 <= y0:
        return

    src_pts = np.array([[0, 0], [pw, 0], [pw, ph]], dtype=np.float32)
    dst_local = dst_pts - np.array([x0, y0], dtype=np.float32)
    mat = cv2.getAffineTransform(src_pts, dst_local)
    warped = cv2.warpAffine(patch, mat, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST)
    cad_mask[y0:y1, x0:x1] |= warped


def _rasterize_dxf_text_local(cad_mask, txt, ox, oy, height_px, rot_deg, tile_w, tile_h, width_factor=1.0):
    """Render a CAD TEXT entity back into tile-local raster coordinates via affine transform."""
    txt = str(txt).strip()
    if not txt or height_px < 1.0:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.25, height_px / 22.0)
    thickness = max(1, int(round(height_px / 14.0)))
    (tw, th), baseline = cv2.getTextSize(txt, font, font_scale, thickness)
    if tw < 1 or th < 1:
        return

    patch = np.zeros((th + baseline + 4, tw + 4), dtype=np.uint8)
    cv2.putText(patch, txt, (2, th + 2), font, font_scale, 255, thickness)

    rad = math.radians(rot_deg)
    ux, uy = math.cos(rad), -math.sin(rad)   # baseline direction in image Y-down coords
    vx, vy = -math.sin(rad), -math.cos(rad)  # cap-up direction in image Y-down coords
    eff_tw = tw * max(0.5, min(1.5, float(width_factor)))

    p_bl = (ox, oy)
    p_br = (ox + eff_tw * ux, oy + eff_tw * uy)
    p_tl = (ox + th * vx, oy + th * vy)

    xs = [p_bl[0], p_br[0], p_tl[0], p_br[0] + th * vx]
    ys = [p_bl[1], p_br[1], p_tl[1], p_br[1] + th * vy]
    x0 = max(0, int(math.floor(min(xs))) - 2)
    y0 = max(0, int(math.floor(min(ys))) - 2)
    x1 = min(tile_w, int(math.ceil(max(xs))) + 2)
    y1 = min(tile_h, int(math.ceil(max(ys))) + 2)
    if x1 <= x0 or y1 <= y0:
        return

    src_pts = np.array([[2.0, th + 2.0], [2.0 + tw, th + 2.0], [2.0, 2.0]], dtype=np.float32)
    dst_local = np.array([
        [p_bl[0] - x0, p_bl[1] - y0],
        [p_br[0] - x0, p_br[1] - y0],
        [p_tl[0] - x0, p_tl[1] - y0],
    ], dtype=np.float32)
    mat = cv2.getAffineTransform(src_pts, dst_local)
    warped = cv2.warpAffine(patch, mat, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST)
    cad_mask[y0:y1, x0:x1] |= warped


def _compute_ink_diff(src_eval, cad_eval, tolerance_px=2):
    """Shared tolerance diff and BGR heatmap generator."""
    eh, ew = src_eval.shape[:2]
    ksize = 2 * tolerance_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    cad_dilated = cv2.dilate(cad_eval, kernel)
    source_dilated = cv2.dilate(src_eval, kernel)

    source_total = np.count_nonzero(src_eval > 0)
    cad_total = np.count_nonzero(cad_eval > 0)

    if source_total == 0:
        coverage = 1.0
        missing_ink = 0.0
    else:
        matched = (src_eval > 0) & (cad_dilated > 0)
        coverage = float(np.count_nonzero(matched)) / float(source_total)
        missing_ink = 1.0 - coverage

    if cad_total == 0:
        extra_ink = 0.0
    else:
        extra = (cad_eval > 0) & (source_dilated == 0)
        extra_ink = float(np.count_nonzero(extra)) / float(cad_total)

    heatmap = np.full((eh, ew, 3), 245, dtype=np.uint8)
    heatmap[(src_eval > 0) & (cad_dilated > 0)] = [34, 139, 34]   # Green: match
    heatmap[(src_eval > 0) & (cad_dilated == 0)] = [0, 0, 220]    # Red: missing
    heatmap[(cad_eval > 0) & (source_dilated == 0)] = [220, 100, 0]  # Blue: extra

    return {
        "coverage": round(coverage, 4),
        "missing_ink": round(missing_ink, 4),
        "extra_ink": round(extra_ink, 4),
        "source_ink_pixels": int(source_total),
        "cad_ink_pixels": int(cad_total),
        "heatmap": heatmap,
    }


def evaluate_tile_ink(
    source_tile_bgr,
    lines,
    texts,
    symbols,
    tolerance_px=2,
    polylines=None,
    eval_scale=1.0,
    adaptive_c=18,
    fills=None,
    circles=None,
    highlighted_only=False,
):
    """
    Evaluates raster recreation quality against source tile ink.
    tolerance_px: pixel dilation tolerance (default 2px).
    eval_scale: e.g. 0.5 to perform coarse verification at 150 DPI from 300 DPI source.
    """
    h, w = source_tile_bgr.shape[:2]
    clean_black, mask_red = extract_ink_masks(source_tile_bgr, adaptive_c=adaptive_c, highlighted_only=highlighted_only)
    source_ink = clean_black | mask_red

    cad_mask = np.zeros((h, w), dtype=np.uint8)
    for l in lines:
        cv2.line(cad_mask, (int(round(l[0])), int(round(l[1]))), (int(round(l[2])), int(round(l[3]))), 255, thickness=2)

    if polylines:
        for pts in polylines:
            if len(pts) >= 2:
                arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(cad_mask, [arr], isClosed=False, color=255, thickness=2)
            elif len(pts) == 1:
                cv2.circle(cad_mask, (int(round(pts[0][0])), int(round(pts[0][1]))), 1, 255, -1)

    if fills:
        for pts in fills:
            if len(pts) >= 3:
                arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(cad_mask, [arr], 255)

    if circles:
        for cx, cy, r in circles:
            cv2.circle(cad_mask, (int(round(cx)), int(round(cy))), max(1, int(round(r))), 255, thickness=2)

    for t in texts:
        _rasterize_text_roi(cad_mask, t, w, h)

    for s in symbols:
        sx, sy = int(round(s["x"])), int(round(s["y"]))
        r = int(round(s.get("radius", 6)))
        cv2.circle(cad_mask, (sx, sy), max(r, 4), 255, thickness=-1)

    if 0 < eval_scale < 1.0:
        ew = max(1, int(round(w * eval_scale)))
        eh = max(1, int(round(h * eval_scale)))
        src_eval = (cv2.resize(source_ink, (ew, eh), interpolation=cv2.INTER_AREA) > 40).astype(np.uint8) * 255
        cad_eval = (cv2.resize(cad_mask, (ew, eh), interpolation=cv2.INTER_AREA) > 40).astype(np.uint8) * 255
    else:
        src_eval = source_ink
        cad_eval = cad_mask

    return _compute_ink_diff(src_eval, cad_eval, tolerance_px=tolerance_px)


def verify_dxf_against_source(
    dxf_path,
    tile_infos,
    img_w,
    img_h,
    page_w_mm,
    page_h_mm,
    out_heatmap_path,
    tolerance_px=2,
    eval_scale=0.5,
    highlighted_only=False,
):
    """
    Reopen the exported DXF file, render every DXF entity back to raster at 150 DPI
    (eval_scale=0.5 relative to 300 DPI source) using the inverse CAD transform,
    and diff tile-by-tile against source ink with 2 px tolerance (flat memory).
    """
    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()

    scale_x = page_w_mm / float(img_w)
    scale_y = page_h_mm / float(img_h)

    def to_eval_px(cx, cy):
        return (cx / scale_x) * eval_scale, (img_h - (cy / scale_y)) * eval_scale

    # Bucket DXF primitives into tile boxes in 150 DPI coordinates (supports 1D strips & 2D grid)
    tile_bands = []
    for info in tile_infos:
        x0_e = info.get("x_offset", 0) * eval_scale
        x1_e = (info.get("x_offset", 0) + info["width"]) * eval_scale
        y0_e = info["y_offset"] * eval_scale
        y1_e = (info["y_offset"] + info["height"]) * eval_scale
        tile_bands.append((info["tile_id"], x0_e, x1_e, y0_e, y1_e))

    tile_prims = {info["tile_id"]: {"lines": [], "polys": [], "fills": [], "texts": []} for info in tile_infos}

    def _assign_to_tiles(xmin_e, xmax_e, ymin_e, ymax_e, kind, payload):
        for tid, x0_e, x1_e, y0_e, y1_e in tile_bands:
            if xmax_e >= x0_e - 4 and xmin_e <= x1_e + 4 and ymax_e >= y0_e - 4 and ymin_e <= y1_e + 4:
                tile_prims[tid][kind].append(payload)

    def _collect_entity(ent):
        etype = ent.dxftype()
        if etype == "LINE":
            x1, y1 = to_eval_px(ent.dxf.start.x, ent.dxf.start.y)
            x2, y2 = to_eval_px(ent.dxf.end.x, ent.dxf.end.y)
            _assign_to_tiles(min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2), "lines", (x1, y1, x2, y2))
        elif etype in ("LWPOLYLINE", "POLYLINE"):
            if etype == "LWPOLYLINE":
                pts = [to_eval_px(p[0], p[1]) for p in ent.get_points("xy")]
                if ent.closed and len(pts) >= 2:
                    pts.append(pts[0])
            else:
                pts = [to_eval_px(v.dxf.location.x, v.dxf.location.y) for v in ent.vertices]
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                _assign_to_tiles(min(xs), max(xs), min(ys), max(ys), "polys", pts)
        elif etype in ("CIRCLE", "ARC", "ELLIPSE", "SPLINE"):
            pts = [to_eval_px(p.x, p.y) for p in ent.flattening(0.5)]
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                _assign_to_tiles(min(xs), max(xs), min(ys), max(ys), "polys", pts)
        elif etype == "HATCH":
            for path in ent.paths:
                if hasattr(path, "vertices"):
                    pts = [to_eval_px(v[0], v[1]) for v in path.vertices]
                    if len(pts) >= 3:
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        _assign_to_tiles(min(xs), max(xs), min(ys), max(ys), "fills", pts)
        elif etype == "TEXT":
            ins = ent.dxf.insert
            ox, oy = to_eval_px(ins.x, ins.y)
            h_px = (float(ent.dxf.height) / scale_y) * eval_scale
            rot = float(ent.dxf.get("rotation", 0.0))
            wf = float(ent.dxf.get("width", 1.0))
            span = max(h_px * 2.0, 20.0) + len(ent.dxf.text) * h_px * max(1.0, wf)
            _assign_to_tiles(ox - span, ox + span, oy - span, oy + span, "texts", (ent.dxf.text, ox, oy, h_px, rot, wf))
        elif etype == "INSERT":
            try:
                for virt in ent.virtual_entities():
                    _collect_entity(virt)
            except Exception:
                pass

    for entity in msp:
        _collect_entity(entity)

    per_tile_scores = []
    heat_thumbs = []
    total_src = 0
    total_cad = 0
    weighted_cov = 0.0
    weighted_ext = 0.0

    for info in tile_infos:
        tid = info["tile_id"]
        tile_bgr = cv2.imread(info["tile_path"], cv2.IMREAD_COLOR)
        if tile_bgr is None:
            continue

        h, w = tile_bgr.shape[:2]
        ew = max(1, int(round(w * eval_scale)))
        eh = max(1, int(round(h * eval_scale)))
        x0_e = info.get("x_offset", 0) * eval_scale
        y0_e = info["y_offset"] * eval_scale

        clean_b, mask_r = extract_ink_masks(tile_bgr, adaptive_c=18, highlighted_only=highlighted_only)
        src_full = clean_b | mask_r
        src_eval = (cv2.resize(src_full, (ew, eh), interpolation=cv2.INTER_AREA) > 40).astype(np.uint8) * 255

        cad_eval = np.zeros((eh, ew), dtype=np.uint8)
        prims = tile_prims[tid]
        for x1, y1, x2, y2 in prims["lines"]:
            cv2.line(cad_eval, (int(round(x1 - x0_e)), int(round(y1 - y0_e))),
                     (int(round(x2 - x0_e)), int(round(y2 - y0_e))), 255, thickness=1)
        for pts in prims["polys"]:
            arr = np.array([(int(round(p[0] - x0_e)), int(round(p[1] - y0_e))) for p in pts], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(cad_eval, [arr], isClosed=False, color=255, thickness=1)
        for pts in prims["fills"]:
            arr = np.array([(int(round(p[0] - x0_e)), int(round(p[1] - y0_e))) for p in pts], dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(cad_eval, [arr], 255)
        for txt, ox, oy, h_px, rot, wf in prims["texts"]:
            _rasterize_dxf_text_local(cad_eval, txt, ox - x0_e, oy - y0_e, h_px, rot, ew, eh, width_factor=wf)

        diff = _compute_ink_diff(src_eval, cad_eval, tolerance_px=tolerance_px)
        heatmap = diff.pop("heatmap")

        per_tile_scores.append({
            "tile_id": tid,
            "coverage": diff["coverage"],
            "missing_ink": diff["missing_ink"],
            "extra_ink": diff["extra_ink"],
            "source_ink_pixels": diff["source_ink_pixels"],
            "cad_ink_pixels": diff["cad_ink_pixels"],
        })
        total_src += diff["source_ink_pixels"]
        total_cad += diff["cad_ink_pixels"]
        weighted_cov += diff["coverage"] * diff["source_ink_pixels"]
        weighted_ext += diff["extra_ink"] * diff["cad_ink_pixels"]

        thumb_w = 400
        thumb_h = max(1, int(round(eh * (thumb_w / max(1, ew)))))
        heat_thumbs.append(cv2.resize(heatmap, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA))

    if heat_thumbs:
        max_width = max(im.shape[1] for im in heat_thumbs)
        padded = [
            cv2.copyMakeBorder(im, 0, 0, 0, max_width - im.shape[1], cv2.BORDER_CONSTANT, value=[255, 255, 255])
            if im.shape[1] < max_width else im
            for im in heat_thumbs
        ]
        cv2.imwrite(str(out_heatmap_path), np.vstack(padded), [cv2.IMWRITE_JPEG_QUALITY, 85])

    g_cov = round(weighted_cov / max(1, total_src), 4)
    g_miss = round(1.0 - g_cov, 4)
    g_ext = round(weighted_ext / max(1, total_cad), 4)

    return {
        "scores": {
            "coverage": g_cov,
            "missing_ink": g_miss,
            "extra_ink": g_ext,
        },
        "per_tile_scores": per_tile_scores,
        "heatmap_thumb": str(out_heatmap_path) if heat_thumbs else None,
    }
