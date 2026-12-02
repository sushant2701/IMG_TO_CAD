#!/usr/bin/env python3
"""
symbol_blocks.py
Defines railway signalling block geometries in DXF and performs verified
symbol detection on raster tiles to deduplicate genuine railway symbols
into AutoCAD BLOCK references without false-positive circle artifacts.
"""

import math
import numpy as np
import cv2


def register_railway_blocks(doc):
    """Register standard railway symbol definitions as reusable blocks in the DXF document."""
    blocks = doc.blocks

    # 1. 2-Aspect Colour Light Signal
    if "SIGNAL_2ASPECT" not in blocks:
        sig2 = blocks.new(name="SIGNAL_2ASPECT")
        sig2.add_line((0, 0), (0, 15), dxfattribs={"layer": "SIGNALS", "color": 1})
        sig2.add_line((-3, 0), (3, 0), dxfattribs={"layer": "SIGNALS", "color": 1})
        sig2.add_circle((0, 15), radius=2.5, dxfattribs={"layer": "SIGNALS", "color": 1})
        sig2.add_circle((0, 20), radius=2.5, dxfattribs={"layer": "SIGNALS", "color": 1})

    # 2. 3-Aspect Colour Light Signal
    if "SIGNAL_3ASPECT" not in blocks:
        sig3 = blocks.new(name="SIGNAL_3ASPECT")
        sig3.add_line((0, 0), (0, 15), dxfattribs={"layer": "SIGNALS", "color": 1})
        sig3.add_line((-3, 0), (3, 0), dxfattribs={"layer": "SIGNALS", "color": 1})
        sig3.add_circle((0, 15), radius=2.5, dxfattribs={"layer": "SIGNALS", "color": 1})
        sig3.add_circle((0, 20), radius=2.5, dxfattribs={"layer": "SIGNALS", "color": 1})
        sig3.add_circle((0, 25), radius=2.5, dxfattribs={"layer": "SIGNALS", "color": 1})

    # 3. Shunt Signal (Ground disc / position light)
    if "SHUNT_SIGNAL" not in blocks:
        shunt = blocks.new(name="SHUNT_SIGNAL")
        shunt.add_circle((0, 5), radius=4, dxfattribs={"layer": "SIGNALS", "color": 1})
        shunt.add_line((-3.5, 5), (3.5, 5), dxfattribs={"layer": "SIGNALS", "color": 1})
        shunt.add_line((0, 0), (0, 1), dxfattribs={"layer": "SIGNALS", "color": 1})

    # 4. Insulated Rail Joint (Track circuit boundary)
    if "INSULATED_JOINT" not in blocks:
        irj = blocks.new(name="INSULATED_JOINT")
        irj.add_line((-2, -5), (-2, 5), dxfattribs={"layer": "TRACK_CIRCUITS", "color": 1})
        irj.add_line((2, -5), (2, 5), dxfattribs={"layer": "TRACK_CIRCUITS", "color": 1})

    # 5. Buffer Stop (Track Termination)
    if "BUFFER_STOP" not in blocks:
        buf = blocks.new(name="BUFFER_STOP")
        buf.add_line((0, -8), (0, 8), dxfattribs={"layer": "TRACK_BLACK", "color": 7, "lineweight": 50})
        buf.add_line((-5, -8), (0, 0), dxfattribs={"layer": "TRACK_BLACK", "color": 7})
        buf.add_line((-5, 8), (0, 0), dxfattribs={"layer": "TRACK_BLACK", "color": 7})

    # 6. Point Machine / Indicator
    if "POINT_MACHINE" not in blocks:
        pm = blocks.new(name="POINT_MACHINE")
        pm.add_lwpolyline([(-3, -3), (3, -3), (3, 3), (-3, 3)], close=True,
                          dxfattribs={"layer": "EQUIPMENT", "color": 7})
        pm.add_line((0, -3), (0, -7), dxfattribs={"layer": "EQUIPMENT", "color": 7})

    # 7. Kilometre Post
    if "KM_POST" not in blocks:
        km = blocks.new(name="KM_POST")
        km.add_lwpolyline([(-4, -6), (4, -6), (4, 4), (0, 7), (-4, 4)], close=True,
                          dxfattribs={"layer": "CIVIL", "color": 7})


def _ring_ink_stats(cx, cy, r, ink_mask, red_mask=None):
    """Check actual ink density, 8-octant continuity, and interior fill of a candidate circle."""
    h, w = ink_mask.shape[:2]
    pad = int(math.ceil(r)) + 3
    x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
    x1, y1 = min(w, int(cx) + pad + 1), min(h, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0, 0, 1.0

    lx, ly = int(round(cx - x0)), int(round(cy - y0))
    ri = max(2, int(round(r)))
    ring_probe = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.circle(ring_probe, (lx, ly), ri, 255, thickness=3)
    ring_total = np.count_nonzero(ring_probe)
    if ring_total == 0:
        return 0.0, 0.0, 0, 1.0

    ink_roi = ink_mask[y0:y1, x0:x1]
    ink_ratio = np.count_nonzero((ring_probe > 0) & (ink_roi > 0)) / float(ring_total)

    # Verify perimeter ink exists in at least 7 of 8 angular octants
    octants_hit = 0
    for oct_idx in range(8):
        hit = False
        for sub in range(3):
            ang = math.radians(oct_idx * 45.0 + sub * 15.0)
            for dr in (-1.0, 0.0, 1.0):
                px = int(round(cx + (r + dr) * math.cos(ang)))
                py = int(round(cy + (r + dr) * math.sin(ang)))
                if 0 <= px < w and 0 <= py < h and ink_mask[py, px] > 0:
                    hit = True
                    break
            if hit:
                break
        if hit:
            octants_hit += 1

    # Check interior fill ratio (hollow signal head vs solid dot/crossing)
    inner_r = max(1, ri - 3)
    inner_probe = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.circle(inner_probe, (lx, ly), inner_r, 255, thickness=-1)
    inner_total = max(1, np.count_nonzero(inner_probe))
    interior_ratio = np.count_nonzero((inner_probe > 0) & (ink_roi > 0)) / float(inner_total)

    red_ratio = 0.0
    if red_mask is not None:
        fill_probe = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.circle(fill_probe, (lx, ly), ri + 1, 255, thickness=-1)
        red_roi = red_mask[y0:y1, x0:x1]
        red_ratio = np.count_nonzero((fill_probe > 0) & (red_roi > 0)) / float(max(1, np.count_nonzero(fill_probe)))

    return ink_ratio, red_ratio, octants_hit, interior_ratio


def _has_mast_stem(group, ink_mask):
    """Verify aligned signal heads have a linear mast stem attached along the head axis."""
    if len(group) < 2:
        return False
    h, w = ink_mask.shape[:2]
    xs = [g[0] for g in group]
    ys = [g[1] for g in group]
    r_avg = sum(g[2] for g in group) / len(group)
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    # Check both ends along dominant axis for a mast line of length >= 1.5 * r_avg
    stem_len = max(8, int(round(2.0 * r_avg)))
    if span_y >= span_x:
        cx = int(round(sum(xs) / len(xs)))
        for y_edge, sign in ((min(ys) - r_avg, -1), (max(ys) + r_avg, 1)):
            hits = 0
            for d in range(2, stem_len + 2):
                py = int(round(y_edge + sign * d))
                if 0 <= py < h and np.any(ink_mask[py, max(0, cx - 2):min(w, cx + 3)] > 0):
                    hits += 1
            if hits >= int(stem_len * 0.7):
                return True
    else:
        cy = int(round(sum(ys) / len(ys)))
        for x_edge, sign in ((min(xs) - r_avg, -1), (max(xs) + r_avg, 1)):
            hits = 0
            for d in range(2, stem_len + 2):
                px = int(round(x_edge + sign * d))
                if 0 <= px < w and np.any(ink_mask[max(0, cy - 2):min(h, cy + 3), px] > 0):
                    hits += 1
            if hits >= int(stem_len * 0.7):
                return True
    return False


def detect_symbols(gray_tile, red_mask=None, text_mask=None, ink_mask=None):
    """
    Detect genuine repeated railway signal symbols in the tile image.
    Rejects circles inside text regions, faint paper grain, crossing lines, and isolated non-signal circles.
    """
    symbols = []
    h, w = gray_tile.shape[:2]

    if ink_mask is None:
        ink_mask = cv2.adaptiveThreshold(
            gray_tile, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 18
        )
        ink_mask[gray_tile > 210] = 0
        if red_mask is not None:
            ink_mask = ink_mask | red_mask

    # Downscale oversized (e.g. 600 DPI) tiles before HoughCircles to avoid OOM
    hough_scale = 1.0
    hough_gray = gray_tile
    if max(h, w) > 5000:
        hough_scale = 0.5
        hough_gray = cv2.resize(gray_tile, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)

    circles = cv2.HoughCircles(
        hough_gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(4, int(round(10 * hough_scale))),
        param1=60,
        param2=32,
        minRadius=max(2, int(round(5 * hough_scale))),
        maxRadius=max(4, int(round(16 * hough_scale))),
    )
    if circles is None:
        return symbols
    if hough_scale != 1.0:
        circles = circles / hough_scale

    # Filter candidate circles against text boxes, 8-octant continuity, and perimeter ink
    valid = []
    for c in np.around(circles[0]).astype(np.float32):
        cx, cy, r = float(c[0]), float(c[1]), float(c[2])
        ix, iy = int(round(cx)), int(round(cy))
        if not (0 <= ix < w and 0 <= iy < h):
            continue
        if text_mask is not None:
            ri = int(math.ceil(r)) + 1
            tx0, ty0 = max(0, ix - ri), max(0, iy - ri)
            tx1, ty1 = min(w, ix + ri + 1), min(h, iy + ri + 1)
            t_roi = text_mask[ty0:ty1, tx0:tx1]
            if t_roi.size > 0 and (np.count_nonzero(t_roi) / float(t_roi.size)) > 0.10:
                continue
        ink_ratio, red_ratio, octants_hit, interior_ratio = _ring_ink_stats(cx, cy, r, ink_mask, red_mask)
        if octants_hit < 7:
            continue
        if (ink_ratio >= 0.62 and interior_ratio < 0.45) or (red_ratio >= 0.55 and ink_ratio >= 0.65 and interior_ratio < 0.45):
            valid.append((cx, cy, r, ink_ratio, red_ratio))

    # Group aligned adjacent circles into 2-aspect or 3-aspect signals (only when mast stem exists)
    used = set()
    for i in range(len(valid)):
        if i in used:
            continue
        x1, y1, r1, ink1, red1 = valid[i]
        group = [valid[i]]
        group_indices = [i]

        for j in range(i + 1, len(valid)):
            if j in used:
                continue
            x2, y2, r2, _, _ = valid[j]
            if abs(r2 - r1) > 3.5:
                continue
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            dist = math.hypot(dx, dy)
            if (1.4 * r1 <= dist <= 3.6 * r1) and (min(dx, dy) <= 0.6 * r1):
                group.append(valid[j])
                group_indices.append(j)

        if len(group) >= 3 and _has_mast_stem(group, ink_mask):
            for idx in group_indices:
                used.add(idx)
            symbols.append({
                "type": "SIGNAL_3ASPECT",
                "x": round(x1, 1),
                "y": round(y1, 1),
                "radius": round(r1, 1),
                "aspects": 3,
            })
        elif len(group) == 2 and _has_mast_stem(group, ink_mask):
            for idx in group_indices:
                used.add(idx)
            symbols.append({
                "type": "SIGNAL_2ASPECT",
                "x": round(x1, 1),
                "y": round(y1, 1),
                "radius": round(r1, 1),
                "aspects": 2,
            })
        elif red1 >= 0.55 and ink1 >= 0.65 and 7.0 <= r1 <= 14.0:
            used.add(i)
            symbols.append({
                "type": "SHUNT_SIGNAL",
                "x": round(x1, 1),
                "y": round(y1, 1),
                "radius": round(r1, 1),
                "aspects": 1,
            })

    return symbols
