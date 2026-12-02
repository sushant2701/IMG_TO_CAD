#!/usr/bin/env python3
"""
raster_to_dxf.py
High-performance parallel raster-to-CAD converter for railway signalling drawings.
Handles CropBox-exact extraction, crease-resistant color separation (black/red),
dual-orientation sub-tiled RapidOCR, component-aware text masking, solid-blob +
topological skeleton-graph centerline vectorization, exclusive tile-band clipping,
global cross-tile collinear merging, and authoritative 150 DPI Light-Box verification.
"""

import os
import re
import sys
import time
import math
import bisect
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import pymupdf
import ezdxf
from skimage.morphology import skeletonize

from symbol_blocks import register_railway_blocks, detect_symbols
from lightbox import evaluate_tile_ink, extract_ink_masks, verify_dxf_against_source


_worker_ocr = None


def get_worker_ocr():
    """Initialize and cache per-worker RapidOCR engine."""
    global _worker_ocr
    if _worker_ocr is None:
        try:
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            from rapidocr_onnxruntime import RapidOCR
            _worker_ocr = RapidOCR(intra_op_num_threads=1)
        except Exception:
            _worker_ocr = None
    return _worker_ocr


def _has_cjk(text):
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _canon_dir(dx, dy):
    """Canonicalize unit direction into the upper/right half-plane without 0/180 flip jumps."""
    if abs(dx) >= abs(dy):
        return (-dx, -dy) if dx < 0 else (dx, dy)
    return (-dx, -dy) if dy < 0 else (dx, dy)


def merge_collinear_segments(lines, max_angle_deg=2.0, max_perp_dist=2.4, max_gap=6.0):
    """
    Spatial-hash O(N) collinear segment merging across all orientations and arbitrary
    drawing lengths, with closed-form Total Least Squares (TLS) line refitting so
    merged tracks stay laser-straight across tile boundaries without angular drift.
    """
    if not lines:
        return []

    cos_thresh = math.cos(math.radians(max_angle_deg))
    cell = 64.0
    step = 32.0
    grid = defaultdict(list)
    segs = []

    for seg in lines:
        x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 1.5:
            continue
        dx, dy = _canon_dir(dx, dy)
        ux, uy = dx / length, dy / length
        segs.append((x1, y1, x2, y2, ux, uy, length))

    segs.sort(key=lambda s: s[6], reverse=True)

    for idx, (x1, y1, x2, y2, ux, uy, length) in enumerate(segs):
        n_steps = max(1, int(math.ceil(length / step)))
        seen_c = set()
        for k in range(n_steps + 1):
            t = k / float(n_steps)
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            c = (int(px // cell), int(py // cell))
            if c not in seen_c:
                seen_c.add(c)
                grid[c].append(idx)

    used = [False] * len(segs)
    merged = []

    def _query_cells_along(rx, ry, ux, uy, t_a, t_b, checked_cells):
        cands = []
        span = max(0.0, t_b - t_a)
        n_s = max(1, int(math.ceil(span / step)))
        for k in range(n_s + 1):
            t = t_a + (k / float(n_s)) * span
            px = rx + t * ux
            py = ry + t * uy
            gx, gy = int(px // cell), int(py // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cc = (gx + dx, gy + dy)
                    if cc not in checked_cells:
                        checked_cells.add(cc)
                        cands.extend(grid.get(cc, ()))
        return cands

    for i, (x1, y1, x2, y2, ux, uy, length) in enumerate(segs):
        if used[i]:
            continue
        used[i] = True

        # Accumulate endpoint moments weighted by segment length for TLS line refit
        w0 = length * 0.5
        sw = length
        sw_x = w0 * (x1 + x2)
        sw_y = w0 * (y1 + y2)
        sw_xx = w0 * (x1 * x1 + x2 * x2)
        sw_yy = w0 * (y1 * y1 + y2 * y2)
        sw_xy = w0 * (x1 * y1 + x2 * y2)

        rx = (x1 + x2) * 0.5
        ry = (y1 + y2) * 0.5
        t1 = ux * (x1 - rx) + uy * (y1 - ry)
        t2 = ux * (x2 - rx) + uy * (y2 - ry)
        if t1 <= t2:
            p_min, p_max = t1, t2
            lo_pt, hi_pt = (x1, y1), (x2, y2)
        else:
            p_min, p_max = t2, t1
            lo_pt, hi_pt = (x2, y2), (x1, y1)

        checked_cells = set()
        cand_pool = _query_cells_along(rx, ry, ux, uy, p_min - max_gap, p_max + max_gap, checked_cells)

        changed = True
        while changed:
            changed = False
            next_pool = []
            for j in cand_pool:
                if used[j]:
                    continue
                jx1, jy1, jx2, jy2, ux2, uy2, jlen = segs[j]
                cur_len = p_max - p_min
                cos_align = abs(ux * ux2 + uy * uy2)
                if cos_align < cos_thresh:
                    # Short junction-wobble segment closely straddling a long parent line
                    cos_short = math.cos(math.radians(max(max_angle_deg, 5.5)))
                    if not (cur_len >= 60.0 and jlen <= 35.0 and cos_align >= cos_short):
                        continue
                eff_perp = max(max_perp_dist, 4.2) if (cur_len >= 80.0 and jlen >= 80.0) else max_perp_dist
                d1 = abs(-uy * (jx1 - rx) + ux * (jy1 - ry))
                d2 = abs(-uy * (jx2 - rx) + ux * (jy2 - ry))
                t1 = ux * (jx1 - rx) + uy * (jy1 - ry)
                t2 = ux * (jx2 - rx) + uy * (jy2 - ry)
                if t1 <= t2:
                    jt1, jt2 = t1, t2
                    dt1, dt2 = d1, d2
                else:
                    jt1, jt2 = t2, t1
                    dt1, dt2 = d2, d1
                eff_gap = max_gap if (cur_len >= 25.0 and jlen >= 25.0) else min(max_gap, 4.0)
                if cur_len >= 60.0 and jlen >= 60.0 and cos_align >= math.cos(math.radians(min(max_angle_deg, 0.50))):
                    eff_gap = max(eff_gap, min(95.0, max_gap * 5.2))
                elif cur_len >= 42.0 and jlen >= 42.0 and cos_align >= math.cos(math.radians(min(max_angle_deg, 0.75))):
                    eff_gap = max(eff_gap, min(54.0, max_gap * 3.0))
                elif cur_len >= 120.0 and jlen >= 120.0 and cos_align >= math.cos(math.radians(min(max_angle_deg, 0.85))):
                    eff_gap = max(eff_gap, min(28.0, max_gap * 2.4))
                if not (jt1 <= p_max + eff_gap and jt2 >= p_min - eff_gap):
                    continue
                overlap = min(jt2, p_max) - max(jt1, p_min)
                if overlap > 12.0:
                    if max(d1, d2) > eff_perp:
                        continue
                else:
                    # Junction endpoint must stay close; wide collinear gaps require tight perpendicular alignment
                    if jt1 >= p_min:
                        d_near, d_far = dt1, dt2
                    else:
                        d_near, d_far = dt2, dt1
                    gap_span = max(0.0, max(jt1 - p_max, p_min - jt2))
                    if gap_span > 45.0:
                        near_lim = min(eff_perp, 2.0)
                    elif gap_span > max(18.0, max_gap * 1.1):
                        near_lim = min(eff_perp, 2.8)
                    else:
                        near_lim = eff_perp
                    if d_near > near_lim:
                        continue
                    eff_far = near_lim
                    if gap_span <= max(18.0, max_gap * 1.1) and cur_len >= 80.0 and jlen >= 80.0 and cos_align >= math.cos(math.radians(min(max_angle_deg, 1.0))):
                        eff_far = max(eff_perp, min(28.0, eff_perp + 0.014 * min(cur_len, jlen)))
                    if d_far > eff_far:
                        continue
                wj = jlen * 0.5
                nsw = sw + jlen
                nsw_x = sw_x + wj * (jx1 + jx2)
                nsw_y = sw_y + wj * (jy1 + jy2)
                nsw_xx = sw_xx + wj * (jx1 * jx1 + jx2 * jx2)
                nsw_yy = sw_yy + wj * (jy1 * jy1 + jy2 * jy2)
                nsw_xy = sw_xy + wj * (jx1 * jy1 + jx2 * jy2)

                nrx = nsw_x / nsw
                nry = nsw_y / nsw
                ncxx = nsw_xx / nsw - nrx * nrx
                ncyy = nsw_yy / nsw - nry * nry
                ncxy = nsw_xy / nsw - nrx * nry
                nang = 0.5 * math.atan2(2.0 * ncxy, ncxx - ncyy)
                nux, nuy = _canon_dir(math.cos(nang), math.sin(nang))
                if nux * ux + nuy * uy < 0:
                    nux, nuy = -nux, -nuy

                # Bound total chord bow so long skewed sheets don't chain 15-40px away from ink
                ext_pts = (lo_pt, hi_pt, (jx1, jy1), (jx2, jy2))
                chord_tol = max(eff_perp, 5.5) if (cur_len >= 80.0 and jlen >= 80.0) else eff_perp
                if max(abs(-nuy * (p[0] - nrx) + nux * (p[1] - nry)) for p in ext_pts) > chord_tol:
                    continue

                used[j] = True
                changed = True
                sw, sw_x, sw_y, sw_xx, sw_yy, sw_xy = nsw, nsw_x, nsw_y, nsw_xx, nsw_yy, nsw_xy
                rx, ry, ux, uy = nrx, nry, nux, nuy

                old_lo, old_hi = p_min, p_max
                projs = [ux * (p[0] - rx) + uy * (p[1] - ry) for p in ext_pts]
                min_idx = min(range(4), key=lambda k: projs[k])
                max_idx = max(range(4), key=lambda k: projs[k])
                lo_pt, hi_pt = ext_pts[min_idx], ext_pts[max_idx]
                p_min, p_max = projs[min_idx], projs[max_idx]
                if p_min < old_lo:
                    next_pool.extend(_query_cells_along(rx, ry, ux, uy, p_min - max_gap, old_lo, checked_cells))
                if p_max > old_hi:
                    next_pool.extend(_query_cells_along(rx, ry, ux, uy, old_hi, p_max + max_gap, checked_cells))
            if next_pool:
                cand_pool.extend(next_pool)

        sx1 = rx + p_min * ux
        sy1 = ry + p_min * uy
        sx2 = rx + p_max * ux
        sy2 = ry + p_max * uy
        if math.hypot(sx2 - sx1, sy2 - sy1) >= 1.5:
            merged.append([round(sx1, 2), round(sy1, 2), round(sx2, 2), round(sy2, 2)])

    return merged


def snap_orthogonal_lines(lines, angle_tol_deg=0.35, min_len=35.0, max_end_shift=3.5):
    """Snap near-horizontal/vertical straight tracks and borders to exact 0/90 deg without drifting ends."""
    if not lines:
        return lines
    tan_tol = math.tan(math.radians(angle_tol_deg))
    max_delta = (2.0 * max_end_shift) if (max_end_shift and max_end_shift > 0) else float("inf")
    out = []
    for x1, y1, x2, y2 in lines:
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        length = math.hypot(dx, dy)
        if length >= min_len:
            if dy <= min(max(1.0, length * tan_tol), max_delta):
                ym = round((y1 + y2) * 0.5, 2)
                out.append([x1, ym, x2, ym])
                continue
            if dx <= min(max(1.0, length * tan_tol), max_delta):
                xm = round((x1 + x2) * 0.5, 2)
                out.append([xm, y1, xm, y2])
                continue
        out.append([x1, y1, x2, y2])
    return out


def prune_isolated_noise_lines(lines, min_isolated_len=7.5, connect_dist=2.8):
    """
    Remove isolated tiny connected components (< min_isolated_len px total length)
    and tiny (< 4px) 1-sided spurs disconnected on one end.
    """
    if not lines:
        return lines
    cell = max(connect_dist, 1.0)
    grid = defaultdict(list)
    ep_deg = [0] * (len(lines) * 2)
    pts = []
    for idx, (x1, y1, x2, y2) in enumerate(lines):
        for end_i, (px, py) in enumerate(((x1, y1), (x2, y2))):
            p_idx = idx * 2 + end_i
            pts.append((idx, px, py))
            grid[(int(px // cell), int(py // cell))].append((p_idx, idx, px, py))

    adj = defaultdict(set)
    for idx, (x1, y1, x2, y2) in enumerate(lines):
        for end_i, (px, py) in enumerate(((x1, y1), (x2, y2))):
            p_idx = idx * 2 + end_i
            gx, gy = int(px // cell), int(py // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for q_pidx, q_idx, qx, qy in grid.get((gx + dx, gy + dy), ()):
                        if q_idx != idx and math.hypot(qx - px, qy - py) <= connect_dist:
                            adj[idx].add(q_idx)
                            ep_deg[p_idx] += 1

    visited = [False] * len(lines)
    keep_flags = [True] * len(lines)
    for i in range(len(lines)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        tot_len = sum(math.hypot(lines[k][2] - lines[k][0], lines[k][3] - lines[k][1]) for k in comp)
        if tot_len < min_isolated_len:
            for k in comp:
                keep_flags[k] = False

    kept = []
    for idx, seg in enumerate(lines):
        if not keep_flags[idx]:
            continue
        seg_len = math.hypot(seg[2] - seg[0], seg[3] - seg[1])
        d0, d1 = ep_deg[idx * 2], ep_deg[idx * 2 + 1]
        if seg_len < 2.5 and ((d0 == 0 and d1 > 0) or (d1 == 0 and d0 > 0)):
            continue
        kept.append(seg)
    return kept


def prune_unpaired_short_lines(lines, min_standalone_len=30.0, peer_gap=180.0, peer_perp=4.0, peer_angle_deg=2.5, connect_dist=2.8):
    """Remove isolated short segments (< min_standalone_len) that lack any collinear dashed-line peers."""
    if len(lines) < 2:
        return lines
    cell = max(connect_dist, 1.0)
    ep_grid = defaultdict(list)
    for idx, (x1, y1, x2, y2) in enumerate(lines):
        for px, py in ((x1, y1), (x2, y2)):
            ep_grid[(int(px // cell), int(py // cell))].append((idx, px, py))

    is_connected = [False] * len(lines)
    for idx, (x1, y1, x2, y2) in enumerate(lines):
        for px, py in ((x1, y1), (x2, y2)):
            gx, gy = int(px // cell), int(py // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for q_idx, qx, qy in ep_grid.get((gx + dx, gy + dy), ()):
                        if q_idx != idx and math.hypot(qx - px, qy - py) <= connect_dist:
                            is_connected[idx] = True
                            break
                if is_connected[idx]:
                    break
            if is_connected[idx]:
                break

    p_cell = 60.0
    seg_grid = defaultdict(list)
    seg_meta = []
    for idx, (x1, y1, x2, y2) in enumerate(lines):
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        ux, uy = (dx / L, dy / L) if L > 1e-6 else (1.0, 0.0)
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        seg_meta.append((x1, y1, x2, y2, ux, uy, L, mx, my))
        seg_grid[(int(mx // p_cell), int(my // p_cell))].append(idx)

    cos_thresh = math.cos(math.radians(peer_angle_deg))
    reach = int(math.ceil((peer_gap + min_standalone_len) / p_cell))
    kept = []
    for idx, (x1, y1, x2, y2, ux, uy, L, mx, my) in enumerate(seg_meta):
        if is_connected[idx] or L >= min_standalone_len:
            kept.append(lines[idx])
            continue
        gx, gy = int(mx // p_cell), int(my // p_cell)
        has_peer = False
        for ddx in range(-reach, reach + 1):
            for ddy in range(-reach, reach + 1):
                for j in seg_grid.get((gx + ddx, gy + ddy), ()):
                    if j == idx:
                        continue
                    jx1, jy1, jx2, jy2, ux2, uy2, jlen, _, _ = seg_meta[j]
                    if abs(ux * ux2 + uy * uy2) < cos_thresh:
                        continue
                    d1 = abs(-uy * (jx1 - mx) + ux * (jy1 - my))
                    d2 = abs(-uy * (jx2 - mx) + ux * (jy2 - my))
                    if max(d1, d2) > peer_perp:
                        continue
                    t1 = ux * (jx1 - mx) + uy * (jy1 - my)
                    t2 = ux * (jx2 - mx) + uy * (jy2 - my)
                    lo_t, hi_t = min(t1, t2), max(t1, t2)
                    half_l = L * 0.5
                    if lo_t <= half_l + peer_gap and hi_t >= -half_l - peer_gap:
                        has_peer = True
                        break
                if has_peer:
                    break
            if has_peer:
                break
        if has_peer:
            kept.append(lines[idx])
    return kept


def snap_endpoints(lines, snap_dist=1.8):
    """Snap nearby endpoints within snap_dist while keeping long orthogonal lines strictly straight."""
    if not lines:
        return lines

    cell = max(snap_dist, 1.0)
    grid = defaultdict(list)
    pts = []
    seg_ortho = []  # (is_long_vert, is_long_horiz)
    for idx, seg in enumerate(lines):
        L = math.hypot(seg[2] - seg[0], seg[3] - seg[1])
        is_v = L >= 40.0 and abs(seg[0] - seg[2]) < 1e-4
        is_h = L >= 40.0 and abs(seg[1] - seg[3]) < 1e-4
        seg_ortho.append((is_v, is_h))
        for end_idx, (px, py) in enumerate(((seg[0], seg[1]), (seg[2], seg[3]))):
            pts.append([px, py, idx, end_idx])
            gx, gy = int(px // cell), int(py // cell)
            grid[(gx, gy)].append(len(pts) - 1)

    snapped_coords = {}
    visited = [False] * len(pts)
    for i, (px, py, idx, end_idx) in enumerate(pts):
        if visited[i]:
            continue
        gx, gy = int(px // cell), int(py // cell)
        cluster = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((gx + dx, gy + dy), ()):
                    if not visited[j]:
                        qx, qy = pts[j][0], pts[j][1]
                        if math.hypot(qx - px, qy - py) <= snap_dist:
                            cluster.append(j)
        if len(cluster) > 1:
            vx = [pts[j][0] for j in cluster if seg_ortho[pts[j][2]][0]]
            hy = [pts[j][1] for j in cluster if seg_ortho[pts[j][2]][1]]
            cx = round(sum(vx) / len(vx), 2) if vx else round(sum(pts[j][0] for j in cluster) / len(cluster), 2)
            cy = round(sum(hy) / len(hy), 2) if hy else round(sum(pts[j][1] for j in cluster) / len(cluster), 2)
            for j in cluster:
                visited[j] = True
                is_v, is_h = seg_ortho[pts[j][2]]
                sx = pts[j][0] if is_v else cx
                sy = pts[j][1] if is_h else cy
                snapped_coords[(pts[j][2], pts[j][3])] = (sx, sy)
        else:
            visited[i] = True

    out = []
    for idx, seg in enumerate(lines):
        p1 = snapped_coords.get((idx, 0), (seg[0], seg[1]))
        p2 = snapped_coords.get((idx, 1), (seg[2], seg[3]))
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= 1.5:
            out.append([p1[0], p1[1], p2[0], p2[1]])
    return out


def _extract_solid_blobs(mask_notext, min_diameter=12, approx_eps=1.1, coord_scale_x=1.0, coord_scale_y=1.0):
    """
    Extract genuinely thick solid-filled shapes (large arrows, solid blocks) via
    morphological opening + solidity/fill verification so closely-spaced parallel
    lines never merge into false HATCH blobs.
    """
    if np.count_nonzero(mask_notext) == 0:
        return []

    k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min_diameter, min_diameter))
    opened = cv2.morphologyEx(mask_notext, cv2.MORPH_OPEN, k_el)
    if np.count_nonzero(opened) == 0:
        return []

    cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fill_polys = []
    h, w = mask_notext.shape[:2]
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 60:
            continue
        hull = cv2.convexHull(c)
        hull_area = max(1.0, cv2.contourArea(hull))
        if (area / hull_area) < 0.76:
            continue
        x0, y0, bw, bh = cv2.boundingRect(c)
        probe = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(probe, [c - [x0, y0]], -1, 255, -1)
        p_total = max(1, np.count_nonzero(probe))
        ink_roi = mask_notext[y0:min(h, y0 + bh), x0:min(w, x0 + bw)]
        if (np.count_nonzero((probe > 0) & (ink_roi > 0)) / float(p_total)) < 0.88:
            continue
        pts = cv2.approxPolyDP(c, approx_eps, closed=True).reshape(-1, 2)
        if len(pts) >= 3:
            fill_polys.append([
                [round(float(p[0]) * coord_scale_x, 1), round(float(p[1]) * coord_scale_y, 1)]
                for p in pts
            ])
    return fill_polys


def _trace_skeleton_graph(mask_notext, approx_eps=1.8, spur_len=3.5, coord_scale_x=1.0, coord_scale_y=1.0):
    """
    Topological 1-pixel skeleton graph tracer:
    - Fills isolated 1px interior pinholes
    - Traces all node-to-node skeleton chains and closed loops without double-wall outlines
    - Emits circular loops as native CAD CIRCLEs and curves with tight loop tolerance
    - Prunes tiny <= spur_len skeletonization spurs at junctions
    - Simplifies via Douglas-Peucker, merges collinear segments, and snaps junctions cleanly.
    """
    if np.count_nonzero(mask_notext) == 0:
        return [], [], [], []

    fill_polys = _extract_solid_blobs(
        mask_notext, min_diameter=12, approx_eps=approx_eps,
        coord_scale_x=coord_scale_x, coord_scale_y=coord_scale_y,
    )

    m_bool = mask_notext > 0
    pad_m = np.pad(m_bool, 1, mode="constant", constant_values=False)
    pinhole = (~m_bool) & pad_m[:-2, 1:-1] & pad_m[2:, 1:-1] & pad_m[1:-1, :-2] & pad_m[1:-1, 2:]
    m_bool = m_bool | pinhole

    skel = skeletonize(m_bool)
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(skel.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)

    circles = []
    scale_avg = max(0.25, (coord_scale_x + coord_scale_y) * 0.5)
    mh, mw = m_bool.shape
    ctrs, hier = cv2.findContours((m_bool.astype(np.uint8)) * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for i_c, cnt in enumerate(ctrs):
            if hier[0][i_c][3] == -1 or len(cnt) < 12:
                continue
            area = cv2.contourArea(cnt)
            perim = cv2.arcLength(cnt, True)
            if area < 15.0 or area > 2600.0 or perim < 14.0:
                continue
            circ = 4.0 * math.pi * area / (perim * perim)
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if circ < 0.70 or min(bw, bh) < 5 or max(bw, bh) / float(min(bw, bh)) > 1.32:
                continue
            pts_c = cnt.reshape(-1, 2).astype(np.float32)
            (cx, cy), _ = cv2.minEnclosingCircle(pts_c)
            r_pts = np.hypot(pts_c[:, 0] - cx, pts_c[:, 1] - cy)
            r_hole = float(np.median(r_pts))
            if not (2.8 <= r_hole <= 25.0) or (float(np.std(r_pts)) / max(1.0, r_hole)) > 0.13:
                continue
            pad_r = int(math.ceil(r_hole + 5.0))
            rx0, rx1 = max(0, int(cx) - pad_r), min(mw, int(cx) + pad_r + 1)
            ry0, ry1 = max(0, int(cy) - pad_r), min(mh, int(cy) + pad_r + 1)
            ys_l, xs_l = np.where(skel[ry0:ry1, rx0:rx1])
            if len(xs_l) < 12:
                continue
            dx_l = (xs_l + rx0) - cx
            dy_l = (ys_l + ry0) - cy
            d_l = np.hypot(dx_l, dy_l)
            band = (d_l >= r_hole + 0.1) & (d_l <= r_hole + 3.2)
            if np.count_nonzero(band) < 12:
                continue
            r_skel = float(np.median(d_l[band]))
            angs_b = np.arctan2(dy_l[band], dx_l[band])
            if len(set(((angs_b + math.pi) / (2.0 * math.pi / 24.0)).astype(int) % 24)) < 18:
                continue
            circles.append([
                round(cx * coord_scale_x, 2),
                round(cy * coord_scale_y, 2),
                round(r_skel * scale_avg, 2),
            ])
            # Erase pure ring pixels while preserving junction pixels (deg >= 3) so touching stems connect cleanly
            erase_mask = (np.abs(d_l - r_skel) <= 1.2)
            ey = ys_l[erase_mask] + ry0
            ex = xs_l[erase_mask] + rx0
            keep_pure = deg[ey, ex] <= 2
            skel[ey[keep_pure], ex[keep_pure]] = False
            # Prune isolated 0-degree junction dots created by ring erasure
            roi_deg = cv2.filter2D(skel[ry0:ry1, rx0:rx1].astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)
            skel[ry0:ry1, rx0:rx1][roi_deg == 0] = False

    deg = cv2.filter2D(skel.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)

    sp = np.pad(skel, 1, mode="constant", constant_values=False)
    dp = np.pad(deg, 1, mode="constant", constant_values=0)
    is_node = sp & (dp != 2)
    visited = np.zeros_like(sp, dtype=bool)

    nbrs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    chains = []

    node_rc = np.argwhere(is_node)
    for r, c in node_rc:
        r, c = int(r), int(c)
        for dr, dc in nbrs:
            nr, nc = r + dr, c + dc
            if not sp[nr, nc]:
                continue
            if is_node[nr, nc]:
                if (r, c) < (nr, nc):
                    chains.append(([(c - 1, r - 1), (nc - 1, nr - 1)], False, dp[r, c] == 1 or dp[nr, nc] == 1))
                continue
            if visited[nr, nc]:
                continue
            chain = [(c - 1, r - 1)]
            cr, cc = nr, nc
            pr, pc = r, c
            while True:
                visited[cr, cc] = True
                chain.append((cc - 1, cr - 1))
                if is_node[cr, cc]:
                    break
                nxt = None
                for ddr, ddc in nbrs:
                    tr, tc = cr + ddr, cc + ddc
                    if (tr, tc) == (pr, pc):
                        continue
                    if sp[tr, tc] and (is_node[tr, tc] or not visited[tr, tc]):
                        nxt = (tr, tc)
                        break
                if nxt is None:
                    break
                pr, pc = cr, cc
                cr, cc = nxt
            end_deg1 = (dp[r, c] == 1) or (dp[cr, cc] == 1)
            chains.append((chain, False, end_deg1))

    rem_rc = np.argwhere(sp & (~visited) & (~is_node))
    for r, c in rem_rc:
        r, c = int(r), int(c)
        if visited[r, c]:
            continue
        chain = []
        cr, cc = r, c
        pr, pc = -1, -1
        while True:
            visited[cr, cc] = True
            chain.append((cc - 1, cr - 1))
            nxt = None
            for ddr, ddc in nbrs:
                tr, tc = cr + ddr, cc + ddc
                if (tr, tc) == (pr, pc):
                    continue
                if sp[tr, tc] and not visited[tr, tc]:
                    nxt = (tr, tc)
                    break
            if nxt is None:
                break
            pr, pc = cr, cc
            cr, cc = nxt
        if len(chain) >= 3:
            chains.append((chain, True, False))

    raw_lines = []
    polylines = []
    loop_eps = min(approx_eps, 0.55)

    for pts, is_loop, has_deg1 in chains:
        if not is_loop and has_deg1 and len(pts) <= 5:
            if math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) <= spur_len:
                continue
        arr = np.array(pts, dtype=np.float32)
        bbox_w = float(arr[:, 0].max() - arr[:, 0].min())
        bbox_h = float(arr[:, 1].max() - arr[:, 1].min())
        max_dim = max(bbox_w, bbox_h)

        if is_loop:
            if len(arr) >= 16:
                cx_m, cy_m = float(arr[:, 0].mean()), float(arr[:, 1].mean())
                radii = np.hypot(arr[:, 0] - cx_m, arr[:, 1] - cy_m)
                r_mean = float(radii.mean())
                if r_mean >= 4.0 and (float(radii.std()) / r_mean) <= 0.11:
                    circles.append([
                        round(cx_m * coord_scale_x, 2),
                        round(cy_m * coord_scale_y, 2),
                        round(r_mean * scale_avg, 2),
                    ])
                    continue
            if max_dim > 90.0:
                # Large closed borders/tables: emit as LINE segments so global straightening aligns them
                approx = cv2.approxPolyDP(arr, approx_eps, closed=True).reshape(-1, 2)
                if len(approx) >= 2:
                    for k_i in range(len(approx)):
                        p_a, p_b = approx[k_i], approx[(k_i + 1) % len(approx)]
                        x1, y1, x2, y2 = float(p_a[0]), float(p_a[1]), float(p_b[0]), float(p_b[1])
                        if math.hypot(x2 - x1, y2 - y1) >= 1.5:
                            raw_lines.append([x1, y1, x2, y2])
            else:
                approx = cv2.approxPolyDP(arr, loop_eps, closed=True).reshape(-1, 2)
                if len(approx) >= 3:
                    perim = sum(
                        math.hypot(float(approx[(k + 1) % len(approx)][0] - approx[k][0]),
                                   float(approx[(k + 1) % len(approx)][1] - approx[k][1]))
                        for k in range(len(approx))
                    )
                    if perim >= 24.0:
                        closed_pts = [
                            [round(float(p[0]) * coord_scale_x, 1), round(float(p[1]) * coord_scale_y, 1)]
                            for p in approx
                        ]
                        closed_pts.append(closed_pts[0])
                        polylines.append(closed_pts)
        else:
            chord_dx = float(arr[-1][0] - arr[0][0])
            chord_dy = float(arr[-1][1] - arr[0][1])
            chord_len = math.hypot(chord_dx, chord_dy)
            # Detect nearly-closed circular shapes broken by a 1-3px mask pinhole
            if max_dim <= 60.0 and len(arr) >= 12 and chord_len <= max(5.0, 0.45 * max_dim):
                cx_m, cy_m = float(arr[:, 0].mean()), float(arr[:, 1].mean())
                radii = np.hypot(arr[:, 0] - cx_m, arr[:, 1] - cy_m)
                r_mean = float(radii.mean())
                if r_mean >= 3.5 and (float(radii.std()) / r_mean) <= 0.14:
                    angs = np.arctan2(arr[:, 1] - cy_m, arr[:, 0] - cx_m)
                    octs = set(((angs + math.pi) / (math.pi / 4.0)).astype(int) % 8)
                    if len(octs) >= 7:
                        circles.append([
                            round(cx_m * coord_scale_x, 2),
                            round(cy_m * coord_scale_y, 2),
                            round(r_mean * scale_avg, 2),
                        ])
                        continue
            is_curved = False
            if max_dim <= 90.0 and len(arr) >= 6:
                if chord_len < 3.0:
                    is_curved = True
                else:
                    nx, ny = -chord_dy / chord_len, chord_dx / chord_len
                    perp_devs = np.abs((arr[:, 0] - arr[0][0]) * nx + (arr[:, 1] - arr[0][1]) * ny)
                    min_dev = max(1.6, chord_len * 0.08) if len(arr) < 10 else max(2.5, chord_len * 0.04)
                    if float(perp_devs.max()) > min_dev:
                        is_curved = True
            if is_curved:
                approx = cv2.approxPolyDP(arr, min(approx_eps, 0.48), closed=False).reshape(-1, 2)
                if len(approx) >= 3:
                    arc_len = sum(
                        math.hypot(float(approx[k + 1][0] - approx[k][0]), float(approx[k + 1][1] - approx[k][1]))
                        for k in range(len(approx) - 1)
                    )
                    min_arc = 22.0 if (has_deg1 and max_dim < 20.0) else 6.0
                    if arc_len >= min_arc:
                        polylines.append([
                            [round(float(p[0]) * coord_scale_x, 1), round(float(p[1]) * coord_scale_y, 1)]
                            for p in approx
                        ])
                elif len(approx) == 2:
                    x1, y1 = float(approx[0][0]), float(approx[0][1])
                    x2, y2 = float(approx[1][0]), float(approx[1][1])
                    if math.hypot(x2 - x1, y2 - y1) >= 1.5:
                        raw_lines.append([x1, y1, x2, y2])
            else:
                approx = cv2.approxPolyDP(arr, approx_eps, closed=False).reshape(-1, 2)
                if len(approx) >= 2:
                    for k_i in range(len(approx) - 1):
                        x1, y1 = float(approx[k_i][0]), float(approx[k_i][1])
                        x2, y2 = float(approx[k_i + 1][0]), float(approx[k_i + 1][1])
                        if math.hypot(x2 - x1, y2 - y1) >= 1.5:
                            raw_lines.append([x1, y1, x2, y2])

    merged = merge_collinear_segments(
        raw_lines, max_angle_deg=2.0, max_perp_dist=2.4 / scale_avg, max_gap=6.0 / scale_avg
    )
    snapped = snap_endpoints(merged, snap_dist=1.8 / scale_avg)

    if coord_scale_x != 1.0 or coord_scale_y != 1.0:
        snapped = [
            [round(l[0] * coord_scale_x, 2), round(l[1] * coord_scale_y, 2),
             round(l[2] * coord_scale_x, 2), round(l[3] * coord_scale_y, 2)]
            for l in snapped
        ]
    snapped = prune_isolated_noise_lines(snapped, min_isolated_len=4.0, connect_dist=2.5)

    return snapped, polylines, fill_polys, circles


def _normalize_ocr_text(txt):
    """Normalize fullwidth Unicode parentheses/punctuation and smart quotes to clean CAD ASCII."""
    if not txt:
        return ""
    out = []
    for ch in txt:
        o = ord(ch)
        if 0xFF01 <= o <= 0xFF5E:
            out.append(chr(o - 0xFEE0))
        elif ch in ("\u2018", "\u2019", "\u2032"):
            out.append("'")
        elif ch in ("\u201c", "\u201d", "\u2033"):
            out.append('"')
        elif ch in ("\u2013", "\u2014", "\u2212"):
            out.append("-")
        elif ch == "\u00a0":
            out.append(" ")
        else:
            out.append(ch)
    res = "".join(out).strip()
    # Fix OHE implantation 'i=' misread as 'j=' or '1=' on low-contrast 200 DPI scans
    res = re.sub(r"(?<![A-Za-z0-9])(?:j|1)\s*=\s*(\d+\.\d+)", r"i=\1", res)
    return res


def _strip_leading_keyhole_char(txt, poly_f):
    """Strip spurious leading [QO0] read from an adjacent keyhole circle on crank-handle CH## labels."""
    m = re.match(r"^[QO0](CH\d+[A-Za-z0-9/-]*)$", txt)
    if not m or len(txt) < 4:
        return txt, poly_f
    frac = 1.0 / float(len(txt))
    new_poly = poly_f.copy()
    new_poly[0] = poly_f[0] + (poly_f[1] - poly_f[0]) * frac
    new_poly[3] = poly_f[3] + (poly_f[2] - poly_f[3]) * frac
    return m.group(1), new_poly


def _is_valid_ocr_box(txt, conf, bw, bh):
    """Reject CJK/Devanagari artifacts, cursive signature hallucinations, symbols, and sideways boxes."""
    if not txt or conf < 0.54 or _has_cjk(txt):
        return False
    if any("\u0900" <= ch <= "\u097f" for ch in txt):
        return False
    if conf < 0.78 and not any(ch.isalnum() for ch in txt):
        return False
    if len(txt) == 1 and txt in "?!|/:.,;~'`" and conf < 0.85:
        return False
    if len(txt) >= 3 and len(set(txt)) == 1 and txt[0].upper() in ("X", "-", "_", ".", "=", "|", "/"):
        return False
    if len(txt) > 1 and bh > bw * 1.15:
        return False
    if bh > 180.0:
        return False
    # Reject cursive/non-Latin signature hallucinations (e.g. '5yDe>as//2=26', '/g/kaa', 'g-tb')
    if any(ch in "><~^{}\\" for ch in txt):
        return False
    alnum = sum(ch.isalnum() for ch in txt)
    if len(txt) >= 4 and alnum < len(txt) * 0.50:
        return False
    if conf < 0.72 and txt != "f":
        if len(txt) <= 3 and (txt[0] in "/-" or any(ch.islower() for ch in txt)):
            return False
        if len(txt) >= 4 and sum(ch in "/=-" for ch in txt) >= 2 and any(ch.islower() for ch in txt):
            return False
    return True


def _run_dual_ocr_on_tile(img_bgr, ocr_engine, vert_mode="ccw", ink_hint=None, zoom_ocr=1.0):
    """
    Run RapidOCR on balanced overlapping sub-windows in 0-deg and vertical orientation(s).
    Crops each window to active ink and upscales low-DPI crowded crops when zoom_ocr > 1.0.
    """
    if ocr_engine is None:
        return []

    h, w = img_bgr.shape[:2]
    raw_dets = []

    def _window_spans(total, target_win=2600, min_ov=500):
        if total <= target_win:
            return [(0, total)]
        step = max(400, target_win - min_ov)
        n = max(2, int(math.ceil((total - min_ov) / float(step))))
        win_len = int(math.ceil((total + (n - 1) * min_ov) / float(n)))
        spans = []
        for idx in range(n):
            s = idx * (win_len - min_ov)
            e = min(total, s + win_len)
            if idx == n - 1 and e < total:
                e = total
                s = max(0, e - win_len)
            spans.append((s, e))
        return spans

    t_win = 2100 if zoom_ocr > 1.05 else 2600
    y_spans = _window_spans(h, target_win=t_win, min_ov=480) if (h > t_win or w > t_win) else [(0, h)]
    x_spans = _window_spans(w, target_win=t_win, min_ov=480) if (h > t_win or w > t_win) else [(0, w)]
    modes = ("ccw", "cw") if vert_mode == "both" else (("cw",) if vert_mode == "cw" else ("ccw",))

    def _touches_internal_seam(pts, ww, wh, is_left, is_right, is_top, is_bot):
        px0, py0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        px1, py1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        pad_s = 6.0
        if not is_left and px0 <= pad_s:
            return True
        if not is_right and px1 >= ww - pad_s:
            return True
        if not is_top and py0 <= pad_s:
            return True
        if not is_bot and py1 >= wh - pad_s:
            return True
        return False

    def _collect_dets(items, inv_z, vm, sw_s, sh_s, sub_x0, sub_y0, c_is_left, c_is_right, c_is_top, c_is_bot):
        for item in (items or []):
            txt = _normalize_ocr_text(str(item[1]))
            conf = float(item[2])
            pts_z = np.array(item[0], dtype=np.float32) * inv_z
            bw = math.hypot(pts_z[1][0] - pts_z[0][0], pts_z[1][1] - pts_z[0][1])
            bh = math.hypot(pts_z[3][0] - pts_z[0][0], pts_z[3][1] - pts_z[0][1])
            if not _is_valid_ocr_box(txt, conf, bw, bh):
                continue
            if vm is None:
                pts_l = pts_z
            elif vm == "cw":
                pts_l = np.stack([pts_z[:, 1], sh_s - 1.0 - pts_z[:, 0]], axis=1)
            else:
                pts_l = np.stack([sw_s - 1.0 - pts_z[:, 1], pts_z[:, 0]], axis=1)
            on_seam = _touches_internal_seam(pts_l, sw_s, sh_s, c_is_left, c_is_right, c_is_top, c_is_bot)
            pts = pts_l.copy()
            pts[:, 0] += sub_x0
            pts[:, 1] += sub_y0
            txt, pts = _strip_leading_keyhole_char(txt, pts)
            raw_dets.append((pts, txt, conf, bw >= bh * 0.85 or len(txt) <= 1, not on_seam))

    for wy0, wy1 in y_spans:
        is_top = (wy0 == 0)
        is_bot = (wy1 >= h)
        for wx0, wx1 in x_spans:
            is_left = (wx0 == 0)
            is_right = (wx1 >= w)
            sub_x0, sub_y0, sub_x1, sub_y1 = wx0, wy0, wx1, wy1
            c_is_left, c_is_right, c_is_top, c_is_bot = is_left, is_right, is_top, is_bot
            if ink_hint is not None:
                hint_win = ink_hint[wy0:wy1, wx0:wx1]
                if int(np.count_nonzero(hint_win)) < 250:
                    continue
                ys_nz = np.where(np.any(hint_win, axis=1))[0]
                xs_nz = np.where(np.any(hint_win, axis=0))[0]
                if len(ys_nz) == 0 or len(xs_nz) == 0:
                    continue
                pad_crop = 24
                wh_l, ww_l = wy1 - wy0, wx1 - wx0
                ay0 = max(0, int(ys_nz[0]) - pad_crop)
                ay1 = min(wh_l, int(ys_nz[-1]) + 1 + pad_crop)
                ax0 = max(0, int(xs_nz[0]) - pad_crop)
                ax1 = min(ww_l, int(xs_nz[-1]) + 1 + pad_crop)
                if ay1 - ay0 < 16 or ax1 - ax0 < 16:
                    continue
                sub_y0, sub_y1 = wy0 + ay0, wy0 + ay1
                sub_x0, sub_x1 = wx0 + ax0, wx0 + ax1
                c_is_left = is_left or (ax0 > 0)
                c_is_right = is_right or (ax1 < ww_l)
                c_is_top = is_top or (ay0 > 0)
                c_is_bot = is_bot or (ay1 < wh_l)

            sub = img_bgr[sub_y0:sub_y1, sub_x0:sub_x1]
            sh_s, sw_s = sub.shape[:2]
            if float(np.median(sub[::4, ::4])) < 222.0:
                sm_b = cv2.resize(sub, (max(1, sw_s // 4), max(1, sh_s // 4)), interpolation=cv2.INTER_AREA)
                bg_b = cv2.resize(cv2.medianBlur(sm_b, 7), (sw_s, sh_s), interpolation=cv2.INTER_LINEAR)
                sub_ocr_src = np.clip(
                    255.0 - 1.50 * np.maximum(0.0, bg_b.astype(np.float32) - sub.astype(np.float32)),
                    0, 255,
                ).astype(np.uint8)
            else:
                sub_ocr_src = sub

            eff_zoom = min(float(zoom_ocr), 2850.0 / max(1, max(sh_s, sw_s))) if zoom_ocr > 1.05 else 1.0
            if eff_zoom > 1.05:
                sub_ocr = cv2.resize(sub_ocr_src, None, fx=eff_zoom, fy=eff_zoom, interpolation=cv2.INTER_CUBIC)
                inv_z = 1.0 / eff_zoom
            else:
                sub_ocr = sub_ocr_src
                inv_z = 1.0

            try:
                r0, _ = ocr_engine(sub_ocr)
            except Exception:
                r0 = None
            _collect_dets(r0, inv_z, None, sw_s, sh_s, sub_x0, sub_y0, c_is_left, c_is_right, c_is_top, c_is_bot)

            for vm in modes:
                rot_flag = cv2.ROTATE_90_CLOCKWISE if vm == "cw" else cv2.ROTATE_90_COUNTERCLOCKWISE
                img90 = cv2.rotate(sub_ocr, rot_flag)
                try:
                    r90, _ = ocr_engine(img90)
                except Exception:
                    r90 = None
                _collect_dets(r90, inv_z, vm, sw_s, sh_s, sub_x0, sub_y0, c_is_left, c_is_right, c_is_top, c_is_bot)

    # Deduplicate overlapping detections across orientations and sub-windows (prefer unclipped, longer upright reads)
    raw_dets.sort(key=lambda d: (d[4], d[3], len(d[1]) * d[2], d[2]), reverse=True)
    kept = []
    for pts, txt, conf, upright, _ in raw_dets:
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        area = max(1.0, (x1 - x0) * (y1 - y0))
        dup = False
        for kpts, _, _, _ in kept:
            kx0, ky0 = float(kpts[:, 0].min()), float(kpts[:, 1].min())
            kx1, ky1 = float(kpts[:, 0].max()), float(kpts[:, 1].max())
            ix0, iy0 = max(x0, kx0), max(y0, ky0)
            ix1, iy1 = min(x1, kx1), min(y1, ky1)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                karea = max(1.0, (kx1 - kx0) * (ky1 - ky0))
                if inter / min(area, karea) > 0.35:
                    dup = True
                    break
        if not dup:
            kept.append((pts, txt, conf, upright))
    return kept


def _component_aware_text_mask(ink_mask, text_boxes):
    """
    Mask ONLY ink glyphs inside OCR bounding boxes, protecting H/V and diagonal straight
    lines so glyphs touching tracks or table borders are cleanly removed without breaking lines.
    """
    if not text_boxes or np.count_nonzero(ink_mask) == 0:
        return np.zeros_like(ink_mask)

    h, w = ink_mask.shape[:2]
    box_mask = np.zeros((h, w), dtype=np.uint8)
    for poly_f in text_boxes:
        cv2.fillPoly(box_mask, [poly_f.astype(np.int32)], 255)
    box_mask = cv2.dilate(box_mask, np.ones((5, 5), dtype=np.uint8))

    # Pass 1: isolated glyph components cleanly inside OCR boxes
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask)
    glyph_mask = np.zeros_like(ink_mask)
    if num_l > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        inside_counts = np.bincount(labels.ravel(), weights=(box_mask > 0).astype(np.int32).ravel(), minlength=num_l)
        is_glyph = inside_counts >= areas * 0.82
        is_glyph[0] = False
        glyph_mask = is_glyph[labels].astype(np.uint8) * 255

    # Pass 2: protect straight lines at ALL angles (H, V, and diagonal) so touching glyphs disconnect cleanly
    rem = cv2.bitwise_and(ink_mask, cv2.bitwise_not(glyph_mask))
    if np.count_nonzero(cv2.bitwise_and(rem, box_mask)) > 0:
        horiz = cv2.morphologyEx(rem, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))
        vert = cv2.morphologyEx(rem, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25)))
        protected = horiz | vert
        hough_segs = cv2.HoughLinesP(rem, 1, np.pi / 180.0, threshold=30, minLineLength=35, maxLineGap=3)
        if hough_segs is not None:
            for seg in hough_segs.reshape(-1, 4):
                cv2.line(protected, (int(seg[0]), int(seg[1])), (int(seg[2]), int(seg[3])), 255, thickness=2)
        protected = cv2.dilate(protected, np.ones((3, 3), dtype=np.uint8))
        rem_unprot = cv2.bitwise_and(rem, cv2.bitwise_not(protected))
        n2, l2, s2, _ = cv2.connectedComponentsWithStats(rem_unprot)
        if n2 > 1:
            a2 = s2[:, cv2.CC_STAT_AREA]
            in2 = np.bincount(l2.ravel(), weights=(box_mask > 0).astype(np.int32).ravel(), minlength=n2)
            g2 = (in2 >= a2 * 0.82) & (a2 <= 4000)
            g2[0] = False
            glyph_mask |= g2[l2].astype(np.uint8) * 255

    return glyph_mask


def _measure_text_ink_metrics(full_ink, poly_f, txt_str):
    """
    Measure true glyph cap-height, baseline origin, and width factor directly from
    central glyph components inside the OCR bounding box so adjacent text lines or
    crossing tracks never inflate text size or shift text onto neighbors.
    """
    pt0, pt1, _, pt3 = poly_f[0], poly_f[1], poly_f[2], poly_f[3]
    bw = math.hypot(pt1[0] - pt0[0], pt1[1] - pt0[1])
    bh = math.hypot(pt3[0] - pt0[0], pt3[1] - pt0[1])
    fallback_h = max(bh * 0.68, 8.0)

    pw, ph = int(round(bw)), int(round(bh))
    if pw < 4 or ph < 4:
        return pt3, fallback_h, 0.80

    src = np.array([pt0, pt1, poly_f[2]], dtype=np.float32)
    dst = np.array([[0.0, 0.0], [float(pw), 0.0], [float(pw), float(ph)]], dtype=np.float32)
    mat = cv2.getAffineTransform(src, dst)
    patch = cv2.warpAffine(full_ink, mat, (pw, ph), flags=cv2.INTER_NEAREST)

    # Strip full-width adjacent border/underline rows near top/bottom edges
    row_sums = (patch > 0).sum(axis=1)
    edge_band = max(2, int(round(ph * 0.22)))
    for r_idx in range(ph):
        if (r_idx < edge_band or r_idx >= ph - edge_band) and row_sums[r_idx] > pw * 0.68:
            patch[r_idx, :] = 0

    num_c, lbl_c, st_c, cent_c = cv2.connectedComponentsWithStats(patch)
    glyph_hs = []
    glyph_bottoms = []
    glyph_xs_min = []
    glyph_xs_max = []

    if num_c > 1:
        for i in range(1, num_c):
            area = st_c[i, cv2.CC_STAT_AREA]
            cx0, cy0, cw, ch, _ = st_c[i]
            cy_mid = float(cent_c[i, 1])
            if area < 5 or ch < 6:
                continue
            # Ignore neighboring lines or crossing bars near box edges or spanning the full width
            if len(txt_str) >= 3 and cw >= pw * 0.80:
                continue
            if ch > ph * 0.88:
                continue
            if not (0.16 * ph <= cy_mid <= 0.84 * ph):
                continue
            glyph_hs.append(float(ch))
            glyph_bottoms.append(float(cy0 + ch))
            glyph_xs_min.append(float(cx0))
            glyph_xs_max.append(float(cx0 + cw))

    if not glyph_hs:
        return pt3, fallback_h, 0.80

    raw_h = float(np.percentile(glyph_hs, 75))
    has_descender = any(c in "gjpqy," for c in txt_str)
    cap_h = raw_h * 0.85 if has_descender else raw_h
    cap_h = max(max(8.0, bh * 0.38), min(bh * 0.82, cap_h))

    base_y_patch = float(np.median(glyph_bottoms))
    if has_descender:
        base_y_patch -= raw_h * 0.15
    x_min = float(min(glyph_xs_min))
    x_max = float(max(glyph_xs_max))
    span_w = max(1.0, x_max - x_min)

    ux, uy = (pt1[0] - pt0[0]) / max(bw, 1e-6), (pt1[1] - pt0[1]) / max(bw, 1e-6)
    vx, vy = (pt3[0] - pt0[0]) / max(bh, 1e-6), (pt3[1] - pt0[1]) / max(bh, 1e-6)
    ox = pt0[0] + x_min * ux + base_y_patch * vx
    oy = pt0[1] + x_min * uy + base_y_patch * vy

    if len(txt_str) >= 2:
        expected_w = len(txt_str) * cap_h * 0.72
        width_factor = max(0.55, min(1.10, span_w / max(1.0, expected_w)))
    else:
        width_factor = 0.80

    return (ox, oy), cap_h, width_factor


def process_tile_task(tile_args):
    """
    Worker process task for a single tile.
    Supports optional high-DPI retry path where extracted geometry is scaled back
    into canonical base-tile pixel coordinates using independent X/Y scale factors.
    """
    cached_texts = None
    vert_mode = "ccw"
    zoom_ocr = 1.0
    highlighted_only = False
    if len(tile_args) == 4:
        tile_id, tile_path, y_offset, tolerance = tile_args
        eval_ref_path, adaptive_c, approx_eps, coord_scale_x, coord_scale_y = tile_path, 18, 1.8, 1.0, 1.0
    elif len(tile_args) == 8:
        tile_id, tile_path, eval_ref_path, y_offset, tolerance, adaptive_c, approx_eps, coord_scale = tile_args
        coord_scale_x = coord_scale_y = coord_scale
    elif len(tile_args) == 9:
        tile_id, tile_path, eval_ref_path, y_offset, tolerance, adaptive_c, approx_eps, coord_scale, cached_texts = tile_args
        coord_scale_x = coord_scale_y = coord_scale
    elif len(tile_args) == 10:
        tile_id, tile_path, eval_ref_path, y_offset, tolerance, adaptive_c, approx_eps, coord_scale_x, coord_scale_y, cached_texts = tile_args
    elif len(tile_args) == 11:
        tile_id, tile_path, eval_ref_path, y_offset, tolerance, adaptive_c, approx_eps, coord_scale_x, coord_scale_y, cached_texts, vert_mode = tile_args
    elif len(tile_args) == 12:
        tile_id, tile_path, eval_ref_path, y_offset, tolerance, adaptive_c, approx_eps, coord_scale_x, coord_scale_y, cached_texts, vert_mode, zoom_ocr = tile_args
    else:
        tile_id, tile_path, eval_ref_path, y_offset, tolerance, adaptive_c, approx_eps, coord_scale_x, coord_scale_y, cached_texts, vert_mode, zoom_ocr, highlighted_only = tile_args

    img = cv2.imread(tile_path, cv2.IMREAD_COLOR)
    if img is None:
        return None

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Color separation & crease/noise despeckling
    clean_black, mask_red = extract_ink_masks(img, adaptive_c=adaptive_c, highlighted_only=highlighted_only)
    full_ink = clean_black | mask_red

    # 2. OCR with RapidOCR (dual-orientation + sub-tiled, or reuse pass-1 texts)
    texts = []
    flagged_texts = []
    text_poly_list = []

    if cached_texts is not None:
        inv_sx = 1.0 / max(coord_scale_x, 1e-6)
        inv_sy = 1.0 / max(coord_scale_y, 1e-6)
        for entry in cached_texts:
            texts.append(entry)
            if entry["confidence"] < 0.70:
                flagged_texts.append(entry)
            poly_f = np.array(entry["box"], dtype=np.float32)
            poly_f[:, 0] *= inv_sx
            poly_f[:, 1] *= inv_sy
            text_poly_list.append(poly_f)
    else:
        ocr_engine = get_worker_ocr()
        dets = _run_dual_ocr_on_tile(img, ocr_engine, vert_mode=vert_mode, ink_hint=full_ink, zoom_ocr=zoom_ocr)
        for poly_f, txt_str, conf, _ in dets:
            pt0, pt1, _, pt3 = poly_f[0], poly_f[1], poly_f[2], poly_f[3]
            dx = float(pt1[0] - pt0[0])
            dy = float(pt1[1] - pt0[1])
            angle = math.degrees(math.atan2(-dy, dx)) % 360.0
            origin, cap_h_px, width_factor = _measure_text_ink_metrics(full_ink, poly_f, txt_str)
            is_vert = abs(angle - 90.0) < 35.0 or abs(angle - 270.0) < 35.0

            text_poly_list.append(poly_f)

            bx0 = max(0, int(np.floor(poly_f[:, 0].min())))
            by0 = max(0, int(np.floor(poly_f[:, 1].min())))
            bx1 = min(w, int(np.ceil(poly_f[:, 0].max())))
            by1 = min(h, int(np.ceil(poly_f[:, 1].max())))
            red_px = np.count_nonzero(mask_red[by0:by1, bx0:bx1])
            blk_px = np.count_nonzero(clean_black[by0:by1, bx0:bx1])
            text_color = "RED" if (red_px > blk_px * 1.15 and red_px >= 10) else "BLACK"

            avg_scale = (coord_scale_x + coord_scale_y) * 0.5
            entry = {
                "text": txt_str,
                "confidence": round(conf, 4),
                "color": text_color,
                "box": [[round(float(p[0]) * coord_scale_x, 1), round(float(p[1]) * coord_scale_y, 1)] for p in poly_f],
                "origin": [round(float(origin[0]) * coord_scale_x, 1), round(float(origin[1]) * coord_scale_y, 1)],
                "height": max(round(cap_h_px * avg_scale, 1), 8.0),
                "width_factor": round(width_factor, 3),
                "angle": round(angle, 1),
                "is_vert": is_vert,
                "tile": tile_id,
            }
            texts.append(entry)
            if conf < 0.70:
                flagged_texts.append(entry)

    glyph_mask_black = _component_aware_text_mask(clean_black, text_poly_list)
    glyph_mask_red = _component_aware_text_mask(mask_red, text_poly_list)
    text_mask_combined = glyph_mask_black | glyph_mask_red

    # 3. Verified Symbol Detection (excluding text regions) & mask out detected symbols to avoid double drawing
    symbols = detect_symbols(gray, red_mask=mask_red, text_mask=text_mask_combined, ink_mask=full_ink)
    sym_mask = np.zeros((h, w), dtype=np.uint8)
    for s in symbols:
        cv2.circle(sym_mask, (int(round(s["x"])), int(round(s["y"]))), int(round(s.get("radius", 8.0))) + 3, 255, -1)
    if coord_scale_x != 1.0 or coord_scale_y != 1.0:
        avg_s = (coord_scale_x + coord_scale_y) * 0.5
        for s in symbols:
            s["x"] = round(s["x"] * coord_scale_x, 1)
            s["y"] = round(s["y"] * coord_scale_y, 1)
            s["radius"] = round(s["radius"] * avg_s, 1)

    mask_black_no_text = cv2.bitwise_and(clean_black, cv2.bitwise_not(glyph_mask_black | sym_mask))
    mask_red_no_text = cv2.bitwise_and(mask_red, cv2.bitwise_not(glyph_mask_red | sym_mask))

    # 4. Clean centerline + solid-blob + circle vectorization
    merged_black, black_polys, black_fills, black_circles = _trace_skeleton_graph(
        mask_black_no_text, approx_eps=approx_eps, coord_scale_x=coord_scale_x, coord_scale_y=coord_scale_y
    )
    merged_red, red_polys, red_fills, red_circles = _trace_skeleton_graph(
        mask_red_no_text, approx_eps=approx_eps, coord_scale_x=coord_scale_x, coord_scale_y=coord_scale_y
    )

    del img, gray, clean_black, mask_red, full_ink, mask_black_no_text, mask_red_no_text
    del glyph_mask_black, glyph_mask_red, text_mask_combined, sym_mask

    # 5. Per-tile Light-Box screening at 150 DPI against canonical base tile
    ref_img = cv2.imread(eval_ref_path, cv2.IMREAD_COLOR)
    ref_h, ref_w = ref_img.shape[:2]
    all_lines = merged_black + merged_red
    all_polys = black_polys + red_polys
    all_fills = black_fills + red_fills
    all_circles = black_circles + red_circles
    eval_result = evaluate_tile_ink(
        ref_img,
        all_lines,
        texts,
        symbols,
        tolerance_px=tolerance,
        polylines=all_polys,
        eval_scale=0.5,
        adaptive_c=18,
        fills=all_fills,
        circles=all_circles,
        highlighted_only=highlighted_only,
    )
    eval_result.pop("heatmap", None)

    return {
        "tile_id": tile_id,
        "y_offset": y_offset,
        "width": ref_w,
        "height": ref_h,
        "black_lines": merged_black,
        "red_lines": merged_red,
        "black_polys": black_polys,
        "red_polys": red_polys,
        "black_fills": black_fills,
        "red_fills": red_fills,
        "black_circles": black_circles,
        "red_circles": red_circles,
        "texts": texts,
        "flagged": flagged_texts,
        "symbols": symbols,
        "eval": eval_result,
    }


def _clip_line_to_y_band(x1, y1, x2, y2, y_min, y_max):
    """Clip a 2D line segment strictly to the horizontal strip [y_min, y_max]."""
    if y1 > y2:
        x1, y1, x2, y2 = x2, y2, x1, y1
    if y2 < y_min or y1 > y_max:
        return None
    dy = y2 - y1
    if dy < 1e-6:
        if y_min <= y1 < y_max:
            return [x1, y1, x2, y2]
        return None
    if y1 < y_min:
        t = (y_min - y1) / dy
        x1 = x1 + t * (x2 - x1)
        y1 = y_min
    if y2 > y_max:
        t = (y_max - y1) / dy
        x2 = x1 + t * (x2 - x1)
        y2 = y_max
    if math.hypot(x2 - x1, y2 - y1) < 1.0:
        return None
    return [x1, y1, x2, y2]


def _clip_line_to_rect(x1, y1, x2, y2, x_min, y_min, x_max, y_max):
    """Clip a 2D line segment strictly to the rectangle [x_min, x_max] x [y_min, y_max] (Liang-Barsky)."""
    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - x_min), (dx, x_max - x1), (-dy, y1 - y_min), (dy, y_max - y1)):
        if abs(p) < 1e-9:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    cx1, cy1 = x1 + t0 * dx, y1 + t0 * dy
    cx2, cy2 = x1 + t1 * dx, y1 + t1 * dy
    if math.hypot(cx2 - cx1, cy2 - cy1) < 1.0:
        return None
    return [cx1, cy1, cx2, cy2]


def _extract_cropped_page_raster(doc, page, dpi):
    """
    Extract raster image aligned strictly with page.rect (respecting PDF CropBox).
    Safely bypasses get_image_info on giant roll images (>400MP) that exceed MuPDF limits.
    """
    page_rect = page.rect
    imgs = page.get_images()
    if len(imgs) == 1 and page.rotation == 0:
        bbox = None
        try:
            infos = page.get_image_info(xrefs=True)
            if infos:
                bbox = pymupdf.Rect(infos[0]["bbox"])
        except Exception:
            bbox = None

        base_img = doc.extract_image(imgs[0][0])
        arr = np.frombuffer(base_img["image"], dtype=np.uint8)
        raw_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if raw_img is not None:
            raw_h, raw_w = raw_img.shape[:2]
            if bbox is not None and bbox.width > 0 and bbox.height > 0:
                x0_px = max(0, int(round((page_rect.x0 - bbox.x0) / bbox.width * raw_w)))
                x1_px = min(raw_w, int(round((page_rect.x1 - bbox.x0) / bbox.width * raw_w)))
                y0_px = max(0, int(round((page_rect.y0 - bbox.y0) / bbox.height * raw_h)))
                y1_px = min(raw_h, int(round((page_rect.y1 - bbox.y0) / bbox.height * raw_h)))
                if x1_px > x0_px and y1_px > y0_px:
                    return np.ascontiguousarray(raw_img[y0_px:y1_px, x0_px:x1_px])
            else:
                cb = page.cropbox
                mb = page.mediabox
                if mb.width > 0 and mb.height > 0:
                    x0_px = max(0, int(round((cb.x0 - mb.x0) / mb.width * raw_w)))
                    x1_px = min(raw_w, int(round((cb.x1 - mb.x0) / mb.width * raw_w)))
                    y0_px = max(0, int(round((cb.y0 - mb.y0) / mb.height * raw_h)))
                    y1_px = min(raw_h, int(round((cb.y1 - mb.y0) / mb.height * raw_h)))
                    if x1_px > x0_px and y1_px > y0_px:
                        return np.ascontiguousarray(raw_img[y0_px:y1_px, x0_px:x1_px])
            return np.ascontiguousarray(raw_img)

    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, pix.n))
    if pix.n == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if pix.n == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def _clean_platen_and_tape_margins(img_bgr):
    """
    When an aged cream/tan roll scan sits inside bright white scanner platen borders
    with narrow top/bottom tape tabs or torn paper edge shadows, cleanly white-fill
    only the external platen margins without touching the inner CAD border frame.
    """
    h, w = img_bgr.shape[:2]
    if h < 4000 or w < 2000:
        return img_bgr
    ds = 8
    sw, sh = max(1, w // ds), max(1, h // ds)
    sg = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)

    left_edge = float(np.median(sg[sh // 4:3 * sh // 4, :max(2, int(0.02 * sw))]))
    right_edge = float(np.median(sg[sh // 4:3 * sh // 4, max(0, sw - max(2, int(0.02 * sw))):]))
    center_med = float(np.median(sg[sh // 4:3 * sh // 4, sw // 4:3 * sw // 4]))
    if left_edge < 232 or right_edge < 232 or center_med > 222:
        return img_bgr

    is_paper = sg < 214
    row_counts = is_paper.sum(axis=1)
    full_rows = row_counts > (sw * 0.62)
    if np.count_nonzero(full_rows) < sh * 0.50:
        return img_bgr

    y_valid = np.where(full_rows)[0]
    y_top_px = int(y_valid[0]) * ds
    y_bot_px = min(h, (int(y_valid[-1]) + 1) * ds)
    if y_top_px > 6:
        img_bgr[:max(0, y_top_px - 6), :] = 255
    if y_bot_px < h - 6:
        img_bgr[min(h, y_bot_px + 6):, :] = 255

    # Per-row sheet left/right paper envelope smoothed across 600px vertical median
    pad_edge = 16
    xl_arr = np.full(sh, 0, dtype=np.float32)
    xr_arr = np.full(sh, sw - 1, dtype=np.float32)
    for r in range(sh):
        xs = np.where(is_paper[r])[0]
        if len(xs) >= sw * 0.45:
            xl_arr[r] = float(xs[0]) * ds + pad_edge
            xr_arr[r] = float(xs[-1]) * ds - pad_edge
        elif r > 0:
            xl_arr[r] = xl_arr[r - 1]
            xr_arr[r] = xr_arr[r - 1]
    def _med1d(arr, half_w=32):
        n_a = len(arr)
        return [float(np.median(arr[max(0, i - half_w):min(n_a, i + half_w + 1)])) for i in range(n_a)]

    xl_med = _med1d(xl_arr, 32)
    xr_med = _med1d(xr_arr, 32)
    for r_y in range(h):
        sr = min(sh - 1, r_y // ds)
        xl = int(xl_med[sr])
        xr = int(xr_med[sr])
        if 20 < xl < w * 0.25:
            img_bgr[r_y, :xl] = 255
        if w * 0.75 < xr < w - 20:
            img_bgr[r_y, xr:] = 255
    return img_bgr


def _clean_wide_roller_margins(img_bgr):
    """
    On ultra-wide horizontal roll scans (w > 3*h) with top/bottom scanner roller shadows
    far outside the continuous outer horizontal CAD frame borders, white-fill only empty
    outer roller bands while keeping generous margin outside the frame border.
    """
    h, w = img_bgr.shape[:2]
    if w < 15000 or w < h * 3:
        return img_bgr
    xs_s = np.linspace(int(w * 0.12), int(w * 0.88), 240, dtype=np.int32)
    g_strip = cv2.cvtColor(img_bgr[:, xs_s], cv2.COLOR_BGR2GRAY)
    row_dark = (g_strip < 145).mean(axis=1)
    top_cands = np.where(row_dark[int(h * 0.10):int(h * 0.35)] > 0.55)[0]
    bot_cands = np.where(row_dark[int(h * 0.65):int(h * 0.90)] > 0.55)[0]
    if len(top_cands) == 0 or len(bot_cands) == 0:
        return img_bgr
    y_top_frame = int(top_cands[0]) + int(h * 0.10)
    y_bot_frame = int(bot_cands[-1]) + int(h * 0.65)
    if (y_bot_frame - y_top_frame) < h * 0.42:
        return img_bgr
    pad = 24
    if y_top_frame > pad + 80:
        img_bgr[:y_top_frame - pad, :] = 255
    if y_bot_frame + pad < h - 80:
        img_bgr[y_bot_frame + pad:, :] = 255
    return img_bgr


def _detect_vertical_ocr_mode(img_bgr):
    """Probe 3 centered 1400x1400 patches along the long axis to pick 'cw' vs 'ccw' vertical OCR."""
    try:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR(use_angle_cls=False, intra_op_num_threads=2)
    except Exception:
        return "ccw"
    h, w = img_bgr.shape[:2]
    if h < 1000 or w < 1000:
        return "ccw"
    cw_score = 0.0
    ccw_score = 0.0
    wide_mode = (w > h * 1.5)
    for frac in (0.25, 0.50, 0.75):
        if wide_mode:
            x0 = max(0, min(w - 1400, int(w * frac) - 700))
            x1 = min(w, x0 + 1400)
            y0 = max(0, (h - min(h, 2400)) // 2)
            y1 = min(h, y0 + min(h, 2400))
        else:
            y0 = max(0, min(h - 1400, int(h * frac) - 700))
            y1 = min(h, y0 + 1400)
            x0 = max(0, (w - min(w, 2400)) // 2)
            x1 = min(w, x0 + min(w, 2400))
        crop = img_bgr[y0:y1, x0:x1]
        for rot_code, is_cw in ((cv2.ROTATE_90_CLOCKWISE, True), (cv2.ROTATE_90_COUNTERCLOCKWISE, False)):
            res, _ = ocr(cv2.rotate(crop, rot_code))
            sc = 0.0
            for item in (res or []):
                txt = str(item[1]).strip()
                conf = float(item[2])
                if len(txt) >= 3 and sum(c.isalpha() for c in txt) >= 2 and conf >= 0.75:
                    pts = np.array(item[0], dtype=np.float32)
                    bw = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
                    bh = math.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1])
                    if bw > bh * 1.45 and abs(pts[1][1] - pts[0][1]) < abs(pts[1][0] - pts[0][0]) * 0.30:
                        sc += conf * len(txt)
            if is_cw:
                cw_score += sc
            else:
                ccw_score += sc
    if cw_score > ccw_score * 1.15:
        return "cw"
    if ccw_score > cw_score * 1.15:
        return "ccw"
    return "both"


def _deskew_wide_sheet_image(img_bgr):
    """Smoothly remove progressive vertical bow/skew along X on wide-format roll scans (w > 2*h)."""
    h, w = img_bgr.shape[:2]
    if w < 6000 or h < 1200 or w <= h * 2:
        return img_bgr
    lsd = cv2.createLineSegmentDetector(0)
    band_w = 2000
    xs, thetas, conf_wts, outer_ys = [], [], [], []
    y_band_top = int(h * 0.35)
    for x0 in range(0, w, band_w):
        x1 = min(w, x0 + band_w)
        if x1 - x0 < 500:
            continue
        g = cv2.cvtColor(img_bgr[:, x0:x1], cv2.COLOR_BGR2GRAY)
        lines = lsd.detect(g)[0]
        angs, wts = [], []
        if lines is not None:
            for seg in lines.reshape(-1, 4):
                sx1, sy1, sx2, sy2 = seg
                dx, dy = sx2 - sx1, sy2 - sy1
                L = math.hypot(dx, dy)
                if L < 80.0:
                    continue
                if abs(dx) > abs(dy) * 10.0:
                    if dx < 0:
                        dx, dy = -dx, -dy
                    ang = math.atan2(dy, dx)
                    if abs(math.degrees(ang)) <= 2.5:
                        angs.append(ang)
                        wts.append(L)
        xs.append(0.5 * (x0 + x1))
        total_w = float(sum(wts)) if wts else 0.0
        conf_wts.append(total_w)
        if total_w >= 400.0:
            idx = np.argsort(angs)
            a_s = np.array(angs)[idx]
            w_s = np.cumsum(np.array(wts)[idx])
            thetas.append(float(a_s[np.searchsorted(w_s, w_s[-1] * 0.5)]))
        else:
            thetas.append(0.0)
        h_hits = (g[:y_band_top, :] < 130).sum(axis=1)
        drows = np.where(h_hits > (x1 - x0) * 0.55)[0]
        if len(drows):
            outer_ys.append(int(drows[-1]))

    good = [i for i, tw in enumerate(conf_wts) if tw >= 400.0]
    if len(good) < 2:
        return img_bgr
    border_drift = (max(outer_ys) - min(outer_ys)) if len(outer_ys) >= 3 else 0
    if border_drift < 12 and max(abs(math.degrees(thetas[i])) for i in good) < 0.25:
        return img_bgr

    xs_arr = np.array(xs, dtype=np.float64)
    th_arr = np.interp(xs_arr, xs_arr[good], np.array([thetas[i] for i in good], dtype=np.float64))
    for _ in range(4):
        if len(th_arr) >= 3:
            sm = th_arr.copy()
            sm[1:-1] = 0.25 * th_arr[:-2] + 0.5 * th_arr[1:-1] + 0.25 * th_arr[2:]
            th_arr = sm

    x_cols = np.arange(w, dtype=np.float64)
    theta_col = np.interp(x_cols, xs_arr, th_arr)
    y_shift_col = np.cumsum(np.tan(theta_col))
    y_shift_col -= float(np.median(y_shift_col))
    sin_col = np.sin(theta_col)
    y_mid = h * 0.5
    pad = int(math.ceil(y_mid * math.sin(math.radians(3.0)))) + 16

    out = np.empty_like(img_bgr)
    y_grid = np.arange(h, dtype=np.float32)[:, None]
    chunk = 2000
    for x0 in range(0, w, chunk):
        x1 = min(w, x0 + chunk)
        cw = x1 - x0
        src_x0 = max(0, x0 - pad)
        src_x1 = min(w, x1 + pad)
        src_slice = img_bgr[:, src_x0:src_x1]
        xx = x_cols[x0:x1][None, :].astype(np.float32) - float(src_x0)
        map_y = np.broadcast_to(y_grid + y_shift_col[x0:x1][None, :].astype(np.float32), (h, cw))
        map_x = xx - (y_grid - float(y_mid)) * sin_col[x0:x1][None, :].astype(np.float32)
        out[:, x0:x1] = cv2.remap(
            src_slice, map_x, map_y, interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
        )
    return out


def _deskew_long_sheet_image(img_bgr):
    """
    Smoothly remove progressive roller-scanner skew/bow on tall engineering roll scans
    when outer vertical borders corroborate horizontal line tilt (avoids rotating un-skewed
    yard turnouts), or wide roll scans via _deskew_wide_sheet_image.
    """
    h, w = img_bgr.shape[:2]
    if w >= 6000 and w > h * 2:
        return _deskew_wide_sheet_image(img_bgr)
    if h < 4000 or w < 1000:
        return img_bgr
    lsd = cv2.createLineSegmentDetector(0)
    band_h = 2000
    ys = []
    thetas = []
    conf_wts = []
    outer_xs = []
    for y0 in range(0, h, band_h):
        y1 = min(h, y0 + band_h)
        if y1 - y0 < 400:
            continue
        g = cv2.cvtColor(img_bgr[y0:y1, :], cv2.COLOR_BGR2GRAY)
        lines = lsd.detect(g)[0]
        angs, wts = [], []
        if lines is not None:
            for seg in lines.reshape(-1, 4):
                x1, sy1, x2, sy2 = seg
                dx, dy = x2 - x1, sy2 - sy1
                L = math.hypot(dx, dy)
                if L < 80.0:
                    continue
                if abs(dx) > abs(dy) * 10.0:
                    if dx < 0:
                        dx, dy = -dx, -dy
                    ang = math.atan2(-dy, dx)
                    if abs(math.degrees(ang)) <= 2.5:
                        angs.append(ang)
                        wts.append(L)
        ys.append(0.5 * (y0 + y1))
        total_w = float(sum(wts)) if wts else 0.0
        conf_wts.append(total_w)
        if total_w >= 400.0:
            idx = np.argsort(angs)
            a_s = np.array(angs)[idx]
            w_s = np.cumsum(np.array(wts)[idx])
            thetas.append(float(a_s[np.searchsorted(w_s, w_s[-1] * 0.5)]))
        else:
            thetas.append(0.0)
        # Check outermost left/right continuous vertical border columns to distinguish
        # true sheet-frame skew from localized angled yard turnouts.
        v_hits_r = (g[:, int(w * 0.72):] < 110).sum(axis=0)
        dcols_r = np.where(v_hits_r > (y1 - y0) * 0.60)[0]
        if len(dcols_r):
            outer_xs.append((0.5 * (y0 + y1), int(dcols_r[-1] + int(w * 0.72))))

    good = [i for i, tw in enumerate(conf_wts) if tw >= 400.0]
    if len(good) < 2:
        return img_bgr
    if max(abs(math.degrees(thetas[i])) for i in good) < 0.30:
        return img_bgr
    # Require physical outer border to tilt consistently (>= 0.25 deg over some stretch
    # matching horizontal tilt sign) rather than un-skewed frames with diagonal turnouts.
    if len(outer_xs) >= 3:
        ox_slopes = []
        for idx_o in range(len(outer_xs) - 1):
            ya, xa = outer_xs[idx_o]
            yb, xb = outer_xs[idx_o + 1]
            if (yb - ya) > 0 and abs(xb - xa) < 300:
                ox_slopes.append(abs(math.degrees(math.atan2(xb - xa, yb - ya))))
        if not ox_slopes or max(ox_slopes) < 0.22:
            return img_bgr
    elif len(outer_xs) >= 2 and (max(x for _, x in outer_xs) - min(x for _, x in outer_xs)) < 45:
        return img_bgr

    ys_arr = np.array(ys, dtype=np.float64)
    th_arr = np.interp(ys_arr, ys_arr[good], np.array([thetas[i] for i in good], dtype=np.float64))
    for _ in range(4):
        if len(th_arr) >= 3:
            sm = th_arr.copy()
            sm[1:-1] = 0.25 * th_arr[:-2] + 0.5 * th_arr[1:-1] + 0.25 * th_arr[2:]
            th_arr = sm

    y_rows = np.arange(h, dtype=np.float64)
    theta_row = np.interp(y_rows, ys_arr, th_arr)
    x_shift_row = np.cumsum(np.tan(theta_row))
    x_shift_row -= x_shift_row[0]
    sin_row = np.sin(theta_row)
    x_mid = w * 0.5
    pad = int(math.ceil(x_mid * math.sin(math.radians(3.0)))) + 16

    out = np.empty_like(img_bgr)
    x_grid = np.arange(w, dtype=np.float32)[None, :]
    chunk = 2000
    for y0 in range(0, h, chunk):
        y1 = min(h, y0 + chunk)
        ch = y1 - y0
        src_y0 = max(0, y0 - pad)
        src_y1 = min(h, y1 + pad)
        src_slice = img_bgr[src_y0:src_y1, :]
        yy = y_rows[y0:y1, None].astype(np.float32) - float(src_y0)
        map_x = np.broadcast_to(x_grid + x_shift_row[y0:y1, None].astype(np.float32), (ch, w))
        map_y = yy - (x_grid - float(x_mid)) * sin_row[y0:y1, None].astype(np.float32)
        out[y0:y1, :] = cv2.remap(
            src_slice, map_x, map_y, interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
        )
    return out


def _load_cached_texts_from_dxf(dxf_path, tile_infos, img_w, img_h, page_w_mm, page_h_mm):
    """Map TEXT entities from an existing DXF back into per-tile cached_texts entries."""
    per_tile = [[] for _ in tile_infos]
    doc = ezdxf.readfile(str(dxf_path))
    scale_x = page_w_mm / float(img_w)
    scale_y = page_h_mm / float(img_h)
    for ent in doc.modelspace():
        if ent.dxftype() != "TEXT":
            continue
        ox_g = float(ent.dxf.insert.x) / scale_x
        oy_g = img_h - (float(ent.dxf.insert.y) / scale_y)
        h_px = max(float(ent.dxf.height) / scale_y, 8.0)
        wf = float(ent.dxf.get("width", 1.0))
        ang = float(ent.dxf.get("rotation", 0.0))
        txt_str = str(ent.dxf.text)
        w_px = max(h_px * 0.6, len(txt_str) * h_px * max(0.55, wf) * 0.72)
        rad = math.radians(ang)
        ux, uy = math.cos(rad), -math.sin(rad)
        vx, vy = math.sin(rad), math.cos(rad)
        pt3 = [ox_g, oy_g]
        pt2 = [ox_g + ux * w_px, oy_g + uy * w_px]
        pt0 = [ox_g - vx * h_px * 1.15, oy_g - vy * h_px * 1.15]
        pt1 = [pt0[0] + ux * w_px, pt0[1] + uy * w_px]
        cx_g = 0.25 * (pt0[0] + pt1[0] + pt2[0] + pt3[0])
        cy_g = 0.25 * (pt0[1] + pt1[1] + pt2[1] + pt3[1])
        layer = ent.dxf.layer
        col = "RED" if "RED" in layer else "BLACK"
        conf = 0.65 if "FLAG" in layer else 0.92
        is_vert = abs(ang - 90.0) < 35.0 or abs(ang - 270.0) < 35.0
        for idx_t, info in enumerate(tile_infos):
            x_off, y_off = float(info.get("x_offset", 0)), float(info["y_offset"])
            t_w, t_h = float(info["width"]), float(info["height"])
            if (x_off - 20.0 <= cx_g <= x_off + t_w + 20.0) and (y_off - 20.0 <= cy_g <= y_off + t_h + 20.0):
                per_tile[idx_t].append({
                    "text": txt_str,
                    "confidence": conf,
                    "color": col,
                    "box": [[round(pt[0] - x_off, 1), round(pt[1] - y_off, 1)] for pt in (pt0, pt1, pt2, pt3)],
                    "origin": [round(ox_g - x_off, 1), round(oy_g - y_off, 1)],
                    "height": round(h_px, 1),
                    "width_factor": round(wf, 3),
                    "angle": round(ang, 1),
                    "is_vert": is_vert,
                    "tile": info["tile_id"],
                })
    return per_tile


def convert_raster_pdf_to_dxf(
    pdf_path,
    out_dxf_path,
    cache_dir="cache",
    tile_height=3000,
    overlap=250,
    target_coverage=0.98,
    workers=None,
    tolerance_px=2,
    budget_sec=540.0,
    dpi=300,
    highlighted_only=False,
    reuse_ocr_dxf=None,
):
    """
    High-performance pipeline converting a raster PDF drawing to DXF R2013 replica.
    """
    t0 = time.time()
    pdf_path = Path(pdf_path)
    out_dxf_path = Path(out_dxf_path)
    out_dxf_path.parent.mkdir(parents=True, exist_ok=True)

    doc_stem = pdf_path.stem.replace(" ", "_")
    cache_tiles_dir = Path(cache_dir) / doc_stem / "tiles"
    cache_tiles_dir.mkdir(parents=True, exist_ok=True)

    # 1. Open document (PDF or direct raster image) & normalize roll margins/skew
    t_stage0 = time.time()
    is_direct_img = pdf_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
    if is_direct_img:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(str(pdf_path)) as im:
            dpi_info = im.info.get("dpi", (200, 200))
            img_dpi = float(dpi_info[0]) if isinstance(dpi_info, tuple) and dpi_info[0] > 10 else 200.0
        full_img = cv2.imread(str(pdf_path), cv2.IMREAD_COLOR)
        if full_img is None:
            raise FileNotFoundError(f"Unable to read image: {pdf_path}")
        raw_h, raw_w = full_img.shape[:2]
        page_w_pt = raw_w * 72.0 / img_dpi
        page_h_pt = raw_h * 72.0 / img_dpi
    else:
        doc = pymupdf.open(str(pdf_path))
        page = doc[0]
        page_rect = page.rect
        page_w_pt, page_h_pt = page_rect.width, page_rect.height
        full_img = _extract_cropped_page_raster(doc, page, dpi=dpi)
        doc.close()

    page_w_mm = page_w_pt * 25.4 / 72.0
    page_h_mm = page_h_pt * 25.4 / 72.0
    full_img = _clean_platen_and_tape_margins(full_img)
    full_img = _deskew_long_sheet_image(full_img)
    full_img = _clean_wide_roller_margins(full_img)
    vert_mode = _detect_vertical_ocr_mode(full_img)
    img_h, img_w = full_img.shape[:2]
    extract_time = time.time() - t_stage0

    # 2. Slice conformal-deskewed lossless PNG tiles (1D strips or 2D grid on ultra-wide sheets)
    t_stage1 = time.time()
    tile_w = 3600 if img_w > 10000 else img_w
    tile_h = 3800 if img_w > 10000 else tile_height

    def _axis_spans(total, tlen, ov):
        if total <= tlen:
            return [(0, total)]
        spans = []
        pos = 0
        while pos < total:
            end = min(pos + tlen, total)
            spans.append((pos, end))
            if end >= total:
                break
            pos = end - ov
        return spans

    y_spans_t = _axis_spans(img_h, tile_h, overlap)
    x_spans_t = _axis_spans(img_w, tile_w, overlap)
    n_rows, n_cols = len(y_spans_t), len(x_spans_t)

    cache_sig = f"{img_w}x{img_h}_ov{overlap}_tw{tile_w}_th{tile_h}_vm{vert_mode}_dsk7"
    meta_path = cache_tiles_dir / "meta.txt"
    cache_valid = meta_path.exists() and meta_path.read_text(encoding="utf-8", errors="ignore").strip() == cache_sig
    if not cache_valid:
        for old_f in cache_tiles_dir.glob("*.png"):
            try:
                old_f.unlink()
            except OSError:
                pass
        meta_path.write_text(cache_sig, encoding="utf-8")

    tile_jobs = []
    tile_infos = []
    tile_idx = 0
    src_thumb_parts = []
    thumb_w = 400
    native_dpi = img_w / max(1e-3, page_w_pt / 72.0)
    zoom_ocr = 1.65 if native_dpi <= 220.0 else 1.0
    for r_i, (y, y_end) in enumerate(y_spans_t):
        for c_i, (x, x_end) in enumerate(x_spans_t):
            tile_crop = full_img[y:y_end, x:x_end]
            exp_h, exp_w = tile_crop.shape[:2]
            tile_file = str(cache_tiles_dir / f"tile_{tile_idx:03d}.png")
            need_write = not cache_valid or not os.path.exists(tile_file)
            if not need_write:
                existing = cv2.imread(tile_file, cv2.IMREAD_COLOR)
                if existing is None or existing.shape[:2] != (exp_h, exp_w):
                    need_write = True
            if need_write:
                cv2.imwrite(tile_file, tile_crop)
            if n_cols == 1:
                keep_top = 0 if r_i == 0 else (overlap // 2)
                keep_bot = exp_h if y_end >= img_h else (exp_h - (overlap - overlap // 2))
                if keep_bot > keep_top:
                    part = tile_crop[keep_top:keep_bot, :]
                    part_h = max(1, int(round(part.shape[0] * (thumb_w / img_w))))
                    src_thumb_parts.append(cv2.resize(part, (thumb_w, part_h), interpolation=cv2.INTER_AREA))
            tile_jobs.append((tile_idx, tile_file, tile_file, y, tolerance_px, 18, 1.8, 1.0, 1.0, None, vert_mode, zoom_ocr, highlighted_only))
            tile_infos.append({
                "tile_id": tile_idx,
                "tile_path": tile_file,
                "x_offset": x,
                "y_offset": y,
                "height": exp_h,
                "width": exp_w,
                "row_idx": r_i,
                "col_idx": c_i,
                "n_rows": n_rows,
                "n_cols": n_cols,
            })
            tile_idx += 1

    if reuse_ocr_dxf and Path(reuse_ocr_dxf).exists():
        reused_texts = _load_cached_texts_from_dxf(reuse_ocr_dxf, tile_infos, img_w, img_h, page_w_mm, page_h_mm)
        tile_jobs = [job[:9] + (reused_texts[idx_j],) + job[10:] for idx_j, job in enumerate(tile_jobs)]

    src_thumb_path = out_dxf_path.parent / "source_thumb.jpg"
    if src_thumb_parts:
        src_thumb = np.vstack(src_thumb_parts)
    else:
        tw_out = 1200 if img_w > img_h * 2 else thumb_w
        thumb_h = max(1, int(round(img_h * (tw_out / img_w))))
        src_thumb = cv2.resize(full_img, (tw_out, thumb_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(src_thumb_path), src_thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])

    del full_img, src_thumb_parts
    tiling_time = time.time() - t_stage1

    # 3. Parallel worker execution + max-2 retry iterations for tiles below target
    t_stage2 = time.time()
    num_workers = workers if workers else min(len(tile_jobs), os.cpu_count() or 4)
    num_workers = max(1, min(num_workers, 16))

    with mp.Pool(processes=num_workers) as pool:
        results = pool.map(process_tile_task, tile_jobs)

        native_dpi = img_w / max(1e-3, page_w_pt / 72.0)
        retry_configs = [(15, 1.7), (12, 1.6)]
        for retry_iter, (retry_c, retry_eps) in enumerate(retry_configs, start=1):
            if (time.time() - t0) >= budget_sec:
                break
            below_indices = [
                i for i, r in enumerate(results)
                if r and r["eval"]["coverage"] < target_coverage
            ]
            if not below_indices:
                break

            retry_label = "450 DPI refined" if native_dpi >= 350.0 else "native-res refined"
            print(f"[Retry {retry_iter}/2] Retrying {len(below_indices)} under-target tiles ({retry_label})...")
            retry_jobs = []
            doc_retry = pymupdf.open(str(pdf_path)) if (native_dpi >= 350.0 and not is_direct_img) else None
            page_retry = doc_retry[0] if doc_retry is not None else None
            for i in below_indices:
                info = tile_infos[i]
                if native_dpi >= 350.0 and page_retry is not None:
                    x0_pt = (info["x_offset"] / float(img_w)) * page_w_pt
                    x1_pt = ((info["x_offset"] + info["width"]) / float(img_w)) * page_w_pt
                    y0_pt = (info["y_offset"] / float(img_h)) * page_h_pt
                    y1_pt = ((info["y_offset"] + info["height"]) / float(img_h)) * page_h_pt
                    clip_rect = pymupdf.Rect(x0_pt, y0_pt, x1_pt, y1_pt)
                    hi_file = str(cache_tiles_dir / f"tile_{info['tile_id']:03d}_450dpi_dsk.png")
                    pix_hi = page_retry.get_pixmap(dpi=450, clip=clip_rect)
                    hi_w, hi_h = pix_hi.width, pix_hi.height
                    if not os.path.exists(hi_file):
                        hi_img = np.frombuffer(pix_hi.samples, dtype=np.uint8).reshape((hi_h, hi_w, pix_hi.n))
                        if pix_hi.n == 4:
                            hi_img = cv2.cvtColor(hi_img, cv2.COLOR_RGBA2BGR)
                        elif pix_hi.n == 1:
                            hi_img = cv2.cvtColor(hi_img, cv2.COLOR_GRAY2BGR)
                        else:
                            hi_img = cv2.cvtColor(hi_img, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(hi_file, hi_img)
                    coord_scale_x = float(info["width"]) / float(max(1, hi_w))
                    coord_scale_y = float(info["height"]) / float(max(1, hi_h))
                    src_path = hi_file
                else:
                    src_path = info["tile_path"]
                    coord_scale_x = 1.0
                    coord_scale_y = 1.0
                retry_jobs.append((
                    info["tile_id"], src_path, info["tile_path"], info["y_offset"],
                    tolerance_px, retry_c, retry_eps, coord_scale_x, coord_scale_y, results[i]["texts"], vert_mode, zoom_ocr, highlighted_only
                ))
            if doc_retry is not None:
                doc_retry.close()

            improved_any = False
            retry_batch = max(1, min(6, num_workers)) if native_dpi >= 350.0 else max(1, num_workers)
            for chunk_start in range(0, len(retry_jobs), retry_batch):
                if (time.time() - t0) >= budget_sec:
                    break
                chunk = retry_jobs[chunk_start:chunk_start + retry_batch]
                chunk_indices = below_indices[chunk_start:chunk_start + len(chunk)]
                retried = pool.map(process_tile_task, chunk)
                for orig_i, new_res in zip(chunk_indices, retried):
                    if new_res and new_res["eval"]["coverage"] > results[orig_i]["eval"]["coverage"]:
                        results[orig_i] = new_res
                        improved_any = True
            if not improved_any:
                break

    trace_time = time.time() - t_stage2

    # 4. Assemble global DXF Document with exclusive Y-band clipping & cross-tile merging
    t_stage3 = time.time()
    dxf = ezdxf.new(dxfversion="AC1027", setup=True)
    dxf.header["$INSUNITS"] = 4  # Millimeters
    msp = dxf.modelspace()

    layers = {
        "TRACK_BLACK": (7, 35),
        "TRACK_RED": (1, 35),
        "TEXT": (7, 0),
        "TEXT_RED": (1, 0),
        "TEXT_FLAGGED": (30, 0),
        "SIGNALS": (1, 25),
        "EQUIPMENT": (7, 20),
        "TRACK_CIRCUITS": (1, 25),
    }
    for lname, (aci_color, lweight) in layers.items():
        if lname not in dxf.layers:
            dxf.layers.add(lname, color=aci_color, lineweight=lweight)

    register_railway_blocks(dxf)

    scale_x = page_w_mm / float(img_w)
    scale_y = page_h_mm / float(img_h)

    def to_cad(x_px, y_px):
        return (x_px * scale_x, (img_h - y_px) * scale_y)

    entity_counts = {k: 0 for k in layers.keys()}
    all_flagged = []
    num_tiles = len(results)
    half_ov = overlap * 0.5

    global_black_lines = []
    global_red_lines = []
    accepted_texts = []  # list of (global_box_np, text_entry_global)

    def _owned_tile_bounds(info):
        x_off = float(info.get("x_offset", 0))
        y_off = float(info["y_offset"])
        t_w = float(info["width"])
        t_h = float(info["height"])
        r_i, c_i = info.get("row_idx", info["tile_id"]), info.get("col_idx", 0)
        n_r, n_c = info.get("n_rows", num_tiles), info.get("n_cols", 1)
        own_x0 = 0.0 if c_i == 0 else x_off + half_ov
        own_x1 = float(img_w) if c_i == n_c - 1 else x_off + t_w - half_ov
        own_y0 = 0.0 if r_i == 0 else y_off + half_ov
        own_y1 = float(img_h) if r_i == n_r - 1 else y_off + t_h - half_ov
        return x_off, y_off, own_x0, own_x1, own_y0, own_y1, (c_i == n_c - 1), (r_i == n_r - 1)

    seen_poly_grid = defaultdict(list)

    def _is_dup_poly(layer_key, gx, gy, span):
        cell_p = 8.0
        icx, icy = int(gx // cell_p), int(gy // cell_p)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for qx, qy, qspan in seen_poly_grid.get((layer_key, icx + dx, icy + dy), ()):
                    if math.hypot(qx - gx, qy - gy) <= 4.0 and abs(qspan - span) <= max(2.0, 0.25 * max(span, qspan)):
                        return True
        seen_poly_grid[(layer_key, icx, icy)].append((gx, gy, span))
        return False

    for r in results:
        if not r:
            continue
        t_idx = r["tile_id"]
        x_off, y_off, own_x0, own_x1, own_y0, own_y1, is_last_c, is_last_r = _owned_tile_bounds(tile_infos[t_idx])

        def _in_owned(gx, gy):
            in_x = (own_x0 <= gx < own_x1) or (is_last_c and gx <= own_x1)
            in_y = (own_y0 <= gy < own_y1) or (is_last_r and gy <= own_y1)
            return in_x and in_y

        for l in r["black_lines"]:
            clipped = _clip_line_to_rect(l[0] + x_off, l[1] + y_off, l[2] + x_off, l[3] + y_off, own_x0, own_y0, own_x1, own_y1)
            if clipped is not None:
                global_black_lines.append(clipped)

        for l in r["red_lines"]:
            clipped = _clip_line_to_rect(l[0] + x_off, l[1] + y_off, l[2] + x_off, l[3] + y_off, own_x0, own_y0, own_x1, own_y1)
            if clipped is not None:
                global_red_lines.append(clipped)

        for poly_key, layer_name, dup_tag in (("black_polys", "TRACK_BLACK", "B"), ("red_polys", "TRACK_RED", "R")):
            for poly in r.get(poly_key, ()):
                mid_x = (sum(p[0] for p in poly) / len(poly)) + x_off
                mid_y = (sum(p[1] for p in poly) / len(poly)) + y_off
                if _in_owned(mid_x, mid_y):
                    xs_p = [p[0] for p in poly]
                    ys_p = [p[1] for p in poly]
                    span_p = max(max(xs_p) - min(xs_p), max(ys_p) - min(ys_p))
                    if _is_dup_poly(dup_tag, mid_x, mid_y, span_p):
                        continue
                    cad_pts = [to_cad(p[0] + x_off, p[1] + y_off) for p in poly]
                    is_closed = len(poly) >= 3 and math.hypot(poly[0][0] - poly[-1][0], poly[0][1] - poly[-1][1]) <= 3.0
                    msp.add_lwpolyline(cad_pts, close=is_closed, dxfattribs={"layer": layer_name, "lineweight": 35})
                    entity_counts[layer_name] += 1

        for circ_key, layer_name in (("black_circles", "TRACK_BLACK"), ("red_circles", "TRACK_RED")):
            for cx, cy, cr in r.get(circ_key, ()):
                cx_g, cy_g = cx + x_off, cy + y_off
                if _in_owned(cx_g, cy_g):
                    msp.add_circle(to_cad(cx_g, cy_g), radius=cr * scale_x,
                                   dxfattribs={"layer": layer_name, "lineweight": 35})
                    entity_counts[layer_name] += 1

        for fill_key, layer_name, h_col in (("black_fills", "TRACK_BLACK", 7), ("red_fills", "TRACK_RED", 1)):
            for poly in r.get(fill_key, ()):
                mid_x = (sum(p[0] for p in poly) / len(poly)) + x_off
                mid_y = (sum(p[1] for p in poly) / len(poly)) + y_off
                if _in_owned(mid_x, mid_y):
                    cad_pts = [to_cad(p[0] + x_off, p[1] + y_off) for p in poly]
                    msp.add_lwpolyline(cad_pts, close=True, dxfattribs={"layer": layer_name, "lineweight": 25})
                    entity_counts[layer_name] += 1
                    try:
                        hatch = msp.add_hatch(color=h_col, dxfattribs={"layer": layer_name})
                        hatch.paths.add_polyline_path(cad_pts, is_closed=True)
                        entity_counts[layer_name] += 1
                    except Exception:
                        pass

        for t in r["texts"]:
            gbox = np.array(t["box"], dtype=np.float32)
            gbox[:, 0] += x_off
            gbox[:, 1] += y_off
            cx, cy = float(gbox[:, 0].mean()), float(gbox[:, 1].mean())
            if not _in_owned(cx, cy):
                continue

            x0, y0 = float(gbox[:, 0].min()), float(gbox[:, 1].min())
            x1, y1 = float(gbox[:, 0].max()), float(gbox[:, 1].max())
            area = max(1.0, (x1 - x0) * (y1 - y0))
            is_dup = False
            for kbox, kt in accepted_texts:
                kx0, ky0 = float(kbox[:, 0].min()), float(kbox[:, 1].min())
                kx1, ky1 = float(kbox[:, 0].max()), float(kbox[:, 1].max())
                ix0, iy0 = max(x0, kx0), max(y0, ky0)
                ix1, iy1 = min(x1, kx1), min(y1, ky1)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    karea = max(1.0, (kx1 - kx0) * (ky1 - ky0))
                    if inter / min(area, karea) > 0.45:
                        is_dup = True
                        break
            if is_dup:
                continue

            ox = t["origin"][0] + x_off
            oy = t["origin"][1] + y_off
            t_copy = dict(t)
            t_copy["origin"] = [round(ox, 1), round(oy, 1)]
            accepted_texts.append((gbox, t_copy))

        for s in r["symbols"]:
            sx_glob, sy_glob = s["x"] + x_off, s["y"] + y_off
            if not _in_owned(sx_glob, sy_glob):
                continue
            stype = s["type"]
            cad_pt = to_cad(sx_glob, sy_glob)
            if stype in dxf.blocks:
                blk_scale = max(0.3, (s.get("radius", 8.0) * scale_x) / 2.5)
                msp.add_blockref(
                    stype, cad_pt,
                    dxfattribs={"layer": "SIGNALS", "xscale": blk_scale, "yscale": blk_scale}
                )
                entity_counts["SIGNALS"] += 1

    def _finalize_global_lines(lines):
        merged1 = merge_collinear_segments(lines, max_angle_deg=2.4, max_perp_dist=4.0, max_gap=14.0)
        ortho1 = snap_orthogonal_lines(merged1, angle_tol_deg=0.95, min_len=18.0, max_end_shift=8.0)
        merged2 = merge_collinear_segments(ortho1, max_angle_deg=1.0, max_perp_dist=4.5, max_gap=18.0)
        ortho2 = snap_orthogonal_lines(merged2, angle_tol_deg=0.95, min_len=18.0, max_end_shift=8.0)
        pruned = prune_isolated_noise_lines(
            snap_endpoints(ortho2, snap_dist=2.6),
            min_isolated_len=14.0, connect_dist=2.8,
        )
        return prune_unpaired_short_lines(pruned, min_standalone_len=30.0)

    global_black_lines = _finalize_global_lines(global_black_lines)
    global_red_lines = _finalize_global_lines(global_red_lines)

    for l in global_black_lines:
        msp.add_line(to_cad(l[0], l[1]), to_cad(l[2], l[3]),
                     dxfattribs={"layer": "TRACK_BLACK", "lineweight": 35})
        entity_counts["TRACK_BLACK"] += 1

    for l in global_red_lines:
        msp.add_line(to_cad(l[0], l[1]), to_cad(l[2], l[3]),
                     dxfattribs={"layer": "TRACK_RED", "lineweight": 35})
        entity_counts["TRACK_RED"] += 1

    for _, t in accepted_texts:
        t_str = t["text"]
        ox, oy = t["origin"]
        cad_orig = to_cad(ox, oy)
        cad_height = max(t["height"] * scale_y, 1.2)
        rot = t["angle"]
        is_flagged = t["confidence"] < 0.70
        if is_flagged:
            t_layer = "TEXT_FLAGGED"
        elif t.get("color") == "RED":
            t_layer = "TEXT_RED"
        else:
            t_layer = "TEXT"

        msp.add_text(
            t_str,
            dxfattribs={
                "insert": cad_orig,
                "height": cad_height,
                "width": float(t.get("width_factor", 1.0)),
                "rotation": rot,
                "layer": t_layer,
            }
        )
        entity_counts[t_layer] += 1
        if is_flagged:
            all_flagged.append(t)

    dxf.saveas(str(out_dxf_path))
    export_time = time.time() - t_stage3

    # 5. Authoritative Light-Box Verification: Reopen exported DXF, render at 150 DPI, diff with 2px tolerance
    t_stage4 = time.time()
    heat_full_path = out_dxf_path.parent / "heatmap_thumb.jpg"
    lb_res = verify_dxf_against_source(
        dxf_path=out_dxf_path,
        tile_infos=tile_infos,
        img_w=img_w,
        img_h=img_h,
        page_w_mm=page_w_mm,
        page_h_mm=page_h_mm,
        out_heatmap_path=heat_full_path,
        tolerance_px=tolerance_px,
        eval_scale=0.5,
        highlighted_only=highlighted_only,
    )
    verify_time = time.time() - t_stage4
    total_time = time.time() - t0

    tiles_below_target = [
        {"tile_id": ts["tile_id"], "coverage": ts["coverage"]}
        for ts in lb_res["per_tile_scores"]
        if ts["coverage"] < target_coverage
    ]

    return {
        "route": "RASTER",
        "dxf_path": str(out_dxf_path),
        "source_thumb": str(src_thumb_path),
        "heatmap_thumb": lb_res["heatmap_thumb"],
        "total_time_seconds": round(total_time, 2),
        "stage_times": {
            "extract": extract_time,
            "tiling": tiling_time,
            "trace_ocr": trace_time,
            "dxf_export": export_time,
            "lightbox_verify": verify_time,
        },
        "scores": lb_res["scores"],
        "tiles_below_target": tiles_below_target,
        "per_tile_scores": lb_res["per_tile_scores"],
        "entity_counts": entity_counts,
        "total_entities": sum(entity_counts.values()),
        "flagged_items": all_flagged,
    }


if __name__ == "__main__":
    if len(sys.argv) > 2:
        res = convert_raster_pdf_to_dxf(sys.argv[1], sys.argv[2])
        print(f"Raster conversion complete: coverage={res['scores']['coverage']*100:.1f}%, entities={res['total_entities']}")
    else:
        print("Usage: python raster_to_dxf.py <input.pdf> <output.dxf>")
