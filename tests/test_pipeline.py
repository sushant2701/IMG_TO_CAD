#!/usr/bin/env python3
"""
test_pipeline.py
Fast unit and integration test suite:
- Crop test verifying line detection, OCR and DXF entity generation
- Lightbox coverage regression test
Total execution time < 15 seconds.
"""

import time
import unittest
from pathlib import Path
import numpy as np
import cv2
import ezdxf

from symbol_blocks import register_railway_blocks, detect_symbols
from lightbox import evaluate_tile_ink, extract_ink_masks
from export_dwg import validate_dxf
from raster_to_dxf import (
    merge_collinear_segments, _clip_line_to_y_band, _clip_line_to_rect, _trace_skeleton_graph,
    _is_valid_ocr_box, snap_orthogonal_lines, prune_isolated_noise_lines, prune_unpaired_short_lines,
    _measure_text_ink_metrics, _normalize_ocr_text, _strip_leading_keyhole_char,
    _deskew_long_sheet_image,
)


class TestPipeline(unittest.TestCase):

    def test_symbol_blocks_registration(self):
        doc = ezdxf.new()
        register_railway_blocks(doc)
        self.assertIn("SIGNAL_2ASPECT", doc.blocks)
        self.assertIn("SIGNAL_3ASPECT", doc.blocks)
        self.assertIn("INSULATED_JOINT", doc.blocks)
        self.assertIn("BUFFER_STOP", doc.blocks)

    def test_lightbox_coverage_regression(self):
        # Create a synthetic tile image with a horizontal line and a circle
        h, w = 300, 300
        tile = np.full((h, w, 3), 255, dtype=np.uint8)
        cv2.line(tile, (50, 150), (250, 150), (0, 0, 0), thickness=2)
        cv2.circle(tile, (150, 100), 10, (0, 0, 200), thickness=-1)

        lines = [[50, 150, 250, 150]]
        symbols = [{"x": 150, "y": 100, "radius": 10}]
        texts = []

        res = evaluate_tile_ink(tile, lines, texts, symbols, tolerance_px=2)
        self.assertGreaterEqual(res["coverage"], 0.95)
        self.assertLessEqual(res["missing_ink"], 0.05)
        self.assertEqual(res["heatmap"].shape, (h, w, 3))

    def test_crop_pipeline_and_dxf_validation(self):
        # Create a sample drawing crop
        crop_path = Path("test_crop.dxf")
        dxf = ezdxf.new(dxfversion="AC1027", setup=True)
        msp = dxf.modelspace()
        dxf.layers.add("TRACK_BLACK", color=7)
        dxf.layers.add("TEXT", color=7)

        msp.add_line((0, 0), (100, 0), dxfattribs={"layer": "TRACK_BLACK"})
        msp.add_text("TEST_CHAINAGE 421.5", dxfattribs={"insert": (10, 5), "layer": "TEXT"})
        dxf.saveas(str(crop_path))

        val = validate_dxf(crop_path)
        self.assertTrue(val["valid"])
        self.assertEqual(val["layer_counts"]["TRACK_BLACK"], 1)
        self.assertEqual(val["layer_counts"]["TEXT"], 1)

        # Cleanup
        if crop_path.exists():
            crop_path.unlink()

    def test_ink_masks_rejects_crease_noise_and_keeps_magenta(self):
        img = np.full((200, 200, 3), 250, dtype=np.uint8)
        # Simulated faint paper crease (light gray)
        cv2.line(img, (0, 50), (199, 50), (180, 180, 180), thickness=3)
        # Real black track line
        cv2.line(img, (20, 120), (180, 120), (20, 20, 20), thickness=2)
        # Magenta/pink signalling line (BGR: high B, low G, high R)
        cv2.line(img, (20, 160), (180, 160), (150, 30, 210), thickness=2)

        cb, mr = extract_ink_masks(img)
        self.assertEqual(np.count_nonzero(cb[45:55, :]), 0)
        self.assertGreater(np.count_nonzero(cb[117:123, :]), 200)
        self.assertGreater(np.count_nonzero(mr[157:163, :]), 200)

    def test_collinear_merge_wraparound_and_clip(self):
        # Two segments near 0/180 deg boundary with tiny 2px gap
        segs = [[10.0, 100.0, 50.0, 100.3], [52.0, 100.3, 100.0, 100.0]]
        merged = merge_collinear_segments(segs, max_angle_deg=2.0, max_perp_dist=2.2, max_gap=4.0)
        self.assertEqual(len(merged), 1)
        self.assertGreater(abs(merged[0][2] - merged[0][0]), 85.0)

        clipped = _clip_line_to_y_band(10.0, 0.0, 10.0, 300.0, 100.0, 200.0)
        self.assertIsNotNone(clipped)
        self.assertAlmostEqual(clipped[1], 100.0)
        self.assertAlmostEqual(clipped[3], 200.0)

    def test_skeleton_graph_traces_clean_crossing_lines(self):
        mask = np.zeros((200, 200), dtype=np.uint8)
        cv2.line(mask, (20, 100), (180, 100), 255, thickness=3)
        cv2.line(mask, (100, 30), (100, 170), 255, thickness=3)
        lines, polys, fills, circles = _trace_skeleton_graph(mask)
        # Should produce clean crossing lines without double-wall contour loops
        self.assertGreaterEqual(len(lines), 2)
        self.assertLessEqual(len(lines), 4)
        self.assertEqual(len(polys), 0)
        self.assertEqual(len(fills), 0)
        self.assertEqual(len(circles), 0)

    def test_detect_symbols_ignores_crossing_lines(self):
        img = np.full((200, 200), 255, dtype=np.uint8)
        cv2.line(img, (20, 100), (180, 100), 0, thickness=2)
        cv2.line(img, (100, 20), (100, 180), 0, thickness=2)
        syms = detect_symbols(img)
        self.assertEqual(len(syms), 0)

    def test_ocr_box_filter_rejects_sideways_and_repeat_noise(self):
        self.assertFalse(_is_valid_ocr_box("246/KSJ/1095/392.26", 0.95, bw=35.0, bh=350.0))
        self.assertFalse(_is_valid_ocr_box("XXXXXXXXXXXXXXX", 0.90, bw=400.0, bh=40.0))
        self.assertFalse(_is_valid_ocr_box("5yDe>as//2=26", 0.62, bw=140.0, bh=24.0))
        self.assertFalse(_is_valid_ocr_box("/g/kaa", 0.60, bw=80.0, bh=22.0))
        self.assertTrue(_is_valid_ocr_box("TL=990.00", 0.98, bw=180.0, bh=32.0))
        self.assertTrue(_is_valid_ocr_box("GONDA Jn.", 0.94, bw=200.0, bh=38.0))

    def test_global_collinear_merge_ortho_and_noise_prune(self):
        # Simulate two long segments across tile boundary at y=20000 with slight 0.05 deg tilt
        segs = [[500.0, 18000.0, 500.8, 20000.0], [500.8, 20004.0, 501.2, 22000.0]]
        merged = merge_collinear_segments(segs, max_angle_deg=2.0, max_perp_dist=2.4, max_gap=9.0)
        self.assertEqual(len(merged), 1)
        ortho = snap_orthogonal_lines(merged, angle_tol_deg=0.35, min_len=35.0)
        self.assertEqual(ortho[0][0], ortho[0][2])

        # Isolated 3px speck and tiny 2-segment noise cluster should be pruned while 30px line survives
        pruned = prune_isolated_noise_lines([
            [10.0, 10.0, 13.0, 10.0],
            [50.0, 50.0, 52.0, 50.0], [52.0, 50.0, 52.0, 52.0],
            [100.0, 100.0, 130.0, 100.0],
        ])
        self.assertEqual(len(pruned), 1)

    def test_long_l_bend_emits_straight_lines_not_polyline(self):
        mask = np.zeros((240, 240), dtype=np.uint8)
        cv2.line(mask, (20, 20), (20, 200), 255, thickness=3)
        cv2.line(mask, (20, 200), (200, 200), 255, thickness=3)
        lines, polys, _, _ = _trace_skeleton_graph(mask)
        self.assertEqual(len(polys), 0)
        self.assertGreaterEqual(len(lines), 2)
        self.assertLessEqual(len(lines), 3)

    def test_measure_text_ink_metrics_strips_ocr_padding(self):
        ink = np.zeros((100, 200), dtype=np.uint8)
        cv2.putText(ink, "TL=990", (30, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        # Padded OCR box (20px taller than actual glyph height)
        poly = np.array([[20.0, 20.0], [180.0, 20.0], [180.0, 80.0], [20.0, 80.0]], dtype=np.float32)
        _, cap_h, wf = _measure_text_ink_metrics(ink, poly, "TL=990")
        self.assertLess(cap_h, 35.0)
        self.assertGreater(cap_h, 15.0)
        self.assertGreaterEqual(wf, 0.65)
        self.assertLessEqual(wf, 1.25)

    def test_cross_tile_skewed_merge_and_gap_bridging(self):
        # Two long tile halves (~2500px + ~3000px) with mild 0.14deg skew and a 22px text-crossing gap
        segs = [
            [100.0, 0.0, 102.0, 2500.0],
            [102.1, 2501.0, 104.0, 5000.0],
            [104.0, 5022.0, 106.0, 7500.0],
        ]
        merged = merge_collinear_segments(segs, max_angle_deg=2.4, max_perp_dist=4.0, max_gap=11.0)
        self.assertEqual(len(merged), 1)
        # Bounded snap keeps endpoints within 3.5px of source ink while shorter orthogonal lines snap exact
        ortho = snap_orthogonal_lines(merged + [[200.0, 0.0, 204.0, 1000.0]], angle_tol_deg=0.45, min_len=25.0, max_end_shift=3.5)
        self.assertEqual(len(ortho), 2)
        self.assertEqual(ortho[1][0], ortho[1][2])

    def test_tan_paper_ink_separation_keeps_black_and_red(self):
        # Simulate aged cream/tan paper (BGR = 179, 203, 221, R-G=+18) with black and red lines
        img = np.full((180, 240, 3), (179, 203, 221), dtype=np.uint8)
        cv2.line(img, (20, 40), (220, 40), (35, 42, 48), thickness=2)
        cv2.line(img, (20, 120), (220, 120), (140, 150, 226), thickness=2)
        black, red = extract_ink_masks(img)
        self.assertGreater(int(np.count_nonzero(black[37:44, 25:215])), 200)
        self.assertGreater(int(np.count_nonzero(red[117:124, 25:215])), 200)
        # Blank tan background margins must not trigger false red pixels
        self.assertEqual(int(np.count_nonzero(red[70:100, :])), 0)

    def test_crossed_signal_circle_recovers_circle_and_stem(self):
        # Ring with touching external stem & isolated internal mark -> native CIRCLE + stem + mark
        mask_ring = np.zeros((160, 160), dtype=np.uint8)
        cv2.circle(mask_ring, (80, 70), 15, 255, thickness=2)
        cv2.line(mask_ring, (80, 85), (80, 140), 255, thickness=2)
        cv2.line(mask_ring, (74, 70), (86, 70), 255, thickness=2)
        lines_r, _, _, circles_r = _trace_skeleton_graph(mask_ring)
        self.assertGreaterEqual(len(circles_r), 1)
        cx, cy, cr = circles_r[0]
        self.assertAlmostEqual(cx, 80.0, delta=2.0)
        self.assertAlmostEqual(cy, 70.0, delta=2.0)
        self.assertAlmostEqual(cr, 15.0, delta=2.0)
        self.assertGreaterEqual(len(lines_r), 2)

        # Bisected signal circle -> smooth curved arcs (never collapsed to 2-point chords) + straight lines
        mask_bisect = np.zeros((160, 160), dtype=np.uint8)
        cv2.circle(mask_bisect, (80, 70), 15, 255, thickness=2)
        cv2.line(mask_bisect, (80, 85), (80, 140), 255, thickness=2)
        cv2.line(mask_bisect, (65, 70), (95, 70), 255, thickness=2)
        lines_b, polys_b, _, _ = _trace_skeleton_graph(mask_bisect)
        self.assertGreaterEqual(len(lines_b), 2)
        self.assertGreaterEqual(len(polys_b), 2)
        self.assertTrue(all(len(p) >= 5 for p in polys_b))

    def test_ocr_normalization_and_keyhole_strip(self):
        self.assertEqual(_normalize_ocr_text("（ii）GONDA Jn.‘A’"), "(ii)GONDA Jn.'A'")
        box = np.array([[10.0, 20.0], [110.0, 20.0], [110.0, 40.0], [10.0, 40.0]], dtype=np.float32)
        txt, nb = _strip_leading_keyhole_char("QCH28", box)
        self.assertEqual(txt, "CH28")
        self.assertGreater(float(nb[0][0]), 25.0)
        txt2, nb2 = _strip_leading_keyhole_char("CH28", box)
        self.assertEqual(txt2, "CH28")
        self.assertEqual(float(nb2[0][0]), 10.0)

    def test_clip_line_to_rect_and_thin_aged_track_mask(self):
        clipped = _clip_line_to_rect(50.0, 150.0, 250.0, 350.0, 100.0, 100.0, 200.0, 300.0)
        self.assertIsNotNone(clipped)
        self.assertAlmostEqual(clipped[0], 100.0, places=2)
        self.assertAlmostEqual(clipped[1], 200.0, places=2)
        self.assertAlmostEqual(clipped[2], 200.0, places=2)
        self.assertAlmostEqual(clipped[3], 300.0, places=2)
        self.assertIsNone(_clip_line_to_rect(0.0, 0.0, 50.0, 50.0, 100.0, 100.0, 200.0, 200.0))

        # Aged beige/gray paper (BGR = 182, 189, 194) with faint thin 1px gray rail line & blue AEC line
        img = np.full((160, 240, 3), (182, 189, 194), dtype=np.uint8)
        cv2.line(img, (20, 50), (220, 50), (173, 180, 185), thickness=1)
        cv2.line(img, (20, 110), (220, 110), (157, 144, 132), thickness=2)
        black, _ = extract_ink_masks(img)
        self.assertGreater(int(np.count_nonzero(black[48:53, 25:215])), 120)
        self.assertGreater(int(np.count_nonzero(black[107:114, 25:215])), 200)

        # Long collinear aligned segments (>=42px) bridge up to 50px gap without bridging short dashes
        long_gaps = [[0.0, 100.0, 60.0, 100.0], [105.0, 100.2, 180.0, 100.0]]
        bridged = merge_collinear_segments(long_gaps, max_angle_deg=1.0, max_perp_dist=4.5, max_gap=18.0)
        self.assertEqual(len(bridged), 1)
        short_dashes = [[0.0, 200.0, 20.0, 200.0], [50.0, 200.0, 70.0, 200.0]]
        unbridged = merge_collinear_segments(short_dashes, max_angle_deg=1.0, max_perp_dist=4.5, max_gap=18.0)
        self.assertEqual(len(unbridged), 2)

    def test_deskew_wide_sheet_straightens_bowed_border(self):
        img = np.full((1400, 6400, 3), (185, 192, 197), dtype=np.uint8)
        xs = np.arange(100, 6300, 20)
        ys_top = (250 + 28 * np.sin(np.pi * xs / 6400.0)).astype(np.int32)
        ys_bot = (1100 + 28 * np.sin(np.pi * xs / 6400.0)).astype(np.int32)
        cv2.polylines(img, [np.stack([xs, ys_top], axis=1).reshape(-1, 1, 2)], False, (25, 25, 25), 3)
        cv2.polylines(img, [np.stack([xs, ys_bot], axis=1).reshape(-1, 1, 2)], False, (25, 25, 25), 3)
        out = _deskew_long_sheet_image(img)
        row_tops = [int(np.argmin(cv2.cvtColor(out[180:330, x:x+200], cv2.COLOR_BGR2GRAY).mean(axis=1))) + 180 for x in (600, 3200, 5600)]
        self.assertLess(max(row_tops) - min(row_tops), 12)

    def test_unpaired_short_noise_prune_and_ohe_text_cleanup(self):
        # Single stray 20px crease in whitespace dropped; 20px dashed wire with collinear peers kept
        segs = [
            [50.0, 50.0, 70.0, 50.0],
            [50.0, 200.0, 70.0, 200.0],
            [130.0, 200.0, 150.0, 200.0],
            [210.0, 200.0, 230.0, 200.0],
        ]
        cleaned = prune_unpaired_short_lines(segs, min_standalone_len=30.0)
        self.assertEqual(len(cleaned), 3)
        self.assertTrue(all(abs(s[1] - 200.0) < 1e-3 for s in cleaned))

        self.assertEqual(_normalize_ocr_text("j=4.50"), "i=4.50")
        self.assertEqual(_normalize_ocr_text("1=3.00BWA"), "i=3.00BWA")
        self.assertEqual(_normalize_ocr_text("j=8.65(M/L)"), "i=8.65(M/L)")
        self.assertTrue(_is_valid_ocr_box("f", 0.58, 12.0, 18.0))

    def test_highlighted_only_clears_faint_rulings_keeps_bold_and_red(self):
        img = np.full((160, 240, 3), (182, 189, 194), dtype=np.uint8)
        cv2.line(img, (20, 40), (220, 40), (173, 180, 185), thickness=1)   # faint gray ruling
        cv2.line(img, (20, 80), (220, 80), (40, 45, 50), thickness=2)      # bold dark track
        cv2.line(img, (20, 120), (220, 120), (130, 140, 225), thickness=2) # red wire
        black_h, red_h = extract_ink_masks(img, highlighted_only=True)
        self.assertEqual(int(np.count_nonzero(black_h[37:44, 25:215])), 0)
        self.assertGreater(int(np.count_nonzero(black_h[77:84, 25:215])), 200)
        self.assertGreater(int(np.count_nonzero(red_h[117:124, 25:215])), 200)


if __name__ == "__main__":
    unittest.main()
