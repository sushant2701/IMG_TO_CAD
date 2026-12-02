#!/usr/bin/env python3
"""
convert.py
Master entrypoint for PDF Railway Drawing to CAD Replica (DXF/DWG).
Executes:
  1. Auto-inspection (Vector vs Raster)
  2. Fast path execution (Direct vector vs Tiled parallel traced)
  3. Light-box verification
  4. Layer validation & DWG conversion
  5. review.html and report.json generation
  6. Final terminal summary table
"""

import sys
import os
import time
import argparse
from pathlib import Path

from inspect_pdf import inspect_pdf
from vector_to_dxf import convert_vector_pdf_to_dxf
from raster_to_dxf import convert_raster_pdf_to_dxf
from export_dwg import validate_dxf, convert_dxf_to_dwg
from review_report import generate_report_json, generate_review_html, SAFETY_WARNING


def process_single_pdf(pdf_path, out_base_dir, args):
    """Process a single PDF through the complete pipeline with elapsed times."""
    pdf_path = Path(pdf_path).resolve()
    stem = pdf_path.stem.replace(" ", "_")
    out_dir = Path(out_base_dir) / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dxf = out_dir / f"{stem}.dxf"

    print("=" * 80)
    print(f"PROCESSING: {pdf_path.name}")
    print(f"Output Directory: {out_dir}")
    print("=" * 80)

    t_file_start = time.time()
    stage_times = {}

    # -------------------------------------------------------------
    # STAGE 1: AUTO-DETECT
    # -------------------------------------------------------------
    print("\n--- [STAGE 1: AUTO-DETECT] ---")
    t0 = time.time()
    insp = inspect_pdf(pdf_path)
    stage_times["inspection"] = time.time() - t0
    
    route = insp.get("overall_route", "VECTOR")
    evidence = insp["pages"][0]["evidence"] if insp.get("pages") else "N/A"
    print(f"Decision: >>> {route} ROUTE <<< (elapsed: {stage_times['inspection']:.3f}s)")
    print(f"Evidence: {evidence}")

    scores = {}
    flagged_items = []
    heatmap_rel_path = None
    entity_counts_dict = {}

    # -------------------------------------------------------------
    # STAGE 2: EXTRACTION / TRACING & VERIFICATION
    # -------------------------------------------------------------
    if route == "VECTOR":
        print("\n--- [STAGE 2: FAST VECTOR PATH] ---")
        t0 = time.time()
        v_res = convert_vector_pdf_to_dxf(pdf_path, out_dxf)
        stage_times["vector_conversion"] = time.time() - t0
        print(f"Direct vector extraction finished in {stage_times['vector_conversion']:.3f}s")
        print(f"Extracted {v_res['total_entities']} entities across layers: {', '.join(v_res['layers'])}")
        scores = {
            "coverage": 1.0,
            "missing_ink": 0.0,
            "extra_ink": 0.0,
            "target": args.target
        }
    else:
        print("\n--- [STAGE 2: FAST TRACED PATH & LIGHT-BOX VERIFICATION] ---")
        t0 = time.time()
        rem_budget_sec = max(60.0, args.budget_min * 60.0 - (time.time() - t_file_start))
        r_res = convert_raster_pdf_to_dxf(
            pdf_path=pdf_path,
            out_dxf_path=out_dxf,
            cache_dir=str(out_dir / "cache"),
            tile_height=args.tile,
            overlap=250,
            target_coverage=args.target,
            workers=args.workers,
            budget_sec=rem_budget_sec,
            dpi=args.dpi,
            highlighted_only=args.highlighted_only,
            reuse_ocr_dxf=args.reuse_ocr_dxf,
        )
        stage_times.update(r_res["stage_times"])
        raster_elapsed = time.time() - t0
        scores = {
            "coverage": r_res["scores"]["coverage"],
            "missing_ink": r_res["scores"]["missing_ink"],
            "extra_ink": r_res["scores"]["extra_ink"],
            "target": args.target,
            "per_tile_scores": r_res.get("per_tile_scores", []),
            "tiles_below_target": r_res.get("tiles_below_target", []),
        }
        flagged_items = r_res["flagged_items"]
        if r_res.get("heatmap_thumb"):
            heatmap_rel_path = Path(r_res["heatmap_thumb"]).name
        print(f"Raster tracing finished in {raster_elapsed:.3f}s")
        print(f"Verification (150 DPI DXF back-render): Coverage = {scores['coverage']*100:.2f}%, Missing = {scores['missing_ink']*100:.2f}%, Extra = {scores['extra_ink']*100:.2f}%")
        if scores["tiles_below_target"]:
            below_ids = [f"tile_{t['tile_id']:03d}({t['coverage']*100:.1f}%)" for t in scores["tiles_below_target"]]
            print(f"Tiles below {args.target*100:.1f}% target after max retries: {', '.join(below_ids)}")
        print(f"Flagged text items (< 70% conf): {len(flagged_items)}")

    # -------------------------------------------------------------
    # STAGE 3: VALIDATION & DWG EXPORT
    # -------------------------------------------------------------
    print("\n--- [STAGE 3: DXF VALIDATION & DWG EXPORT] ---")
    t0 = time.time()
    val_info = validate_dxf(out_dxf)
    stage_times["dxf_validation"] = time.time() - t0
    print(f"DXF Validated: {val_info['total_entities']} total entities across {len(val_info['layer_counts'])} layers.")

    t0 = time.time()
    dwg_res = convert_dxf_to_dwg(out_dxf, out_dir)
    stage_times["dwg_export"] = time.time() - t0
    if dwg_res.get("status") == "CONVERTED":
        print(f"DWG generated: {dwg_res['dwg_path']}")
        dwg_status = "GENERATED"
    else:
        print(f"DWG Command ready:")
        print(f"  {dwg_res['command']}")
        dwg_status = "COMMAND_PROVIDED"

    dwg_info = {
        "status": dwg_status,
        "dwg_path": dwg_res.get("dwg_path", str(out_dir / f"{stem}.dwg")),
        "command": dwg_res.get("command", "")
    }

    # -------------------------------------------------------------
    # STAGE 4: REPORT & REVIEW HTML GENERATION
    # -------------------------------------------------------------
    print("\n--- [STAGE 4: REPORTS & REVIEW UI] ---")
    entity_counts_dict = {
        "total_entities": val_info["total_entities"],
        "entities_by_layer": val_info["layer_counts"],
        "entity_types": val_info.get("entities_by_type", {})
    }

    report_json_path = out_dir / "report.json"
    generate_report_json(
        out_dir=out_dir,
        file_name=pdf_path.name,
        route=route,
        stage_times=stage_times,
        entity_counts=entity_counts_dict,
        scores=scores,
        flagged_items=flagged_items,
        dwg_info=dwg_info
    )
    print(f"Report written: {report_json_path}")

    review_html_path = out_dir / "review.html"
    generate_review_html(
        out_dir=out_dir,
        file_name=pdf_path.name,
        route=route,
        stage_times=stage_times,
        entity_counts=entity_counts_dict,
        scores=scores,
        flagged_items=flagged_items,
        dwg_info=dwg_info,
        heatmap_rel_path=heatmap_rel_path
    )
    print(f"Review HTML written: {review_html_path}")

    total_file_time = time.time() - t_file_start
    print(f"\n[OK] Completed {pdf_path.name} in {total_file_time:.2f}s total.")

    return {
        "file": pdf_path.name,
        "route": route,
        "layer_counts": val_info["layer_counts"],
        "total_entities": val_info["total_entities"],
        "coverage": scores["coverage"],
        "total_time": round(total_file_time, 2),
        "flagged_count": len(flagged_items),
        "dxf_path": str(out_dxf),
        "dwg_path": dwg_info["dwg_path"],
        "review_html": str(review_html_path),
        "report_json": str(report_json_path)
    }


def main():
    parser = argparse.ArgumentParser(description="Railway drawing PDF to CAD replica converter (Fast Mode)")
    parser.add_argument("files", nargs="*", help="PDF files to convert")
    parser.add_argument("--all", action="store_true", help="Process all PDFs in input directory")
    parser.add_argument("--out", default="out", help="Output directory (default: out/)")
    parser.add_argument("--fast", action="store_true", default=True, help="Run in fast mode")
    parser.add_argument("--dpi", type=int, default=300, help="Raster DPI (default: 300)")
    parser.add_argument("--tile", type=int, default=3000, help="Tile height in pixels (default: 3000)")
    parser.add_argument("--target", type=float, default=0.98, help="Target coverage (default: 0.98)")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes")
    parser.add_argument("--budget-min", type=float, default=10.0, help="Time budget in minutes (default: 10)")
    parser.add_argument("--highlighted-only", action="store_true", help="Strict mode: keep only bold dark/colored lines & text, clearing faint gray background rulings/noise")
    parser.add_argument("--reuse-ocr-dxf", default=None, help="Optional path to an existing DXF to reuse extracted TEXT detections cleanly")
    args = parser.parse_args()

    wall_start = time.time()

    # Determine files to process
    targets = []
    if args.files:
        targets = [Path(f) for f in args.files]
    elif args.all:
        in_dir = Path("input")
        exts = ("*.pdf", "*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff")
        if in_dir.exists():
            # Find unique files (avoid duplicates with spaces)
            found = [f for pat in exts for f in in_dir.glob(pat)]
            # Deduplicate files with identical size
            seen_sizes = set()
            for f in sorted(found, key=lambda x: str(x)):
                sz = f.stat().st_size
                if sz not in seen_sizes:
                    seen_sizes.add(sz)
                    targets.append(f)
        else:
            targets = [f for pat in exts for f in Path(".").glob(pat)]

    if not targets:
        print("[!] No PDF files found to convert. Place files in input/ or provide file paths.")
        sys.exit(1)

    print("\n" + "=" * 90)
    print("RAILWAY DRAWING TO CAD REPLICA CONVERTER (FAST MODE)")
    print(f"Time Budget: {args.budget_min} minutes | Target Coverage: {args.target * 100:.1f}%")
    print(f"Files to process ({len(targets)}): {[t.name for t in targets]}")
    print("=" * 90 + "\n")

    summary_results = []
    for target in targets:
        # Check budget
        elapsed_min = (time.time() - wall_start) / 60.0
        if elapsed_min >= args.budget_min:
            print(f"[!] TIME BUDGET EXCEEDED ({elapsed_min:.2f} min >= {args.budget_min} min). Stopping further runs.")
            break
        res = process_single_pdf(target, args.out, args)
        summary_results.append(res)

    wall_total = time.time() - wall_start

    # Print Final Summary Table
    print("\n" + "=" * 120)
    print("FINAL SUMMARY REPORT")
    print("=" * 120)
    header = f"{'File':<30} | {'Route':<7} | {'Coverage':<8} | {'Entities':<8} | {'Flagged':<7} | {'Time (s)':<8} | {'Status'}"
    print(header)
    print("-" * 120)
    for r in summary_results:
        cov_str = f"{r['coverage']*100:.1f}%"
        status = "PASSED" if r['coverage'] >= 0.90 else "REVIEW"
        row = f"{r['file'][:30]:<30} | {r['route']:<7} | {cov_str:<8} | {r['total_entities']:<8} | {r['flagged_count']:<7} | {r['total_time']:<8.2f} | {status}"
        print(row)
    print("-" * 120)

    print("\nLAYER ENTITY BREAKDOWN:")
    for r in summary_results:
        print(f"  [{r['file']}]:")
        for lyr, cnt in sorted(r["layer_counts"].items()):
            print(f"    - {lyr}: {cnt}")

    print("\nDELIVERABLE ARTIFACTS:")
    for r in summary_results:
        print(f"  [{r['file']}]:")
        print(f"    - DXF:         {r['dxf_path']}")
        print(f"    - DWG:         {r['dwg_path']}")
        print(f"    - Review HTML: {r['review_html']}")
        print(f"    - Report JSON: {r['report_json']}")

    print("\n" + "=" * 120)
    print(f"ALL JOBS FINISHED. Total Wall-Clock Time: {wall_total:.2f}s (Budget: {args.budget_min * 60:.0f}s).")
    print(f"⚠️  {SAFETY_WARNING}")
    print("=" * 120 + "\n")


if __name__ == "__main__":
    main()
