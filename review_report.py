#!/usr/bin/env python3
"""
review_report.py
Generates out/<name>/review.html and out/<name>/report.json.
Interactive visual review and machine-readable verification summary with
safety-critical railway warnings and flagged item review.
"""

import html
import json
from pathlib import Path

SAFETY_WARNING = "Safety-critical railway drawing. Output must be verified by a human against the original before use."


def generate_report_json(out_dir, file_name, route, stage_times, entity_counts, scores, flagged_items, dwg_info):
    """Write machine-readable report.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_data = {
        "safety_disclaimer": SAFETY_WARNING,
        "file": file_name,
        "route_used": route,
        "total_time_sec": round(sum(stage_times.values()), 3),
        "stage_times_sec": {k: round(v, 3) for k, v in stage_times.items()},
        "verification_scores": {
            "coverage_percent": round(scores.get("coverage", 0.0) * 100, 2),
            "missing_ink_percent": round(scores.get("missing_ink", 0.0) * 100, 2),
            "extra_ink_percent": round(scores.get("extra_ink", 0.0) * 100, 2),
            "target_coverage_met": scores.get("coverage", 0.0) >= scores.get("target", 0.98),
            "target": scores.get("target", 0.98),
            "tiles_below_target": scores.get("tiles_below_target", []),
            "per_tile_scores": scores.get("per_tile_scores", []),
        },
        "entity_counts": entity_counts,
        "flagged_items_count": len(flagged_items),
        "flagged_items": flagged_items,
        "dwg_export": dwg_info,
    }

    report_path = out_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    return report_data


def generate_review_html(out_dir, file_name, route, stage_times, entity_counts, scores, flagged_items, dwg_info, heatmap_rel_path=None):
    """Generate self-contained interactive review.html."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cov_pct = round(scores.get("coverage", 0.0) * 100, 2)
    missing_pct = round(scores.get("missing_ink", 0.0) * 100, 2)
    extra_pct = round(scores.get("extra_ink", 0.0) * 100, 2)
    total_time = round(sum(stage_times.values()), 2)

    # Flagged items table rows
    flagged_rows = ""
    for idx, item in enumerate(flagged_items[:200], start=1):
        raw_conf = item.get("confidence", item.get("conf", 0.0))
        conf_val = round(raw_conf * 100, 1)
        text_str = html.escape(str(item.get("text", "")))
        origin = item.get("origin", [item.get("x", 0), item.get("y", 0)])
        loc_str = f"({int(origin[0])}, {int(origin[1])})"
        flagged_rows += f"""
        <tr>
            <td>{idx}</td>
            <td><strong style="color: #b32d00;">{text_str}</strong></td>
            <td><span class="badge badge-warning">{conf_val}%</span></td>
            <td><code>{loc_str}</code></td>
            <td><input type="checkbox" id="chk_{idx}"> <label for="chk_{idx}">Verified</label></td>
        </tr>
        """

    if not flagged_rows:
        flagged_rows = '<tr><td colspan="5" style="text-align:center; color: #2e7d32;">No low-confidence items flagged! All items passed confidence thresholds.</td></tr>'

    # Entity layers table
    layer_rows = ""
    for lyr, count in sorted(entity_counts.get("entities_by_layer", {}).items()):
        color_dot = "#000"
        if "RED" in lyr.upper():
            color_dot = "#d32f2f"
        elif "GREEN" in lyr.upper():
            color_dot = "#388e3c"
        elif "BLUE" in lyr.upper():
            color_dot = "#1976d2"
        elif "TEXT" in lyr.upper():
            color_dot = "#f57c00"
        
        layer_rows += f"""
        <tr>
            <td><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:{color_dot};margin-right:8px;"></span>{lyr}</td>
            <td><strong>{count}</strong></td>
        </tr>
        """

    # Stage timing rows
    stage_rows = ""
    for stg, t_val in stage_times.items():
        stage_rows += f"""
        <tr>
            <td>{stg.replace('_', ' ').title()}</td>
            <td>{round(t_val, 2)} s</td>
        </tr>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Railway CAD Verification Review - {file_name}</title>
    <style>
        :root {{
            --bg: #f8fafc;
            --surface: #ffffff;
            --primary: #1e3a8a;
            --warning-bg: #fef2f2;
            --warning-border: #dc2626;
            --text-main: #0f172a;
            --text-muted: #64748b;
            --border: #e2e8f0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 0;
            padding: 24px;
            background: var(--bg);
            color: var(--text-main);
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 2px solid var(--border);
            padding-bottom: 16px;
            margin-bottom: 20px;
        }}
        .disclaimer-banner {{
            background: var(--warning-bg);
            border-left: 6px solid var(--warning-border);
            padding: 16px 20px;
            border-radius: 6px;
            margin-bottom: 24px;
            font-size: 15px;
            font-weight: 600;
            color: #991b1b;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .metric-card {{
            background: var(--surface);
            padding: 18px;
            border-radius: 8px;
            border: 1px solid var(--border);
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .metric-card .title {{
            font-size: 13px;
            color: var(--text-muted);
            text-transform: uppercase;
            font-weight: 600;
        }}
        .metric-card .value {{
            font-size: 28px;
            font-weight: 700;
            margin-top: 6px;
            color: var(--primary);
        }}
        .metric-card .value.good {{ color: #15803d; }}
        .metric-card .value.warn {{ color: #b45309; }}
        .two-column {{
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 24px;
            margin-bottom: 24px;
        }}
        .card {{
            background: var(--surface);
            border-radius: 8px;
            border: 1px solid var(--border);
            padding: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .card h2 {{
            margin-top: 0;
            font-size: 18px;
            border-bottom: 1px solid var(--border);
            padding-bottom: 10px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        }}
        th, td {{
            padding: 10px 12px;
            text-align: left;
            border-bottom: 1px solid var(--border);
        }}
        th {{
            background: #f1f5f9;
            font-weight: 600;
            color: #475569;
        }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 600;
        }}
        .badge-warning {{ background: #fef3c7; color: #92400e; }}
        .badge-success {{ background: #dcfce7; color: #166534; }}
        .preview-box {{
            width: 100%;
            background: #111;
            border-radius: 6px;
            overflow: auto;
            max-height: 600px;
            text-align: center;
        }}
        .preview-box img {{
            max-width: 100%;
            height: auto;
            display: block;
            margin: 0 auto;
        }}
        .code-box {{
            background: #1e293b;
            color: #f8fafc;
            padding: 12px;
            border-radius: 6px;
            font-family: monospace;
            font-size: 13px;
            overflow-x: auto;
            word-break: break-all;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div>
                <h1 style="margin: 0; font-size: 24px;">Railway CAD Replica Verification</h1>
                <div style="color: var(--text-muted); margin-top: 4px;">Drawing: <strong>{file_name}</strong> | Route: <strong>{route}</strong></div>
            </div>
            <div>
                <span class="badge badge-success" style="font-size: 14px; padding: 6px 14px;">Total Runtime: {total_time}s</span>
            </div>
        </div>

        <div class="disclaimer-banner">
            ⚠️ <strong>SAFETY MANDATE:</strong> {SAFETY_WARNING}
        </div>

        <div class="metrics-grid">
            <div class="metric-card">
                <div class="title">Verification Coverage</div>
                <div class="value {'good' if cov_pct >= 95.0 else 'warn'}">{cov_pct}%</div>
            </div>
            <div class="metric-card">
                <div class="title">Missing Ink</div>
                <div class="value">{missing_pct}%</div>
            </div>
            <div class="metric-card">
                <div class="title">Extra Ink</div>
                <div class="value">{extra_pct}%</div>
            </div>
            <div class="metric-card">
                <div class="title">Total CAD Entities</div>
                <div class="value">{entity_counts.get('total_entities', 0)}</div>
            </div>
            <div class="metric-card">
                <div class="title">Flagged Items (OCR)</div>
                <div class="value {'warn' if len(flagged_items) > 0 else 'good'}">{len(flagged_items)}</div>
            </div>
        </div>

        <div class="two-column">
            <div class="card">
                <h2>Side-by-Side: Original vs CAD Heatmap Overlay</h2>
                <p style="color: var(--text-muted); font-size: 13px;">
                    <span style="color: #2e7d32; font-weight: bold;">■ Green:</span> Matched Ink |
                    <span style="color: #c62828; font-weight: bold;">■ Red:</span> Missing Source Ink |
                    <span style="color: #0288d1; font-weight: bold;">■ Blue:</span> Extra CAD Linework
                </p>
                <div class="preview-box" style="display: flex; gap: 8px; justify-content: center; align-items: flex-start; padding: 8px;">
                    {'<div style="flex:1;"><div style="color:#ccc;font-size:12px;margin-bottom:4px;">Original Source</div><img src="source_thumb.jpg" alt="Source Drawing"></div>' if (out_dir / "source_thumb.jpg").exists() else ''}
                    <div style="flex:1;">
                        <div style="color:#ccc;font-size:12px;margin-bottom:4px;">CAD Verification Heatmap</div>
                        {'<img src="' + heatmap_rel_path + '" alt="CAD Verification Heatmap Overlay">' if heatmap_rel_path else '<p style="color:#aaa; padding: 40px;">Vector Path Direct Export (Zero-loss Vector Precision)</p>'}
                    </div>
                </div>
            </div>

            <div class="card">
                <h2>DXF Layer Distribution</h2>
                <table>
                    <thead>
                        <tr><th>Layer</th><th>Entities</th></tr>
                    </thead>
                    <tbody>
                        {layer_rows}
                    </tbody>
                </table>

                <h2 style="margin-top: 24px;">Stage Execution Time</h2>
                <table>
                    <thead>
                        <tr><th>Pipeline Stage</th><th>Elapsed</th></tr>
                    </thead>
                    <tbody>
                        {stage_rows}
                    </tbody>
                </table>
            </div>
        </div>

        <div class="card" style="margin-bottom: 24px;">
            <h2>DWG Export Command</h2>
            <p style="color: var(--text-muted); font-size: 13px;">
                Status: <strong>{dwg_info.get('status', 'COMMAND_READY')}</strong>
            </p>
            <div class="code-box">{dwg_info.get('command', 'N/A')}</div>
        </div>

        <div class="card">
            <h2>Flagged Items for Human Review ({len(flagged_items)} items)</h2>
            <p style="color: var(--text-muted); font-size: 13px;">
                Low-confidence text strings detected below confidence threshold. Verify each item against original drawing.
            </p>
            <table>
                <thead>
                    <tr>
                        <th>#</th>
                        <th>Extracted String</th>
                        <th>Confidence</th>
                        <th>Location (X, Y)</th>
                        <th>Human Check</th>
                    </tr>
                </thead>
                <tbody>
                    {flagged_rows}
                </tbody>
            </table>
        </div>
    </div>
</body>
</html>
"""

    html_path = out_dir / "review.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return html_path
