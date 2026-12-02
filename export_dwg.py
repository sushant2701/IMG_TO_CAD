#!/usr/bin/env python3
"""
export_dwg.py
Validates DXF R2013+ files with ezdxf and converts or generates CLI commands for DWG conversion.
"""

import sys
import os
import subprocess
from pathlib import Path
import ezdxf


def validate_dxf(dxf_path):
    """
    Reopens and validates DXF file using ezdxf.
    Returns entity counts per layer, total entity count, and units.
    """
    dxf_path = Path(dxf_path)
    if not dxf_path.exists():
        return {"error": f"DXF file not found: {dxf_path}"}

    try:
        doc = ezdxf.readfile(str(dxf_path))
    except Exception as e:
        return {"error": f"Failed to parse DXF: {e}"}

    units_code = doc.header.get("$INSUNITS", 0)
    units_map = {0: "Unitless", 1: "Inches", 2: "Feet", 4: "Millimeters", 5: "Centimeters", 6: "Meters"}
    units_name = units_map.get(units_code, f"Code {units_code}")

    msp = doc.modelspace()
    layer_counts = {}
    type_counts = {}
    total = 0

    for entity in msp:
        layer = entity.dxf.layer
        etype = entity.dxftype()
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
        type_counts[etype] = type_counts.get(etype, 0) + 1
        total += 1

    return {
        "valid": True,
        "dxf_version": doc.dxfversion,
        "units": units_name,
        "units_code": units_code,
        "total_entities": total,
        "layer_counts": layer_counts,
        "entities_by_layer": layer_counts,
        "entities_by_type": type_counts,
    }


def find_oda_converter():
    """Look for ODAFileConverter in PATH and standard Windows locations."""
    import shutil
    oda_in_path = shutil.which("ODAFileConverter") or shutil.which("ODAFileConverter.exe")
    if oda_in_path:
        return Path(oda_in_path)

    candidates = [
        r"C:\Program Files\ODA",
        r"C:\Program Files (x86)\ODA",
    ]
    for c in candidates:
        p = Path(c)
        if p.exists():
            exes = list(p.rglob("ODAFileConverter.exe"))
            if exes:
                return exes[0]

    return None


def export_to_dwg(dxf_path, out_dwg_dir=None, acad_version="ACAD2018"):
    """
    Converts DXF to DWG using ODA File Converter if available,
    or returns the exact one-line command to execute.
    """
    dxf_path = Path(dxf_path).resolve()
    if out_dwg_dir is None:
        out_dwg_dir = dxf_path.parent
    else:
        out_dwg_dir = Path(out_dwg_dir).resolve()
    out_dwg_dir.mkdir(parents=True, exist_ok=True)

    in_dir = dxf_path.parent
    expected_dwg = out_dwg_dir / f"{dxf_path.stem}.dwg"

    oda_exe = find_oda_converter()

    default_oda = r"C:\Program Files\ODA\ODAFileConverter.exe"
    exe_str = str(oda_exe) if oda_exe else default_oda
    cmd_str = f'"{exe_str}" "{in_dir}" "{out_dwg_dir}" "{acad_version}" "DWG" "0" "1"'

    if oda_exe and oda_exe.exists():
        try:
            res = subprocess.run(
                [str(oda_exe), str(in_dir), str(out_dwg_dir), acad_version, "DWG", "0", "1"],
                capture_output=True,
                text=True,
                timeout=60
            )
            if expected_dwg.exists():
                return {
                    "status": "CONVERTED",
                    "dwg_path": str(expected_dwg),
                    "command": cmd_str,
                }
            else:
                return {
                    "status": "COMMAND_READY",
                    "command": cmd_str,
                    "note": f"ODA converter finished but DWG not found at expected path: {res.stdout} {res.stderr}"
                }
        except Exception as e:
            return {
                "status": "COMMAND_READY",
                "command": cmd_str,
                "note": f"Execution failed ({e})"
            }

    return {
        "status": "COMMAND_READY",
        "command": cmd_str,
        "dwg_expected_path": str(expected_dwg),
        "note": "ODA File Converter not detected. Run the exact one-line command above to generate DWG."
    }


convert_dxf_to_dwg = export_to_dwg


if __name__ == "__main__":
    if len(sys.argv) > 1:
        dxf_file = sys.argv[1]
        val = validate_dxf(dxf_file)
        print("Validation:", val)
        dwg = export_to_dwg(dxf_file)
        print("DWG Export:", dwg)
    else:
        print("Usage: python export_dwg.py <file.dxf>")
