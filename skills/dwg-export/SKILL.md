---
name: dwg-export
description: DXF structure validation with ezdxf and native DWG generation via Open Design Alliance (ODA) File Converter CLI.
---

# DWG Export & Validation Protocol

## When to Use
Final export stage after verification passes. Reopens the DXF file to ensure valid formatting and converts to native AutoCAD DWG.

## Inputs & Outputs
- **Input**: Clean DXF file (`AC1027` R2013+).
- **Output**: Native AutoCAD DWG (`ACAD2018` format), validated entity count per layer, or copy-paste CLI execution string.

## Validation Checks
- Header verification: Check `$INSUNITS` equals 4 (Millimeters).
- Layer validation: Verify `TRACK_BLACK`, `TRACK_RED`, `TEXT`, `SIGNALS` contain valid entity counts.
- Zero corrupted entity handles.

## ODA Converter CLI Command
```powershell
"C:\Program Files\ODA\ODAFileConverter.exe" "<inDir>" "<outDir>" "ACAD2018" "DWG" "0" "1"
```

## Failure Modes & Fallbacks
- ODA File Converter not installed on system: Automatically generate the exact one-line command and provide the validated DXF file.
