---
name: symbol-blocks
description: Detects repeated railway signalling symbols and replaces them with semantic AutoCAD BLOCK references to deduplicate geometry.
---

# Railway Symbol Blocks Protocol

## When to Use
Invoked during raster or vector conversion to detect standard railway equipment symbols and deduplicate geometry into semantic AutoCAD `BLOCK` definitions.

## Registered Block Catalog
1. `SIGNAL_2ASPECT`: 2-aspect colour light signal on mast.
2. `SIGNAL_3ASPECT`: 3-aspect colour light signal on mast.
3. `SHUNT_SIGNAL`: Ground position light / disc shunt signal.
4. `INSULATED_JOINT`: Double perpendicular tick marks indicating track circuit boundaries.
5. `BUFFER_STOP`: Dead-end track buffer stop with cross struts.
6. `POINT_MACHINE`: Point motor box adjacent to turnout rail.
7. `KM_POST`: Mileage / chainage marker post.

## Detection Strategy
- Hough Circle Gradient detection for signal heads with aspect alignment checks.
- Perpendicular tick clustering along track lines for insulated rail joints.
- Deduplication: Matched symbol regions are replaced by single `msp.add_blockref(name, pt, ...)` calls.

## Failure Modes
- Degraded / skewed symbol stamps: If circular aspect confidence is low, fallback to raw linework and flag for review.
