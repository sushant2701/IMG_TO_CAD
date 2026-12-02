import time
from raster_to_dxf import process_tile_task, _init_worker

_init_worker()
t0 = time.time()
tile_path = 'out/Kasganj_Final_LOP-page/cache/Kasganj_Final_LOP-page/tiles/tile_000.png'
res = process_tile_task((0, tile_path, 0, 2))
elapsed = time.time() - t0
print(f"Tile 0 done in {elapsed:.2f}s:")
print(f"  Black lines: {len(res['black_lines'])}")
print(f"  Red lines: {len(res['red_lines'])}")
print(f"  Texts: {len(res['texts'])}")
print(f"  Symbols: {len(res['symbols'])}")
print(f"  Coverage: {res['eval']['coverage']*100:.2f}%")
print(f"  Missing: {res['eval']['missing_ink']*100:.2f}%")
