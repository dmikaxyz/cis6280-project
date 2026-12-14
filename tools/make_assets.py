"""Pack every video (*.mp4) and trace array (*.npz) under results/ into one zip for a GitHub release asset.
Paths inside the zip are relative to the repo root, so unzipping there restores them in place.

    python tools/make_assets.py ~/release/videos-and-traces.zip
"""
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
files = sorted(p for ext in ("*.mp4", "*.npz") for p in (root / "results").rglob(ext))
out = Path(sys.argv[1]).expanduser()
out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, p.relative_to(root))
print(f"{out}: {len(files)} files, {out.stat().st_size / 2**20:.0f} MB")
