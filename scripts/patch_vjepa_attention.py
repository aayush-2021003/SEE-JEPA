"""Apply the Q/K dtype compatibility fix to a pinned external checkout if needed.

Run only after inspecting the upstream revision. The patch is idempotent and
fails closed when the expected upstream attention code has changed.
"""
from pathlib import Path


path = Path("deps/vjepa2/app/vjepa_2_1/models/utils/modules.py")
if not path.is_file():
    raise FileNotFoundError(path)
source = path.read_text()
old = "            k = torch.cat([kd, kh, kw], dim=-1)\n\n        if self.use_sdpa:"
new = (
    "            k = torch.cat([kd, kh, kw], dim=-1)\n\n"
    "        q = q.to(v.dtype)\n"
    "        k = k.to(v.dtype)\n\n"
    "        if self.use_sdpa:"
)
if new in source:
    print("External attention fix already present")
elif old not in source:
    raise RuntimeError("External source differs; inspect the attention code before patching")
else:
    path.write_text(source.replace(old, new, 1))
    print(f"Patched {path}")
