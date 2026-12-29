#!/usr/bin/env python3
"""Regenerate the design guide's 32 x 16 expert plot from a real layer check."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
samples = json.loads((ROOT / "docs/results/first-layer.json").read_text())["samples"]
assert len(samples) == 3 and all(s["block"] == 3 for s in samples)
dst = ROOT / "docs/figures/routing.svg"
dst.parent.mkdir(parents=True, exist_ok=True)
orange = "#ff481a"
parts = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="340" viewBox="0 0 1280 340" role="img" aria-labelledby="name detail">
<title id="name">NemoChonk · expert routing</title>
<desc id="detail">Block 3, 10 of 512 experts. A separate set of routes is shown for each of three real embedding inputs. Each grid has 32 columns and 16 rows, numbered from the top left.</desc>
<style>
text {font-family: ui-monospace,Menlo,Consolas,monospace;fill:#aaaeb8}
</style>
<rect width="1280" height="340" fill="#0b0d11"/>
<text font-size="19" x="34" y="46" style="fill:#f7f6f1" letter-spacing="2">NEMOCHONK   /   BLOCK 03</text>
<text font-size="19" x="1246" y="46" text-anchor="end">10 ACTIVE EXPERTS PER TOKEN</text>
<path d="M34 70H1246" stroke="#363941"/>
<defs>
 <pattern id="cells" width="12" height="12" patternUnits="userSpaceOnUse">
  <rect x="3" y="3" width="6" height="6" rx=".8" fill="#353941"/>
 </pattern>
</defs>''']
for j, sample in enumerate(samples):
    assert len(set(sample["routed"])) == 10
    parts.append(f'<g transform="translate({34+414*j} 92)">')
    parts.append('<rect width="384" height="192" fill="url(#cells)"/>')
    for i in sample["routed"]:
        assert 0 <= i < 512
        x, y = 1 + (i % 32)*12, 1 + (i // 32)*12
        parts.append(f'<rect x="{x}" y="{y}" width="10" height="10" fill="{orange}"/>')
    parts.append(f'<text x="192" y="224" text-anchor="middle" font-size="18" letter-spacing="2">TOKEN {sample["token"]:05}</text></g>')
parts.append('</svg>')
dst.write_text("\n".join(parts)+"\n")
