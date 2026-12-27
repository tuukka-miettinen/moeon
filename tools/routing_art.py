#!/usr/bin/env python3
"""Regenerate the README's 32 x 16 expert plot from a real layer check."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
samples = json.loads((ROOT / "docs/results/first-layer.json").read_text())["samples"]
assert len(samples) == 3 and all(s["block"] == 3 for s in samples)
dst = ROOT / "docs/figures/routing.svg"
dst.parent.mkdir(parents=True, exist_ok=True)
lime = "#c1fc53"
parts = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="420" viewBox="0 0 1200 420" role="img" aria-labelledby="name detail">
<title id="name">moeon · MoE unleashed.</title>
<desc id="detail">Block 3 of NemoChonk. The ten illuminated dots identify the routed experts for one injected token embedding out of 512 possibilities. The map cycles through three measured inputs. Rows are numbered from the top left.</desc>
<defs>
 <radialGradient id="wash" cx="73%" cy="49%" r="63%">
  <stop stop-color="#19241d"/><stop offset="1" stop-color="#0e1012"/>
 </radialGradient>
 <radialGradient id="glow"><stop stop-color="#c1fc53" stop-opacity=".45"/><stop offset="1" stop-color="#c1fc53" stop-opacity="0"/></radialGradient>
 <style>
  text {font-family: ui-monospace,Menlo,Consolas,monospace;fill:#9ca8a3}
  .on {fill:#c1fc53}
  .white {fill:#f4f6ed}
  @media (prefers-reduced-motion:no-preference) {
    .frame {animation:turn 9s steps(1,end) infinite}
    #b {animation-delay:-6s}
    #c {animation-delay:-3s}
    @keyframes turn {0%{opacity:1}33.333333%{opacity:0}100%{opacity:0}}
  }
 </style>
</defs>
<rect width="1200" height="420" rx="22" fill="url(#wash)"/>
<g fill="none" stroke="#39403e">
 <path d="M518 49V371M567 86H1144M567 340H1144"/>
</g>
<g font-size="16" letter-spacing="2">
 <text x="54" y="62">AMD RDNA 3  /  RUST + HIP</text>
 <text x="567" y="62" class="white">NEMOCHONK</text>
 <text x="1144" y="62" text-anchor="end">BLOCK 03</text>
</g>
<!-- Lowercase lettering with the second o acting as a switch. -->
<g transform="translate(61 150)" stroke="#f4f6ed" stroke-width="14" fill="none" stroke-linecap="round" stroke-linejoin="round">
 <path d="M0 58V2M0 24C0 -7 44 -9 44 24V58M44 24C44 -7 88 -9 88 24V58"/>
 <circle cx="142" cy="30" r="29"/>
 <path d="M249 51A29 29 0 1 1 255 27H199"/>
 <g stroke="#c1fc53">
  <path d="M295 7A29 29 0 1 0 333 7"/>
  <path d="M314 -10V25" stroke-width="12"/>
 </g>
 <path d="M370 58V2M370 28C370 -8 426 -10 426 27V58"/>
</g>
<text x="54" y="286" class="white" font-size="35" font-weight="500" letter-spacing="-.7" style="font-family:Helvetica,Arial,sans-serif">MoE unleashed.</text>
<text x="55" y="373" font-size="16" letter-spacing="1.5">LOCAL INFERENCE FOR AGENTS</text>
<text x="1144" y="373" text-anchor="end" font-size="16" letter-spacing="1"><tspan class="on">10</tspan> / 512 EXPERTS</text>
<g fill="#4a554f">''']
def point(index):
    return 576 + (index % 32) * 18, 108 + (index // 32) * 14

for i in range(512):
    x, y = point(i)
    parts.append(f'<circle cx="{x}" cy="{y}" r="2.35"/>')
parts.append('</g>')
for j, sample in enumerate(samples):
    assert len(set(sample["routed"])) == 10
    parts.append(f'<g class="frame" id="{"abc"[j]}" opacity="{int(j == 0)}">')
    parts.append(f'<text x="567" y="373" font-size="16" letter-spacing="1">TOKEN <tspan class="white">{sample["token"]:05}</tspan></text>')
    for i in sample["routed"]:
        assert 0 <= i < 512
        x, y = point(i)
        parts.append(f'<g transform="translate({x} {y})"><circle r="19" fill="url(#glow)"/>'
                     f'<circle r="5" fill="{lime}"/></g>')
    parts.append('</g>')
parts.append('</svg>')
dst.write_text("\n".join(parts)+"\n")
