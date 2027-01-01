#!/usr/bin/env python3
"""Regenerate the two README benchmark layouts from the published HTTP runs."""
import json
from pathlib import Path
from statistics import median

DOCS = Path(__file__).resolve().parents[1] / 'docs'
CASES = ('prompt-4k', 'prompt-16k')


def measurements():
    def read(name):
        return json.loads((DOCS / 'results' / name).read_text(encoding='utf-8'))

    def row(samples, length='read_tokens', first='first_token_s'):
        assert len(samples) == 3 and not any(s['cached_tokens'] for s in samples)
        tokens, = {s[length] for s in samples}
        rates = [median(s[k] for s in samples) for k in ('prompt_tps', 'decode_tps', first)]
        return tokens, *rates

    n = read('am4-v030-defaults.json')['runs']['release']
    q = read('am4-v030-qwen4-defaults.json')['engines']['moeon']
    assert n['executable_sha256'] == q['executable_sha256'] and n['source'] == q['version']
    replay = n['short_replay']
    assert replay['options']['tokens'] == 128 and replay['requests_with_visible_text'] == 0
    rows = []
    for test in ('short_replay', 'engine_comparison'):
        samples = n[test]['measurements']
        for case in CASES:
            rows.append(row([s for s in samples if s['case'] == case]))
    for case in CASES:
        rows.append(row(q['workloads'][case]['runs'], 'prompt_tokens', 'ttft_s'))
    bursts = [s['throughput'] for s in n['engine_comparison']['measurements'] if s['case'] == 'eight']
    assert len(bursts) == 3
    return n['source'], rows, median(bursts)


# Draw the title and numeric displays without relying on a downloaded font.
# Each glyph occupies a 10 by 14 grid, with 1-unit stepped corners.
GLYPHS = {
    'B': 'M0 0H9V1H10V6H9V8H10V13H9V14H0ZM3 3V6H7V3ZM3 8V11H7V8Z',
    'E': 'M0 0H10V3H3V5.5H9V8.5H3V11H10V14H0Z',
    'N': 'M0 0H3V3H4V5H5V7H6V9H7V0H10V14H7V13H6V11H5V9H4V7H3V14H0Z',
    'C': 'M1 0H10V3H3V11H10V14H1V13H0V1H1Z',
    'H': 'M0 0H3V5.5H7V0H10V14H7V8.5H3V14H0Z',
    'M': 'M0 0H3V2H4V4H6V2H7V0H10V14H7V6H6V9H4V6H3V14H0Z',
    'A': 'M1 0H9V1H10V14H7V9H3V14H0V1H1ZM3 3V6H7V3Z',
    'R': 'M0 0H9V1H10V8H8V10H9V12H10V14H7V12H6V10H5V9H3V14H0ZM3 3V6H7V3Z',
    'K': 'M0 0H3V5H5V3H6V1H7V0H10V2H9V4H8V6H7V8H8V10H9V12H10V14H7V13H6V11H5V9H3V14H0Z',
    'S': 'M1 0H10V3H3V5.5H9V6.5H10V13H9V14H0V11H7V8.5H1V7.5H0V1H1Z',
    '0': 'M1 0H9V1H10V13H9V14H1V13H0V1H1ZM3 3V11H7V3Z',
    '1': 'M4 0H7V11H10V14H1V11H4V4H1V2H3V1H4Z',
    '2': 'M0 0H9V1H10V7.5H9V8.5H3V11H10V14H0V6.5H1V5.5H7V3H0Z',
    '3': 'M0 0H9V1H10V6H9V8H10V13H9V14H0V11H7V8.5H2V5.5H7V3H0Z',
    '4': 'M0 0H3V6H6V0H9V6H10V9H9V14H6V9H0Z',
    '5': 'M0 0H10V3H3V5.5H9V6.5H10V13H9V14H0V11H7V8.5H0Z',
    '6': 'M1 0H9V3H3V5H9V6H10V13H9V14H1V13H0V1H1ZM3 8V11H7V8Z',
    '7': 'M0 0H10V5H9V7H8V9H7V11H6V14H3V10H4V8H5V6H6V4H7V3H0Z',
    '8': 'M1 0H9V1H10V6H9V8H10V13H9V14H1V13H0V8H1V6H0V1H1ZM3 3V5.5H7V3ZM3 8.5V11H7V8.5Z',
    '9': 'M1 0H9V1H10V13H9V14H1V11H7V9H1V8H0V1H1ZM3 3V6H7V3Z',
    ',': 'M0 11H3V15H2V16H0V14H1V13H0Z',
    '.': 'M0 11H3V14H0Z',
}
GLYPH_IDS = {'.': 'point', ',': 'comma'}


def display(text, x, y, scale, color, right=False):
    uses = []
    offset = 0
    for char in text:
        glyph = GLYPH_IDS.get(char, char)
        uses.append(f'<use x="{offset}" xlink:href="#g{glyph}"/>')
        offset += 5 if char in '.,' else 12
    if right:
        x -= scale * (offset - 2)
    return (f'<g fill="{color}" transform="translate({x:g} {y:g}) scale({scale})">'
            f'<title>{text}</title>{"".join(uses)}</g>')


def render(version, rows, burst, mobile):
    if mobile:
        width, height, size = 440, 644, 1.5
        columns = 100, 203, 306, 411
        centers = (237, 273, 354, 390, 508, 544)
        scale = 1.45
    else:
        width, height, size = 960, 536, 1
        columns = 474, 630, 778, 914
        centers = (226, 266, 314, 354, 402, 442)
        scale = 1.6

    desc = []
    cells = []
    for i, (n, prefill, decode, first) in enumerate(rows):
        if i % 2 == 0:
            desc.append(('NemoChonk coding, 128-token cap, reasoning only.',
                         'NemoChonk summaries, 512-token cap.',
                         'Qwen4 summaries, 512-token cap.')[i // 2])
        desc.append(f'{n:,} input tokens, {prefill:,.0f} prefill and {decode:.1f} decode tokens/s, '
                    f'{first:.2f} seconds to first token.')
        cy = centers[i]
        cells.extend((
            f'<text class="input" x="{columns[0]}" y="{cy + 7}">{n:,}</text>',
            display(f'{prefill:,.0f}', columns[1], cy - 7 * scale, scale, '#ffb670', True),
            display(f'{decode:.1f}', columns[2], cy - 7 * scale, scale, '#ff6b3e', True),
            f'<text class="latency" x="{columns[3]}" y="{cy + 7}">{first:.2f} s</text>',
        ))
    desc.append(f'NemoChonk, eight clients combined including prefill, {burst:.1f} tokens/s.')
    glyphs = '\n'.join(f'<path id="g{GLYPH_IDS.get(c, c)}" d="{d}"/>' for c, d in GLYPHS.items())
    headline = display('BENCHMARKS', 0, 0, 3.8, 'inherit')
    table = compact(version, burst) if mobile else wide(version, burst)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{width * size:g}" height="{height * size:g}" viewBox="0 0 {width} {height}"
     fill-rule="evenodd" role="img" aria-labelledby="name details">
<!-- Generated by tools/performance_art.py -->
<title id="name">Moeon {version} · RX 7900 XTX · median of three runs</title>
<desc id="details">{' '.join(desc)}</desc>
<style>
  text {{font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Liberation Sans", Arial, sans-serif}}
  .mono, .input, .latency {{font-family: ui-monospace, Menlo, Consolas, "Liberation Mono", monospace}}
  .input {{font-size:19px;fill:#d7dae2}}
  .latency {{font-size:19px;fill:#f4f3ef}}
  .label {{fill:#b6bccb;font-size:{16 if mobile else 15}px}}
  @media (prefers-reduced-motion: no-preference) {{
    .pulse {{animation: sweep 2.3s ease-in-out .2s 1 both}}
    @keyframes sweep {{
      from {{transform:translateX(-128px);opacity:0}}
      25%,70% {{opacity:.85}}
      to {{transform:translateX(384px);opacity:0}}
    }}
  }}
</style>
<defs>
<linearGradient id="top" x2="0" y2="1">
 <stop stop-color="#ff9953"/><stop offset="1" stop-color="#ff481a"/>
</linearGradient>
<linearGradient id="spark">
 <stop stop-color="#ff481a" stop-opacity="0"/><stop offset=".75" stop-color="#ffc579"/>
 <stop offset="1" stop-color="#ff632d" stop-opacity="0"/>
</linearGradient>
<pattern id="grid" width="12" height="12" patternUnits="userSpaceOnUse">
 <rect x="2.5" y="2.5" width="7" height="7" rx="1.2" fill="#fff"/>
</pattern>
<mask id="pixels" maskUnits="userSpaceOnUse" x="0" y="0" width="384" height="96">
 <rect width="384" height="96" fill="url(#grid)"/>
</mask>
<path id="arrow" d="M12 0H60V12H72V24H84V36H96V60H84V72H72V84H60V96H12V84H24V72H36V60H48V36H36V24H24V12H12Z"/>
<g id="panel" mask="url(#pixels)">
 <rect width="384" height="96" fill="#292c36"/>
 <use xlink:href="#arrow" fill="#50271d"/>
 <use xlink:href="#arrow" x="72" fill="#872e19"/>
 <use xlink:href="#arrow" x="144" fill="#cd3b14"/>
 <use xlink:href="#arrow" x="216" fill="#ff591e"/>
 <use xlink:href="#arrow" x="288" fill="#ffa35c"/>
 <rect class="pulse" opacity="0" width="128" height="96" fill="url(#spark)"/>
</g>
<g id="headline">{headline}</g>
<g id="heading">
 <use xlink:href="#headline" x="6" y="6" fill="#64250e" stroke="#64250e" stroke-width=".45"/>
 <use xlink:href="#headline" x="3" y="3" fill="#b33310"/>
 <use xlink:href="#headline" fill="url(#top)"/>
</g>
<g id="nemo" transform="scale(4)">
 <path fill="#ffd24a" d="M1 0H2V1H1ZM5 0H6V1H5Z"/>
 <path fill="#ff9425" d="M1 1H3V2H1ZM4 1H6V2H4Z"/>
 <path fill="#ff601a" d="M1 2H6V3H1Z"/>
 <path fill="#ff391a" d="M1 3H2V4H1ZM3 3H4V4H3ZM5 3H6V4H5Z"/>
 <path fill="#ea2e22" d="M0 4H2V5H0ZM5 4H7V5H5Z"/>
</g>
<g id="qwen">
 <path id="arm" fill="inherit" d="M-14 -7H-4L0 -14H6L10 -7H4L1 -2H-11Z"/>
 <use xlink:href="#arm" transform="rotate(120)"/>
 <use xlink:href="#arm" transform="rotate(240)"/>
</g>
<path id="eight" fill="#ff673b" d="M0 0h6v6H0zM9 0h6v6H9zM18 0h6v6H18zM27 0h6v6H27zM0 9h6v6H0zM9 9h6v6H9zM18 9h6v6H18zM27 9h6v6H27z"/>
{glyphs}
</defs>
<rect width="{width}" height="{height}" rx="12" fill="#0d0f14"/>
<g fill="#f6f5f2">
{table}
</g>
<g text-anchor="end">
{chr(10).join(cells)}
</g>
</svg>
'''


def wide(version, burst):
    return f'''<use xlink:href="#heading" x="31" y="28"/>
<use xlink:href="#panel" x="544" y="24"/>
<text x="32" y="115" fill="#e1e2e8" font-size="18" font-weight="500">Radeon RX 7900 XTX · Ryzen 7 5700X · 96 GiB DDR4</text>
<rect x="24.5" y="148.5" width="911" height="365" rx="8" fill="none" stroke="#41434d"/>
<path d="M40 148.5H180 M650 148.5H919" stroke="#0d0f14" stroke-width="22"/>
<text x="46" y="154" class="mono" font-size="17" font-weight="700" fill="#ff9564">Moeon {version}</text>
<text x="914" y="154" text-anchor="end" class="mono label">1 client · median of 3 runs</text>
<g class="label" font-weight="600">
 <text x="46" y="187">Model</text>
 <text x="250" y="187">Task / cap</text>
 <g text-anchor="end">
  <text x="474" y="187">Input tokens</text>
  <text x="630" y="187">Prefill (tok/s)</text>
  <text x="778" y="187">Decode (tok/s)</text>
  <text x="914" y="187">First token</text>
 </g>
</g>
<path d="M46 201.5H914 M46 377.5H914 M46 465.5H914" stroke="#373942"/>
<path d="M250 289.5H914" stroke="#2b2d36"/>
<use xlink:href="#nemo" x="46" y="255"/>
<text x="86" y="272" font-size="21" font-weight="700">NemoChonk</text>
<text x="86" y="296" font-size="17" fill="#d7dae2">Nano 95B A7B</text>
<text x="86" y="319" class="mono label">Uncensored</text>
<text x="86" y="339" class="mono label">MXFP4_MOE</text>
<use xlink:href="#qwen" x="60" y="402" fill="#8a84ff"/>
<text x="86" y="408" font-size="21" font-weight="700">Qwen4</text>
<text x="86" y="431" font-size="17" fill="#d7dae2">35B A3B</text>
<text x="86" y="452" class="mono label">UD-Q4_K_XL</text>
<g font-size="18" font-weight="600">
 <text x="250" y="231">Coding replay</text>
 <text x="250" y="329">Summaries</text>
 <text x="250" y="417">Summaries</text>
</g>
<g class="label">
 <text x="250" y="253">128 tokens</text>
 <text x="250" y="273">Reasoning only</text>
 <text x="250" y="352">512 tokens</text>
 <text x="250" y="440">512 tokens</text>
</g>
<use xlink:href="#eight" x="46" y="482"/>
<text x="92" y="495" font-size="17" font-weight="600">NemoChonk · 8 clients</text>
{display(f'{burst:.1f}', 324, 479, 1.45, '#ff7749')}
<text x="413" y="495" font-size="17">tok/s combined</text>
<text x="914" y="495" text-anchor="end" class="mono label">Includes prefill and cooling</text>'''


def compact(version, burst):
    return f'''<use xlink:href="#heading" transform="translate(18 18) scale(.56)"/>
<use xlink:href="#panel" transform="translate(286 18) scale(.36)"/>
<text x="18" y="80" fill="#e1e2e8" font-size="17">RX 7900 XTX · Ryzen 7 5700X · 96 GiB DDR4</text>
<rect x="12.5" y="108.5" width="415" height="522" rx="8" fill="none" stroke="#41434d"/>
<path d="M22 108.5H155 M219 108.5H417" stroke="#0d0f14" stroke-width="22"/>
<text x="28" y="114" class="mono" font-size="16" font-weight="700" fill="#ff9564">Moeon {version}</text>
<text x="411" y="114" text-anchor="end" class="label">1 client · 3-run median</text>
<g class="label" font-weight="600" text-anchor="end">
 <text x="100" y="147">Input</text>
 <text x="203" y="147">Prefill</text>
 <text x="306" y="147">Decode</text>
 <text x="411" y="147">1st token</text>
</g>
<path d="M28 159.5H411 M28 294.5H411 M28 415.5H411 M28 569.5H411" stroke="#373942"/>
<use xlink:href="#nemo" x="28" y="174"/>
<text x="64" y="192" font-size="17" font-weight="700">NemoChonk 95B</text>
<use xlink:href="#qwen" x="42" y="445" fill="#8a84ff"/>
<text x="64" y="451" font-size="17" font-weight="700">Qwen4 35B A3B</text>
<g text-anchor="end" class="mono" font-size="15" fill="#b6bccb">
 <text x="411" y="192">Uncensored MXFP4_MOE</text>
 <text x="411" y="451">UD-Q4_K_XL</text>
</g>
<g class="label">
 <text x="28" y="215">Coding replay · 128 tokens of reasoning</text>
 <text x="28" y="328">Record summaries · 512-token cap</text>
 <text x="28" y="478">Record summaries · 512-token cap</text>
</g>
<use xlink:href="#eight" x="28" y="585"/>
<text x="69" y="599" font-size="16" font-weight="600">NemoChonk · 8 clients</text>
{display(f'{burst:.1f}', 361, 583, 1.38, '#ff7749', True)}
<text x="411" y="599" text-anchor="end" font-size="17">tok/s</text>
<text x="28" y="621" class="label">Rates in tok/s · Total includes prefill</text>'''


if __name__ == '__main__':
    data = measurements()
    for name, mobile in [('performance', False), ('performance-mobile', True)]:
        path = DOCS / 'figures' / f'{name}.svg'
        path.write_text(render(*data, mobile=mobile), encoding='utf-8')
