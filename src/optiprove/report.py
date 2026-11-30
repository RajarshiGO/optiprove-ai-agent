"""Self-contained HTML report (no external assets) from eval run directories."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

MODES = [
    ("oneshot", "One-shot LLM"),
    ("bestofk", "Best-of-k, no feedback"),
    ("agent", "OptiProve agent"),
]

CSS = """
:root{--surface:#fcfcfb;--panel:#f3f2ef;--text:#0b0b0b;--text2:#52514e;--muted:#8a8984;
--grid:#e4e3df;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--good:#0a7a33;--bad:#c62828;color-scheme:light}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){--surface:#1a1a19;
--panel:#242422;--text:#f0efec;--text2:#c3c2b7;--muted:#8f8e86;--grid:#34332f;--s1:#3987e5;
--s2:#d95926;--s3:#199e70;--good:#4cc27a;--bad:#ef6b6b;color-scheme:dark}}
:root[data-theme="dark"]{--surface:#1a1a19;--panel:#242422;--text:#f0efec;--text2:#c3c2b7;
--muted:#8f8e86;--grid:#34332f;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--good:#4cc27a;
--bad:#ef6b6b;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--text);
font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 16px 64px}h1{font-size:28px;margin:0 0 4px}
h2{font-size:19px;margin:40px 0 12px}.sub{color:var(--text2);margin:0 0 24px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.tile{background:var(--panel);border-radius:10px;padding:14px 16px}.tile b{display:block;
font-size:26px;font-variant-numeric:tabular-nums}.tile span{color:var(--text2);font-size:13px}
.legend{display:flex;gap:18px;flex-wrap:wrap;color:var(--text2);font-size:13px;margin:8px 0}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;
vertical-align:-1px}.chart{width:100%;overflow-x:auto}svg text{fill:var(--text2);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:right}th:first-child,
td:first-child{text-align:left}th{color:var(--text2);font-weight:600}.tw{overflow-x:auto}
.ok{color:var(--good)}.no{color:var(--bad)}details{background:var(--panel);border-radius:10px;
padding:10px 14px;margin:8px 0}summary{cursor:pointer;font-weight:600}
pre{background:var(--surface);padding:12px;border-radius:8px;overflow-x:auto;font-size:12.5px}
.step{font-size:13px;color:var(--text2);margin:2px 0 2px 12px}#tip{position:fixed;
pointer-events:none;background:var(--text);color:var(--surface);padding:6px 9px;
border-radius:6px;font-size:12px;display:none;z-index:9}
"""


def _load(run_dirs: list[Path]) -> dict[str, dict]:
    out = {}
    for d in run_dirs:
        data = json.loads((Path(d) / "results.json").read_text())
        data["dir"] = Path(d)
        out[data["mode"]] = data
    return out


def _chart(runs: dict, kernels: list[str]) -> str:
    modes = [m for m, _ in MODES if m in runs]
    rows = {m: {r["kernel"]: r for r in runs[m]["rows"]} for m in modes}
    vmax = max([r["speedup"] for m in modes for r in rows[m].values()] + [2])
    lmax = math.ceil(math.log10(vmax) * 2) / 2 or 0.5
    left, width, bar, gap = 170, 560, 9, 2
    group = len(modes) * (bar + gap) + 12
    h = 28 + group * len(kernels) + 24
    x = lambda v: left + width * (math.log10(max(v, 1.0)) / lmax)  # noqa: E731
    parts = [
        f'<svg viewBox="0 0 {left + width + 70} {h}" width="100%" role="img" '
        f'aria-label="Speedup per kernel by method, log scale">'
    ]
    ticks = [
        t
        for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
        if math.log10(t) <= lmax + 1e-9
    ]
    for t in ticks:
        parts.append(
            f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="20" y2="{h - 20}" '
            f'stroke="var(--grid)"/><text x="{x(t):.1f}" y="14" text-anchor="middle">'
            f"{t}×</text>"
        )
    for gi, k in enumerate(kernels):
        y0 = 28 + gi * group
        parts.append(
            f'<text x="{left - 10}" y="{y0 + group / 2 - 4}" text-anchor="end">'
            f"{html.escape(k)}</text>"
        )
        for mi, m in enumerate(modes):
            r = rows[m].get(k)
            if not r:
                continue
            y = y0 + mi * (bar + gap)
            w = max(2.0, x(r["speedup"]) - left)
            label = dict(MODES)[m]
            tip = f"{k} · {label}: {r['speedup']:.2f}× ({r['level']})"
            parts.append(
                f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar}" rx="3" '
                f'fill="var(--s{mi + 1 if len(modes) == 3 else MODES_IDX[m]})" '
                f'data-tip="{html.escape(tip)}"/>'
            )
            if m == "agent":
                parts.append(
                    f'<text x="{left + w + 6:.1f}" y="{y + bar - 1}">{r["speedup"]:.1f}×</text>'
                )
    parts.append(f'<line x1="{left}" x2="{left}" y1="20" y2="{h - 20}" stroke="var(--muted)"/>')
    parts.append("</svg>")
    return "".join(parts)


MODES_IDX = {m: i + 1 for i, (m, _) in enumerate(MODES)}


def _details(agent: dict) -> str:
    out = []
    for r in sorted(agent["rows"], key=lambda r: -r["speedup"]):
        k = r["kernel"]
        kdir = agent["dir"] / k
        best = (kdir / "best.c").read_text() if (kdir / "best.c").exists() else ""
        attempts = (
            json.loads((kdir / "attempts.json").read_text())
            if (kdir / "attempts.json").exists()
            else []
        )
        steps = []
        for a in attempts:
            h = a["hypothesis"]
            verdicts = " → ".join(
                (
                    f'<span class="ok">pass {s["speedup"]:.2f}×</span>'
                    if s["verdict"]["ok"] and s.get("speedup")
                    else '<span class="ok">pass</span>'
                    if s["verdict"]["ok"]
                    else f'<span class="no">{s["verdict"]["stage"]}</span>'
                )
                for s in a["steps"]
            )
            steps.append(
                f'<div class="step">round {a["round"]} · <b>{html.escape(h["title"])}'
                f"</b>: {verdicts or html.escape(a.get('error', ''))}</div>"
            )
        out.append(
            f"<details><summary>{html.escape(k)} — {r['speedup']:.2f}× · {r['level']}</summary>"
            f"{''.join(steps)}<pre><code>{html.escape(best)}</code></pre></details>"
        )
    return "".join(out)


def build_report(run_dirs: list[Path], out: Path) -> None:
    runs = _load(run_dirs)
    base = runs.get("agent") or next(iter(runs.values()))
    kernels = [r["kernel"] for r in sorted(base["rows"], key=lambda r: -r["speedup"])]
    s = base["summary"]
    tiles = [
        (f"{s['geomean_speedup']:.2f}×", "geomean speedup over the -O3 reference"),
        (f"{s['improved_kernels']}/{s['kernels']}", "kernels made ≥1.1× faster"),
        (f"{s['proved_kernels']}", "results also proved with CBMC"),
        (f"${s['cost_usd']:.2f}", f"LLM cost ({s.get('model', '')})"),
    ]
    if "oneshot" in runs:
        rate = runs["oneshot"]["summary"].get("first_sample_wrong_rate", 0)
        tiles.append((f"{rate:.0%}", "one-shot LLM answers that were wrong code"))
    tiles_html = "".join(
        f"<div class=tile><b>{v}</b><span>{html.escape(t)}</span></div>" for v, t in tiles
    )
    present = [(m, lbl) for m, lbl in MODES if m in runs]
    legend = "".join(
        f'<span><i style="background:var(--s{MODES_IDX[m]})"></i>{lbl}</span>' for m, lbl in present
    )
    rows_by = {m: {r["kernel"]: r for r in runs[m]["rows"]} for m, _ in present}
    head = "".join(f"<th>{lbl}</th>" for _, lbl in present)
    body = []
    for k in kernels:
        cells = "".join(
            f"<td>{rows_by[m][k]['speedup']:.2f}×</td>" if k in rows_by[m] else "<td>–</td>"
            for m, _ in present
        )
        lvl = rows_by.get("agent", rows_by[present[-1][0]]).get(k, {}).get("level", "")
        body.append(f"<tr><td>{html.escape(k)}</td>{cells}<td>{lvl}</td></tr>")
    summary_rows = "".join(
        f"<tr><td>{lbl}</td><td>{runs[m]['summary']['geomean_speedup']:.2f}×</td>"
        f"<td>{runs[m]['summary']['improved_kernels']}</td>"
        f"<td>{runs[m]['summary']['llm_calls']}</td><td>${runs[m]['summary']['cost_usd']:.3f}</td>"
        f"<td>{runs[m]['summary']['seconds']:.0f}</td>"
        f"<td>{html.escape(str(runs[m]['summary'].get('model', '')))}</td></tr>"
        for m, lbl in present
    )
    agent_details = _details(runs["agent"]) if "agent" in runs else ""
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>OptiProve Results</title>
<style>{CSS}</style></head><body><main>
<h1>OptiProve results</h1>
<p class="sub">LLM agents propose C optimizations; sanitizers, differential fuzzing and CBMC decide.
Speedups are against the reference compiled with the same -O3 flags. Rejected outputs count as 1×.</p>
<div class="tiles">{tiles_html}</div>
<h2>Speedup per kernel (log scale)</h2><div class="legend">{legend}</div>
<div class="chart">{_chart(runs, kernels)}</div>
<h2>Methods</h2><div class="tw"><table><tr><th>method</th><th>geomean</th><th>improved</th>
<th>LLM calls</th><th>cost</th><th>time s</th><th>models that answered</th></tr>{summary_rows}</table></div>
<h2>Per kernel</h2><div class="tw"><table><tr><th>kernel</th>{head}<th>verification</th></tr>
{"".join(body)}</table></div>
<h2>What the agent tried</h2>{agent_details}
</main><div id="tip"></div><script>
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{{
 el.addEventListener('mousemove',e=>{{tip.textContent=el.dataset.tip;tip.style.display='block';
  tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';}});
 el.addEventListener('mouseleave',()=>tip.style.display='none');}});
</script></body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
