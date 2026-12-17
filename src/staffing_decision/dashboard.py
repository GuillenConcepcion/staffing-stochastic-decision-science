"""Standalone self-contained interactive HTML Executive Dashboard for Store Staffing (Ch. 5-8)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .config import DATA_PROCESSED_DIR, PROJECT_ROOT, REPORTS_DASHBOARD_DIR

DEFAULT_DASHBOARD_PATH = REPORTS_DASHBOARD_DIR / "staffing_stochastic_dashboard.html"
GITHUB_PAGES_INDEX_PATH = PROJECT_ROOT / "docs" / "index.html"

HYPOTHESIS_SUMMARY: list[dict[str, str]] = [
    {
        "id": "H1",
        "title": "Sobredispersión vs. Poisson Puro (Test χ²)",
        "result": "Rechaza H0 en 8/8 tiendas",
        "pvalue": "p < 1e-4 (ST-03: 1.49e-131)",
        "takeaway": "Ratio Var/Media entre 1.59x y 8.07x; obliga a modelar con Gamma-Poisson.",
    },
    {
        "id": "H2",
        "title": "Heterogeneidad de Tráfico y Varianza entre Tiendas",
        "result": "Rechaza H0 (ANOVA, Kruskal, Levene)",
        "pvalue": "p = 2.14e-119 / 4.19e-34",
        "takeaway": "Asignaciones planas (4-5 cajeros) destruyen eficiencia en toda la red.",
    },
    {
        "id": "H3",
        "title": "Trampa de Jensen en Colas Erlang-C (ST-01, c=6)",
        "result": "Confirmada (E[Wq] > Wq(E[λ]))",
        "pvalue": "p = 4.75e-49 (espera) / 2.37e-82",
        "takeaway": "Espera real 7.37 min vs 2.01 min plug-in (+3.6x); sesgo optimista +$273/h.",
    },
    {
        "id": "H4",
        "title": "Superioridad MILP en Simulación Mensual (300h acopladas)",
        "result": "Confirmada (Test t pareado + Bootstrap)",
        "pvalue": "p = 1.73e-39 / 2.08e-121",
        "takeaway": "+$209k/mes a costo $0 (36 caj) y +$732k/mes con ROI 5.04x (58 caj).",
    },
]

MONTHLY_SIM_SUMMARY: list[dict[str, str | int | float]] = [
    {
        "policy": "Status Quo (36 cajeros)",
        "cashiers": 36,
        "wage_mo": 237600,
        "profit_mo": 606848,
        "delta_mo": 0,
        "lost_customers": 39305,
        "churn_cost_mo": 281289,
        "sla_breach_pct": 26.3,
        "roi": "Base",
    },
    {
        "policy": "Determinista Ingenuo (28 cajeros)",
        "cashiers": 28,
        "wage_mo": 184800,
        "profit_mo": 107553,
        "delta_mo": -499295,
        "lost_customers": 65158,
        "churn_cost_mo": 406810,
        "sla_breach_pct": 62.7,
        "roi": "Destruye valor",
    },
    {
        "policy": "MILP Fijo (36 cajeros · $0 extra)",
        "cashiers": 36,
        "wage_mo": 237600,
        "profit_mo": 815864,
        "delta_mo": 209016,
        "lost_customers": 37114,
        "churn_cost_mo": 108417,
        "sla_breach_pct": 25.8,
        "roi": "Infinito ($0 extra)",
    },
    {
        "policy": "MILP Óptimo Regional (58 cajeros + SLA)",
        "cashiers": 58,
        "wage_mo": 382800,
        "profit_mo": 1338700,
        "delta_mo": 731852,
        "lost_customers": 1640,
        "churn_cost_mo": 25703,
        "sla_breach_pct": 0.1,
        "roi": "5.04x",
    },
]

GLOSSARY_ITEMS: list[dict[str, str]] = [
    {"term": "Erlang-C (M/M/c)", "cat": "Colas", "def": "Modelo analítico de colas con c servidores en paralelo; cuando utilización ρ -> 1 el tiempo de espera Wq crece exponencialmente."},
    {"term": "Desigualdad de Jensen", "cat": "Estadística", "def": "Para funciones convexas como Wq(λ), evaluar en el promedio subestima el valor esperado real: E[Wq(λ)] > Wq(E[λ])."},
    {"term": "Gamma-Poisson (Bayes)", "cat": "Estadística", "def": "Inferencia conjugada que captura sobredispersión (Var > Media) actualizando creencias previas con conteos reales de POS."},
    {"term": "Equivalente Cierto (CARA)", "cat": "Riesgo", "def": "Beneficio determinista equivalente en utilidad bajo aversión al riesgo (γ > 0); penaliza la volatilidad a la baja."},
    {"term": "CVaR 95% (Expected Shortfall)", "cat": "Riesgo", "def": "Beneficio promedio en el peor 5% de las horas pico; medida coherente de exposición en colas extremas."},
    {"term": "Monte Carlo SAA", "cat": "Optimización", "def": "Sample Average Approximation: aproxima expectativas no lineales usando N escenarios estocásticos con seed determinista (crc32)."},
    {"term": "MILP Exacto", "cat": "Optimización", "def": "Programación Lineal Entera Mixta que selecciona la asignación óptima global de cajeros enteros bajo restricciones de nómina y SLA."},
    {"term": "Guardrail SLA", "cat": "Negocio", "def": "Restricción operativa que garantiza P(Espera > 4.0 min) <= 5% para proteger experiencia y CLV."},
    {"term": "Breakeven de Staffing", "cat": "Negocio", "def": "Clientes extra por hora necesarios para pagar un cajero adicional: $22 / $16.50 = 1.33 clientes/hora."},
]


def _render_html(payload: dict) -> str:
    data_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Stochastic Store Staffing &amp; Queue Cockpit — Guillén Concepción</title>
<style>
  :root {{
    --bg: #0b1120; --surface: #111827; --surface-2: #1e293b; --border: #334155;
    --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; --emerald: #10b981;
    --amber: #f59e0b; --rose: #f43f5e; --violet: #a78bfa; --radius: 14px;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: radial-gradient(circle at top right, #172554 0%, var(--bg) 45%);
    color: var(--text); min-height: 100vh; line-height: 1.45;
  }}
  header {{
    padding: 18px 26px; border-bottom: 1px solid rgba(51,65,85,.7);
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px;
    background: rgba(11,17,32,.92); backdrop-filter: blur(10px); position: sticky; top: 0; z-index: 40;
  }}
  .brand h1 {{ font-size: 1.2rem; font-weight: 700; }}
  .brand p {{ font-size: 0.8rem; color: var(--muted); }}
  .badge {{
    font-size: 0.72rem; font-weight: 600; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--surface-2); color: var(--accent);
  }}
  .tabs {{
    display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px;
    border-bottom: 1px solid var(--border); padding-bottom: 10px;
  }}
  .tab-btn {{
    background: var(--surface); color: var(--muted); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 16px; font-size: 0.84rem; font-weight: 600;
    cursor: pointer; transition: all .2s ease;
  }}
  .tab-btn.active {{
    background: linear-gradient(90deg, #0284c7, #0ea5e9); color: #ffffff; border-color: transparent;
  }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .container {{ max-width: 1380px; margin: 0 auto; padding: 18px 22px 36px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 18px; }}
  .kpi {{
    background: linear-gradient(180deg, rgba(30,41,59,.7), rgba(17,24,39,.95));
    border: 1px solid var(--border); border-radius: var(--radius); padding: 15px 16px;
  }}
  .kpi .label {{ font-size: 0.73rem; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .value {{ font-size: 1.48rem; font-weight: 800; margin-top: 6px; }}
  .kpi .sub {{ font-size: 0.75rem; color: var(--muted); margin-top: 4px; }}
  .c-emerald {{ color: var(--emerald); }} .c-accent {{ color: var(--accent); }}
  .c-amber {{ color: var(--amber); }} .c-rose {{ color: var(--rose); }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 16px; }}
  .card {{
    background: rgba(17,24,39,.92); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 18px; margin-bottom: 16px;
  }}
  .card h2 {{ font-size: 1rem; font-weight: 700; margin-bottom: 4px; }}
  .card .subtitle {{ font-size: 0.8rem; color: var(--muted); margin-bottom: 14px; }}
  .bar-row {{ margin-bottom: 11px; }}
  .bar-head {{ display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px; gap: 8px; }}
  .bar-track {{ width: 100%; height: 10px; background: #0f172a; border-radius: 999px; overflow: hidden; border: 1px solid #1e293b; }}
  .bar-fill {{ height: 100%; border-radius: 999px; transition: width .25s ease; }}
  select, input[type="range"], input[type="text"] {{
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 0.85rem;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th, td {{ padding: 9px 10px; text-align: left; border-bottom: 1px solid rgba(51,65,85,.6); }}
  th {{ color: var(--muted); font-size: 0.72rem; text-transform: uppercase; background: rgba(15,23,42,.6); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem;
    font-weight: 700; background: rgba(16,185,129,.15); color: var(--emerald); border: 1px solid rgba(16,185,129,.35);
  }}
  .gloss-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }}
  .gloss-item {{
    background: rgba(15,23,42,.75); border: 1px solid var(--border); border-radius: 10px; padding: 13px;
  }}
  .gloss-item h3 {{ font-size: 0.88rem; color: var(--accent); margin-bottom: 4px; }}
  .gloss-item p {{ font-size: 0.79rem; color: var(--muted); }}
  footer {{
    margin-top: 24px; padding-top: 14px; border-top: 1px solid var(--border);
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    font-size: 0.78rem; color: var(--muted);
  }}
  footer a {{ color: var(--accent); text-decoration: none; }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>Stochastic Store Staffing &amp; Queue Optimization Cockpit</h1>
    <p>Daniel Vaughan (Cap. 5–8) · Fermi · Erlang-C · Bayes Gamma-Poisson · Monte Carlo SAA · MILP</p>
  </div>
  <div>
    <span class="badge">8 Tiendas · Red Regional</span>
    <span class="badge">Guillén Concepción · Senior DS &amp; MLOps</span>
  </div>
</header>

<div class="container">
  <div class="tabs">
    <button class="tab-btn active" data-tab="cockpit">1. Cockpit &amp; Simulador</button>
    <button class="tab-btn" data-tab="inference">2. Hipótesis H1–H4 &amp; Simulación 30 Días</button>
    <button class="tab-btn" data-tab="glossary">3. Postulados &amp; Glosario Técnico</button>
  </div>

  <!-- TAB 1: COCKPIT & SIMULATOR -->
  <div class="tab-panel active" id="tab-cockpit">
    <div class="kpi-grid" id="top-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2>Comparativa de 5 Políticas Regionales (Cap. 7)</h2>
        <p class="subtitle">Beneficio Neto Esperado por Hora (USD/h) — Por qué Determinista ≠ Estocástico</p>
        <div id="policy-bars"></div>
      </div>

      <div class="card">
        <h2>Simulador Interactivo por Tienda (Cap. 5–7)</h2>
        <p class="subtitle">Explora cómo cambian Beneficio Esperado, CVaR-95%, Espera y SLA al variar cajeros</p>
        <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:14px;">
          <select id="store-sel"></select>
          <label style="font-size:.82rem;">Cajeros: <strong id="c-val" class="c-accent">6</strong></label>
          <input type="range" id="c-slider" min="2" max="12" step="1" value="6" style="flex:1;" />
        </div>
        <div class="kpi-grid" id="sim-kpis" style="grid-template-columns:repeat(2,1fr);margin-bottom:0;"></div>
      </div>
    </div>

    <div class="card">
      <h2>Business Case Preliminar de Fermi vs. Óptimo Estocástico MILP por Tienda</h2>
      <p class="subtitle">Conexión directa desde la simplificación de Cap. 5 hasta la asignación exacta bajo incertidumbre de Cap. 7</p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Tienda</th><th>Segmento</th><th class="num">λ (cli/h)</th>
              <th class="num">Actual</th><th class="num">Fermi Mín</th>
              <th class="num">MILP Misma Plantilla</th><th class="num">MILP Óptimo</th>
              <th class="num">Espera Óptima</th><th class="num">Beneficio Óptimo/h</th>
            </tr>
          </thead>
          <tbody id="network-table"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 2: HYPOTHESES & 30-DAY SIMULATION -->
  <div class="tab-panel" id="tab-inference">
    <div class="card">
      <h2>Contrastes de Hipótesis Estadísticas Formales (α = 0.05)</h2>
      <p class="subtitle">Validación estadística de sobredispersión, heterogeneidad, Trampa de Jensen y superioridad MILP (Notebook 00)</p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>ID</th><th>Hipótesis Contrastada</th><th>Resultado</th><th>p-value</th><th>Implicación de Negocio</th></tr>
          </thead>
          <tbody id="hyp-table"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>Simulación Operativa de 1 Mes Completo (30 Días × 10 Horas = 300 Horas Acopladas)</h2>
      <p class="subtitle">Evaluación P&amp;L mensual bajo exactamente los mismos shocks de demanda (Common Random Numbers)</p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Política</th><th class="num">Cajeros</th><th class="num">Nómina / Mes</th>
              <th class="num">Beneficio Neto / Mes</th><th class="num">Delta vs. Status Quo</th>
              <th class="num">Clientes Perdidos</th><th class="num">Costo Churn / Mes</th>
              <th class="num">SLA Breach</th><th class="num">ROI Nómina Extra</th>
            </tr>
          </thead>
          <tbody id="monthly-table"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 3: GLOSSARY & POSTULATES -->
  <div class="tab-panel" id="tab-glossary">
    <div class="card">
      <h2>Glosario Interactivo de Decision Science, Colas y MLOps</h2>
      <p class="subtitle">Filtra conceptos matemáticos, estadísticos y operativos implementados en el sistema</p>
      <input type="text" id="gloss-filter" placeholder="Buscar término (ej. Jensen, CVaR, MILP, Erlang, Bayes)..." style="width:100%;max-width:440px;margin-bottom:14px;" />
      <div class="gloss-grid" id="gloss-grid"></div>
    </div>
  </div>

  <footer>
    <div>Generado automáticamente desde <code>src/staffing_decision/</code> · <span id="gen-ts"></span></div>
    <div>
      <strong>Guillén Concepción</strong> (Senior Data Scientist &amp; MLOps Engineer) ·
      <a href="https://github.com/GuillenConcepcion" target="_blank" rel="noopener">GitHub</a> ·
      <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127" target="_blank" rel="noopener">LinkedIn</a>
    </div>
  </footer>
</div>

<script>
const DATA = {data_json};
const fmtUSD = v => "$" + Number(v).toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
const fmtIntUSD = v => (v < 0 ? "-$" : "$") + Math.abs(Number(v)).toLocaleString("en-US", {{ maximumFractionDigits: 0 }});

document.getElementById("gen-ts").textContent = DATA.generated_at;

// Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  }});
}});

// Top KPIs
const sq = DATA.policies[0];
const milpFix = DATA.policies[3];
const milpOpt = DATA.policies[4];
document.getElementById("top-kpis").innerHTML = [
  {{ l: `Status Quo (${{sq.total_cashiers}} cajeros)`, v: fmtUSD(sq.expected_profit_hr_usd) + "/h", s: `Espera media: ${{sq.avg_wait_min}} min · ~$607k/mes`, cls: "c-amber" }},
  {{ l: `MILP Misma Plantilla (${{milpFix.total_cashiers}})`, v: fmtUSD(milpFix.expected_profit_hr_usd) + "/h", s: `+${{fmtUSD(milpFix.incremental_profit_hr_usd)}}/h · +$209k/mes ($0 extra)`, cls: "c-accent" }},
  {{ l: `MILP Óptimo (${{milpOpt.total_cashiers}} cajeros)`, v: fmtUSD(milpOpt.expected_profit_hr_usd) + "/h", s: `+${{fmtUSD(milpOpt.incremental_profit_hr_usd)}}/h · +$732k/mes (ROI 5.04x)`, cls: "c-emerald" }},
  {{ l: "Espera Media Óptima", v: milpOpt.avg_wait_min + " min", s: `Incumplimiento SLA: ${{milpOpt.avg_sla_breach_pct}}% · -95.8% abandonos`, cls: "c-emerald" }},
].map(k => `<div class="kpi"><div class="label">${{k.l}}</div><div class="value ${{k.cls}}">${{k.v}}</div><div class="sub">${{k.s}}</div></div>`).join("");

// Policy bars
const maxP = Math.max(...DATA.policies.map(p => p.expected_profit_hr_usd), 1);
document.getElementById("policy-bars").innerHTML = DATA.policies.map((p, idx) => `
  <div class="bar-row">
    <div class="bar-head">
      <span><strong>${{p.policy}}</strong></span>
      <span>${{fmtUSD(p.expected_profit_hr_usd)}}/h <span style="color:var(--muted)">(${{p.total_cashiers}} caj · ${{p.avg_wait_min}} min)</span></span>
    </div>
    <div class="bar-track"><div class="bar-fill" style="width:${{Math.max(0, (p.expected_profit_hr_usd/maxP)*100)}}%;background:${{idx>=3?'linear-gradient(90deg,#0284c7,#10b981)':'#64748b'}};"></div></div>
  </div>
`).join("");

// Store simulator
const sel = document.getElementById("store-sel");
DATA.fermi.forEach(s => {{
  const o = document.createElement("option");
  o.value = s.store_id;
  o.textContent = `${{s.store_id}} — ${{s.store_name}} (λ=${{s.lambda_hr}}/h)`;
  sel.appendChild(o);
}});

function renderSim() {{
  const sid = sel.value;
  const c = Number(document.getElementById("c-slider").value);
  document.getElementById("c-val").textContent = c;
  const row = DATA.saa.find(r => r.store_id === sid && r.cashiers === c);
  if (!row) return;
  document.getElementById("sim-kpis").innerHTML = `
    <div class="kpi"><div class="label">Beneficio Esperado E[Π]</div><div class="value c-emerald">${{fmtUSD(row.expected_profit_usd)}}/h</div><div class="sub">Determinista: ${{fmtUSD(row.det_profit_usd)}}/h</div></div>
    <div class="kpi"><div class="label">Equivalente Cierto / CVaR 95%</div><div class="value c-accent">${{fmtUSD(row.certainty_equivalent_usd)}}</div><div class="sub">CVaR 95%: ${{fmtUSD(row.cvar_95_profit_usd)}}/h</div></div>
    <div class="kpi"><div class="label">Espera Estocástica E[Wq]</div><div class="value ${{row.expected_wait_min>4?'c-rose':'c-emerald'}}">${{row.expected_wait_min.toFixed(2)}} min</div><div class="sub">Plug-in: ${{row.plugin_wait_min.toFixed(2)}} min · P95: ${{row.p95_wait_min.toFixed(1)}}m</div></div>
    <div class="kpi"><div class="label">Abandono / Riesgo SLA</div><div class="value c-amber">${{row.expected_abandon_pct.toFixed(1)}}%</div><div class="sub">P(Espera &gt; 4m): ${{(row.sla_breach_prob*100).toFixed(1)}}%</div></div>
  `;
}}
sel.addEventListener("change", renderSim);
document.getElementById("c-slider").addEventListener("input", renderSim);
renderSim();

// Network summary table
document.getElementById("network-table").innerHTML = DATA.fermi.map(f => {{
  const mf = DATA.milp_fixed.find(r => r.store_id === f.store_id);
  const mo = DATA.milp_opt.find(r => r.store_id === f.store_id);
  return `<tr>
    <td><strong>${{f.store_id}}</strong> · ${{f.store_name}}</td>
    <td>${{f.segment}}</td>
    <td class="num">${{f.lambda_hr.toFixed(1)}}</td>
    <td class="num">${{f.current_cashiers}}</td>
    <td class="num">${{f.fermi_min_cashiers}}</td>
    <td class="num c-accent"><strong>${{mf ? mf.cashiers : "-"}}</strong></td>
    <td class="num c-emerald"><strong>${{mo ? mo.cashiers : "-"}}</strong></td>
    <td class="num">${{mo ? mo.expected_wait_min.toFixed(2) + " min" : "-"}}</td>
    <td class="num c-emerald"><strong>${{mo ? fmtUSD(mo.expected_profit_usd) : "-"}}</strong></td>
  </tr>`;
}}).join("");

// Hypotheses table
document.getElementById("hyp-table").innerHTML = DATA.hypotheses.map(h => `
  <tr>
    <td><span class="pill">${{h.id}}</span></td>
    <td><strong>${{h.title}}</strong></td>
    <td class="c-emerald">${{h.result}}</td>
    <td><code>${{h.pvalue}}</code></td>
    <td style="color:var(--muted)">${{h.takeaway}}</td>
  </tr>
`).join("");

// Monthly simulation table
document.getElementById("monthly-table").innerHTML = DATA.monthly_sim.map(m => `
  <tr>
    <td><strong>${{m.policy}}</strong></td>
    <td class="num">${{m.cashiers}}</td>
    <td class="num">${{fmtIntUSD(m.wage_mo)}}</td>
    <td class="num c-emerald"><strong>${{fmtIntUSD(m.profit_mo)}}</strong></td>
    <td class="num ${{m.delta_mo < 0 ? 'c-rose' : (m.delta_mo > 0 ? 'c-emerald' : '')}}"><strong>${{m.delta_mo > 0 ? '+' : ''}}${{fmtIntUSD(m.delta_mo)}}</strong></td>
    <td class="num">${{Number(m.lost_customers).toLocaleString("en-US")}}</td>
    <td class="num">${{fmtIntUSD(m.churn_cost_mo)}}</td>
    <td class="num">${{m.sla_breach_pct}}%</td>
    <td class="num c-accent"><strong>${{m.roi}}</strong></td>
  </tr>
`).join("");

// Glossary filter
function renderGlossary(q = "") {{
  const query = q.trim().toLowerCase();
  const items = DATA.glossary.filter(g => !query || g.term.toLowerCase().includes(query) || g.def.toLowerCase().includes(query) || g.cat.toLowerCase().includes(query));
  document.getElementById("gloss-grid").innerHTML = items.map(g => `
    <div class="gloss-item">
      <h3>${{g.term}} <span class="badge" style="float:right;font-size:.66rem;">${{g.cat}}</span></h3>
      <p>${{g.def}}</p>
    </div>
  `).join("");
}}
document.getElementById("gloss-filter").addEventListener("input", e => renderGlossary(e.target.value));
renderGlossary();
</script>
</body>
</html>
"""


def build_standalone_dashboard(
    processed_dir: Path = DATA_PROCESSED_DIR,
    output_path: Path = DEFAULT_DASHBOARD_PATH,
    sync_github_pages: bool | None = None,
) -> Path:
    """Build self-contained HTML dashboard from processed CSV/JSON outputs (Single Source of Truth)."""
    hyp_path = processed_dir / "hypothesis_tests.json"
    monthly_path = processed_dir / "monthly_simulation.csv"

    hypotheses = (
        json.loads(hyp_path.read_text(encoding="utf-8"))
        if hyp_path.exists()
        else HYPOTHESIS_SUMMARY
    )
    monthly_sim = (
        pd.read_csv(monthly_path).to_dict(orient="records")
        if monthly_path.exists()
        else MONTHLY_SIM_SUMMARY
    )

    payload = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "fermi": pd.read_csv(processed_dir / "fermi_business_case.csv").to_dict(orient="records"),
        "policies": pd.read_csv(processed_dir / "policy_comparison.csv").to_dict(orient="records"),
        "saa": pd.read_csv(processed_dir / "network_saa_grid.csv").to_dict(orient="records"),
        "milp_fixed": pd.read_csv(processed_dir / "alloc_milp_fixed.csv").to_dict(orient="records"),
        "milp_opt": pd.read_csv(processed_dir / "alloc_milp_optimal.csv").to_dict(orient="records"),
        "hypotheses": hypotheses,
        "monthly_sim": monthly_sim,
        "glossary": GLOSSARY_ITEMS,
    }
    html = _render_html(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")

    should_sync = (output_path == DEFAULT_DASHBOARD_PATH) if sync_github_pages is None else sync_github_pages
    if should_sync:
        GITHUB_PAGES_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        GITHUB_PAGES_INDEX_PATH.write_text(html, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = build_standalone_dashboard()
    print(f"Dashboard generated: {out} ({out.stat().st_size / 1024:.1f} KB)")
