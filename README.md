<p align="center">
  <img src="images/project_banner.png" alt="Stochastic Store Staffing &amp; Queue Optimization Banner" width="100%" />
</p>

# Stochastic Store Staffing & Queue Optimization

[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-GitHub_Pages-0ea5e9?style=for-the-badge&logo=githubpages&logoColor=white)](https://guillenconcepcion.github.io/staffing-stochastic-decision-science/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/Managed_with-uv-10b981?style=for-the-badge)](pyproject.toml)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All_Rights_Reserved-f59e0b?style=for-the-badge)](LICENSE)

> **De la Simplificación de Fermi a la Optimización Estocástica Multi-Tienda (Monte Carlo SAA + MILP)** — Proyecto integral de Decision Science e Investigación Operativa fundamentado en los **Capítulos 5 al 8** de *Analytical Skills for AI and Data Science* (Daniel Vaughan), complementario a [`churn-prescriptive-analytics`](https://github.com/GuillenConcepcion/churn-prescriptive-analytics) (Cap. 3 y 4).
>
> **¿Eres Reclutador / Hiring Manager o Data Scientist?**  
> 👉 Revisa la [**Guía de Alto Impacto (30s / 5 min + Q&A Técnico)**](docs/RECRUITER_AND_DS_STRATEGY.md) · Explora el [**Cockpit Interactivo en Vivo**](https://guillenconcepcion.github.io/staffing-stochastic-decision-science/) · Abre el [**Notebook Raíz (`00_`)**](notebooks/00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb).

---

## Motivación Técnica y Roadmap

Asignar personal en tiendas físicas o centros de atención suele resolverse con reglas deterministas (*"si llegan 60 clientes/hora y cada cajero atiende 14, pongo 5 cajeros"*). Como demuestra Daniel Vaughan en los Capítulos 5–7, ese enfoque **destruye valor masivamente** por dos motivos matemáticos:

1. **No linealidad de colas (Erlang-C):** Cuando la utilización $\rho = \lambda/(c\mu)$ se acerca a 1, el tiempo de espera $W_q$ explota exponencialmente, disparando el abandono inmediato y el churn futuro.
2. **Desigualdad de Jensen ($\mathbb{E}[W_q(\lambda)] > W_q(\mathbb{E}[\lambda])$):** Evaluar la cola usando el promedio de llegadas subestima sistemáticamente la congestión real bajo demanda volátil.

Este sistema demuestra cómo integrar **simplificación de Fermi (Cap. 5)**, **inferencia Bayesiana Gamma-Poisson y aversión al riesgo CARA/CVaR (Cap. 6)** y **optimización estocástica Monte Carlo SAA + MILP exacto (Cap. 7–8)** sobre una red regional de 8 tiendas, con API FastAPI, `Containerfile` (Podman/Docker), Dashboard HTML autocontenido y CI en GitHub Actions.

---

## 1. Arquitectura Analítica (Vaughan Cap. 5–8)

```mermaid
flowchart LR
    A["Cap. 5 · Simplificación & Fermi\n(Notebook 01 · Business Case)"] --> B["Cap. 6 · Incertidumbre & Riesgo\n(Notebook 02 · Bayes Gamma-Poisson + CARA/CVaR)"]
    B --> C["Cap. 7 · Optimización Estocástica\n(Notebook 03 · Monte Carlo SAA + MILP)"]
    C --> D["Cap. 8 · Producción Decision AI\n(FastAPI · CLI · Podman · HTML Dashboard)"]
```

| Capítulo Vaughan | Concepto Teórico Clave | Implementación en `src/staffing_decision/` |
| :--- | :--- | :--- |
| **Cap. 5 — Simplificación** | Efectos de 1.º orden, Problemas de Fermi (*business case* preliminar) y modelo determinista base. | [`fermi.py`](src/staffing_decision/fermi.py), [`queueing.py`](src/staffing_decision/queueing.py) |
| **Cap. 6 — Incertidumbre** | Fuentes de incertidumbre, **Bayes Gamma-Poisson**, Utilidad Esperada, Paradoja de San Petersburgo y **Aversión al Riesgo (CARA + CVaR 95%)**. | [`uncertainty.py`](src/staffing_decision/uncertainty.py) |
| **Cap. 7 — Optimización** | Determinista vs. **Erlang-C**, **Trampa de Jensen**, **Simulación Monte Carlo (SAA)**, Heurística de redistribución de Vaughan y **MILP Exacto**. | [`optimization.py`](src/staffing_decision/optimization.py) |
| **Cap. 8 — Empresa *AI-Driven*** | Integración en software productivo: CLI idempotente, **FastAPI + Pydantic V2**, **Containerfile**, CI y Dashboard HTML interactivo. | [`cli.py`](src/staffing_decision/cli.py), [`api.py`](src/staffing_decision/api.py), [`dashboard.py`](src/staffing_decision/dashboard.py) |

---

## 2. Resultados Verificados (Red Regional de 8 Tiendas)

Comparativa ejecutada sobre la misma malla estocástica **Monte Carlo SAA (`600` escenarios/tienda × `11` niveles de cajeros)** derivada de inferencia Bayesiana Gamma-Poisson:

| Política Regional Evaluada | Cajeros Totales | Nómina / Hora | Beneficio Esperado / h | Incremental vs. Status Quo | Equivalente Cierto (CARA) | CVaR 95% / h | Espera Media | Incumpl. SLA (>4m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Status Quo (Actual)** | 36 | \$792.00 | \$2,092.11 | \$0.00 | \$1,552.30 | -\$745.10 | 5.88 min | 25.0% |
| **2. Determinista Ingenuo (Sin Colas)** | 28 | \$616.00 | \$364.33 | **-\$1,727.78** | -\$84.05 | -\$1,805.25 | 13.51 min | 62.7% |
| **3. Heurística Vaughan (Misma Plantilla)** | 36 | \$792.00 | \$2,358.13 | +\$266.02 | \$1,589.94 | -\$1,884.47 | 4.24 min | 21.2% |
| **4. MILP Exacto (Misma Plantilla, Averso al Riesgo)** | **36** | **\$792.00** | **\$2,730.77** | **+\$638.66 (+30.5%)** | **\$2,555.98** | **+\$871.98** | 10.18 min | 25.7% |
| **5. MILP Óptimo Regional (Averso al Riesgo + SLA)** | **58** | **\$1,276.00** | **\$4,449.18** | **+\$2,357.07 (+112.7%)** | **\$4,123.76** | **+\$1,957.57** | **0.13 min** | **0.1%** |

> **Conclusiones clave:**
> * **El modelo determinista destruye `-\$1,727.78/h`:** ahorrar `\$176/h` en nómina ignorando colas y volatilidad colapsa el beneficio neto por abandono y churn.
> * **Reasignar con MILP a costo salarial cero (`\$0` extra):** eleva el beneficio neto un **`+30.5%`** (`+\$638.66/h`) y transforma el riesgo de cola (`CVaR 95%`) de pérdidas (`-\$745.10/h`) a ganancia positiva (`+\$871.98/h`).
> * **Escalar al óptimo regional MILP (`58` cajeros):** más que duplica el beneficio neto (`+\$2,357.07/h`, **`+112.7%`**) erradicando el incumplimiento de SLA (`0.1%`).
> * **Validación Inferencial y Simulación Mensual (30 días / 300 h):** En el notebook raíz [`00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb`](notebooks/00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb) se validan 4 hipótesis formales (sobredispersión $\chi^2$ en 8/8 tiendas $p < 10^{-4}$, heterogeneidad ANOVA/Levene $p < 10^{-33}$, Trampa de Jensen $p < 10^{-48}$ y superioridad MILP en 300 h acopladas $p < 10^{-38}$), demostrando **`+\$209,016/mes`** a costo cero (`36` cajeros) y **`+\$731,852/mes`** (ROI **5.04×**, `-95.8%` clientes perdidos) en el óptimo regional.

![Determinista vs Erlang-C y Trampa de Jensen](reports/figures/01_deterministic_vs_erlangc_jensen.png)
![Incertidumbre Bayesiana y CVaR 95%](reports/figures/02_bayesian_demand_uncertainty_and_cvar.png)
![Redistribución Multi-Tienda MILP](reports/figures/03_multistore_milp_redistribution.png)
![Frontera Eficiente Plantilla vs Riesgo](reports/figures/04_sensitivity_risk_aversion_frontier.png)

---

## 3. Estructura del Proyecto

```text
staffing-stochastic-decision-science/
├── pyproject.toml                  # Dependencias y scripts CLI con uv + hatchling
├── Containerfile                   # Imagen multi-stage Podman/Docker (runtime no-root) para FastAPI
├── .containerignore                # Exclusión de notebooks, media y caché en builds OCI
├── LICENSE                         # All Rights Reserved (Portfolio & Evaluation)
├── .github/
│   ├── CODEOWNERS                  # Aprobación obligatoria @GuillenConcepcion
│   └── workflows/ci.yml            # CI automático (ruff + pytest)
├── data/processed/                 # Tablas Fermi, tráfico, malla SAA y asignaciones MILP
├── docs/
│   ├── index.html                                    # Dashboard HTML interactivo (3 pestañas) listo para GitHub Pages
│   ├── ARCHITECTURE_AND_ROADMAP.md                   # Motivación, Roadmap, Diagramas C4, Proceso y Secuencia
│   └── MATHEMATICAL_POSTULATES_AND_GLOSSARY.md       # Análisis de contexto de postulados matemáticos/estadísticos y Glosario
├── images/
│   ├── project_banner.png          # Banner panorámico oficial del repositorio
│   └── guillen_logo.png            # Logo oficial de autoría
├── notebooks/
│   ├── 00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb  # Notebook raíz: Business Objective, EDA, Hipótesis H1-H4 y Simulación 30 días
│   ├── 01_cap5_simplificacion_fermi_y_colas.ipynb
│   ├── 02_cap6_incertidumbre_bayesiana_y_aversion_riesgo.ipynb
│   └── 03_cap7_8_optimizacion_estocastica_montecarlo_milp.ipynb
├── reports/
│   ├── dashboard/staffing_stochastic_dashboard.html
│   ├── figures/                    # 4 visualizaciones editoriales (PNG 180 DPI)
│   └── media/                      # Video HD MP4 showcase de todos los artefactos
├── src/staffing_decision/
│   ├── config.py                   # Unit economics y red regional de 8 tiendas
│   ├── fermi.py                    # Cap. 5: Business cases de Fermi
│   ├── queueing.py                 # Cap. 5 & 7: Determinista, Erlang-C y Trampa de Jensen
│   ├── uncertainty.py              # Cap. 6: Bayes Gamma-Poisson, CARA y CVaR 95%
│   ├── optimization.py             # Cap. 7: Monte Carlo SAA, Heurística Vaughan y MILP
│   ├── simulation.py               # Single Source of Truth: Data Contract, H1-H4, Simulación 30d y run_manifest.json
│   ├── visualization.py            # Figuras editoriales
│   ├── dashboard.py                # Dashboard HTML autocontenido (3 pestañas) + GitHub Pages
│   ├── media.py                    # Generador de video HD MP4 de artefactos
│   ├── api.py                      # Servicio REST FastAPI (/v1/optimize-store, /v1/optimize-network) + observabilidad
│   └── cli.py                      # Pipeline batch idempotente + trazabilidad SHA-256
└── tests/
    └── test_staffing_suite.py      # Suite unitaria integral
```

---

## 4. Documentación Arquitectónica, Estrategia, Postulados y Grabación

<p align="center">
  <img src="reports/media/project_demo_preview.gif" alt="Demo animada de artefactos del proyecto" width="88%" />
</p>

* **Estrategia para Reclutadores y Data Scientists (Pitch, STAR, LinkedIn & Q&A):** [`docs/RECRUITER_AND_DS_STRATEGY.md`](docs/RECRUITER_AND_DS_STRATEGY.md)
* **Roadmap, Diagramas C4, Proceso y Secuencia:** [`docs/ARCHITECTURE_AND_ROADMAP.md`](docs/ARCHITECTURE_AND_ROADMAP.md)
* **Análisis de Postulados Matemáticos/Estadísticos y Glosario:** [`docs/MATHEMATICAL_POSTULATES_AND_GLOSSARY.md`](docs/MATHEMATICAL_POSTULATES_AND_GLOSSARY.md)
* **Grabación Completa HD (MP4 720p) + Preview GIF:** [`reports/media/staffing_artifacts_showcase.mp4`](reports/media/staffing_artifacts_showcase.mp4) (`uv run python -m staffing_decision.media`)
* **Dashboard Ejecutivo Interactivo (3 Pestañas):** [`docs/index.html`](docs/index.html)

---

## 5. Reproducibilidad y Despliegue

```powershell
# 1. Instalar entorno reproducible
uv sync

# 2. Ejecutar pipeline completo (Fermi -> Bayes -> Monte Carlo SAA -> MILP -> Figuras -> Dashboard)
uv run python -m staffing_decision.cli

# 3. Validar linter y pruebas unitarias
uv run ruff check src tests
uv run pytest -v

# 4. Abrir Dashboard HTML local o levantar servicio FastAPI (/dashboard y /v1/optimize-store)
Start-Process docs\index.html
uv run uvicorn staffing_decision.api:app --host 0.0.0.0 --port 8000
```

---

## 6. Autor

<table>
  <tr>
    <td width="115" align="center" valign="middle">
      <img src="images/guillen_logo.png" alt="Guillén Concepción" width="96" />
    </td>
    <td valign="middle">
      <strong>Guillén Concepción</strong> — <em>Senior Data Scientist &amp; MLOps Engineer</em><br/>
      Experto en diseño, desarrollo y despliegue de soluciones integrales de Inteligencia Artificial. Pragmático y centrado en el valor de negocio, abarcando desde la fase de investigación (CRISP-DM) hasta sistemas de producción escalables, resilientes y auditables utilizando arquitecturas Cloud-Native y prácticas MLOps.<br/><br/>
      <strong>LinkedIn:</strong> <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">linkedin.com/in/guillen-concepcion-25266b127</a> ·
      <strong>GitHub:</strong> <a href="https://github.com/GuillenConcepcion">github.com/GuillenConcepcion</a> ·
      <strong>Email:</strong> <a href="mailto:guillenconcepcion@gmail.com">guillenconcepcion@gmail.com</a>
    </td>
  </tr>
</table>
