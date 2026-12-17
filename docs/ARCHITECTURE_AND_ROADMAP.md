# Arquitectura, Roadmap y Procesos — Stochastic Store Staffing & Queue Optimization

> **Autor:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
> **Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) · [GitHub](https://github.com/GuillenConcepcion) · [guillenconcepcion@gmail.com](mailto:guillenconcepcion@gmail.com)

---

## 1. Descriptiva Motivacional del Proyecto

En operaciones de retail físico, banca de sucursales y centros de atención presencial, la planificación de personal (*staffing*) es una de las palancas de mayor impacto directo sobre el EBITDA —y, paradójicamente, una de las peor gestionadas analíticamente. La práctica estándar de la industria se apoya en **reglas deterministas sobre promedios** (*"si llegan 50 clientes por hora y un cajero atiende 14, asigno 4 cajeros"*).

Ese enfoque comete un error estructural costoso: **confunde eficiencia aparente de nómina con rentabilidad real del negocio**. Cuando la demanda fluctúa —por clima, horarios pico, vuelos o eventos locales— una tienda dimensionada al promedio entra en saturación severa durante las horas críticas. El cliente no espera pasivamente: abandona la fila (pérdida inmediata de margen bruto) o, si espera demasiado, se deteriora su experiencia y reduce su frecuencia futura (pérdida silenciosa de *Customer Lifetime Value*).

Este proyecto nace para cerrar la brecha entre la **ciencia de datos descriptiva** y la **toma de decisiones prescriptivas bajo incertidumbre** (*Decision Science*, fundamentado en los Capítulos 5–8 de *Analytical Skills for AI and Data Science* de Daniel Vaughan). En lugar de detenerse en predecir la demanda media, el sistema modela explícitamente:
- La **incertidumbre bayesiana** de la demanda con sobredispersión real.
- La **no linealidad física de las colas** (Erlang-C) y el comportamiento de abandono/churn del cliente.
- La **aversión al riesgo ejecutiva** (Equivalente Cierto CARA y riesgo de cola CVaR 95%).
- La **asignación óptima exacta multi-tienda** (MILP) desplegada como software productivo, auditable y contenedorizado.

El resultado transforma la conversación con finanzas y operaciones: demuestra que **recortar nómina a ciegas destruye ~\$499k/mes**, mientras que **reasignar inteligentemente a costo salarial cero genera +\$209k/mes** y **escalar al óptimo regional retorna \$5.04 por cada dólar invertido en nómina**.

---

## 2. Roadmap del Proyecto

```mermaid
flowchart LR
    F0["Fase 0 · Discovery & Fermi\n(Cap. 5 · Business Case)"] --> F1["Fase 1 · EDA & Inferencia\n(Cap. 6 · Bayes + Hipótesis H1-H4)"]
    F1 --> F2["Fase 2 · Optimización Estocástica\n(Cap. 7 · Monte Carlo SAA + MILP)"]
    F2 --> F3["Fase 3 · Producción & MLOps\n(Cap. 8 · FastAPI · Podman · CI · Dashboard)"]
    F3 --> F4["Fase 4 · Escalamiento Futuro\n(Turnos Intradía · Streaming POS · A/B Live)"]
```

| Fase | Horizonte | Objetivo Estratégico | Entregables Clave | Estado |
| :--- | :--- | :--- | :--- | :---: |
| **Fase 0 — Discovery & Fermi** | Semana 1 | Acotar unit economics, restricciones operativas y *business case* de 1.º orden antes de modelar. | `config.py`, `fermi.py`, Notebook 01, `fermi_business_case.csv` | ✅ Completado |
| **Fase 1 — EDA, Inferencia & Hipótesis** | Semana 2 | Validar estadísticamente sobredispersión (H1), heterogeneidad (H2) y Trampa de Jensen (H3); inferencia Bayesiana Gamma-Poisson. | `uncertainty.py`, Notebook 00 (Business Case + EDA + H1–H4), Notebook 02 | ✅ Completado |
| **Fase 2 — Optimización Estocástica** | Semana 3 | Construir malla Monte Carlo SAA reproducible (`zlib.crc32`), utilidad CARA, CVaR 95% y solver MILP exacto con guardrail SLA. | `queueing.py`, `optimization.py`, Notebook 03, Simulación 30 días | ✅ Completado |
| **Fase 3 — Productivización MLOps** | Semana 4 | Exponer decisiones vía REST API, CLI idempotente, `Containerfile`, CI automático, Dashboard HTML y Video Showcase. | `api.py`, `cli.py`, `dashboard.py`, `Containerfile`, `ci.yml`, `docs/index.html`, Video MP4 | ✅ Completado |
| **Fase 4 — Evolución Continua** | Trimestre 2+ | Integrar telemetría POS en tiempo real, programación de turnos intradía (franjas de 30 min) y experimentos *Switchback* en tiendas piloto. | Conectores streaming, modelo MILP multi-periodo, monitoreo drift $\lambda$ | 🗺️ Roadmap |

---

## 3. Arquitectura del Sistema (Modelo C4)

### 3.1 Nivel 1 — Diagrama de Contexto del Sistema

```mermaid
flowchart TD
    COO["COO / Director Regional\n(Aprueba presupuesto y SLAs)"]
    SM["Gerentes de Tienda\n(Consultan turnos y simulador)"]
    WFM["Sistema WFM / POS Externo\n(Provee tráfico horario histórico)"]

    subgraph SYS["Stochastic Store Staffing Decision Platform"]
        APP["Plataforma de Optimización Estocástica\n(Batch CLI + API FastAPI + Cockpit HTML)"]
    end

    WFM -->|"Conteos horarios de llegadas (CSV / JSON)"| APP
    APP -->|"Recomendaciones óptimas de cajeros y riesgo (JSON / HTML)"| COO
    APP -->|"Simulador interactivo por tienda y SLA"| SM
    COO -->|"Políticas de presupuesto, SLA y aversión al riesgo (gamma)"| APP
```

### 3.2 Nivel 2 — Diagrama de Contenedores

```mermaid
flowchart TD
    USER["Usuario Ejecutivo / Cliente WFM"]

    subgraph PLAT["Entorno Productivo (Podman / Docker + GitHub Pages)"]
        API["FastAPI Decision Service\n(Uvicorn · Python 3.12+ · Pydantic V2)\nEndpoints: /health, /dashboard, /v1/optimize-store"]
        CLI["Batch Optimization Pipeline\n(CLI Idempotente: staffing-pipeline)\nEjecución semanal programada"]
        DASH["Executive Cockpit HTML\n(Standalone SPA sin backend externo)\nreports/dashboard/ + docs/index.html"]
        STORE["Almacenamiento de Artefactos\n(data/processed/*.csv · reports/figures/*.png · reports/media/*.mp4)"]
    end

    USER -->|"HTTPS / REST JSON"| API
    USER -->|"Navegador Web (GitHub Pages)"| DASH
    CLI -->|"Genera tablas SAA, MILP, figuras y HTML"| STORE
    CLI -->|"Publica HTML autocontenido"| DASH
    API -->|"Sirve dashboard y calcula SAA on-demand"| STORE
```

### 3.3 Nivel 3 — Diagrama de Componentes (`src/staffing_decision/`)

```mermaid
flowchart LR
    CFG["config.py\nUnit Economics & 8 Tiendas"]
    FERMI["fermi.py\nBusiness Case 1.º Orden"]
    QUEUE["queueing.py\nDeterminista vs. Erlang-C M/M/c"]
    UNC["uncertainty.py\nBayes Gamma-Poisson · CARA · CVaR"]
    OPT["optimization.py\nMonte Carlo SAA · Heurística · MILP"]
    VIS["visualization.py\nFiguras Editoriales 180 DPI"]
    DASH["dashboard.py\nGenerador Cockpit HTML"]
    API["api.py\nFastAPI + Pydantic V2"]
    CLI["cli.py\nOrquestador Batch"]

    CFG --> FERMI
    CFG --> QUEUE
    CFG --> UNC
    QUEUE --> OPT
    UNC --> OPT
    OPT --> VIS
    OPT --> CLI
    FERMI --> CLI
    VIS --> CLI
    CLI --> DASH
    OPT --> API
    DASH --> API
```

---

## 4. Diagrama de Proceso Operativo (Pipeline End-to-End)

```mermaid
flowchart TD
    START(["Inicio: Ingesta de Tráfico POS (120h/tienda)"]) --> VALID{"¿Integridad y\nEsquema OK?"}
    VALID -->|"No"| ALERT["Alerta de Calidad de Datos\ny Abortar Ejecución"]
    VALID -->|"Sí"| FERMI["1. Sizing Preliminar de Fermi\n(Breakeven & Utilización Base)"]
    FERMI --> BAYES["2. Inferencia Bayesiana Gamma-Poisson\n(Posterior Media + Predictive CV)"]
    BAYES --> SAA["3. Simulación Monte Carlo SAA\n(600 escenarios × 11 niveles × 8 tiendas)"]
    SAA --> RISK["4. Evaluación de Riesgo\n(CARA Certainty Equivalent + CVaR 95% + SLA)"]
    RISK --> MODE{"¿Modo de\nDecisión?"}
    MODE -->|"Presupuesto Fijo ($0 extra)"| MILP1["5a. MILP Exacto Plantilla Fija\n(sum c_s <= 36)"]
    MODE -->|"Crecimiento Óptimo + SLA"| MILP2["5b. MILP Óptimo Regional\n(P[Wq > 4m] <= 5%)"]
    MILP1 --> PUB["6. Exportar CSVs, Figuras PNG,\nDashboard HTML y GitHub Pages"]
    MILP2 --> PUB
    PUB --> END(["Fin: Decisiones Listas para Turnos y API"])
```

---

## 5. Diagramas de Secuencia

### 5.1 Secuencia Online — Servicio REST (`POST /v1/optimize-store`)

```mermaid
sequenceDiagram
    autonumber
    actor Client as Cliente WFM / Gerente
    participant API as FastAPI (api.py)
    participant VAL as Pydantic V2 Validator
    participant SAA as Monte Carlo SAA (optimization.py)
    participant Q as Motor Erlang-C (queueing.py)
    participant U as Riesgo CARA/CVaR (uncertainty.py)

    Client->>API: POST /v1/optimize-store {lambda, cv, min_c, max_c, n_draws}
    API->>VAL: Validar rangos y regla min_cashiers <= max_cashiers
    alt Parámetros inválidos
        VAL-->>API: ValidationError
        API-->>Client: HTTP 422 Unprocessable Entity
    else Parámetros válidos
        VAL-->>API: StoreOptimizationRequest válido
        API->>SAA: evaluate_store_monte_carlo_saa(store, n_draws)
        loop Para cada nivel c en [min_c .. max_c]
            SAA->>Q: Evaluar Erlang-C en N escenarios Gamma
            Q-->>SAA: Vectores de beneficio neto y espera Wq
            SAA->>U: summarize_uncertainty_metrics(profits, waits)
            U-->>SAA: E[Π], CE(CARA), CVaR 95%, SLA breach
        end
        SAA-->>API: DataFrame de evaluación estocástica
        API-->>Client: HTTP 200 JSON {recommended_cashiers, E[Π], CE, CVaR, Wq, SLA}
    end
```

### 5.2 Secuencia Batch — Pipeline Reproducible (`staffing-pipeline`)

```mermaid
sequenceDiagram
    autonumber
    actor Ops as Scheduler / MLOps Engineer
    participant CLI as cli.py
    participant DATA as uncertainty.py + fermi.py
    participant OPT as optimization.py (SAA + MILP)
    participant ART as visualization.py + dashboard.py

    Ops->>CLI: uv run python -m staffing_decision.cli
    CLI->>DATA: build_network_fermi_table() + generate_historical_traffic()
    DATA-->>CLI: fermi_df, traffic_df
    CLI->>OPT: evaluate_network_saa(traffic_df, seed=42 + crc32)
    OPT-->>CLI: network_saa_grid (88 filas)
    CLI->>OPT: compare_network_policies(saa_df) [5 políticas + MILP]
    OPT-->>CLI: policy_comparison, alloc_milp_fixed, alloc_milp_optimal
    CLI->>ART: Generar 4 PNGs (180 DPI) + Dashboard HTML + docs/index.html
    ART-->>CLI: Rutas de artefactos sincronizados
    CLI-->>Ops: Resumen JSON de políticas (Exit Code 0)
```
