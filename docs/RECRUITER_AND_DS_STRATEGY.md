# Estrategia de Alto Impacto para Reclutadores y Científicos de Datos

> **Proyecto:** Stochastic Store Staffing & Queue Optimization  
> **Autor:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
> **Contacto:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) · [GitHub](https://github.com/GuillenConcepcion) · [guillenconcepcion@gmail.com](mailto:guillenconcepcion@gmail.com)

---

## 1. Estrategia para Reclutadores, Hiring Managers y Directores (Impacto en 30 Segundos)

Los reclutadores y *Hiring Managers* rara vez leen 1,000 líneas de código en el primer filtro; buscan **señales inmediatas de impacto de negocio, rigor end-to-end y capacidad de llevar modelos a producción**.

### 1.1 Elevator Pitch (30 segundos)
> *"Construí una plataforma completa de Decision Science y MLOps que resuelve un problema clásico de retail físico: cuántos cajeros asignar por tienda cuando la demanda es volátil. Mientras un enfoque tradicional basado en promedios destruiría casi \$500k/mes por abandono de clientes y churn, mi motor —que combina inferencia Bayesiana, teoría de colas Erlang-C, simulación Monte Carlo y programación entera MILP— genera **+\$209k/mes adicionales con \$0 de nómina extra** o **+\$732k/mes con un ROI de 5.04×**, desplegado como API FastAPI en contenedor no-root con dashboard interactivo, trazabilidad SHA-256 y CI automatizado."*

### 1.2 Bullets STAR Listos para CV y Sección "Proyectos" de LinkedIn
- **Impacto Financiero & Prescriptive Analytics:** Diseñé un sistema de optimización estocástica multi-tienda (Bayes Gamma-Poisson + Erlang-C + Monte Carlo SAA + MILP) que incrementó el beneficio neto simulado en **+34.4% (+\$209k/mes) a presupuesto salarial constante** y **+120.6% (+\$732k/mes, ROI 5.04×)** en crecimiento óptimo, reduciendo abandonos en **95.8%** y el incumplimiento de SLA de **26.3% a 0.1%**.
- **Rigor Estadístico & Inferencia:** Validé 4 hipótesis formales ($\alpha = 0.05$) sobre 960 observaciones tienda-hora —sobredispersión $\chi^2$ ($p < 10^{-4}$ en 8/8 tiendas), heterogeneidad ANOVA/Levene ($p < 10^{-33}$), Trampa de Jensen ($p < 10^{-48}$) y superioridad MILP en 300 horas acopladas ($p < 10^{-38}$).
- **Ingeniería MLOps Production-Grade:** Productivicé el motor como microservicio **FastAPI + Pydantic V2** (`/v1/optimize-store`, `/v1/optimize-network`), **Containerfile multi-stage no-root** (Podman/Docker), pipeline CLI idempotente con manifiesto de auditoría **SHA-256**, **Dashboard HTML autocontenido** en GitHub Pages y **CI en GitHub Actions** (`ruff` + `pytest-cov` con 79% cobertura global y 97–100% en lógica core).

### 1.3 Guion de Publicación de Alto Impacto para LinkedIn

> **Gancho (Primeras 2 líneas visibles):**  
> En retail, recortar plantilla usando promedios de Excel puede costarte **medio millón de dólares al mes**.  
> Aquí te muestro matemáticamente por qué —y cómo resolverlo con Decision Science + MLOps. 👇
>
> **Cuerpo:**  
> Cuando una tienda atiende 52 clientes/hora y cada cajero procesa 14, la regla determinista dice: *"pon 4 cajeros"*.  
> Pero en el mundo real la demanda fluctúa y las colas son altamente no lineales (**Erlang-C** + **Desigualdad de Jensen**).
>
> En mi nuevo proyecto open-portfolio (`staffing-stochastic-decision-science`, inspirado en los Cap. 5–8 de Daniel Vaughan), construí la solución completa end-to-end para una red regional de 8 tiendas:
> - 📊 **EDA e Hipótesis H1–H4:** Probamos sobredispersión en 8/8 tiendas (hasta 8.07× vs. Poisson puro) y una brecha de Jensen de 3.6× en tiempos de espera.
> - 🧠 **Bayes + Aversión al Riesgo:** Inferencia conjugada Gamma-Poisson, Equivalente Cierto **CARA** y riesgo de cola **CVaR 95%**.
> - ⚙️ **Monte Carlo SAA + MILP Exacto:** Reasignando los mismos 36 cajeros (`$0` extra) se ganan **+$209k/mes**; escalando a 58 cajeros se generan **+$732k/mes (ROI 5.04×)** y el incumplimiento de SLA cae al **0.1%**.
> - 🚀 **Listo para Producción:** API REST FastAPI (`/v1/optimize-network`), contenedor multi-stage no-root, trazabilidad SHA-256, CI con `pytest-cov` y Cockpit HTML interactivo.
>
> 🔗 **Explora el Dashboard interactivo en vivo:** `https://guillenconcepcion.github.io/staffing-stochastic-decision-science/`  
> 💻 **Código, Notebooks (`00_` a `03_`) y Arquitectura C4:** `https://github.com/GuillenConcepcion/staffing-stochastic-decision-science`
>
> *(Adjuntar el video `reports/media/staffing_artifacts_showcase.mp4` nativamente en el post de LinkedIn para maximizar retención y alcance).*

---

## 2. Estrategia para Científicos de Datos y Staff ML Engineers (Revisión Técnica en 5 Minutos)

Cuando un par técnico o entrevistador de *Data Science / OR / MLOps* abre el repositorio, este recorrido demuestra dominio profundo sin humo:

| Minuto | Qué Abrir | Qué Demuestra a Nivel Senior/Staff |
| :---: | :--- | :--- |
| **Min 1** | [`README.md`](../README.md) + GIF Demo | Claridad ejecutiva, resultados reproducibles y navegación inmediata. |
| **Min 2** | [`notebooks/00_business_case_...ipynb`](../notebooks/00_business_case_eda_inferencia_hipotesis_y_simulacion.ipynb) | Framing CRISP-DM, auditoría de dataset, pruebas H1–H4 con p-values reales y simulación 30 días. |
| **Min 3** | [`src/staffing_decision/optimization.py`](../src/staffing_decision/optimization.py) + [`simulation.py`](../src/staffing_decision/simulation.py) | Separación research/prod, seed determinista `zlib.crc32`, Single Source of Truth y `run_manifest.json` SHA-256. |
| **Min 4** | [`src/staffing_decision/api.py`](../src/staffing_decision/api.py) + [`Containerfile`](../Containerfile) | Contratos Pydantic V2, MILP online (`/v1/optimize-network`), logging JSON, `X-Process-Time-Ms` y runtime no-root. |
| **Min 5** | [`docs/ARCHITECTURE_AND_ROADMAP.md`](ARCHITECTURE_AND_ROADMAP.md) + [`ci.yml`](../.github/workflows/ci.yml) | Diagramas C4/Secuencia, cobertura `pytest-cov` (97–100% en módulos core) y visión de escalamiento Fase 4. |

### 2.1 Banco de 6 Preguntas Difíciles de Entrevista Técnica (y Cómo Defenderlas)

1. **¿Por qué usar MILP sobre una grilla discreta SAA en lugar de optimización continua o gradiente?**  
   *Respuesta:* El número de cajeros $c_s \in \{2,\dots,12\}$ es entero y la respuesta Erlang-C es altamente no lineal. Precalcular $\text{CE}_{s,c}$ vía Monte Carlo SAA y formular variables binarias $x_{s,c} \in \{0,1\}$ linealiza exactamente el objetivo y garantiza **óptimo global exacto** en milisegundos con HiGHS (`scipy.optimize.milp`).
2. **¿Por qué Gamma-Poisson en lugar de un modelo Poisson estándar?**  
   *Respuesta:* En nuestra prueba H1 ($\chi^2$), 8 de 8 tiendas mostraron sobredispersión ($D = s^2/\bar{x}$ hasta `8.07×`). Poisson asume $D = 1$, subestimando las colas derechas donde ocurren las pérdidas catastróficas.
3. **¿Qué diferencia hay entre optimizar $\mathbb{E}[\Pi]$ y optimizar Equivalente Cierto CARA?**  
   *Respuesta:* Maximizar $\mathbb{E}[\Pi]$ asume neutralidad al riesgo. Bajo utilidad cóncava CARA ($\gamma = 0.0025$), el optimizador penaliza la varianza negativa y protege el **CVaR 95%**, logrando un equilibrio superior entre rentabilidad y resiliencia en horas pico.
4. **¿Por qué usaste `zlib.crc32` en lugar de `hash()` de Python para los seeds por tienda?**  
   *Respuesta:* En Python 3 `hash()` se aleatoriza en cada proceso (`PYTHONHASHSEED`), rompiendo la reproducibilidad entre ejecuciones. `zlib.crc32` garantiza idempotencia determinista bit a bit en cualquier máquina o contenedor CI.
5. **¿Cómo evitas sesgo al comparar políticas en la simulación de 30 días?**  
   *Respuesta:* Usamos **Common Random Numbers (CRN)**: las 4 políticas enfrentan exactamente las mismas 300 horas de shocks Gamma de demanda, reduciendo la varianza del estimador de diferencia y permitiendo pruebas pareadas válidas (H4).
6. **¿Cómo llevarías esto a producción real en 500 tiendas?**  
   *Respuesta:* Fase 4 del Roadmap: externalizar configuración en YAML/Feature Store, vectorizar Erlang-C con NumPy/Numba, entrenar pronósticos intradía por franja de 30 min con intervalos conformales/Bayesianos, monitorear *drift* de $\lambda$ y validar causalmente con experimentos *Switchback* en tiendas piloto.
