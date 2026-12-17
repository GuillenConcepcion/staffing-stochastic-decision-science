# Análisis de Contexto de Postulados Matemáticos, Estadísticos y Glosario

> **Proyecto:** Stochastic Store Staffing & Queue Optimization (Daniel Vaughan, Cap. 5–8)  
> **Autor:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*

---

## 1. Análisis de Contexto en los Postulados Matemáticos y Estadísticos

Cada ecuación implementada en `src/staffing_decision/` responde a una falla específica de los métodos tradicionales en operaciones físicas. A continuación se analiza el **postulado formal**, su **contexto de negocio**, sus **supuestos/límites** y la **evidencia empírica** obtenida en la red de 8 tiendas.

### 1.1 Simplificación de Fermi y Regla de Equilibrio de 1.º Orden (`fermi.py`)
- **Postulado:**
  $$c_{\min}^{\text{Fermi}} = \left\lceil \frac{\lambda}{\mu} \right\rceil, \qquad \Delta N_{\text{breakeven}} = \frac{w}{m}$$
  donde $\lambda$ es la tasa media de llegadas (cli/h), $\mu = 14$ clientes/h/cajero es la tasa de servicio, $w = \$22/\text{h}$ el salario horario y $m = \$16.50$ el margen bruto por cesta.
- **Contexto de Negocio:** Antes de invertir semanas en modelos complejos, el *breakeven* de primer orden revela que **un cajero adicional se paga solo si rescata apenas `1.33` clientes por hora** (`1.96%` del tráfico en *Downtown Flagship*). Esto anticipa una **asimetría de costos extrema**: errar por defecto (faltar personal) es órdenes de magnitud más caro que errar por exceso.
- **Límite del Postulado:** Ignora la variabilidad de llegadas y el tiempo de espera; sirve como cota inferior y filtro de viabilidad, nunca como decisión final.

### 1.2 Teoría de Colas M/M/c — Fórmula Erlang-C (`queueing.py`)
- **Postulado:** Sea $a = \lambda/\mu$ la carga ofrecida (Erlangs) y $\rho = a / c < 1$ la utilización del sistema con $c$ cajeros en paralelo. La probabilidad de esperar $P_W$ y el tiempo medio en cola $W_q$ son:
  $$P_W = \frac{\frac{a^c}{c!\,(1-\rho)}}{\sum_{k=0}^{c-1}\frac{a^k}{k!} + \frac{a^c}{c!\,(1-\rho)}}, \qquad W_q = \frac{P_W}{c\mu - \lambda}$$
- **Contexto de Negocio:** A medida que $\rho \to 1$, el denominador $(c\mu - \lambda) \to 0$ y **$W_q$ explota de forma convexa y no lineal**. Operar al `95%` de utilización parece "eficiente" en un Excel contable, pero genera colas de más de 25 minutos que destruyen ventas. En nuestra implementación, para $\rho \ge 0.995$ (régimen inestable), se aplica un proxy suave de saturación física acotado en `45 min` para reflejar el límite real de aforo de la tienda.
- **Vínculo con P&L:** El tiempo $W_q$ se traduce en abandono exponencial $P_{\text{aband}} = 1 - e^{-(\ln 2 / t_{1/2}) W_q}$ ($t_{1/2} = 8\text{ min}$) y en probabilidad de churn diferido $P_{\text{churn}} = \min(0.25,\, 0.012 \cdot W_q)$ sobre `\$140` de CLV.

### 1.3 Desigualdad de Jensen — La "Trampa de los Promedios" (`queueing.py`)
- **Postulado:** Para toda función estrictamente convexa $g(\cdot)$ y variable aleatoria no degenerada $\lambda$:
  $$\mathbb{E}[g(\lambda)] > g(\mathbb{E}[\lambda])$$
  Como $W_q(\lambda)$ es fuertemente convexa y el beneficio $\Pi(\lambda)$ es cóncavo respecto a los picos de congestión:
  $$\mathbb{E}[W_q(\lambda)] > W_q(\mathbb{E}[\lambda]) \quad \text{y} \quad \mathbb{E}[\Pi(\lambda)] < \Pi(\mathbb{E}[\lambda])$$
- **Contexto de Negocio:** Evaluar una cola usando la demanda promedio ("plug-in") **subestima sistemáticamente la congestión real y sobreestima la ganancia**.
- **Evidencia Empírica (Hipótesis H3):** En *Downtown Flagship* (`ST-01`, $c=6$), el cálculo plug-in predice `2.01 min` de espera y `+\$617.00/h`, pero la realidad estocástica es `7.37 min` (`3.6×` peor, $p = 4.75 \times 10^{-49}$) y `+\$343.56/h` (`-\$273.44/h` de sesgo optimista, $p = 2.37 \times 10^{-82}$).

### 1.4 Sobredispersión e Inferencia Conjugada Bayesiana Gamma-Poisson (`uncertainty.py`)
- **Postulado:** Si el conteo horario $Y_t \mid \lambda_t \sim \text{Poisson}(\lambda_t)$ con prior conjugado $\lambda \sim \text{Gamma}(\alpha_0, \beta_0)$:
  $$\lambda \mid y_{1:n} \sim \text{Gamma}\!\left(\alpha_0 + \sum_{t=1}^n y_t,\; \beta_0 + n\right)$$
  Y cuando la tasa latente fluctúa entre horas ($\text{Var}(\lambda_t) > 0$), por la ley de la varianza total:
  $$\text{Var}(Y_t) = \mathbb{E}[\lambda_t] + \text{Var}(\lambda_t) > \mathbb{E}[Y_t]$$
- **Contexto de Negocio:** Un modelo Poisson simple asume varianza igual a la media ($D = s^2/\bar{y} = 1$). En retail real existen shocks exógenos (vuelos en aeropuertos, clima, quincena). En nuestras pruebas (**Hipótesis H1**), **8 de 8 tiendas rechazan Poisson puro** ($p < 10^{-4}$), alcanzando una sobredispersión de `8.07×` en `ST-03`. Estimar explícitamente la varianza latente $\widehat{\text{Var}}(\lambda) = \max(s^2 - \bar{y},\, 0.05\bar{y})$ permite generar escenarios Monte Carlo fieles a las colas pesadas reales.

### 1.5 Utilidad Esperada CARA y Equivalente Cierto (`uncertainty.py`)
- **Postulado:** Bajo una función de utilidad cóncava con Aversión Absoluta al Riesgo Constante (*CARA*, $\gamma > 0$), $u(x) = -e^{-\gamma x}$, el **Equivalente Cierto** ($\text{CE}$) es el monto determinista que produce la misma utilidad que la lotería aleatoria $\Pi$:
  $$\text{CE}(\Pi) = -\frac{1}{\gamma} \ln\!\left(\mathbb{E}\left[e^{-\gamma \Pi}\right]\right) \approx \mathbb{E}[\Pi] - \frac{\gamma}{2}\text{Var}(\Pi)$$
- **Contexto de Negocio:** Dos políticas pueden tener el mismo beneficio promedio, pero si una sufre desplomes catastróficos en horas pico, un CFO racional (averso al riesgo) prefiere estabilidad. Maximizar $\text{CE}$ en lugar de solo $\mathbb{E}[\Pi]$ penaliza automáticamente la volatilidad a la baja. Se implementa mediante *log-sum-exp shift* para evitar desbordamiento numérico.

### 1.6 Conditional Value-at-Risk — CVaR 95% (`uncertainty.py`)
- **Postulado:** También conocido como *Expected Shortfall* al nivel $\alpha = 0.05$:
  $$\text{CVaR}_{0.95}(\Pi) = \mathbb{E}\!\left[\Pi \;\middle|\; \Pi \le q_{0.05}(\Pi)\right]$$
- **Contexto de Negocio:** Mide el **beneficio promedio en el peor 5% de las horas operativas** (picos extremos de demanda). A diferencia del VaR, el CVaR es una medida coherente de riesgo que captura la severidad real de las pérdidas en las colas. En nuestro proyecto, reasignar con MILP a costo `\$0` transforma el `CVaR 95%` regional de **-\$745.10/h** a **+\$871.98/h**.

### 1.7 Sample Average Approximation (Monte Carlo SAA) y Common Random Numbers (`optimization.py`)
- **Postulado:** Se aproxima la expectativa intractable $\mathbb{E}_\lambda[f(c, \lambda)]$ mediante el promedio muestral sobre $N$ realizaciones independientes $\lambda^{(1)}, \dots, \lambda^{(N)}$ generadas con semilla determinista (`seed + crc32(store_id)`):
  $$\hat{F}_N(c) = \frac{1}{N} \sum_{i=1}^N f(c, \lambda^{(i)})$$
- **Contexto de Negocio:** Utilizar exactamente los mismos shocks aleatorios (*Common Random Numbers*, CRN) al comparar niveles de cajeros $c \in [2, 12]$ y al comparar políticas en la simulación mensual (300 horas) reduce la varianza de las diferencias y garantiza comparaciones justas y 100% reproducibles entre ejecuciones.

### 1.8 Programación Lineal Entera Mixta — MILP Multi-Tienda (`optimization.py`)
- **Postulado:** Dado el rendimiento precalculado $\text{CE}_{s,c}$ de cada par *(tienda $s$, dotación $c$)*, se resuelve el problema binario exacto:
  $$\max_{x_{s,c} \in \{0,1\}} \sum_{s=1}^{S} \sum_{c=c_{\min}}^{c_{\max}} \left(\text{CE}_{s,c} - M \cdot \max(0,\, p^{\text{SLA}}_{s,c} - \tau)\right) x_{s,c}$$
  sujeto a:
  $$\sum_{c} x_{s,c} = 1 \;\;\forall s, \qquad \sum_{s,c} c\, x_{s,c} \le C_{\max}$$
- **Contexto de Negocio:** Linealizar la respuesta no lineal de colas discretizando la variable entera $c$ transforma un problema estocástico no convexo en un **MILP exacto resoluble en milisegundos** (`scipy.optimize.milp` / HiGHS), garantizando óptimo global sin quedar atrapado en mínimos locales como ocurre con heurísticas miopes.

### 1.9 Marco de Pruebas de Hipótesis Estadísticas (Notebook 00)
- **H1 (Test $\chi^2$ de Dispersión):** Contrasta si el tráfico es Poisson puro ($H_0: D = 1$) o sobredisperso ($H_1: D > 1$).
- **H2 (ANOVA, Kruskal-Wallis y Levene):** Contrasta igualdad de medias y homogeneidad de varianzas entre tiendas (paramétrico y no paramétrico).
- **H3 (Test t de una cola):** Contrasta empíricamente la brecha de Jensen en espera y beneficio.
- **H4 (Test t pareado + IC Bootstrap 95%):** Valida la significancia estadística del incremento mensual de beneficio en 300 horas acopladas ($p = 1.73 \times 10^{-39}$ para MILP Fijo; $p = 2.08 \times 10^{-121}$ para MILP Óptimo).

---

## 2. Glosario Técnico y de Negocio

### A. Negocio Retail & Unit Economics
- **Abandono (*Balking / Reneging*):** Proporción de clientes que deciden no formarse o abandonan la fila ante tiempos de espera elevados, perdiendo inmediatamente el margen de su compra.
- **Breakeven de Staffing:** Número mínimo de clientes adicionales atendidos por hora necesarios para cubrir el salario horario de un cajero extra (`wage / gross_margin = 1.33 cli/h`).
- **CLV (*Customer Lifetime Value*):** Valor presente neto de los márgenes futuros esperados de un cliente; en este modelo, `\$140` en riesgo si una mala experiencia en cola induce deserción (*churn*).
- **EBITDA / Margen Neto Horario ($\Pi$):** Margen bruto de clientes atendidos menos costo salarial de cajeros y penalidad esperada por churn inducido por esperas.
- **Guardrail SLA (*Service Level Agreement*):** Umbral ejecutivo de calidad de servicio; en este sistema, mantener el tiempo de espera en cola por debajo de `4.0 minutos` en al menos el `95%` de las horas.
- **ROI de Nómina Incremental:** Ratio entre el beneficio neto incremental mensual y el costo salarial incremental necesario para lograrlo (`5.04×` en la política MILP Óptimo).
- **Status Quo:** Asignación histórica actual de personal (`36` cajeros distribuidos en 4–5 por tienda) usada como línea base (*baseline*).

### B. Estadística, Probabilidad y Riesgo
- **Aversión al Riesgo ($\gamma$, CARA):** Preferencia de un tomador de decisiones por un resultado más predecible frente a uno volátil con el mismo valor esperado.
- **Bootstrap:** Método de remuestreo no paramétrico con reemplazo usado para construir intervalos de confianza sin asumir normalidad.
- **CV (*Coeficiente de Variación*):** Relación $\sigma / \mu$ que mide la volatilidad relativa de la demanda respecto a su media.
- **CVaR 95% (*Conditional Value-at-Risk*):** Promedio del beneficio en el peor 5% de los escenarios simulados; mide la exposición real en horas extremas.
- **Desigualdad de Jensen:** Propiedad matemática por la cual el promedio de una función convexa supera a la función evaluada en el promedio ($\mathbb{E}[g(X)] > g(\mathbb{E}[X])$).
- **Equivalente Cierto (*Certainty Equivalent*, CE):** Beneficio seguro equivalente en utilidad a una distribución incierta de beneficios bajo aversión al riesgo.
- **Índice de Dispersión ($D = s^2/\bar{x}$):** Cociente varianza-media; valores $> 1$ indican sobredispersión respecto a un proceso Poisson puro.
- **Inferencia Bayesiana Conjugada (Gamma-Poisson):** Actualización analítica exacta de creencias previas (*prior* Gamma) con datos de conteo (*likelihood* Poisson) para obtener una distribución *posterior* Gamma cerrada.
- **Incertidumbre Epistémica vs. Aleatoria:** La epistémica surge de tener muestra finita sobre el parámetro medio $\lambda$ (se reduce con más datos); la aleatoria es la fluctuación inherente hora a hora (requiere colchón operativo).
- **Test de Levene / Kruskal-Wallis / ANOVA:** Pruebas inferenciales para contrastar igualdad de varianzas y diferencias de distribución/medias entre múltiples grupos (tiendas).

### C. Teoría de Colas e Investigación Operativa
- **Carga Ofrecida ($a = \lambda / \mu$, Erlangs):** Demanda normalizada por la capacidad de un solo servidor; representa el número teórico mínimo continuo de servidores.
- **Common Random Numbers (CRN):** Técnica de reducción de varianza que evalúa distintas políticas sobre exactamente las mismas trayectorias aleatorias.
- **Erlang-C (M/M/c):** Modelo analítico de colas con llegadas Markovianas (Poisson), tiempos de servicio exponenciales, $c$ servidores en paralelo y capacidad infinita de fila.
- **Heurística de Vaughan:** Regla iterativa descrita en Cap. 7 que transfiere 1 cajero desde la tienda con menor espera hacia la tienda con mayor espera hasta reducir la brecha, manteniendo fija la plantilla.
- **MILP (*Mixed-Integer Linear Programming*):** Optimización matemática lineal con variables discretas/binarias que encuentra la solución global óptima sujeta a restricciones exactas.
- **SAA (*Sample Average Approximation*):** Técnica de optimización estocástica que reemplaza esperanzas analíticas complejas por promedios sobre escenarios Monte Carlo.
- **Utilización ($\rho = \lambda / (c\mu)$):** Fracción de la capacidad instalada ocupada; el sistema es estable solo si $\rho < 1$.

### D. Ingeniería de Software y MLOps
- **CI (*Continuous Integration*):** Ejecución automatizada de linter (`ruff`) y pruebas unitarias (`pytest`) en GitHub Actions ante cada *push* o *Pull Request*.
- **Containerfile Multi-Stage:** Receta OCI compatible con Podman y Docker que separa la compilación de dependencias (`builder`) de la imagen liviana de ejecución (`runtime`).
- **Idempotencia:** Propiedad por la cual ejecutar el pipeline repetidas veces con los mismos datos produce exactamente los mismos artefactos y métricas (asegurada mediante `zlib.crc32` y seeds fijos).
- **Pydantic V2:** Librería de validación de contratos de datos en Python utilizada por FastAPI para validar esquemas y reglas de negocio (`min_cashiers <= max_cashiers`) antes de ejecutar el modelo.
- **uv:** Gestor ultrarrápido de entornos virtuales y lockfiles (`uv.lock`) en Rust para reproducibilidad determinista de dependencias Python.
