"""Generate an executive HD MP4 showcase video of all project artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .config import DATA_PROCESSED_DIR, PROJECT_ROOT, REPORTS_FIGURES_DIR

DEFAULT_VIDEO_PATH = PROJECT_ROOT / "reports" / "media" / "staffing_artifacts_showcase.mp4"
DEFAULT_GIF_PATH = PROJECT_ROOT / "reports" / "media" / "project_demo_preview.gif"
WIDTH, HEIGHT = 1280, 720
FPS = 24


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _base_canvas() -> Image.Image:
    """Create dark executive slate canvas with subtle top accent bar."""
    img = Image.new("RGB", (WIDTH, HEIGHT), (11, 17, 32))
    draw = ImageDraw.Draw(img)
    # Top accent bar
    draw.rectangle([(0, 0), (WIDTH, 6)], fill=(14, 165, 233))
    # Subtle footer divider
    draw.line([(48, HEIGHT - 54), (WIDTH - 48, HEIGHT - 54)], fill=(51, 65, 85), width=1)
    f_foot = _load_font(16, bold=False)
    draw.text(
        (48, HEIGHT - 40),
        "Stochastic Store Staffing & Queue Optimization  |  Daniel Vaughan (Cap. 5-8)",
        fill=(148, 163, 184),
        font=f_foot,
    )
    draw.text(
        (WIDTH - 430, HEIGHT - 40),
        "Guillén Concepción · Senior DS & MLOps Engineer",
        fill=(56, 189, 248),
        font=f_foot,
    )
    return img


def _make_cover_slide(policies_df: pd.DataFrame) -> Image.Image:
    img = _base_canvas()
    draw = ImageDraw.Draw(img)
    f_tag = _load_font(20, bold=True)
    f_title = _load_font(44, bold=True)
    f_sub = _load_font(22, bold=False)
    f_kpi_lbl = _load_font(16, bold=True)
    f_kpi_val = _load_font(34, bold=True)
    f_kpi_sub = _load_font(16, bold=False)

    # Optional author logo
    logo_path = PROJECT_ROOT / "images" / "guillen_logo.png"
    if logo_path.exists():
        logo = Image.open(logo_path).convert("RGBA")
        logo.thumbnail((116, 116), Image.Resampling.LANCZOS)
        img.paste(logo, (WIDTH - 168, 44), logo)

    draw.text((56, 56), "DECISION SCIENCE & MLOPS SHOWCASE", fill=(56, 189, 248), font=f_tag)
    draw.text((56, 98), "Stochastic Store Staffing &", fill=(248, 250, 252), font=f_title)
    draw.text((56, 152), "Queue Optimization", fill=(16, 185, 129), font=f_title)
    draw.text(
        (56, 220),
        "De la Simplificación de Fermi a la Optimización Estocástica Multi-Tienda (Bayes + SAA + MILP)",
        fill=(203, 213, 225),
        font=f_sub,
    )

    sq = policies_df.iloc[0]
    mfix = policies_df.iloc[3]
    mopt = policies_df.iloc[4]

    cards = [
        (
            "STATUS QUO (36 CAJEROS)",
            f"${sq['expected_profit_hr_usd']:,.2f}/h",
            f"Espera: {sq['avg_wait_min']}m · SLA Breach: {sq['avg_sla_breach_pct']}%",
            (245, 158, 11),
        ),
        (
            "MILP FIJO ($0 EXTRA)",
            f"+${mfix['incremental_profit_hr_usd']:,.2f}/h",
            "~$209k/mes adicionales · CVaR +$872/h",
            (56, 189, 248),
        ),
        (
            "MILP ÓPTIMO (58 CAJEROS)",
            f"+${mopt['incremental_profit_hr_usd']:,.2f}/h",
            "~$732k/mes · ROI 5.04x · SLA Breach 0.1%",
            (16, 185, 129),
        ),
    ]

    x0 = 56
    card_w = 372
    gap = 26
    for idx, (lbl, val, sub, color) in enumerate(cards):
        cx = x0 + idx * (card_w + gap)
        cy = 310
        draw.rounded_rectangle(
            [(cx, cy), (cx + card_w, cy + 178)],
            radius=16,
            fill=(17, 24, 39),
            outline=(51, 65, 85),
            width=2,
        )
        draw.rectangle([(cx + 18, cy + 18), (cx + 70, cy + 23)], fill=color)
        draw.text((cx + 18, cy + 38), lbl, fill=(148, 163, 184), font=f_kpi_lbl)
        draw.text((cx + 18, cy + 72), val, fill=color, font=f_kpi_val)
        draw.text((cx + 18, cy + 126), sub, fill=(203, 213, 225), font=f_kpi_sub)

    draw.text(
        (56, 534),
        "Artefactos incluidos: EDA + Hipótesis H1-H4 · Erlang-C & Jensen · Bayes & CVaR · MILP · Simulación 30 días",
        fill=(148, 163, 184),
        font=_load_font(19, bold=False),
    )
    return img


def _make_architecture_slide() -> Image.Image:
    img = _base_canvas()
    draw = ImageDraw.Draw(img)
    draw.text((56, 42), "ARQUITECTURA ANALÍTICA & VALIDACIÓN DE HIPÓTESIS", fill=(56, 189, 248), font=_load_font(18, True))
    draw.text((56, 72), "Pipeline End-to-End: Del Business Case a Producción MLOps", fill=(248, 250, 252), font=_load_font(32, True))

    stages = [
        ("1. Fermi & EDA", "Breakeven 1.33 cli/h\n960 obs · 0 nulos"),
        ("2. Bayes & H1-H4", "Gamma-Poisson\n8/8 sobredispersas"),
        ("3. Monte Carlo SAA", "600 esc. x 11 niveles\nSeed crc32 exacto"),
        ("4. MILP Exacto", "CARA + CVaR 95%\nGuardrail SLA <= 5%"),
        ("5. MLOps Prod", "FastAPI · Podman\nCI · Cockpit HTML"),
    ]
    x = 56
    w = 216
    for i, (t, desc) in enumerate(stages):
        draw.rounded_rectangle([(x, 145), (x + w, 290)], radius=14, fill=(17, 24, 39), outline=(56, 189, 248), width=2)
        draw.text((x + 16, 165), t, fill=(16, 185, 129), font=_load_font(20, True))
        draw.multiline_text((x + 16, 206), desc, fill=(226, 232, 240), font=_load_font(16, False), spacing=6)
        if i < len(stages) - 1:
            draw.text((x + w + 4, 204), "->", fill=(148, 163, 184), font=_load_font(18, True))
        x += w + 24

    draw.text((56, 332), "Resultados de Contrastes de Hipótesis Estadísticas (α = 0.05)", fill=(248, 250, 252), font=_load_font(24, True))
    hyps = [
        ("H1 · Sobredispersión vs. Poisson (Chi2)", "Rechaza H0 en 8/8 tiendas (hasta 8.07x en ST-03, p = 1.49e-131)"),
        ("H2 · Heterogeneidad entre Tiendas", "ANOVA p = 2.14e-119 · Kruskal p = 2.35e-101 · Levene p = 4.19e-34"),
        ("H3 · Trampa de Jensen (ST-01, c=6)", "Espera real 7.37m vs 2.01m plug-in (p = 4.75e-49) · Sesgo -$273/h"),
        ("H4 · Superioridad MILP (Simulación 300h)", "MILP Fijo +$209k/mes (p = 1.73e-39) · MILP Óptimo +$732k/mes (p = 2.08e-121)"),
    ]
    y = 382
    for title, detail in hyps:
        draw.rounded_rectangle([(56, y), (WIDTH - 56, y + 54)], radius=10, fill=(17, 24, 39), outline=(51, 65, 85), width=1)
        draw.text((76, y + 14), title, fill=(56, 189, 248), font=_load_font(18, True))
        draw.text((470, y + 15), detail, fill=(226, 232, 240), font=_load_font(17, False))
        y += 66

    return img


def _make_figure_slide(tag: str, title: str, subtitle: str, fig_path: Path) -> Image.Image:
    img = _base_canvas()
    draw = ImageDraw.Draw(img)
    draw.text((56, 34), tag, fill=(56, 189, 248), font=_load_font(17, True))
    draw.text((56, 60), title, fill=(248, 250, 252), font=_load_font(28, True))
    draw.text((56, 98), subtitle, fill=(148, 163, 184), font=_load_font(17, False))

    if fig_path.exists():
        fig = Image.open(fig_path).convert("RGB")
        max_w, max_h = WIDTH - 112, 505
        fig.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        fx = (WIDTH - fig.width) // 2
        fy = 136 + (max_h - fig.height) // 2
        # White card frame
        draw.rounded_rectangle(
            [(fx - 10, fy - 10), (fx + fig.width + 10, fy + fig.height + 10)],
            radius=12,
            fill=(255, 255, 255),
        )
        img.paste(fig, (fx, fy))
    return img


def _make_closing_slide(monthly_df: pd.DataFrame | None = None) -> Image.Image:
    img = _base_canvas()
    draw = ImageDraw.Draw(img)
    draw.text((56, 56), "SIMULACIÓN OPERATIVA 30 DÍAS & CIERRE EJECUTIVO", fill=(16, 185, 129), font=_load_font(20, True))
    draw.text((56, 96), "Impacto Verificado en 300 Horas Operativas (8 Tiendas)", fill=(248, 250, 252), font=_load_font(36, True))

    rows: list[tuple[str, str, str, str, str, str]] = [
        ("Política", "Cajeros", "Beneficio / Mes", "Delta vs. SQ", "Clientes Perdidos", "SLA Breach"),
    ]
    if monthly_df is not None and len(monthly_df) >= 4:
        for _, r in monthly_df.iterrows():
            delta = float(r["delta_mo"])
            delta_s = f"+${delta:,.0f}" if delta > 0 else (f"-${abs(delta):,.0f}" if delta < 0 else "$0")
            if r.get("roi") not in ("Base", "Destruye valor", "Infinito ($0 extra)", None):
                delta_s = f"{delta_s} (ROI {r['roi']})"
            rows.append(
                (
                    str(r["policy"])[:24],
                    str(int(r["cashiers"])),
                    f"${float(r['profit_mo']):,.0f}",
                    delta_s,
                    f"{int(r['lost_customers']):,}",
                    f"{float(r['sla_breach_pct']):.1f}%",
                )
            )
    else:
        rows.extend(
            [
                ("Status Quo", "36", "$606,848", "$0", "39,305", "26.3%"),
                ("Determinista Ingenuo", "28", "$107,553", "-$499,295", "65,158", "62.7%"),
                ("MILP Fijo ($0 extra)", "36", "$815,864", "+$209,016", "37,114", "25.8%"),
                ("MILP Óptimo (+ SLA)", "58", "$1,338,700", "+$731,852 (ROI 5.04x)", "1,640", "0.1%"),
            ]
        )
    col_x = [72, 340, 460, 645, 920, 1110]
    y = 178
    for r_idx, row in enumerate(rows):
        bg = (30, 41, 59) if r_idx == 0 else ((17, 24, 39) if r_idx < 4 else (6, 78, 59))
        draw.rounded_rectangle([(56, y), (WIDTH - 56, y + 52)], radius=8, fill=bg)
        for c_idx, cell in enumerate(row):
            color = (148, 163, 184) if r_idx == 0 else (248, 250, 252)
            if r_idx == 2 and c_idx == 3:
                color = (251, 113, 133)
            elif r_idx >= 3 and c_idx in (2, 3):
                color = (52, 211, 153)
            draw.text((col_x[c_idx], y + 15), cell, fill=color, font=_load_font(18, bold=(r_idx in (0, 4))))
        y += 62

    draw.text(
        (56, 515),
        "Explora el Cockpit Interactivo (docs/index.html) y la API REST FastAPI (/v1/optimize-store)",
        fill=(56, 189, 248),
        font=_load_font(22, True),
    )
    draw.text(
        (56, 558),
        "GitHub: github.com/GuillenConcepcion  ·  LinkedIn: linkedin.com/in/guillen-concepcion-25266b127",
        fill=(203, 213, 225),
        font=_load_font(18, False),
    )
    return img


def _make_hero_banner_slide() -> Image.Image | None:
    banner_path = PROJECT_ROOT / "images" / "project_banner_16x9.png"
    if not banner_path.exists():
        return None
    return Image.open(banner_path).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def _make_mlops_slide() -> Image.Image:
    img = _base_canvas()
    draw = ImageDraw.Draw(img)
    draw.text((56, 44), "CAPÍTULO 8 · INGENIERÍA PRODUCTION-GRADE & MLOPS", fill=(56, 189, 248), font=_load_font(18, True))
    draw.text((56, 76), "Del Notebook al Microservicio Auditable en Producción", fill=(248, 250, 252), font=_load_font(33, True))

    cards = [
        (
            "FastAPI + Pydantic V2",
            "• POST /v1/optimize-store\n• POST /v1/optimize-network (MILP)\n• Logging JSON + X-Process-Time-Ms",
            (56, 189, 248),
        ),
        (
            "Containerfile No-Root",
            "• Multi-stage Podman / Docker\n• Runtime sin privilegios (appuser)\n• .containerignore + Healthcheck",
            (16, 185, 129),
        ),
        (
            "Single Source of Truth",
            "• simulation.py + Data Contracts\n• run_manifest.json (SHA-256)\n• Seed determinista zlib.crc32",
            (245, 158, 11),
        ),
        (
            "CI Automatizado (GitHub)",
            "• Ruff linter: 0 errores\n• Pytest-cov: 12 tests (79% total)\n• 97–100% en lógica core",
            (167, 139, 250),
        ),
    ]
    positions = [(56, 155), (656, 155), (56, 395), (656, 395)]
    for (title, body, col), (cx, cy) in zip(cards, positions, strict=True):
        draw.rounded_rectangle([(cx, cy), (cx + 568, cy + 205)], radius=16, fill=(17, 24, 39), outline=(51, 65, 85), width=2)
        draw.rectangle([(cx + 22, cy + 20), (cx + 90, cy + 25)], fill=col)
        draw.text((cx + 22, cy + 40), title, fill=col, font=_load_font(23, True))
        draw.multiline_text((cx + 22, cy + 84), body, fill=(226, 232, 240), font=_load_font(19, False), spacing=10)
    return img


def build_artifacts_video(
    output_path: Path = DEFAULT_VIDEO_PATH,
    gif_path: Path | None = DEFAULT_GIF_PATH,
    figures_dir: Path = REPORTS_FIGURES_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    seconds_per_slide: float = 3.5,
) -> Path:
    """Render an HD MP4 video and optional README GIF preview of all project artifacts."""
    import imageio.v2 as imageio

    policies_df = pd.read_csv(processed_dir / "policy_comparison.csv")
    monthly_path = processed_dir / "monthly_simulation.csv"
    monthly_df = pd.read_csv(monthly_path) if monthly_path.exists() else None

    slides: list[Image.Image] = []
    hero = _make_hero_banner_slide()
    if hero is not None:
        slides.append(hero)
    slides.extend(
        [
            _make_cover_slide(policies_df),
            _make_architecture_slide(),
            _make_figure_slide(
                "ARTEFACTO 01 · CAPÍTULOS 5 Y 7",
                "Determinista vs. Erlang-C y la Trampa de Jensen",
                "Evaluar colas en el promedio subestima la espera real en 3.6x y oculta pérdidas severas",
                figures_dir / "01_deterministic_vs_erlangc_jensen.png",
            ),
            _make_figure_slide(
                "ARTEFACTO 02 · CAPÍTULO 6",
                "Incertidumbre Bayesiana Gamma-Poisson y Riesgo de Cola (CVaR 95%)",
                "Sobredispersión real en Airport Express (ST-03) y protección de downside bajo aversión al riesgo",
                figures_dir / "02_bayesian_demand_uncertainty_and_cvar.png",
            ),
            _make_figure_slide(
                "ARTEFACTO 03 · CAPÍTULO 7",
                "Redistribución Exacta Multi-Tienda con MILP",
                "Comparativa de 5 políticas sobre 8 tiendas: +30.5% a costo $0 y +112.7% en el óptimo regional",
                figures_dir / "03_multistore_milp_redistribution.png",
            ),
            _make_figure_slide(
                "ARTEFACTO 04 · FRONTERA EFICIENTE",
                "Frontera Plantilla Regional vs. Beneficio, CVaR 95% y Espera SLA",
                "Compromiso exacto entre inversión salarial, estabilidad del P&L y meta SLA de 4.0 minutos",
                figures_dir / "04_sensitivity_risk_aversion_frontier.png",
            ),
            _make_mlops_slide(),
            _make_closing_slide(monthly_df),
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    hold_frames = max(1, round(seconds_per_slide * FPS))
    fade_frames = round(0.5 * FPS)

    arrays = [np.asarray(s, dtype=np.uint8) for s in slides]
    with imageio.get_writer(str(output_path), fps=FPS, codec="libx264", quality=8) as writer:
        for idx, arr in enumerate(arrays):
            for _ in range(hold_frames):
                writer.append_data(arr)
            if idx < len(arrays) - 1:
                nxt = arrays[idx + 1]
                for f in range(1, fade_frames + 1):
                    alpha = f / (fade_frames + 1)
                    blended = ((1.0 - alpha) * arr + alpha * nxt).astype(np.uint8)
                    writer.append_data(blended)

    if gif_path is not None:
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        gif_frames = [s.resize((720, 405), Image.Resampling.LANCZOS) for s in slides]
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=2400,
            loop=0,
            optimize=True,
        )
    return output_path


if __name__ == "__main__":
    out = build_artifacts_video()
    print(f"Video generated: {out} ({out.stat().st_size / 1024:.1f} KB)")
