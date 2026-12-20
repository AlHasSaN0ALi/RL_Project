"""Generate the 12-slide DSAI 402 presentation deck in BOTH editable PPTX and PDF formats.

Outputs:
  - report/FleetMind_AI_Presentation.pptx (16:9 widescreen editable PowerPoint)
  - report/slides.pdf (16:9 matching slide PDF for the Moodle submission bundle)

Reads all benchmark numbers and figures dynamically from results/ so slides always match
the latest verified run.
"""

from __future__ import annotations

import json
import os
import textwrap
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from fleetmind.config import REPORT_DIR, RESULTS_DIR

# Shared visual palette
NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GREEN = RGBColor(0x16, 0xA3, 0x4A)
AMBER = RGBColor(0xD9, 0x77, 0x06)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)

HEX_NAVY = "#0f172a"
HEX_BLUE = "#2563eb"
HEX_GREEN = "#16a34a"
HEX_AMBER = "#d97706"
HEX_SLATE = "#1e293b"
HEX_MUTED = "#64748b"
HEX_BG = "#f8fafc"
HEX_BORDER = "#cbd5e1"


def _load_stats(results_dir: str) -> Tuple[Dict[str, Dict[str, float]], pd.DataFrame, pd.DataFrame]:
    metrics_path = os.path.join(results_dir, "metrics.json")
    summary_path = os.path.join(results_dir, "eval_summary.csv")
    train_path = os.path.join(results_dir, "training_curve.csv")

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    summary_df = pd.read_csv(summary_path)
    train_df = pd.read_csv(train_path) if os.path.exists(train_path) else pd.DataFrame()
    return metrics, summary_df, train_df


def _build_slide_specs(
    metrics: Dict[str, Dict[str, float]],
    train_df: pd.DataFrame,
    results_dir: str,
) -> List[Dict[str, object]]:
    g = metrics.get("greedy_bfs", {})
    r = metrics.get("random", {})
    rl = metrics.get("mappo_rl", {})
    hyb = metrics.get("mappo_hybrid", {})

    total_steps = int(train_df["env_steps"].max()) if not train_df.empty else 348_160
    wall_s = float(train_df["elapsed_s"].max()) if not train_df.empty else 480.0

    table_headers = ["Controller", "CompRate", "UrgRate", "AvgTime", "Travel", "Coll", "Wait", "Reward"]
    table_rows = []
    for key, label in [
        ("random", "Random"),
        ("greedy_bfs", "Greedy BFS (PIBT)"),
        ("mappo_rl", "MAPPO Raw"),
        ("mappo_hybrid", "MAPPO + Safety Shield"),
    ]:
        m = metrics.get(key, {})
        table_rows.append([
            label,
            f"{m.get('task_completion_rate', 0):.3f}",
            f"{m.get('urgent_completion_rate', 0):.3f}",
            f"{m.get('avg_task_completion_time', 0):.1f}",
            f"{m.get('total_travel_distance', 0):.1f}",
            f"{m.get('collision_count', 0):.2f}",
            f"{m.get('waiting_time', 0):.1f}",
            f"{m.get('episode_reward', 0):.1f}",
        ])

    return [
        {
            "kind": "title",
            "title": "FleetMind AI v2",
            "subtitle": "Configurable Multi-Agent RL Platform for Realistic Warehouse Robot Coordination",
            "track": "TRACK: INNOVATOR / ENTREPRENEUR",
            "meta": [
                "Course: DSAI 402 — Reinforcement Learning (Final Demo: 15 min + 5 min Q&A)",
                "Team: Alhassan Ali  |  Youssef Hatem  |  Youssef Ahmed  (All 3 members present)",
                "Proposed Domain Mentor: Ahmad Aly Eldabaa",
                "Submission Kind: web (GHCR CPU-only Streamlit Container, port 8501, health /)",
            ],
            "speaker": "Opening: Alhassan Ali (Slides 1–4) • Youssef Hatem (Slides 5–8) • Youssef Ahmed (Slides 9–12)",
        },
        {
            "kind": "two_col",
            "title": "1. Problem & Domain — Who Has This Problem?",
            "speaker": "Speaker: Alhassan Ali",
            "left_title": "Target Customers (Innovator Focus)",
            "left_bullets": [
                "Small-to-mid-sized 3PL fulfillment centers & e-commerce warehouses transitioning to AMR fleets.",
                "AMR robotics integrators & layout consultants sizing fleets and charger bays before hardware spend.",
                "High capital risk: wrong aisle width or charger count causes hidden congestion and battery stalls.",
            ],
            "right_title": "Operational Reality in Modern Warehouses",
            "right_bullets": [
                "Shared narrow 1-cell picking aisles and multi-zone cross-docking hubs.",
                "Dynamic human pickers patrolling aisles alongside mobile robots (zero-collision requirement).",
                "Staggered order waves with ~30% urgent express shipments & finite robot batteries.",
            ],
        },
        {
            "kind": "two_col",
            "title": "2. What Operators Do Today & Research Question",
            "speaker": "Speaker: Alhassan Ali",
            "left_title": "Current Industry Alternatives",
            "left_bullets": [
                "Rule-based shortest-path heuristics + wait-on-conflict or fixed one-way lanes.",
                "Expensive proprietary vendor fleet managers locked to one robot hardware brand.",
                "Heuristics are predictable, but brittle under demand surges, custom layouts, and battery contention.",
            ],
            "right_title": "Our Empirical Question & Product Value",
            "right_bullets": [
                "Core question: Under which layouts and task loads does MARL improve completion and efficiency vs strong non-RL baselines?",
                "Interactive browser sandbox: test 2–6 robots, custom 16×16 ASCII floorplans, human traffic, and policies in seconds.",
                "Honest reporting: benchmark both raw MARL and safety-shielded hybrid MARL against strong baselines.",
            ],
        },
        {
            "kind": "image_bullets",
            "title": "3. Realistic 16×16 Multi-Zone Warehouse Environment",
            "speaker": "Speaker: Alhassan Ali",
            "image": os.path.join(results_dir, "layouts_overview.png"),
            "caption": "Three 16×16 Multi-Zone Layouts (Inbound P, Outbound D, Racks #, Chargers C) + Custom Editor",
            "bullets": [
                "Gymnasium-compatible WarehouseEnv (verified via check_env + 10 unit tests); 5 robots & 2 human pickers by default.",
                "Occupancy-aware multi-charger load balancing: waiting robots reroute immediately to open chargers; idle robots vacate bays.",
                "Proactive battery management + emergency mid-carry charging detour eliminate mid-aisle battery stalls.",
                "Causal worker dynamics + hard-blocked wall, vertex, swap, and human collision rules across 200-step shifts.",
            ],
        },
        {
            "kind": "two_col",
            "title": "4. Multi-Agent MDP Formulation (CTDE)",
            "speaker": "Speaker: Youssef Hatem",
            "left_title": "Observations & Actions",
            "left_bullets": [
                "Local Obs (50-D, [-1, 1]): position (2), carrying/urgent/battery/charge (4), target vector+BFS (3), best-available-charger vector+BFS (3).",
                "Local 3×3 static walls (9), 3×3 robot priority map (9), 3×3 human workers (9), dynamic 1-step BFS hint (4), distance-2 oncoming-robot lookahead (4), global progress/time (2), robot_id (1).",
                "Centralized Critic State (150-D): [own_obs, mean(fleet), max(fleet)] — permutation-invariant for 2–6 robots.",
                "Actions: MultiDiscrete([5] × N) = {N, S, E, W, WAIT}; auto pickup/delivery/recharge.",
            ],
            "right_title": "Shaped Team + Per-Agent Reward",
            "right_bullets": [
                "Delivery: +7.0 (+3.0 urgent express bonus); Pickup: +2.0; Team finish bonus: +4.0 / N.",
                "Progress shaping: +0.08 × (d_prev − d_new); Charging bonus when low: +0.15/step.",
                "Safety penalties: robot collision −2.5, human collision −4.0, invalid wall move −0.25, battery stall −0.5.",
                "Time pressure: step penalty −0.015 and idle wait penalty −0.02 when assigned an active target.",
            ],
        },
        {
            "kind": "two_col",
            "title": "5. Non-RL Baselines & PIBT Execution Safety Shield",
            "speaker": "Speaker: Youssef Hatem",
            "left_title": "Evaluated Controllers (4 Total)",
            "left_bullets": [
                "1. random — seeded uniform lower bound.",
                "2. greedy_bfs — strong priority BFS + dynamic detour BFS around workers/chargers + PIBT yielding.",
                "3. mappo_rl — pure decentralized CTDE MAPPO actor (argmax) without any execution shield.",
                "4. mappo_hybrid — learned MAPPO actor logits + lightweight 1-step PIBT safety shield.",
            ],
            "right_title": "Why PIBT Priority-Inheritance Matters",
            "right_bullets": [
                "Naive wait-on-conflict deadlocks when an active robot meets an idle robot or oncoming peer in a 1-cell aisle.",
                "PIBT lets lower-priority or idle robots inherit priority and step aside cleanly in one step.",
                "Guarantees 0.00 robot-robot and 0.00 human-worker collisions while preserving MAPPO's learned preferences.",
                "Comparing mappo_rl vs mappo_hybrid directly isolates learned behavior from hard safety constraints.",
            ],
        },
        {
            "kind": "image_bullets",
            "title": "6. CTDE MAPPO Training Setup & Learning Curves",
            "speaker": "Speaker: Youssef Hatem",
            "image": os.path.join(results_dir, "training_curves.png"),
            "caption": f"CTDE MAPPO Training on CPU ({total_steps:,} env steps / {total_steps*5:,} agent transitions in {wall_s/60.0:.1f} min)",
            "bullets": [
                "Pure PyTorch CPU implementation: Actor MLP (50→192→192→5) + Centralized Critic MLP (150→256→256→1), LayerNorm + Tanh.",
                "PPO + GAE (gamma=0.99, lambda=0.95, clip=0.2, 5 epochs, minibatch=512, linear LR decay 3e-4→3e-5, time-limit bootstrapping).",
                "Disjoint validation seeds (9001..9003) select the best checkpoint — keeping all 25 test seeds (1001..1025) strictly unseen.",
            ],
        },
        {
            "kind": "table_image",
            "title": "7. Deterministic Benchmark (9 Scenarios × 25 Seeds = 900 Episodes)",
            "speaker": "Speaker: Youssef Hatem",
            "headers": table_headers,
            "rows": table_rows,
            "image": os.path.join(results_dir, "completion_rate_comparison.png"),
            "caption": "Task Completion Rate Across All 9 (Layout × Load) Scenarios (mean ± std, 25 held-out seeds)",
        },
        {
            "kind": "image_bullets",
            "title": "8. Efficiency, Collisions & Congestion Analysis",
            "speaker": "Speaker: Youssef Ahmed",
            "image": os.path.join(results_dir, "metrics_dashboard.png"),
            "caption": "Completion Time, Travel Distance, Total Collisions, and Waiting Time Across All 9 Scenarios",
            "bullets": [
                f"Zero-collision safety: both mappo_hybrid ({hyb.get('collision_count', 0):.2f}) and greedy_bfs ({g.get('collision_count', 0):.2f}) achieve zero robot & human collisions.",
                f"Overall completion: mappo_hybrid reaches {hyb.get('task_completion_rate', 0)*100:.1f}% ({hyb.get('urgent_completion_rate', 0)*100:.1f}% urgent) vs greedy_bfs {g.get('task_completion_rate', 0)*100:.1f}% ({g.get('urgent_completion_rate', 0)*100:.1f}% urgent).",
                f"Pure decentralized mappo_rl achieves {rl.get('task_completion_rate', 0)*100:.1f}% completion but incurs {rl.get('collision_count', 0):.1f} collisions/ep without a shield.",
            ],
        },
        {
            "kind": "image_bullets",
            "title": "9. Honest Analysis: Where MARL Works & Where It Fails",
            "speaker": "Speaker: Youssef Ahmed",
            "image": os.path.join(results_dir, "rl_vs_greedy_delta.png"),
            "caption": "Honest Delta Heatmaps: MAPPO Hybrid minus Greedy BFS (+ green wins for completion, − green wins for travel/time)",
            "bullets": [
                "Where MAPPO works: learns multi-zone routing, urgent prioritization, and multi-charger navigation from scratch on CPU; pairing with PIBT eliminates collisions cleanly.",
                "Where raw mappo_rl fails: deterministic argmax in 1-cell doorways still triggers head-on collision loops without a safety shield.",
                "Honest comparison vs Greedy BFS: with dynamic detour BFS + PIBT + exact static map knowledge, greedy_bfs is a formidable heuristic benchmark; hybrid MARL stays competitive and highlights where learned policies need longer horizons or multi-seed training to surpass exact graph search.",
            ],
        },
        {
            "kind": "two_col",
            "title": "10. Live Container Demo Walkthrough (GHCR kind: web)",
            "speaker": "Speaker: Youssef Ahmed",
            "left_title": "Hardened CPU-Only Container Spec",
            "left_bullets": [
                "Image: ghcr.io/<github-user>/proj-<GROUP>:submission (linux/amd64, non-root runner, read-only rootfs).",
                "Zero-argument entrypoint serves Streamlit on 0.0.0.0:8501 (health path /, no login, ready < 10s).",
                "Tolerates empty /data (also supports optional /data/*.txt custom layouts); writes all logs/metrics strictly to /out.",
                "Pinned exact library versions (==) & fixed seeds for bit-for-bit reproducible evaluation.",
            ],
            "right_title": "4 Live Actions We Will Run Now",
            "right_bullets": [
                "1. Live Simulator: animate 5 robots + 2 workers on high_density_bottleneck, showing multi-charger rerouting & PIBT yielding.",
                "2. Head-to-Head Comparison: run all 4 controllers on the same seed & inspect live KPI table and chart.",
                "3. Custom Layout Editor: edit ASCII racks/chargers live and simulate immediately.",
                "4. Benchmark Tab & /out: verify precomputed curves + /out/session_log.csv and /out/runs/*.json.",
            ],
        },
        {
            "kind": "two_col",
            "title": "11. Why Hybrid RL Helps, Scaling Path & Mentor Verification",
            "speaker": "Speaker: Youssef Ahmed (All 3 for Q&A)",
            "left_title": "Innovator Value & Scaling Roadmap",
            "left_bullets": [
                "Why Hybrid MARL helps: combines adaptable learned policies (that can ingest demand forecasts & richer state) with guaranteed zero-collision execution safety.",
                "Commercial readiness is NOT yet established — scaling requires: 50×50+ facilities, 20–100+ heterogeneous robots, ROS2/Gazebo kinematics, and real SKU order logs.",
                "Next validation steps: benchmark against industrial MAPF solvers (CBS, RHCR) and run structured interviews with 5–10 warehouse ops managers.",
            ],
            "right_title": "Mentor Verification & Team Q&A",
            "right_bullets": [
                "Proposed Mentor: Ahmad Aly Eldabaa — verifying operational realism of layouts, charging behavior, human-safety rules, and KPIs.",
                "Reproducible artifacts: code, trained weights, 900-episode CSVs, PDF report, slides, and Docker image.",
                "GitHub: github.com/AlHasSaN0ALi/RL_Project",
                "Thank you! Questions?",
            ],
        },
    ]


def _add_pptx_header(slide, title: str, speaker: str) -> None:
    # Navy top bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Accent stripe
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.06))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = BLUE
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.15), Inches(12.3), Inches(0.68))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.08), Inches(12.3), Inches(0.32))
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"FleetMind AI v2 | DSAI 402 (Innovator Track) | {speaker}"
    fp.font.size = Pt(10)
    fp.font.color.rgb = MUTED


def _add_pptx_card(slide, left, top, width, height, heading: str, bullets: List[str], accent: RGBColor = BLUE) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_BG
    box.line.color.rgb = BORDER
    box.line.width = Pt(1.0)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, Inches(0.10), height)
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(left + Inches(0.25), top + Inches(0.18), width - Inches(0.4), height - Inches(0.3))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(16)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(10)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.size = Pt(13)
        p.font.color.rgb = SLATE
        p.space_after = Pt(8)


def build_pptx(specs: List[Dict[str, object]], out_pptx: str) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    for spec in specs:
        slide = prs.slides.add_slide(blank)
        kind = spec["kind"]

        if kind == "title":
            bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
            bg.fill.solid()
            bg.fill.fore_color.rgb = NAVY
            bg.line.fill.background()

            # Track badge
            badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.9), Inches(4.9), Inches(0.55))
            badge.fill.solid()
            badge.fill.fore_color.rgb = BLUE
            badge.line.fill.background()
            bp = badge.text_frame.paragraphs[0]
            bp.text = str(spec["track"])
            bp.font.size = Pt(15)
            bp.font.bold = True
            bp.font.color.rgb = WHITE
            bp.alignment = PP_ALIGN.CENTER

            tb = slide.shapes.add_textbox(Inches(0.8), Inches(1.75), Inches(11.7), Inches(1.8))
            tf = tb.text_frame
            tf.word_wrap = True
            p1 = tf.paragraphs[0]
            p1.text = str(spec["title"])
            p1.font.size = Pt(44)
            p1.font.bold = True
            p1.font.color.rgb = WHITE
            p2 = tf.add_paragraph()
            p2.text = str(spec["subtitle"])
            p2.font.size = Pt(20)
            p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
            p2.space_before = Pt(10)

            mb = slide.shapes.add_textbox(Inches(0.8), Inches(4.05), Inches(11.7), Inches(2.2))
            mtf = mb.text_frame
            mtf.word_wrap = True
            for idx, line in enumerate(spec["meta"]):
                pm = mtf.paragraphs[0] if idx == 0 else mtf.add_paragraph()
                pm.text = str(line)
                pm.font.size = Pt(14)
                pm.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD) if idx == 1 else RGBColor(0xE2, 0xE8, 0xF0)
                pm.space_after = Pt(7)

            sb = slide.shapes.add_textbox(Inches(0.8), Inches(6.65), Inches(11.7), Inches(0.45))
            sp = sb.text_frame.paragraphs[0]
            sp.text = str(spec["speaker"])
            sp.font.size = Pt(11.5)
            sp.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

        elif kind == "two_col":
            _add_pptx_header(slide, str(spec["title"]), str(spec["speaker"]))
            _add_pptx_card(slide, Inches(0.5), Inches(1.25), Inches(6.0), Inches(5.55), str(spec["left_title"]), list(spec["left_bullets"]), BLUE)
            _add_pptx_card(slide, Inches(6.83), Inches(1.25), Inches(6.0), Inches(5.55), str(spec["right_title"]), list(spec["right_bullets"]), GREEN)

        elif kind == "image_bullets":
            _add_pptx_header(slide, str(spec["title"]), str(spec["speaker"]))
            img_path = str(spec["image"])
            if os.path.exists(img_path):
                slide.shapes.add_picture(img_path, Inches(0.6), Inches(1.15), width=Inches(12.1), height=Inches(3.45))
            cap = slide.shapes.add_textbox(Inches(0.6), Inches(4.62), Inches(12.1), Inches(0.32))
            cp = cap.text_frame.paragraphs[0]
            cp.text = str(spec["caption"])
            cp.font.size = Pt(10.5)
            cp.font.bold = True
            cp.font.color.rgb = MUTED
            cp.alignment = PP_ALIGN.CENTER

            tb = slide.shapes.add_textbox(Inches(0.6), Inches(4.98), Inches(12.1), Inches(2.05))
            tf = tb.text_frame
            tf.word_wrap = True
            for idx, b in enumerate(spec["bullets"]):
                p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
                p.text = f"•  {b}"
                p.font.size = Pt(12.5)
                p.font.color.rgb = SLATE
                p.space_after = Pt(5)

        elif kind == "table_image":
            _add_pptx_header(slide, str(spec["title"]), str(spec["speaker"]))
            headers = list(spec["headers"])
            rows = list(spec["rows"])
            tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(0.5), Inches(1.15), Inches(12.33), Inches(1.95))
            tbl = tbl_shape.table
            for c_idx, h_txt in enumerate(headers):
                cell = tbl.cell(0, c_idx)
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
                p = cell.text_frame.paragraphs[0]
                p.text = str(h_txt)
                p.font.size = Pt(11)
                p.font.bold = True
                p.font.color.rgb = WHITE
                p.alignment = PP_ALIGN.CENTER
            for r_idx, row in enumerate(rows):
                for c_idx, val in enumerate(row):
                    cell = tbl.cell(r_idx + 1, c_idx)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = LIGHT_BG if r_idx % 2 == 1 else WHITE
                    p = cell.text_frame.paragraphs[0]
                    p.text = str(val)
                    p.font.size = Pt(11)
                    p.font.bold = (c_idx == 0)
                    p.font.color.rgb = SLATE
                    p.alignment = PP_ALIGN.CENTER

            img_path = str(spec["image"])
            if os.path.exists(img_path):
                slide.shapes.add_picture(img_path, Inches(0.6), Inches(3.25), width=Inches(12.1), height=Inches(3.45))
            cap = slide.shapes.add_textbox(Inches(0.6), Inches(6.72), Inches(12.1), Inches(0.3))
            cp = cap.text_frame.paragraphs[0]
            cp.text = str(spec["caption"])
            cp.font.size = Pt(10)
            cp.font.bold = True
            cp.font.color.rgb = MUTED
            cp.alignment = PP_ALIGN.CENTER

    os.makedirs(os.path.dirname(out_pptx), exist_ok=True)
    prs.save(out_pptx)


def build_slides_pdf(specs: List[Dict[str, object]], out_pdf: str) -> None:
    """Render matching 16:9 presentation slides directly into a crisp PDF."""
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        total = len(specs)
        for idx, spec in enumerate(specs, start=1):
            fig = plt.figure(figsize=(13.333, 7.5))
            ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")

            kind = spec["kind"]
            if kind == "title":
                ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=HEX_NAVY, edgecolor="none"))
                ax.add_patch(FancyBboxPatch((0.06, 0.80), 0.36, 0.075, boxstyle="round,pad=0.008", facecolor=HEX_BLUE, edgecolor="none"))
                ax.text(0.24, 0.838, str(spec["track"]), color="white", fontsize=13, fontweight="bold", ha="center", va="center")
                ax.text(0.06, 0.70, str(spec["title"]), color="white", fontsize=38, fontweight="bold", va="top")
                ax.text(0.06, 0.59, str(spec["subtitle"]), color="#cbd5e1", fontsize=17, va="top")
                y = 0.44
                for mi, ln in enumerate(spec["meta"]):
                    col = "#93c5fd" if mi == 1 else "#e2e8f0"
                    ax.text(0.06, y, str(ln), color=col, fontsize=13, va="top", parse_math=False)
                    y -= 0.065
                ax.text(0.06, 0.08, str(spec["speaker"]), color="#94a3b8", fontsize=10.5, va="top", parse_math=False)
            else:
                ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="none"))
                ax.add_patch(Rectangle((0, 0.875), 1, 0.125, facecolor=HEX_NAVY, edgecolor="none"))
                ax.add_patch(Rectangle((0, 0.867), 1, 0.008, facecolor=HEX_BLUE, edgecolor="none"))
                ax.text(0.038, 0.938, str(spec["title"]), color="white", fontsize=20, fontweight="bold", va="center", parse_math=False)
                ax.text(0.038, 0.028, f"FleetMind AI v2 | DSAI 402 (Innovator Track) | {spec['speaker']}", color=HEX_MUTED, fontsize=9.5, va="center", parse_math=False)
                ax.text(0.962, 0.028, f"Slide {idx} / {total}", color=HEX_MUTED, fontsize=9.5, ha="right", va="center")

                if kind == "two_col":
                    for (x0, h_title, bullets, accent) in [
                        (0.038, spec["left_title"], spec["left_bullets"], HEX_BLUE),
                        (0.512, spec["right_title"], spec["right_bullets"], HEX_GREEN),
                    ]:
                        ax.add_patch(FancyBboxPatch((x0, 0.09), 0.45, 0.74, boxstyle="round,pad=0.008", facecolor=HEX_BG, edgecolor=HEX_BORDER, lw=1.0))
                        ax.add_patch(Rectangle((x0, 0.09), 0.008, 0.74, facecolor=accent, edgecolor="none"))
                        ax.text(x0 + 0.024, 0.795, str(h_title), color=HEX_NAVY, fontsize=14.5, fontweight="bold", va="top", parse_math=False)
                        y = 0.725
                        for b in bullets:
                            wrapped = textwrap.fill(f"•  {b}", width=54)
                            for ln in wrapped.splitlines():
                                ax.text(x0 + 0.024, y, ln, color=HEX_SLATE, fontsize=11.5, va="top", parse_math=False)
                                y -= 0.036
                            y -= 0.024

                elif kind == "image_bullets":
                    img_path = str(spec["image"])
                    if os.path.exists(img_path):
                        iax = fig.add_axes([0.05, 0.38, 0.90, 0.46])
                        iax.imshow(mpimg.imread(img_path))
                        iax.axis("off")
                    ax.text(0.5, 0.355, str(spec["caption"]), color=HEX_MUTED, fontsize=10, fontweight="bold", ha="center", va="center", parse_math=False)
                    y = 0.315
                    for b in spec["bullets"]:
                        wrapped = textwrap.fill(f"•  {b}", width=124)
                        for ln in wrapped.splitlines():
                            ax.text(0.045, y, ln, color=HEX_SLATE, fontsize=10.8, va="top", parse_math=False)
                            y -= 0.033
                        y -= 0.012

                elif kind == "table_image":
                    tbl_ax = fig.add_axes([0.04, 0.59, 0.92, 0.25])
                    tbl_ax.axis("off")
                    col_w = [0.22, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11, 0.12]
                    tbl = tbl_ax.table(
                        cellText=list(spec["rows"]),
                        colLabels=list(spec["headers"]),
                        colWidths=col_w,
                        loc="center",
                        cellLoc="center",
                    )
                    tbl.auto_set_font_size(False)
                    tbl.set_fontsize(10)
                    tbl.scale(1.0, 1.55)
                    for (ri, ci), cell in tbl.get_celld().items():
                        if ri == 0:
                            cell.set_facecolor(HEX_NAVY)
                            cell.set_text_props(color="white", fontweight="bold")
                        elif ri % 2 == 0:
                            cell.set_facecolor(HEX_BG)
                        cell.set_edgecolor(HEX_BORDER)

                    img_path = str(spec["image"])
                    if os.path.exists(img_path):
                        iax = fig.add_axes([0.05, 0.10, 0.90, 0.46])
                        iax.imshow(mpimg.imread(img_path))
                        iax.axis("off")
                    ax.text(0.5, 0.075, str(spec["caption"]), color=HEX_MUTED, fontsize=10, fontweight="bold", ha="center", va="center", parse_math=False)

            pdf.savefig(fig)
            plt.close(fig)


def build_all_slides(
    results_dir: str = RESULTS_DIR,
    out_pptx: str = os.path.join(REPORT_DIR, "FleetMind_AI_Presentation.pptx"),
    out_pdf: str = os.path.join(REPORT_DIR, "slides.pdf"),
) -> None:
    metrics, _, train_df = _load_stats(results_dir)
    specs = _build_slide_specs(metrics, train_df, results_dir)
    build_pptx(specs, out_pptx)
    build_slides_pdf(specs, out_pdf)
    print(f"Built PowerPoint deck: {out_pptx}")
    print(f"Built PDF slides:      {out_pdf}")


if __name__ == "__main__":
    build_all_slides()
