# -*- coding: utf-8 -*-
"""Generate clean, print-readable 300-DPI PNG diagrams for DenseUAV_unified thesis report.

Run from DenseUAV_unified root:
    python report/scripts/make_report_diagrams.py

The numbers printed in the diagrams are read from results/report_metrics_final.json and
results/online_latency.json, so they cannot drift from the tables of the report.

Outputs in report/figures/:
    overall_arch.png
    hybrid_pipeline.png
    lebesgue_ring_sector_concept.png
"""
from __future__ import division, print_function

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
import numpy as np

# Windows consoles default to a legacy code page that cannot print Vietnamese paths
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def _load(name):
    with open(ROOT / "results" / name, encoding="utf-8") as f:
        return json.load(f)


METRICS = _load("report_metrics_final.json")
LATENCY = _load("online_latency.json")["online"]

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
})

# Margin between the best image and the first image of the next location (rank 7)
MARGIN = r"$\hat{s}_V^{\,(1)} - \hat{s}_V^{\,(7)}$"


def _box(ax, x, y, w, h, title, body="", fc="#ffffff", ec="#334155",
         lw=1.8, title_fs=11.0, body_fs=9.4, title_color="#0f172a", radius=0.018):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if body:
        ax.text(cx, y + h * 0.72, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color,
                linespacing=1.18, zorder=4)
        ax.text(cx, y + h * 0.30, body, ha="center", va="center",
                fontsize=body_fs, color="#1e293b", linespacing=1.28, zorder=4)
    else:
        ax.text(cx, y + h * 0.50, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color,
                linespacing=1.28, zorder=4)
    return patch


def _arrow(ax, p1, p2, color="#334155", lw=2.0, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=7.0,head_width=4.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2, shrinkB=2, zorder=5
    )
    ax.add_patch(arr)
    return arr


def draw_overall_arch():
    """Readable A4 architecture diagram of DenseUAV_unified."""
    visual = METRICS["visual_baselines"]["M4"]
    hybrid = METRICS["altitude_breakdown"]["M4"]["campus_cv"]["overall"]
    result = "Thị giác: {:.2f}%\nHệ lai: {:.2f}%\n({:+.2f} điểm %,\n{:+.1f} m)".format(
        100 * visual["recall@1"], 100 * hybrid["mean"]["recall@1"], hybrid["delta_recall1_pct"],
        hybrid["mean"]["mean_error_m"] - visual["mean_error_m"])
    fig, ax = plt.subplots(figsize=(11.6, 6.4), dpi=300)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Channel 1 group box
    g1 = FancyBboxPatch((0.185, 0.53), 0.585, 0.435,
                        boxstyle="round,pad=0.01,rounding_size=0.02",
                        facecolor="#eff6ff", edgecolor="#2563eb",
                        linewidth=1.7, linestyle="--", zorder=1)
    ax.add_patch(g1)
    ax.text(0.200, 0.942,
            "KÊNH 1: THỊ GIÁC LIÊN TỤC ĐỊA LÝ (M4, SEED 666)",
            ha="left", va="center", fontsize=10.5, fontweight="bold", color="#1d4ed8", zorder=2)

    # Channel 2 group box
    g2 = FancyBboxPatch((0.185, 0.03), 0.585, 0.445,
                        boxstyle="round,pad=0.01,rounding_size=0.02",
                        facecolor="#ecfdf5", edgecolor="#059669",
                        linewidth=1.7, linestyle="--", zorder=1)
    ax.add_patch(g2)
    ax.text(0.200, 0.448,
            "KÊNH 2: HÌNH HỌC LEBESGUE (KHÔNG HUẤN LUYỆN THÊM)",
            ha="left", va="center", fontsize=10.5, fontweight="bold", color="#047857", zorder=2)

    # Left column inputs
    _box(ax, 0.014, 0.725, 0.146, 0.185,
         "Ảnh UAV", "H80/H90/H100\n2,331 ảnh\n(224×224)",
         fc="#f8fafc", ec="#475569", title_fs=10.8, body_fs=9.0)
    _box(ax, 0.014, 0.415, 0.146, 0.185,
         "Kho Vệ tinh", "6 ảnh/vị trí\n18,198 ảnh\n(2020 & 2022)",
         fc="#f8fafc", ec="#475569", title_fs=10.8, body_fs=9.0)
    _box(ax, 0.014, 0.075, 0.146, 0.200,
         "Lấy mẫu GPS", "GeoNeighbor\n8 cụm/lô\n($B=16$, $R=60$ m)",
         fc="#fefce8", ec="#ca8a04", title_color="#854d0e", title_fs=10.4, body_fs=8.9)

    # Channel 1 modules
    _box(ax, 0.202, 0.695, 0.168, 0.205,
         "Siamese ViT-B/16", "Chia sẻ trọng số\nCLS + 196 patch\n($C=768$)",
         fc="#dbeafe", ec="#2563eb", title_color="#1e3a8a", title_fs=10.3, body_fs=9.0)
    _box(ax, 0.392, 0.695, 0.172, 0.205,
         "RDR-Head ($b=2$)", "2 vành mềm\n(6 tham số)\n1,536 chiều",
         fc="#ffedd5", ec="#ea580c", title_color="#9a3412", title_fs=10.3, body_fs=9.0)
    _box(ax, 0.586, 0.695, 0.168, 0.205,
         "Truy xuất Cosine", "Điểm $s_V$, Top-20\nBiên liên vị trí:\n" + MARGIN,
         fc="#f3e8ff", ec="#7c3aed", title_color="#5b21b6", title_fs=10.3, body_fs=8.9)

    # Training loss bar
    _box(ax, 0.202, 0.553, 0.432, 0.098,
         r"$\mathcal{L}_{total} = \mathcal{L}_{cls} + \mathcal{L}_{tri} + \mathcal{L}_{KL} + 0.1\,\mathcal{L}_{cont}$" + "\n"
         r"$\|\hat{z}_i - \hat{z}_j\|_2 \rightarrow \min(0.01\,d_{ij},\ 2.0),\ \ d_{ij} \leq 60$ m",
         fc="#faf5ff", ec="#9333ea", title_fs=9.3, title_color="#6b21a8")

    # Channel 2 modules
    _box(ax, 0.202, 0.145, 0.168, 0.235,
         "SegFormer-B2", "LoveDA (8 lớp)\nChỉ giữ Building\nMặt nạ + $r(I)$",
         fc="#d1fae5", ec="#059669", title_color="#065f46", title_fs=10.4, body_fs=9.0)
    _box(ax, 0.392, 0.145, 0.172, 0.235,
         "5 góc neo $x^*$", "Trực giao hóa\nTop-5 (≥ $0.08S$)\nFallback tâm $c$",
         fc="#ccfbf1", ec="#0d9488", title_color="#115e59", title_fs=10.4, body_fs=9.0)
    _box(ax, 0.586, 0.145, 0.168, 0.235,
         "Lebesgue 24D", "Lưới cực 3×8\nĐồng thuận 5 neo\ncùng $(s, t)$",
         fc="#dcfce7", ec="#16a34a", title_color="#166534", title_fs=10.4, body_fs=9.0)

    # Right column: Confidence Fusion + Margin Gate
    _box(ax, 0.862, 0.395, 0.180, 0.450,
         "Hợp nhất &\nMargin Gate",
         "$m_V \\geq \\tau$:\nGiữ nguyên $s_V$\n\n$m_V < \\tau$ và $c > 0$:\nTrộn thích nghi\n"
         r"$s_H = \alpha_{eff}\,\tilde{s}_V$" + "\n" + r"$+\,(1-\alpha_{eff})\,\tilde{s}_L$",
         fc="#fef2f2", ec="#dc2626", lw=2.0, title_color="#991b1b", title_fs=10.8, body_fs=9.0)
    _box(ax, 0.862, 0.095, 0.180, 0.215,
         "Recall@1", result,
         fc="#f8fafc", ec="#0f172a", lw=2.0, title_color="#0f172a", title_fs=10.6, body_fs=9.0)

    # Arrows
    _arrow(ax, (0.168, 0.82), (0.194, 0.82), color="#1e40af")
    _arrow(ax, (0.168, 0.53), (0.194, 0.76), color="#1e40af")
    _arrow(ax, (0.168, 0.76), (0.194, 0.31), color="#047857")
    _arrow(ax, (0.168, 0.47), (0.194, 0.23), color="#047857")
    _arrow(ax, (0.168, 0.17), (0.194, 0.60), color="#b45309", ls="--", rad=-0.12)

    _arrow(ax, (0.378, 0.798), (0.384, 0.798), color="#1e40af")
    _arrow(ax, (0.572, 0.798), (0.578, 0.798), color="#1e40af")

    # Top-20 candidate shortlist arrow
    _arrow(ax, (0.670, 0.686), (0.670, 0.389), color="#7c3aed", ls=":")
    ax.text(0.682, 0.500, "Top-20", ha="left", va="center",
            fontsize=9.4, fontweight="bold", color="#6d28d9",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="#c4b5fd", lw=1.0), zorder=6)

    _arrow(ax, (0.378, 0.262), (0.384, 0.262), color="#047857")
    _arrow(ax, (0.572, 0.262), (0.578, 0.262), color="#047857")

    _arrow(ax, (0.762, 0.785), (0.854, 0.700), color="#dc2626")
    ax.text(0.818, 0.785, "$s_V, m_V$", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.16", fc="#ffffff", ec="#fecaca", lw=0.8), zorder=6)

    _arrow(ax, (0.762, 0.265), (0.854, 0.495), color="#059669")
    ax.text(0.830, 0.345, "$s_L, c$", ha="center", va="top",
            fontsize=9.2, fontweight="bold", color="#047857",
            bbox=dict(boxstyle="round,pad=0.16", fc="#ffffff", ec="#a7f3d0", lw=0.8), zorder=6)

    _arrow(ax, (0.952, 0.386), (0.952, 0.319), color="#0f172a", lw=2.2)

    fig.tight_layout(pad=0.25)
    fig.savefig(OUT / "overall_arch.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_hybrid_pipeline():
    """Readable A4 two-stage inference & Margin-Gated Top-20 re-ranking flowchart."""
    fig, ax = plt.subplots(figsize=(11.4, 4.9), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ms = {k: v["mean"] for k, v in LATENCY["stages_ms"].items()}
    ratio = ms["lebesgue_full_gallery"] / ms["rerank"]

    _box(ax, 0.015, 0.33, 0.195, 0.48,
         "Giai đoạn 1:\nTruy xuất thị giác",
         "ViT-B/16 + RDR (M4)\nCosine 18,198 ảnh\nTop-20 (phủ 99.49%)\n{:.1f} ms".format(ms["vit"] + ms["cosine_top20"]),
         fc="#dbeafe", ec="#2563eb", title_color="#1e3a8a", title_fs=10.6, body_fs=8.9)

    _box(ax, 0.240, 0.33, 0.175, 0.48,
         "Kiểm tra biên\nMargin Gate",
         "$m_V$ = " + MARGIN + "\n(bỏ 6 ảnh cùng vị trí)\nSo với ngưỡng $\\tau$",
         fc="#f3e8ff", ec="#7c3aed", title_color="#5b21b6", title_fs=10.6, body_fs=8.9)

    _box(ax, 0.448, 0.61, 0.312, 0.31,
         r"Nhánh tự tin:  $m_V(q) \geq \tau$",
         "Tắt kênh hình học ($\\alpha_{eff}=1$)\nGiữ nguyên thứ hạng M4\n0 ms chi phí hình học",
         fc="#f1f5f9", ec="#475569", title_color="#0f172a", title_fs=10.5, body_fs=9.2)

    _box(ax, 0.448, 0.12, 0.312, 0.40,
         r"Nhánh phân vân:  $m_V(q) < \tau$",
         "1. UAV: SegFormer-B2 + 5 neo $x^*$ ({:.0f} ms)\n2. Vệ tinh: đọc bộ đệm ngoại tuyến\n3. Đồng thuận 5 neo ({:.1f} ms CPU)\n4. Trộn thích nghi z-score Top-20".format(
             ms["segformer"] + ms["geometry"], ms["rerank"]),
         fc="#dcfce7", ec="#059669", title_color="#065f46", title_fs=10.5, body_fs=8.9)

    _box(ax, 0.790, 0.33, 0.195, 0.48,
         "Giai đoạn 2:\nXếp hạng cuối",
         "Cập nhật Top-20\nXếp hạng lại: {:.1f} ms\nNhanh hơn ~{:.0f} lần\nso với quét cả kho\n({:,.0f} ms)".format(
             ms["rerank"], round(ratio, -1), ms["lebesgue_full_gallery"]),
         fc="#fef2f2", ec="#dc2626", lw=2.0, title_color="#991b1b", title_fs=10.6, body_fs=8.9)

    _arrow(ax, (0.218, 0.57), (0.232, 0.57), color="#1e40af", lw=2.1)
    _arrow(ax, (0.423, 0.66), (0.440, 0.76), color="#475569", lw=2.0)
    _arrow(ax, (0.423, 0.46), (0.440, 0.32), color="#059669", lw=2.0)
    _arrow(ax, (0.768, 0.76), (0.782, 0.66), color="#475569", lw=2.0)
    _arrow(ax, (0.768, 0.32), (0.782, 0.46), color="#dc2626", lw=2.0)

    ax.text(0.5, 0.035,
            "Siêu tham số ($\\alpha_0, \\tau$) chọn bằng kiểm định chéo theo trường: chọn trên hai trường, chấm trên hai trường còn lại",
            ha="center", va="center", fontsize=9.8, style="italic", color="#334155")

    fig.tight_layout(pad=0.22)
    fig.savefig(OUT / "hybrid_pipeline.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_lebesgue_concept():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=300)

    ax1.set_xlim(0, 256)
    ax1.set_ylim(256, 0)
    ax1.set_facecolor("#f1f5f9")
    ax1.set_aspect("equal")
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title("(a) Đa giác mái nhà & điểm neo góc 90° $x^*$",
                  fontsize=11.0, fontweight="bold", pad=8)

    b1 = np.array([[145, 70], [220, 70], [220, 145], [145, 145]])
    b2 = np.array([[36, 42], [115, 42], [115, 95], [36, 95]])
    b3 = np.array([[50, 155], [130, 155], [130, 225], [50, 225]])
    for b in (b1, b2, b3):
        ax1.add_patch(Polygon(b, closed=True, facecolor="#f59e0b", alpha=0.45,
                              edgecolor="#b45309", linewidth=2.0))

    ax1.scatter([128], [128], s=85, c="#2563eb", marker="+", linewidths=2.5, zorder=5,
                label="Tâm ảnh $c$ = (128, 128)")
    ax1.scatter([145], [145], s=110, c="#dc2626", marker="*", zorder=6,
                label="Điểm neo góc 90° $x^*$ = (145, 145)")
    ax1.plot([128, 145], [128, 145], "--", color="#2563eb", lw=1.6, zorder=4)
    ax1.text(119, 118, "$c$", color="#1d4ed8", fontsize=11, fontweight="bold")
    ax1.text(151, 161, "$x^*$ (90°)", color="#b91c1c", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=9.0, framealpha=0.92)

    ax2.set_xlim(0, 256)
    ax2.set_ylim(256, 0)
    ax2.set_facecolor("#f8fafc")
    ax2.set_aspect("equal")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title("(b) Lưới cực 3 × 8 quanh $x^*$ (24 ô $U_{k,j}$)",
                  fontsize=11.0, fontweight="bold", pad=8)

    for b in (b1, b2, b3):
        ax2.add_patch(Polygon(b, closed=True, facecolor="#fbbf24", alpha=0.35,
                              edgecolor="#d97706", linewidth=1.4))

    cx, cy = 145.0, 145.0
    R = 82.0
    n_r, n_t = 3, 8
    colors = ["#ef4444", "#f97316", "#eab308"]
    for k in range(n_r, 0, -1):
        rk = R * k / n_r
        ax2.add_patch(Circle((cx, cy), rk, facecolor=colors[k - 1], alpha=0.10,
                             edgecolor="#0f766e", linewidth=1.8, linestyle="--"))
        rk_mid = R * (k - 0.45) / n_r
        ax2.text(cx + rk_mid * 0.36, cy - rk_mid * 0.90, f"Vành {k}", fontsize=8.4,
                 color="#0f766e", fontweight="bold", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.8))

    for j in range(n_t):
        th = 2.0 * math.pi * j / n_t
        x1 = cx + R * math.cos(th)
        y1 = cy - R * math.sin(th)
        ax2.plot([cx, x1], [cy, y1], color="#0f766e", lw=1.2, alpha=0.85)
        tx = cx + (R + 14) * math.cos(th + math.pi / n_t)
        ty = cy - (R + 14) * math.sin(th + math.pi / n_t)
        ax2.text(tx, ty, f"$j={j+1}$", fontsize=9.0, color="#334155", ha="center", va="center")

    ax2.scatter([cx], [cy], s=110, c="#dc2626", marker="*", zorder=6)
    ax2.text(128, 246, r"$w_{k,j}(x^*) = \int_\Omega f_{x^*}(x)\,\chi_{B \cap U_{k,j}(x^*)}(x)\,dm(x)$",
             ha="center", va="center", fontsize=9.4, fontweight="bold", color="#0f172a",
             bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#cbd5e1"))

    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "lebesgue_ring_sector_concept.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw_overall_arch()
    draw_hybrid_pipeline()
    draw_lebesgue_concept()
    print("Generated 3 readable PNG diagrams in", OUT)
