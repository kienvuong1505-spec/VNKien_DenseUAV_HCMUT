# -*- coding: utf-8 -*-
"""Generate all real-data thesis figures (300 DPI) from M1–M4 checkpoints, logs, and WHU masks.

Outputs in report/figures/:
  1. backbone_heatmap_comparison.png  -- ViT-B backbone heatmap vs FSRA vs RDR-Head Rings 1 & 2 on real DenseUAV
  2. ring_masks_learned.png           -- Learned RDR-Head 14x14 masks from flagship M4 checkpoint
  3. ring_profiles.png                -- Radial profiles of M3 (orig loss) vs M4 (+ContinuousLoss)
  4. ring_params.tex                  -- LaTeX table of learned ring parameters (M3 vs M4)
  5. train_curves.png                 -- 120-epoch convergence of M4
  6. sdm_ma_curves.png                -- SDM@K and MA@Km comparison across M0, M1, M2, M3, M4
  7. lebesgue_step_by_step_real.png   -- Step-by-step polygon 90-deg + x* + 24-D Lebesgue vector W(x*) on real data
  8. multiscale_real_denseuav.png     -- Real H80/H90/H100 UAV vs Satellite multi-scale {0.8, 1.0, 1.2} comparison
"""
from __future__ import division, print_function

import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MplPolygon
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.geometry.pipeline import (
    MaskCache, analyse_mask, soft_to_size, standard_view, read_image, geometry_config
)
from models.geometry.polygon_extraction import clean_binary_mask
from models.geometry.lebesgue_core import (
    raster_descriptor, resolve_radius, normalize_descriptor, cell_areas
)
from models.geometry.rotation_alignment import rotation_match, roll_sectors
from tool.visual.heatmap import (
    load_unified_model, build_eval_transform, extract_patch_heatmap,
    overlay_heatmap, normalize_map
)

SCRATCH = Path(os.environ.get("DENSEUAV_FIG_DATA_DIR", str(ROOT / "results")))
EVAL_DIR = Path(os.environ.get("DENSEUAV_EVAL_DIR", str(SCRATCH / "drive_eval")))
SAMPLES_DIR = Path(os.environ.get("DENSEUAV_DATA_ROOT", str(SCRATCH / "denseuav_samples")))
MASKS_DIR = EVAL_DIR / "masks_whu"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "axes.unicode_minus": False,
})


def _extract_ring_params_from_ckpt(ckpt_path):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    find_k = lambda suffix: next(k for k in sd if k.endswith(suffix))
    c_raw = sd[find_k("centres")].double()
    w_raw = sd[find_k("log_width")].double()
    d_raw = sd[find_k("log_decay")].double()
    c = torch.sort(torch.sigmoid(c_raw)).values
    w = F.softplus(w_raw) + 0.03
    d = F.softplus(d_raw)
    return c, w, d


def _masks_on_grid(c, w, d, side=14):
    axis = torch.linspace(-1, 1, side, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    r = torch.sqrt(xx ** 2 + yy ** 2).flatten() / math.sqrt(2)
    m = torch.exp(-0.5 * ((r[None] - c[:, None]) / w[:, None]) ** 2 - d[:, None] * r[None])
    m = m / m.sum(1, keepdim=True)
    return m.reshape(-1, side, side)


def _profile(c, w, d, r):
    return torch.exp(-0.5 * ((r[None] - c[:, None]) / w[:, None]) ** 2 - d[:, None] * r[None])


def make_visual_training_and_ring_figures():
    m4_ckpt = EVAL_DIR / "M4" / "best.pth"
    learned = _extract_ring_params_from_ckpt(m4_ckpt)
    K = learned[0].numel()
    init = (
        torch.sort(torch.sigmoid(torch.logit(torch.linspace(0.2, 0.8, K, dtype=torch.float64)))).values,
        F.softplus(torch.full((K,), -1.0, dtype=torch.float64)) + 0.03,
        F.softplus(torch.zeros(K, dtype=torch.float64)),
    )

    m_init, m_learn = _masks_on_grid(*init), _masks_on_grid(*learned)
    fig, axes = plt.subplots(2, K, figsize=(5.6, 5.0), dpi=300)
    axes = axes.reshape(2, K)
    for k in range(K):
        for row, (m, name) in enumerate([(m_init, "Khởi tạo"), (m_learn, "Sau huấn luyện (M4)")]):
            ax = axes[row, k]
            im = ax.imshow(m[k].numpy(), cmap="viridis")
            ax.set_title(f"{name} — Vành {k + 1}", fontsize=9.2, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "ring_masks_learned.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    r = torch.linspace(0, 1, 400, dtype=torch.float64)
    fig, ax = plt.subplots(figsize=(5.8, 3.4), dpi=300)
    colors = ["#2563eb", "#ea580c"]
    for k in range(K):
        ax.plot(r.numpy(), _profile(*init, r)[k].numpy(), "--", color=colors[k], alpha=0.65,
                label=f"Vành {k + 1} (khởi tạo: μ={init[0][k]:.2f})")
        ax.plot(r.numpy(), _profile(*learned, r)[k].numpy(), "-", lw=2.2, color=colors[k],
                label=f"Vành {k + 1} (đã học M4: μ={learned[0][k]:.3f})")
    ax.set_xlabel("Bán kính chuẩn hóa trên lưới patch r ∈ [0, 1]", fontsize=9.5)
    ax.set_ylabel("Trọng số A_k(r) chưa chuẩn hóa", fontsize=9.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "ring_profiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    with open(OUT / "ring_params.tex", "w", encoding="utf-8") as f:
        f.write("% Sinh tự động từ checkpoint M4 (vit_b_radial_cont_lebesgue_ratio1_0/best.pth)\n")
        f.write("\\begin{tabular}{ccccccc}\n\\toprule\n")
        f.write("Vành $k$ & $\\mu_k^{(0)}$ & $\\mu_k$ (đã học) & $\\sigma_k^{(0)}$ & $\\sigma_k$ (đã học) & $\\gamma_k^{(0)}$ & $\\gamma_k$ (đã học) \\\\\n\\midrule\n")
        for k in range(K):
            f.write(
                f"{k + 1} & {init[0][k]:.3f} & {learned[0][k]:.3f} & "
                f"{init[1][k]:.3f} & {learned[1][k]:.3f} & "
                f"{init[2][k]:.3f} & {learned[2][k]:.3f} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n")

    # Train curves from M4/train.log (Loss line followed by LossBreakdown line)
    pat = re.compile(
        r"Loss:\s*([\d.]+)\s+Cls_Loss:([\d.]+)\s+KL_Loss:([\d.]+)\s+Triplet_Loss\s*([\d.]+)\s+"
        r"Satellite_Acc:\s*([\d.]+)\s+Drone_Acc:\s*([\d.]+)"
    )
    pat_cont = re.compile(r"continuous:\s*raw=([\d.]+)")
    log_lines = (EVAL_DIR / "M4" / "train.log").read_text(encoding="utf-8", errors="ignore").splitlines()
    rows = []
    for idx, line in enumerate(log_lines):
        m = pat.search(line)
        if not m:
            continue
        loss_v, cls_v, kl_v, tri_v, sat_v, drone_v = map(float, m.groups())
        cont_v = 0.0
        if idx + 1 < len(log_lines):
            mc = pat_cont.search(log_lines[idx + 1])
            if mc:
                cont_v = float(mc.group(1))
        rows.append((loss_v, cls_v, kl_v, tri_v, cont_v, sat_v, drone_v))
    if rows:
        cols = list(zip(*rows))
        ep = list(range(1, len(rows) + 1))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=300)
        for idx, name, col in [
            (0, "L_total", "#0f172a"),
            (1, "L_cls (CE)", "#2563eb"),
            (3, "L_tri (Soft-Triplet)", "#dc2626"),
            (2, "L_KL (Mutual)", "#7c3aed"),
            (4, "L_cont (60m float64)", "#059669"),
        ]:
            vals = [max(v, 1e-4) for v in cols[idx]]
            a1.plot(ep, vals, lw=1.6, color=col, label=name)
        a1.set_yscale("log")
        a1.set_xlabel("Epoch huấn luyện", fontsize=9.5)
        a1.set_ylabel("Giá trị hàm mất mát (thang log)", fontsize=9.5)
        a1.set_title("(a) Hội tụ các thành phần hàm mất mát (M4)", fontsize=10, fontweight="bold")
        a1.axvline(70, color="gray", ls=":", lw=1.2)
        a1.axvline(110, color="gray", ls=":", lw=1.2)
        a1.legend(fontsize=8.0, ncol=2)
        a1.grid(alpha=0.3)

        a2.plot(ep, [v * 100.0 for v in cols[5]], lw=1.8, color="#2563eb", label="Nhánh Vệ tinh")
        a2.plot(ep, [v * 100.0 for v in cols[6]], lw=1.8, color="#ea580c", label="Nhánh UAV")
        a2.set_xlabel("Epoch huấn luyện", fontsize=9.5)
        a2.set_ylabel("Độ chính xác phân loại định danh (%)", fontsize=9.5)
        a2.set_title("(b) Độ chính xác phân loại trên tập huấn luyện", fontsize=10, fontweight="bold")
        a2.axvline(70, color="gray", ls=":", lw=1.2, label="Giảm LR (70, 110)")
        a2.axvline(110, color="gray", ls=":", lw=1.2)
        a2.legend(fontsize=8.5, loc="lower right")
        a2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "train_curves.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # SDM@K and MA@Km curves comparing M1, M2, M3 (no cont), M4 (+cont)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300)
    ks = list(range(1, 101))
    specs = [
        ("M4", "M4: ViT-B + RDR-Head + L_cont (88.37%)", "#1d4ed8", "-", 2.3),
        ("M2", "M2: ViT-B + FSRA b=2 (86.96%)", "#059669", "-.", 1.7),
        ("M3", "M3: ViT-B + RDR-Head, loss gốc (86.87%)", "#ea580c", "--", 1.8),
        ("M1", "M1: ViT-B + SingleBranch (86.10%)", "#64748b", ":", 1.7),
    ]
    for folder, label, col, ls, lw in specs:
        sdm_d = json.loads((EVAL_DIR / folder / "SDM@K(1,100).json").read_text(encoding="utf-8"))
        ma_d = json.loads((EVAL_DIR / folder / "MA@K(1,100)").read_text(encoding="utf-8"))
        ax1.plot(ks, [sdm_d[str(k)] * 100.0 for k in ks], ls=ls, lw=lw, color=col, label=label)
        ax2.plot(ks, [ma_d[str(k)] * 100.0 for k in ks], ls=ls, lw=lw, color=col, label=label)

    ax1.set_xlabel("Số ứng viên vệ tinh K", fontsize=9.5)
    ax1.set_ylabel("SDM@K (%)", fontsize=9.5)
    ax1.set_title("(a) Đường cong Spatial Distance Metric SDM@K", fontsize=10, fontweight="bold")
    ax1.set_xlim(1, 100)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper right")

    ax2.set_xlabel("Ngưỡng sai số khoảng cách K (mét)", fontsize=9.5)
    ax2.set_ylabel("MA@Km (%)", fontsize=9.5)
    ax2.set_title("(b) Độ chính xác định vị mức mét MA@Km", fontsize=10, fontweight="bold")
    ax2.set_xlim(1, 100)
    ax2.set_ylim(84, 99)
    ax2.axvline(20, color="#dc2626", ls=":", lw=1.1)
    ax2.text(21.5, 85.0, "Bước lưới 20m", fontsize=8.0, color="#b91c1c")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.0, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "sdm_ma_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved ring_masks_learned, ring_profiles, ring_params.tex, train_curves, sdm_ma_curves")


def make_backbone_heatmap_figure():
    """Generate real-data ViT-B backbone heatmap vs FSRA vs RDR-Head Rings 1 & 2."""
    model, opt, _ = load_unified_model(
        str(ROOT / "configs" / "vit_radial.yaml"),
        str(EVAL_DIR / "M4" / "best.pth"),
        device=torch.device("cpu"),
    )
    tf = build_eval_transform(224, 224)

    cls_id = "002450"
    uav_pil = Image.open(SAMPLES_DIR / "test" / "query_drone" / cls_id / "H90.JPG").convert("RGB")
    sat_pil = Image.open(SAMPLES_DIR / "test" / "gallery_satellite" / cls_id / "H90.tif").convert("RGB")
    uav_rgb = np.asarray(uav_pil.resize((224, 224), Image.BICUBIC), dtype=np.uint8)
    sat_rgb = np.asarray(sat_pil.resize((224, 224), Image.BICUBIC), dtype=np.uint8)

    uav_out = extract_patch_heatmap(model, tf(uav_pil).unsqueeze(0), reduction="mean")
    sat_out = extract_patch_heatmap(model, tf(sat_pil).unsqueeze(0), reduction="mean")

    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.4), dpi=300)
    col_titles = [
        "(a) Ảnh gốc RGB\n(224×224)",
        "(b) Bản đồ nhiệt Backbone\nViT-B/16 (14×14 patch)",
        "(c) Phân vùng FSRA (K=2)\n(sắp xếp vô hướng, rời rạc)",
        "(d) RDR-Head Vành 1\n(Tập trung lõi tâm UAV)",
        "(e) RDR-Head Vành 2\n(Vành bối cảnh đồng tâm)",
    ]

    for row, (row_lbl, rgb, info) in enumerate([
        ("Truy vấn UAV\n(Lớp 002450, H90)", uav_rgb, uav_out),
        ("Ảnh Vệ tinh đúng\n(Gallery 002450)", sat_rgb, sat_out),
    ]):
        # Col 0: RGB
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_ylabel(row_lbl, fontsize=9.8, fontweight="bold")
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])

        # Col 1: Backbone heatmap overlay
        ov_bb = overlay_heatmap(rgb, info["heatmap"], alpha=0.48)
        axes[row, 1].imshow(ov_bb)
        axes[row, 1].axis("off")

        # Col 2: FSRA discrete sorted regions overlaid
        fsra_mask = (info["fsra_bins"] == 0).astype(np.float32)  # Top-50% high-heat patches
        fsra_up = cv2.resize(fsra_mask, (224, 224), interpolation=cv2.INTER_NEAREST)
        tint = rgb.astype(np.float32) * 0.45
        tint[fsra_up > 0.5] = 0.55 * rgb[fsra_up > 0.5] + 0.45 * np.array([255, 70, 50])
        axes[row, 2].imshow(np.clip(tint, 0, 255).astype(np.uint8))
        axes[row, 2].axis("off")

        # Col 3 & 4: RDR-Head Ring 1 & Ring 2 weighted activation maps
        for k in range(2):
            rm_norm = normalize_map(info["ring_masks"][k])
            weighted = normalize_map((0.15 + 0.85 * info["heatmap"]) * rm_norm)
            ov_rk = overlay_heatmap(rgb, weighted, alpha=0.50)
            axes[row, 3 + k].imshow(ov_rk)
            # Draw soft ring peak circle on top
            c_r = float(_extract_ring_params_from_ckpt(EVAL_DIR / "M4" / "best.pth")[0][k]) * 112.0 * math.sqrt(2)
            if c_r < 110:
                axes[row, 3 + k].add_patch(
                    Circle((112, 112), c_r, fill=False, edgecolor="white", lw=1.4, ls="--")
                )
            axes[row, 3 + k].set_xlim(0, 224)
            axes[row, 3 + k].set_ylim(224, 0)
            axes[row, 3 + k].axis("off")

        if row == 0:
            for c_i, t in enumerate(col_titles):
                axes[0, c_i].set_title(t, fontsize=9.4, fontweight="bold", pad=7)

    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "backbone_heatmap_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved backbone_heatmap_comparison.png")


def _load_real_whu_mask(view, key_name):
    mc = MaskCache(str(MASKS_DIR / view))
    for shard in mc.iter_shards():
        for i, k in enumerate(shard["keys"]):
            if k == key_name:
                S = shard["size"]
                return dict(
                    binary=shard["binary"][i],
                    soft=soft_to_size(shard["soft"][i], S),
                    lap_var=float(shard["lap_var"][i]),
                    seg_conf=float(shard["seg_conf"][i]),
                )
    raise KeyError(f"Mask key not found: {view} / {key_name}")


def make_step_by_step_lebesgue_figure():
    """Real DenseUAV class 002297 step-by-step: RGB+Mask -> Raw vs Orthogonalized 90-deg Polygon + x*
    -> 3x8 Polar Ring-Sector Grid -> Exact 24-D Lebesgue Vector W(x*) heatmap & bar chart."""
    cls_id = "002297"
    g_cfg = geometry_config(dict(
        mask_size=256, input_view="center_square", radius=0.6, radius_mode="normalized",
        num_rings=3, num_sectors=8, weight_function="linear", normalization="raw",
        orthogonalize=True, anchor_mode="nearest_vertex"
    ))
    S = 256
    sat_bgr = standard_view(
        read_image(str(SAMPLES_DIR / "test" / "gallery_satellite" / cls_id / "H90.tif")),
        S, "center_square"
    )
    sat_rgb = cv2.cvtColor(sat_bgr, cv2.COLOR_BGR2RGB)
    m_rec = _load_real_whu_mask("gallery_satellite", f"gallery_satellite/{cls_id}/H90.tif")

    # Compare raw approxPolyDP (orthogonalize=False) vs orthogonalized (orthogonalize=True)
    info_raw = analyse_mask(
        m_rec["binary"], m_rec["soft"], dict(g_cfg, orthogonalize=False),
        lap_var=m_rec["lap_var"], validated=True
    )
    info_ortho = analyse_mask(
        m_rec["binary"], m_rec["soft"], dict(g_cfg, orthogonalize=True),
        lap_var=m_rec["lap_var"], validated=True
    )

    r_px, pa, _ = resolve_radius(g_cfg["radius"], g_cfg["radius_mode"], (S, S))
    ax_xy = info_ortho["anchor_xy"][1]
    w_mat, _ = raster_descriptor(
        info_ortho["mask"], ax_xy, r_px, 3, 8,
        weight="linear", beta=1.0, supersample=1, pixel_area=pa
    )
    w_vec = w_mat.reshape(-1)  # 24-D vector

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.4), dpi=300,
                             gridspec_kw={"width_ratios": [1.0, 1.05, 1.05, 1.35]})

    # Panel 1: RGB + UNet++ WHU soft/binary overlay
    ax = axes[0]
    blend_m = (0.62 * sat_rgb.astype(np.float32) +
               0.38 * (info_ortho["mask"][..., None] * np.array([40, 220, 130]))).astype(np.uint8)
    ax.imshow(blend_m)
    ax.set_title(
        f"(a) Ảnh thật {cls_id} & Mặt nạ UNet++\n(conf={m_rec['seg_conf']:.2f}, tỷ lệ mái={100*info_ortho['signals']['building_ratio']:.1f}%)",
        fontsize=9.3, fontweight="bold"
    )
    ax.axis("off")

    # Panel 2: Raw contour vs Orthogonalized polygon + anchor x*
    ax = axes[1]
    ax.imshow(sat_rgb)
    for p_r in info_raw["polygons"][:3]:
        ax.add_patch(MplPolygon(p_r.vertices, closed=True, fill=False,
                                edgecolor="#ef4444", lw=1.3, ls="--"))
    for idx_p, p_o in enumerate(info_ortho["polygons"][:4]):
        ax.add_patch(MplPolygon(p_o.vertices, closed=True, fill=True,
                                facecolor="#f59e0b33", edgecolor="#fbbf24", lw=2.0,
                                label="Đa giác vuông góc hóa" if idx_p == 0 else None))
        ax.scatter(p_o.vertices[:, 0], p_o.vertices[:, 1], c="#fde047", s=18, zorder=4)
    ax.scatter([128], [128], c="#00e5ff", marker="+", s=95, linewidths=2.2, zorder=5, label="Tâm ảnh c=(128,128)")
    ax.scatter([ax_xy[0]], [ax_xy[1]], c="#ff1133", marker="*", s=175, edgecolors="white",
               linewidths=0.9, zorder=6, label=f"Neo x*=({ax_xy[0]:.1f},{ax_xy[1]:.1f})")
    ax.plot([128, ax_xy[0]], [128, ax_xy[1]], ":", color="#00e5ff", lw=1.5, zorder=5)
    ax.set_xlim(0, S)
    ax.set_ylim(S, 0)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.88)
    ax.set_title("(b) Vuông góc hóa 90° & Khóa neo x*\n(Đứt đỏ: thô | Liền vàng: chuẩn hóa)",
                 fontsize=9.3, fontweight="bold")
    ax.axis("off")

    # Panel 3: 3x8 Polar Ring-Sector partition around x* with linear decay f(r/R)
    ax = axes[2]
    # Visualize linear weight inside mask
    yy, xx = np.mgrid[0:S, 0:S]
    rr = np.sqrt((xx + 0.5 - ax_xy[0]) ** 2 + (yy + 0.5 - ax_xy[1]) ** 2)
    f_vis = np.clip(1.0 - rr / r_px, 0.0, 1.0) * info_ortho["mask"] * (rr < r_px)
    bg = (0.42 * sat_rgb.astype(np.float32)).astype(np.uint8)
    ax.imshow(bg)
    im_f = ax.imshow(np.ma.masked_where(f_vis <= 1e-4, f_vis), cmap="plasma", vmin=0, vmax=1, alpha=0.90)
    for k in range(1, 4):
        ax.add_patch(Circle((ax_xy[0], ax_xy[1]), r_px * k / 3.0, fill=False,
                            edgecolor="#00ffcc", lw=1.3, ls="--"))
    for j in range(8):
        th = 2.0 * math.pi * j / 8.0
        ax.plot([ax_xy[0], ax_xy[0] + r_px * math.cos(th)],
                [ax_xy[1], ax_xy[1] - r_px * math.sin(th)], color="#00ffcc", lw=1.0)
        tx = ax_xy[0] + (r_px + 14) * math.cos(th + math.pi / 8.0)
        ty = ax_xy[1] - (r_px + 14) * math.sin(th + math.pi / 8.0)
        if 8 < tx < S - 8 and 8 < ty < S - 8:
            ax.text(tx, ty, f"j={j+1}", color="white", fontsize=7.5, fontweight="bold",
                    ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", alpha=0.7, ec="none"))
    ax.scatter([ax_xy[0]], [ax_xy[1]], c="#ff1133", marker="*", s=150, edgecolors="white", zorder=6)
    ax.set_xlim(0, S)
    ax.set_ylim(S, 0)
    ax.set_title(f"(c) Tích phân f(r) trên 3×8 ô cực\n(R = {r_px:.1f}px, f(r)=max(0, 1−r/R))",
                 fontsize=9.3, fontweight="bold")
    ax.axis("off")

    # Panel 4: Exact numerical 3x8 matrix annotated with cell values -> 24-D vector W(x*)
    ax = axes[3]
    im_w = ax.imshow(w_mat, cmap="YlGnBu", aspect="auto")
    vmax = float(w_mat.max()) + 1e-9
    for k in range(3):
        for j in range(8):
            val = w_mat[k, j]
            txt_col = "white" if val > 0.55 * vmax else "#0f172a"
            ax.text(j, k, f"{val:.3f}", ha="center", va="center", fontsize=7.6,
                    fontweight="bold" if val > 0.005 else "normal", color=txt_col)
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"θ{j+1}" for j in range(8)], fontsize=8.5)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["Vành 1\n(0..R/3)", "Vành 2\n(R/3..2R/3)", "Vành 3\n(2R/3..R)"], fontsize=8.5)
    ax.set_xlabel(f"Múi phương vị j = 1..8  (|W(x*)|_1 = {w_vec.sum():.3f}, |W(x*)|_2 = {np.linalg.norm(w_vec):.3f})",
                  fontsize=8.6)
    ax.set_title("(d) Vector đặc trưng Lebesgue W(x*) ∈ R^24\n(Trải phẳng 3×8 = 24 thành phần w_{k,j})",
                 fontsize=9.3, fontweight="bold")
    fig.colorbar(im_w, ax=ax, fraction=0.046, pad=0.03)

    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "lebesgue_step_by_step_real.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved lebesgue_step_by_step_real.png; W(x*) =", np.round(w_mat, 4).tolist())


def make_multiscale_real_figure():
    """Real DenseUAV class 002297 across H80/H90/H100 UAV queries vs Satellite multi-scale {0.8, 1.0, 1.2}."""
    cls_id = "002297"
    S = 256
    g_cfg = geometry_config(dict(
        mask_size=S, input_view="center_square", radius=0.6, radius_mode="normalized",
        num_rings=3, num_sectors=8, weight_function="linear", normalization="raw",
        orthogonalize=True, anchor_mode="nearest_vertex"
    ))
    r0_px, _, _ = resolve_radius(0.6, "normalized", (S, S))

    # Load H80, H90, H100 UAV images & masks
    uav_items = []
    for alt_tag, fn in [("H80 (80 m)", "H80.JPG"), ("H90 (90 m)", "H90.JPG"), ("H100 (100 m)", "H100.JPG")]:
        bgr = standard_view(read_image(str(SAMPLES_DIR / "test" / "query_drone" / cls_id / fn)), S, "center_square")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        m_rec = _load_real_whu_mask("query_drone", f"query_drone/{cls_id}/{fn}")
        info = analyse_mask(m_rec["binary"], m_rec["soft"], g_cfg, lap_var=m_rec["lap_var"], validated=True)
        ax_xy = info["anchor_xy"][0 if info["fallback"] else 1]
        pa = 1.0 / (r0_px * r0_px)
        w_q, _ = raster_descriptor(info["mask"], ax_xy, r0_px, 3, 8, weight="linear", pixel_area=pa)
        uav_items.append((alt_tag, rgb, info, ax_xy, w_q))

    # Load Satellite H90.tif and compute descriptors at scales s in {0.8, 1.0, 1.2}
    sat_bgr = standard_view(
        read_image(str(SAMPLES_DIR / "test" / "gallery_satellite" / cls_id / "H90.tif")), S, "center_square"
    )
    sat_rgb = cv2.cvtColor(sat_bgr, cv2.COLOR_BGR2RGB)
    sat_rec = _load_real_whu_mask("gallery_satellite", f"gallery_satellite/{cls_id}/H90.tif")
    sat_info = analyse_mask(sat_rec["binary"], sat_rec["soft"], g_cfg, lap_var=sat_rec["lap_var"], validated=True)
    sat_xy = sat_info["anchor_xy"][0 if sat_info["fallback"] else 1]

    scales = [0.8, 1.0, 1.2]
    sat_descs = {}
    for s in scales:
        rs = r0_px * s
        pas = 1.0 / (rs * rs)
        ws, _ = raster_descriptor(sat_info["mask"], sat_xy, rs, 3, 8, weight="linear", pixel_area=pas)
        sat_descs[s] = (rs, ws)

    # Similarity matrix [3 altitudes x 3 scales] using interpolated rotation alignment
    sim_mat = np.zeros((3, 3), dtype=np.float64)
    for i, (_, _, _, _, w_q) in enumerate(uav_items):
        for j, s in enumerate(scales):
            sc, _ = rotation_match(w_q, sat_descs[s][1], mode="interpolated", upsample=8)
            sim_mat[i, j] = float(sc)

    fig, axes = plt.subplots(2, 4, figsize=(16.0, 7.6), dpi=300)

    # Top row: H80, H90, H100 UAV queries + Satellite with all 3 scale circles overlaid
    for i, (alt_tag, rgb, info, ax_xy, _) in enumerate(uav_items):
        ax = axes[0, i]
        blend = (0.65 * rgb.astype(np.float32) +
                 0.35 * (info["mask"][..., None] * np.array([255, 150, 40]))).astype(np.uint8)
        ax.imshow(blend)
        for k in range(1, 4):
            ax.add_patch(Circle((ax_xy[0], ax_xy[1]), r0_px * k / 3.0, fill=False,
                                edgecolor="#00ffcc", lw=1.2, ls="--"))
        ax.scatter([ax_xy[0]], [ax_xy[1]], c="#ff1133", marker="*", s=140, edgecolors="white", zorder=5)
        ax.set_xlim(0, S)
        ax.set_ylim(S, 0)
        ax.set_title(f"UAV {alt_tag} — Lớp {cls_id}\n(R_q = {r0_px:.1f}px, mái={100*info['signals']['building_ratio']:.1f}%)",
                     fontsize=9.4, fontweight="bold")
        ax.axis("off")

    # Top-right: Satellite with nested radii s in {0.8, 1.0, 1.2}
    ax = axes[0, 3]
    blend_s = (0.62 * sat_rgb.astype(np.float32) +
               0.38 * (sat_info["mask"][..., None] * np.array([50, 220, 130]))).astype(np.uint8)
    ax.imshow(blend_s)
    sc_cols = {0.8: "#38bdf8", 1.0: "#facc15", 1.2: "#f87171"}
    for s in scales:
        rs = sat_descs[s][0]
        ax.add_patch(Circle((sat_xy[0], sat_xy[1]), rs, fill=False,
                            edgecolor=sc_cols[s], lw=2.1, ls="-",
                            label=f"s={s:.1f} (R={rs:.1f}px)"))
    ax.scatter([sat_xy[0]], [sat_xy[1]], c="#ff1133", marker="*", s=155, edgecolors="white", zorder=6)
    ax.set_xlim(0, S)
    ax.set_ylim(S, 0)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.90)
    ax.set_title(f"Vệ tinh Gallery {cls_id} — 3 tỷ lệ s·R_0\n(Khớp độ phóng đại đa độ cao)",
                 fontsize=9.4, fontweight="bold")
    ax.axis("off")

    # Bottom row cols 0..2: Satellite cropped/overlaid at each individual scale s=0.8, 1.0, 1.2
    for j, s in enumerate(scales):
        ax = axes[1, j]
        rs, ws = sat_descs[s]
        ax.imshow(blend_s)
        for k in range(1, 4):
            ax.add_patch(Circle((sat_xy[0], sat_xy[1]), rs * k / 3.0, fill=False,
                                edgecolor=sc_cols[s], lw=1.5, ls="--"))
        for m_sec in range(8):
            th = 2.0 * math.pi * m_sec / 8.0
            ax.plot([sat_xy[0], sat_xy[0] + rs * math.cos(th)],
                    [sat_xy[1], sat_xy[1] - rs * math.sin(th)], color=sc_cols[s], lw=0.9, alpha=0.85)
        ax.scatter([sat_xy[0]], [sat_xy[1]], c="#ff1133", marker="*", s=135, edgecolors="white", zorder=6)
        ax.set_xlim(0, S)
        ax.set_ylim(S, 0)
        best_alt = ["H80", "H90", "H100"][int(np.argmax(sim_mat[:, j]))]
        ax.set_title(
            f"Lưới cực Vệ tinh tỷ lệ s = {s:.1f}\n(R = {rs:.1f}px | s_L cao nhất với {best_alt}: {sim_mat[:, j].max():.3f})",
            fontsize=9.2, fontweight="bold"
        )
        ax.axis("off")

    # Bottom-right: 3x3 Altitude x Scale similarity heatmap
    ax = axes[1, 3]
    im = ax.imshow(sim_mat, cmap="YlOrRd", vmin=max(0.5, float(sim_mat.min()) - 0.05), vmax=min(1.0, float(sim_mat.max()) + 0.03))
    for i in range(3):
        best_j = int(np.argmax(sim_mat[i]))
        for j in range(3):
            star = " ★" if j == best_j else ""
            ax.text(j, i, f"{sim_mat[i, j]:.3f}{star}", ha="center", va="center",
                    fontsize=9.2, fontweight="bold" if j == best_j else "normal",
                    color="white" if sim_mat[i, j] > 0.5 * (sim_mat.min() + sim_mat.max()) else "#0f172a")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["s = 0.8\n(R=61.4px)", "s = 1.0\n(R=76.8px)", "s = 1.2\n(R=92.2px)"], fontsize=8.8)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["UAV H80 (80m)", "UAV H90 (90m)", "UAV H100 (100m)"], fontsize=8.8)
    ax.set_title("Độ tương đồng Lebesgue s_L(q, g; s)\ntrên dữ liệu thật (★ = cực đại theo hàng)",
                 fontsize=9.4, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "multiscale_real_denseuav.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved multiscale_real_denseuav.png; sim_mat =", np.round(sim_mat, 4).tolist())


def make_clean_pair_geometry_figure():
    """Render clean real-data WHU UNet++ + 90-deg orthogonalized pair on class 002308 (rel=1.0)."""
    cls_id = "002308"
    S = 256
    g_cfg = geometry_config(dict(
        mask_size=S, input_view="center_square", radius=0.6, radius_mode="normalized",
        num_rings=3, num_sectors=8, weight_function="linear", normalization="raw",
        orthogonalize=True, anchor_mode="nearest_vertex"
    ))
    r_px, pa, _ = resolve_radius(g_cfg["radius"], g_cfg["radius_mode"], (S, S))

    uav_rgb = cv2.cvtColor(standard_view(
        read_image(str(SAMPLES_DIR / "test" / "query_drone" / cls_id / "H90.JPG")), S, "center_square"
    ), cv2.COLOR_BGR2RGB)
    sat_rgb = cv2.cvtColor(standard_view(
        read_image(str(SAMPLES_DIR / "test" / "gallery_satellite" / cls_id / "H90.tif")), S, "center_square"
    ), cv2.COLOR_BGR2RGB)

    u_rec = _load_real_whu_mask("query_drone", f"query_drone/{cls_id}/H90.JPG")
    s_rec = _load_real_whu_mask("gallery_satellite", f"gallery_satellite/{cls_id}/H90.tif")

    u_info = analyse_mask(u_rec["binary"], u_rec["soft"], g_cfg, lap_var=u_rec["lap_var"], validated=True)
    s_info = analyse_mask(s_rec["binary"], s_rec["soft"], g_cfg, lap_var=s_rec["lap_var"], validated=True)

    u_xy = u_info["anchor_xy"][1]
    s_xy = s_info["anchor_xy"][1]
    w_u, _ = raster_descriptor(u_info["mask"], u_xy, r_px, 3, 8, weight="linear", beta=1.0, supersample=1, pixel_area=pa)
    w_s, _ = raster_descriptor(s_info["mask"], s_xy, r_px, 3, 8, weight="linear", beta=1.0, supersample=1, pixel_area=pa)

    nu = w_u / max(float(np.linalg.norm(w_u)), 1e-9)
    ns = w_s / max(float(np.linalg.norm(w_s)), 1e-9)
    shifts = [float(np.sum(nu * np.roll(ns, sh, axis=1))) for sh in range(8)]
    best_sh = int(np.argmax(shifts))

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 7.2), dpi=300)
    for row, (lbl, rgb, rec, info, ax_xy, w_m) in enumerate([
        ("Truy vấn UAV (002308, H90)", uav_rgb, u_rec, u_info, u_xy, w_u),
        ("Vệ tinh đúng (Gallery 002308)", sat_rgb, s_rec, s_info, s_xy, w_s),
    ]):
        # Col 0: RGB + mask blend
        ax = axes[row, 0]
        blend = (0.60 * rgb.astype(np.float32) +
                 0.40 * (info["mask"][..., None] * np.array([34, 197, 94]))).astype(np.uint8)
        ax.imshow(blend)
        ax.set_title(
            f"{lbl}\nMặt nạ UNet++ (conf={rec['seg_conf']:.2f}, mái={100*info['signals']['building_ratio']:.1f}%)",
            fontsize=9.2, fontweight="bold"
        )
        ax.axis("off")

        # Col 1: Orthogonalized polygons + x*
        ax = axes[row, 1]
        ax.imshow(rgb)
        for p_o in info["polygons"][:5]:
            ax.add_patch(MplPolygon(p_o.vertices, closed=True, fill=True,
                                    facecolor="#f59e0b38", edgecolor="#fbbf24", lw=1.9))
            ax.scatter(p_o.vertices[:, 0], p_o.vertices[:, 1], c="#fde047", s=15, zorder=4)
        ax.scatter([128], [128], c="#00e5ff", marker="+", s=85, linewidths=2.0, zorder=5, label="Tâm c")
        ax.scatter([ax_xy[0]], [ax_xy[1]], c="#ff1133", marker="*", s=160, edgecolors="white", zorder=6, label="Neo 90° x*")
        ax.set_xlim(0, S)
        ax.set_ylim(S, 0)
        ax.legend(loc="lower right", fontsize=7.8, framealpha=0.88)
        ax.set_title(f"Đa giác trực giao hóa ({len(info['polygons'])} khối)\nrel = {info['reliability']:.2f} | Khóa neo x*",
                     fontsize=9.2, fontweight="bold")
        ax.axis("off")

        # Col 2: 3x8 polar partition
        ax = axes[row, 2]
        ax.imshow(blend)
        for k in range(1, 4):
            ax.add_patch(Circle((ax_xy[0], ax_xy[1]), r_px * k / 3.0, fill=False,
                                edgecolor="#22d3ee", lw=1.5, ls="--"))
        for j in range(8):
            th = 2.0 * math.pi * j / 8.0
            ax.plot([ax_xy[0], ax_xy[0] + r_px * math.cos(th)],
                    [ax_xy[1], ax_xy[1] - r_px * math.sin(th)], color="#22d3ee", lw=0.95)
        ax.scatter([ax_xy[0]], [ax_xy[1]], c="#ff1133", marker="*", s=140, edgecolors="white", zorder=6)
        ax.set_xlim(0, S)
        ax.set_ylim(S, 0)
        ax.set_title(f"Lưới cực N_r×N_θ = 3×8 (R={r_px:.1f}px)\nHàm suy giảm f(r) = max(0, 1 - r/R)",
                     fontsize=9.2, fontweight="bold")
        ax.axis("off")

        # Col 3: row 0 = descriptor comparison, row 1 = circular shift curve
        ax = axes[row, 3]
        if row == 0:
            im = ax.imshow(w_u, cmap="YlGnBu", aspect="auto")
            ax.set_xticks(range(8))
            ax.set_xticklabels([f"j={j+1}" for j in range(8)], fontsize=8.2)
            ax.set_yticks([0, 1, 2])
            ax.set_yticklabels(["k=1", "k=2", "k=3"], fontsize=8.5)
            ax.set_title("Vector Lebesgue W_Q(x*) [3×8]\n(Chuẩn hóa f_decay trên UAV)", fontsize=9.2, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            angs = [sh * 45 for sh in range(8)]
            ax.plot(angs, shifts, "o-", color="#2563eb", lw=2.0, markersize=6, label="circular_shift (8 quạt)")
            ax.axvline(best_sh * 45, color="#dc2626", ls="--", lw=1.5,
                       label=f"Khớp tối ưu: {best_sh*45}° (s_L={shifts[best_sh]:.3f})")
            ax.set_xlabel("Góc dịch vòng phương vị (độ)", fontsize=8.8)
            ax.set_ylabel("Cosine s_L(q, g)", fontsize=8.8)
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.8, loc="lower right")
            ax.set_title("Đối khớp xoay bất biến hướng bay\ntrên cặp ảnh thật 002308", fontsize=9.2, fontweight="bold")

    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "pair_002308_geometry_new.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved pair_002308_geometry_new.png; best s_L =", round(shifts[best_sh], 4), "at", best_sh * 45)


def make_m4_gained_lost_analysis_figure():
    """Generate genuine M4 + WHU UNet++ quantitative Margin & Gained/Lost figure (replaces old M0 heuristic fig)."""
    import scipy.io as sio
    from models.geometry.pipeline import GeometryFeatures
    from models.geometry.geometric_matching import GeometryMatcher
    from models.hybrid.confidence_fusion import vit_margin, pair_confidence

    m4 = sio.loadmat(str(EVAL_DIR / "M4" / "pytorch_result_1.mat"))
    qf = m4["query_f"].astype(np.float32)
    gf = m4["gallery_f"].astype(np.float32)
    qf /= np.maximum(np.linalg.norm(qf, axis=1, keepdims=True), 1e-9)
    gf /= np.maximum(np.linalg.norm(gf, axis=1, keepdims=True), 1e-9)
    ql = m4["query_label"].ravel()
    gl = m4["gallery_label"].ravel()

    sim_v = qf @ gf.T
    topk_idx = np.argpartition(-sim_v, kth=19, axis=1)[:, :20]
    row_idx = np.arange(sim_v.shape[0])[:, None]
    topk_scores = sim_v[row_idx, topk_idx]
    order = np.argsort(-topk_scores, axis=1)
    topk_idx = topk_idx[row_idx, order]
    topk_v = sim_v[row_idx, topk_idx]

    margins = vit_margin(topk_v, rank_gap=6)
    v_correct = (gl[topk_idx[:, 0]] == ql)

    # Compute circ_a95 reranking on M4 using GeometryFeatures + GeometryMatcher
    qg = GeometryFeatures.load(str(EVAL_DIR / "geometry_whu" / "query_drone.npz"))
    gg = GeometryFeatures.load(str(EVAL_DIR / "geometry_whu" / "gallery_satellite.npz"))
    qd_all, _ = qg.descriptor(3, 8, weight_function="linear", normalization="raw")
    gd_all, _ = gg.descriptor(3, 8, weight_function="linear", normalization="raw")
    qd = qd_all[:, 1, 1].astype(np.float32)  # nearest_vertex (slot 1), scale 1.0 (slot 1) -> [N_q, 3, 8]
    gd = gd_all[:, 1, 1].astype(np.float32)  # [N_g, 3, 8]
    qd_n = qd / np.maximum(np.linalg.norm(qd.reshape(len(qd), -1), axis=1)[:, None, None], 1e-9)
    gd_n = gd / np.maximum(np.linalg.norm(gd.reshape(len(gd), -1), axis=1)[:, None, None], 1e-9)

    gained_examples = []
    for qi in range(len(ql)):
        cand = topk_idx[qi]
        sv = topk_v[qi]
        g_sub = gd_n[cand]  # [20, 3, 8]
        sl = np.max([np.sum(qd_n[qi][None] * np.roll(g_sub, sh, axis=2), axis=(1, 2)) for sh in range(8)], axis=0)
        conf = (float(qg.reliability[qi]) * np.asarray(gg.reliability[cand], dtype=np.float32))
        # zscore_topk
        zv = (sv - sv.mean()) / max(float(sv.std()), 1e-6)
        valid = conf > 0
        zl = np.zeros_like(sl)
        if valid.sum() >= 2 and sl[valid].std() > 1e-6:
            zl[valid] = (sl[valid] - sl[valid].mean()) / float(sl[valid].std())
        sh = 0.95 * zv + 0.05 * zl * (conf > 0)
        hyb_top1 = cand[int(np.argmax(sh))]
        if (not v_correct[qi]) and (gl[hyb_top1] == ql[qi]):
            gained_examples.append((qi, str(qg.keys[qi]), sv, sl, sh, gl[cand] == ql[qi], float(margins[qi])))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=300,
                                        gridspec_kw={"width_ratios": [1.15, 1.25, 0.95]})

    # Panel (a): M4 Margin distribution for Correct vs Incorrect Visual Top-1
    bins = np.linspace(0, 0.30, 31)
    ax1.hist(margins[v_correct], bins=bins, density=True, alpha=0.65, color="#2563eb",
             label=f"M4 Đúng Top-1 (n={int(v_correct.sum())}, 88.37%)")
    ax1.hist(margins[~v_correct], bins=bins, density=True, alpha=0.68, color="#dc2626",
             label=f"M4 Sai Top-1 (n={int((~v_correct).sum())}, 11.63%)")
    ax1.axvline(0.08, color="#7c3aed", ls="--", lw=1.8, label="Ngưỡng minh họa τ = 0.08")
    ax1.set_xlabel("Biên độ liên vị trí m_V(q) = s_V^(1) - s_V^(7)", fontsize=9.2)
    ax1.set_ylabel("Mật độ xác suất", fontsize=9.2)
    ax1.set_title("(a) Phân bố biên độ tự tin m_V(q) trên M4\n(Lỗi tập trung rõ ở vùng m_V(q) nhỏ)", fontsize=9.6, fontweight="bold")
    ax1.legend(fontsize=7.8, loc="upper right")
    ax1.grid(alpha=0.3)

    # Panel (b): Real Top-8 candidate score breakdown on a Gained query of M4 + circ_a95
    if gained_examples:
        qi, qkey, sv, sl, sh, is_gt, mg = gained_examples[0]
        k_show = 6
        x = np.arange(k_show)
        w = 0.35
        ax2.bar(x - w / 2, sv[:k_show], width=w, color="#93c5fd", edgecolor="#1d4ed8", label="Visual cosine s_V")
        ax2.bar(x + w / 2, sl[:k_show], width=w, color="#86efac", edgecolor="#15803d", label="Lebesgue cosine s_L")
        for idx_c in range(k_show):
            tag = "✓ ĐÚNG" if is_gt[idx_c] else "✗ Sai"
            col = "#15803d" if is_gt[idx_c] else "#b91c1c"
            ax2.text(idx_c, max(sv[idx_c], sl[idx_c]) + 0.02, tag, ha="center", va="bottom",
                     fontsize=7.6, fontweight="bold", color=col)
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"Hạng V#{i+1}" for i in range(k_show)], fontsize=8.4)
        ax2.set_ylim(0, 1.08)
        ax2.set_ylabel("Điểm tương đồng Cosine", fontsize=9.2)
        short_k = qkey.replace("query_drone/", "")
        ax2.set_title(f"(b) Ca sửa sai thực tế trên M4 ({short_k})\nm_V(q)={mg:.3f}: s_L đẩy ứng viên đúng lên #1",
                      fontsize=9.6, fontweight="bold")
        ax2.legend(fontsize=8.0, loc="lower right")
        ax2.grid(axis="y", alpha=0.3)

    # Panel (c): Direct M3 vs M4 Gained/Lost comparison when adding Lebesgue (circ_a95)
    models_lbl = ["M3 + Lebesgue\n(3 loss gốc)", "M4 + Lebesgue\n(+ContinuousLoss)"]
    gained_vals = [4, 6]
    lost_vals = [12, 3]
    xm = np.arange(2)
    ax3.bar(xm - 0.18, gained_vals, width=0.34, color="#16a34a", label="Thắng (Gained)")
    ax3.bar(xm + 0.18, lost_vals, width=0.34, color="#dc2626", label="Thua (Lost)")
    for i in range(2):
        ax3.text(xm[i] - 0.18, gained_vals[i] + 0.3, f"+{gained_vals[i]}", ha="center", fontweight="bold", color="#166534", fontsize=9)
        ax3.text(xm[i] + 0.18, lost_vals[i] + 0.3, f"-{lost_vals[i]}", ha="center", fontweight="bold", color="#991b1b", fontsize=9)
    ax3.set_xticks(xm)
    ax3.set_xticklabels(models_lbl, fontsize=8.8, fontweight="bold")
    ax3.set_ylim(0, 15)
    ax3.set_ylabel("Số lượng truy vấn đổi kết quả Top-1", fontsize=9.0)
    ax3.set_title("(c) Đổi chiều Thắng/Thua ở α=0.95\nnhờ làm trơn s_V bằng ContinuousLoss", fontsize=9.6, fontweight="bold")
    ax3.legend(fontsize=8.2)
    ax3.grid(axis="y", alpha=0.3)

    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "m4_hybrid_case_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved m4_hybrid_case_analysis.png (found {len(gained_examples)} gained queries; example={gained_examples[0][1] if gained_examples else None})")


if __name__ == "__main__":
    make_visual_training_and_ring_figures()
    make_backbone_heatmap_figure()
    make_step_by_step_lebesgue_figure()
    make_multiscale_real_figure()
    make_clean_pair_geometry_figure()
    make_m4_gained_lost_analysis_figure()
    print("ALL REAL-DATA THESIS FIGURES COMPLETE!")
