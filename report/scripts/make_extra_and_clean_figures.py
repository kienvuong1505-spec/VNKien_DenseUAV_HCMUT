# -*- coding: utf-8 -*-
"""Generate requested real-data figures and cleaned overall architecture diagram (300 DPI).

Outputs in report/figures/:
  1. head_pooling_comparison_uav.png  -- Real UAV (002450) comparison: Original+14x14 grid, SingleBranch, LPN, FSRA
  2. augmentation_real_denseuav.png   -- Real DenseUAV (002450 UAV & Satellite): Original, RotateAndCrop, RandomAffine, Brightness, RandomErasing
  3. overall_arch.png                 -- Clean inference-focused overall architecture (removed 120-epoch training & GPS sampler, concise annotations)
"""
from __future__ import division, print_function

import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Polygon, Rectangle
import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "axes.unicode_minus": False,
})


def load_real_002450_crops():
    """Extract clean high-res RGB UAV, Satellite, and real M4 FSRA K=2 14x14 mask from backbone_heatmap_comparison.png."""
    bb = np.array(Image.open(FIG_DIR / "backbone_heatmap_comparison.png").convert("RGB"))
    # Exact verified panel bounds:
    # Row 0 (UAV 002450 H90): y = 149..1022
    # Row 1 (SAT 002450 H90): y = 1027..1899
    # Col 0 (RGB):            x = 155..1029
    # Col 2 (FSRA K=2):       x = 1954..2828
    uav_rgb = bb[152:1019, 158:1026].copy()
    sat_rgb = bb[1030:1896, 158:1026].copy()
    fsra_panel = bb[152:1019, 1957:2825].copy()

    # Recover exact 14x14 binary FSRA Top-50% patch mask from col 2 vs col 0
    # In make_real_data_figures.py:
    #   non-top: 0.45 * rgb
    #   top-50%: 0.55 * rgb + 0.45 * [255, 70, 50]
    # So top patches have much higher R channel relative to (0.45 * rgb_R).
    uav_224 = cv2.resize(uav_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    fsra_224 = cv2.resize(fsra_panel, (224, 224), interpolation=cv2.INTER_AREA)
    red_excess = fsra_224[:, :, 0].astype(np.float32) - 0.50 * uav_224[:, :, 0].astype(np.float32)
    fsra_14 = np.zeros((14, 14), dtype=np.float32)
    for r in range(14):
        for c in range(14):
            fsra_14[r, c] = red_excess[r * 16 + 2:(r + 1) * 16 - 2, c * 16 + 2:(c + 1) * 16 - 2].mean()
    # Select exactly top 98 patches (K=2 -> 196 / 2 = 98 patches)
    flat_idx = np.argsort(fsra_14.ravel())[::-1]
    fsra_mask_14 = np.zeros(196, dtype=np.int32)
    fsra_mask_14[flat_idx[:98]] = 1
    fsra_mask_14 = fsra_mask_14.reshape(14, 14)

    return uav_rgb, sat_rgb, fsra_mask_14


# ==============================================================================
# 1. Real UAV Illustration for SingleBranch, LPN, and FSRA before ClassBlock
# ==============================================================================
def make_head_pooling_comparison(uav_rgb, fsra_mask_14):
    uav_224 = cv2.resize(uav_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    uav_f = uav_224.astype(np.float32) / 255.0

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 5.25), dpi=300)
    plt.subplots_adjust(wspace=0.12, bottom=0.17, top=0.77, left=0.02, right=0.98)

    # Helper to draw 14x14 ViT patch grid
    def draw_grid(ax, color="white", alpha=0.35, lw=0.6):
        for i in range(1, 14):
            ax.axhline(i * 16, color=color, alpha=alpha, lw=lw)
            ax.axvline(i * 16, color=color, alpha=alpha, lw=lw)

    # Panel (a): Original UAV + 14x14 patch grid
    ax = axes[0]
    ax.imshow(uav_224)
    draw_grid(ax, color="#f8fafc", alpha=0.55, lw=0.75)
    # Highlight one example 16x16 patch
    ax.add_patch(Rectangle((6 * 16, 6 * 16), 16, 16, fill=False, edgecolor="#facc15", lw=2.0))
    ax.set_title("(a) Ảnh UAV thật & Lưới 14×14\n(196 patch + 1 token CLS)", fontsize=10.0, fontweight="bold", pad=8)
    ax.text(112, 240, "Đầu ra ViT: Z ∈ R^(197×C)\n(ViT-S: C=384 | ViT-B: C=768)",
            ha="center", va="top", fontsize=8.4, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#cbd5e1", lw=1.0))
    ax.set_xlim(0, 224); ax.set_ylim(224, 0); ax.axis("off")

    # Panel (b): SingleBranch (only CLS token -> global representation)
    ax = axes[1]
    overlay_sb = np.clip(uav_f * 0.68 + np.array([0.15, 0.39, 0.92]) * 0.32, 0, 1)
    ax.imshow(overlay_sb)
    ax.add_patch(Rectangle((3, 3), 218, 218, fill=False, edgecolor="#2563eb", lw=3.5))
    ax.text(112, 112, "Chỉ dùng z_cls\n(Toàn ảnh — 1 nhánh)\nBỏ qua 196 patch",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.45", fc="#1d4ed8", ec="white", alpha=0.88, lw=1.4))
    ax.set_title("(b) SingleBranch (N_b = 1)\nChỉ nén token toàn cục CLS", fontsize=10.0, fontweight="bold", pad=8, color="#1e3a8a")
    ax.text(112, 240, "1 ClassBlock → f_0 ∈ R^512\nNhược: Không tách tâm – rìa",
            ha="center", va="top", fontsize=8.4, color="#1e3a8a",
            bbox=dict(boxstyle="round,pad=0.32", fc="#eff6ff", ec="#93c5fd", lw=1.0))
    ax.set_xlim(0, 224); ax.set_ylim(224, 0); ax.axis("off")

    # Panel (c): LPN (Square concentric rings on 14x14 grid, K=3 matching models/Head/LPN.py)
    # In LPN.py: H=W=14, c=7, block=3 -> per = floor(14 / 6) = 2
    # Ring 1: [5:9, 5:9] (4x4 = 16 patches)
    # Ring 2: [3:11, 3:11] \ Ring 1 (48 patches)
    # Ring 3: [0:14, 0:14] \ [3:11, 3:11] (132 patches)
    ax = axes[2]
    lpn_grid = np.full((14, 14), 2, dtype=np.int32)
    lpn_grid[3:11, 3:11] = 1
    lpn_grid[5:9, 5:9] = 0
    lpn_up = cv2.resize(lpn_grid.astype(np.float32), (224, 224), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    lpn_colors = np.array([
        [0.94, 0.27, 0.27],  # Ring 1: Red (inner core)
        [0.96, 0.62, 0.04],  # Ring 2: Amber (middle ring)
        [0.06, 0.65, 0.91],  # Ring 3: Sky blue (outer border)
    ])
    tint_lpn = uav_f * 0.56 + lpn_colors[lpn_up] * 0.44
    ax.imshow(np.clip(tint_lpn, 0, 1))
    draw_grid(ax, color="white", alpha=0.28, lw=0.55)
    # Crisp square boundaries
    ax.add_patch(Rectangle((5 * 16, 5 * 16), 4 * 16, 4 * 16, fill=False, edgecolor="#fef2f2", lw=2.2))
    ax.add_patch(Rectangle((3 * 16, 3 * 16), 8 * 16, 8 * 16, fill=False, edgecolor="#fef3c7", lw=2.2))
    ax.add_patch(Rectangle((1.5, 1.5), 221, 221, fill=False, edgecolor="#e0f2fe", lw=2.2))
    ax.text(112, 112, "Vành 1", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc="#dc2626", ec="none", alpha=0.88))
    ax.text(112, 64, "Vành 2", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.18", fc="#d97706", ec="none", alpha=0.88))
    ax.text(112, 22, "Vành 3 (rìa)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.18", fc="#0284c7", ec="none", alpha=0.88))
    ax.set_title("(c) LPN (K = 3 vành vuông)\nCắt cứng theo khoảng cách Chebyshev", fontsize=10.0, fontweight="bold", pad=8, color="#9a3412")
    ax.text(112, 240, "4 ClassBlock (CLS + 3 vành) → 2048-D\nNhược: Góc vuông lệch khi UAV xoay lẻ",
            ha="center", va="top", fontsize=8.4, color="#9a3412",
            bbox=dict(boxstyle="round,pad=0.32", fc="#fff7ed", ec="#fdba74", lw=1.0))
    ax.set_xlim(0, 224); ax.set_ylim(224, 0); ax.axis("off")

    # Panel (d): FSRA (K=2 sorted activation regions, exact M4 14x14 bins on 002450)
    ax = axes[3]
    fsra_up = cv2.resize(fsra_mask_14.astype(np.float32), (224, 224), interpolation=cv2.INTER_NEAREST) > 0.5
    tint_fsra = np.zeros_like(uav_f)
    # Group 1 (high activation): Coral Red; Group 2 (low activation): Cool Slate/Teal darkened
    tint_fsra[fsra_up] = uav_f[fsra_up] * 0.52 + np.array([0.95, 0.25, 0.22]) * 0.48
    tint_fsra[~fsra_up] = uav_f[~fsra_up] * 0.45 + np.array([0.08, 0.20, 0.35]) * 0.55
    ax.imshow(np.clip(tint_fsra, 0, 1))
    draw_grid(ax, color="white", alpha=0.30, lw=0.55)
    # Legend pills inside top/bottom
    ax.text(112, 18, "■ Nhóm 1: Top-98 patch (h_p cao)", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="#dc2626", ec="white", alpha=0.88, lw=0.8))
    ax.text(112, 206, "■ Nhóm 2: 98 patch còn lại (h_p thấp)", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="#1e3a5f", ec="white", alpha=0.88, lw=0.8))
    ax.set_title("(d) FSRA (K = 2 nhóm ngữ nghĩa)\nSắp xếp theo bản đồ kích hoạt h_p", fontsize=10.0, fontweight="bold", pad=8, color="#991b1b")
    ax.text(112, 240, "3 ClassBlock (CLS + 2 nhóm) → 1536-D\nNhược: Bỏ qua bán kính, dễ gom mái ở mép",
            ha="center", va="top", fontsize=8.4, color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.32", fc="#fef2f2", ec="#fca5a5", lw=1.0))
    ax.set_xlim(0, 224); ax.set_ylim(224, 0); ax.axis("off")

    fig.suptitle("Minh họa cơ chế gộp không gian trước khối nén ClassBlock trên ảnh UAV thực tế (Lớp 002450, H90)",
                 fontsize=11.6, fontweight="bold", y=0.965, color="#0f172a")
    out_path = FIG_DIR / "head_pooling_comparison_uav.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


# ==============================================================================
# 2. Real-Data Augmentation Showcase: RotateAndCrop, RandomAffine, Brightness, RandomErasing
# ==============================================================================
def rotate_and_crop_exact(img_rgb, angle_deg, output_size=(512, 512)):
    """Exact implementation of datasets/queryDataset.py RotateAndCrop.getPosByAngle."""
    h, w, _ = img_rgb.shape
    y_center = h // 2
    x_center = w // 2
    r = min(h, w) // 2
    angle_list = [angle_deg - 45, angle_deg + 45, angle_deg + 135, angle_deg + 225]
    pts = []
    for ang in angle_list:
        x1 = x_center + r * math.cos(ang * math.pi / 180.0)
        y1 = y_center + r * math.sin(ang * math.pi / 180.0)
        pts.append([x1, y1])
    pts_ori = np.float32(pts)
    pts_after = np.float32([
        [0, 0],
        [0, output_size[0]],
        [output_size[0], output_size[1]],
        [output_size[1], 0],
    ])
    M = cv2.getPerspectiveTransform(pts_ori, pts_after)
    return cv2.warpPerspective(img_rgb, M, output_size, flags=cv2.INTER_CUBIC)


def random_affine_exact(img_rgb, angle_deg=35.0, translate=(0.05, -0.04)):
    """Reproduces torchvision.transforms.RandomAffine(180) rotation with black fill corners."""
    h, w = img_rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    M[0, 2] += translate[0] * w
    M[1, 2] += translate[1] * h
    return cv2.warpAffine(img_rgb, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def brightness_jitter_exact(img_rgb, brightness_factor=1.42, contrast_factor=1.08, sat_factor=1.06):
    """Reproduces ColorJitter(brightness=0.5, contrast=0.1, saturation=0.1, hue=0) from make_dataloader.py."""
    pil = Image.fromarray(img_rgb)
    pil = ImageEnhance.Brightness(pil).enhance(brightness_factor)
    pil = ImageEnhance.Contrast(pil).enhance(contrast_factor)
    pil = ImageEnhance.Color(pil).enhance(sat_factor)
    return np.array(pil)


def random_erasing_exact(img_rgb, box_frac=(0.24, 0.42, 0.36, 0.32)):
    """Exact datasets/queryDataset.py RandomErasing (replaces rectangle with per-channel image mean)."""
    out = img_rgb.copy()
    h, w = out.shape[:2]
    mean_rgb = out.mean(axis=(0, 1))
    y1 = int(box_frac[0] * h)
    x1 = int(box_frac[1] * w)
    eh = int(box_frac[2] * h)
    ew = int(box_frac[3] * w)
    out[y1:y1 + eh, x1:x1 + ew, 0] = int(round(mean_rgb[0]))
    out[y1:y1 + eh, x1:x1 + ew, 1] = int(round(mean_rgb[1]))
    out[y1:y1 + eh, x1:x1 + ew, 2] = int(round(mean_rgb[2]))
    return out, (x1, y1, ew, eh)


def make_augmentation_showcase(uav_rgb, sat_rgb):
    # Resize clean copies to 512x512 for crisp rendering
    uav = cv2.resize(uav_rgb, (512, 512), interpolation=cv2.INTER_AREA)
    sat = cv2.resize(sat_rgb, (512, 512), interpolation=cv2.INTER_AREA)

    uav_rot = rotate_and_crop_exact(uav, angle_deg=38, output_size=(512, 512))
    sat_rot = rotate_and_crop_exact(sat, angle_deg=38, output_size=(512, 512))

    uav_aff = random_affine_exact(uav, angle_deg=36, translate=(0.0, 0.0))
    sat_aff = random_affine_exact(sat, angle_deg=-32, translate=(0.0, 0.0))

    uav_bri = brightness_jitter_exact(uav, brightness_factor=1.42, contrast_factor=1.08, sat_factor=1.06)
    sat_bri = brightness_jitter_exact(sat, brightness_factor=0.62, contrast_factor=0.95, sat_factor=0.95)

    uav_era, uav_box = random_erasing_exact(uav, box_frac=(0.22, 0.45, 0.34, 0.30))
    sat_era, sat_box = random_erasing_exact(sat, box_frac=(0.30, 0.18, 0.32, 0.34))

    fig, axes = plt.subplots(2, 5, figsize=(16.2, 7.1), dpi=300)
    plt.subplots_adjust(wspace=0.08, hspace=0.22, left=0.055, right=0.99, top=0.86, bottom=0.04)

    col_titles = [
        "(a) Ảnh gốc RGB\n(Dữ liệu DenseUAV 002450)",
        "(b) Random Rotate\n(RotateAndCrop, θ = 38°)",
        "(c) Random Affine\n(RandomAffine(180))",
        "(d) Brightness / ColorJitter\n(brightness = 0.5)",
        "(e) Random Erasing\n(Xóa vùng màu TB, p = 0.3)",
    ]

    rows_data = [
        ("Nhánh UAV\n(002450, H90)", [
            (uav, None, None),
            (uav_rot, "✓ BẬT (rr=uav)", "#15803d"),
            (uav_aff, "✗ TẮT ở UAV", "#64748b"),
            (uav_bri, "✗ TẮT (giữ phổ màu)", "#b45309"),
            (uav_era, "✗ TẮT ở UAV", "#64748b"),
        ], uav_box),
        ("Nhánh Vệ tinh\n(002450, Gallery)", [
            (sat, None, None),
            (sat_rot, "✗ TẮT ở Vệ tinh", "#64748b"),
            (sat_aff, "✓ BẬT (ra=satellite)", "#15803d"),
            (sat_bri, "✗ TẮT (giữ phổ màu)", "#b45309"),
            (sat_era, "✓ BẬT (re=satellite)", "#15803d"),
        ], sat_box),
    ]

    for r_idx, (row_lbl, items, era_box) in enumerate(rows_data):
        for c_idx, (img, badge, badge_col) in enumerate(items):
            ax = axes[r_idx, c_idx]
            ax.imshow(img)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.5, fontweight="bold", pad=8, color="#0f172a")
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=9.8, fontweight="bold", color="#0f172a", labelpad=8)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.axis("off")

            # Highlight active augmentations with green frame
            if badge and badge.startswith("✓"):
                ax.add_patch(Rectangle((4, 4), 504, 504, fill=False, edgecolor="#16a34a", lw=4.0))
            if c_idx == 4:
                x1, y1, ew, eh = era_box
                ax.add_patch(Rectangle((x1, y1), ew, eh, fill=False, edgecolor="#facc15", lw=1.8, ls="--"))
            if badge:
                ax.text(256, 488, badge, ha="center", va="bottom", fontsize=8.3,
                        fontweight="bold", color="white",
                        bbox=dict(boxstyle="round,pad=0.25", fc=badge_col, ec="white", lw=0.9, alpha=0.92))

    fig.suptitle("Minh họa các phép tăng cường dữ liệu (Data Augmentation) trên cặp ảnh thực tế DenseUAV (Lớp 002450)",
                 fontsize=11.6, fontweight="bold", y=0.96, color="#0f172a")
    out_path = FIG_DIR / "augmentation_real_denseuav.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


# ==============================================================================
# 3. Clean Overall Architecture Diagram (No 120-epoch training, No GPS sampler, Concise text)
# ==============================================================================
def _rbox(ax, x, y, w, h, fc="#ffffff", ec="#334155", lw=1.5, ls="-", r=0.016, z=2):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0.004,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(p)
    return p


def _header_card(ax, x, y, w, h, title, header_fc, body_fc, ec, header_h=0.068, title_fs=9.6, z=3):
    # Main card background
    _rbox(ax, x, y, w, h, fc=body_fc, ec=ec, lw=1.7, r=0.016, z=z)
    # Top colored header band
    hb = FancyBboxPatch((x, y + h - header_h), w, header_h,
                        boxstyle="round,pad=0.004,rounding_size=0.016",
                        facecolor=header_fc, edgecolor=ec, linewidth=1.2, zorder=z + 1)
    ax.add_patch(hb)
    # Square off bottom corners of header
    ax.add_patch(Rectangle((x - 0.003, y + h - header_h - 0.004), w + 0.006, 0.018,
                           facecolor=header_fc, edgecolor="none", zorder=z + 1))
    ax.text(x + w / 2.0, y + h - header_h / 2.0, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color="white", zorder=z + 2)


def _arrow(ax, p1, p2, color="#334155", lw=1.9, ls="-", rad=0.0, z=6):
    arr = FancyArrowPatch(p1, p2,
                          arrowstyle="-|>,head_length=6.8,head_width=4.0",
                          color=color, linewidth=lw, linestyle=ls,
                          connectionstyle=f"arc3,rad={rad}",
                          shrinkA=2, shrinkB=2, zorder=z)
    ax.add_patch(arr)
    return arr


def _draw_patch_icon(ax, x0, y0, size_x, aspect_xy=15.4 / 6.9, z=5):
    """Draw tiny 4x4 ViT blue patch grid icon (visually square)."""
    cx = size_x / 4.0
    cy = cx * aspect_xy
    shades = [
        ["#3b82f6", "#60a5fa", "#93c5fd", "#bfdbfe"],
        ["#60a5fa", "#2563eb", "#60a5fa", "#93c5fd"],
        ["#93c5fd", "#60a5fa", "#1d4ed8", "#60a5fa"],
        ["#bfdbfe", "#93c5fd", "#60a5fa", "#3b82f6"],
    ]
    for r in range(4):
        for c in range(4):
            ax.add_patch(Rectangle((x0 + c * cx, y0 + (3 - r) * cy), cx, cy,
                                   facecolor=shades[r][c], edgecolor="white", lw=0.6, zorder=z))


def draw_clean_overall_arch(uav_rgb, sat_rgb):
    """Clean overall system architecture: NO 120-epoch training box, NO GPS sampler, minimal text."""
    fig, ax = plt.subplots(figsize=(15.4, 6.9), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Group containers: Channel 1 (top) & Channel 2 (bottom)
    # ------------------------------------------------------------------
    _rbox(ax, 0.145, 0.515, 0.625, 0.455, fc="#f8fbff", ec="#3b82f6", lw=1.6, ls="--", r=0.02, z=1)
    ax.text(0.162, 0.946,
            "KÊNH 1 — MẠNG THỊ GIÁC SIAMESE (ViT-B/16 + RDR-Head)",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color="#1d4ed8", zorder=2)

    _rbox(ax, 0.145, 0.035, 0.625, 0.435, fc="#f3fdf8", ec="#10b981", lw=1.6, ls="--", r=0.02, z=1)
    ax.text(0.162, 0.445,
            "KÊNH 2 — BỘ MÔ TẢ HÌNH HỌC TÍCH PHÂN LEBESGUE",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color="#047857", zorder=2)

    # ------------------------------------------------------------------
    # Left column: Real UAV & Satellite Inputs (NO GPS sampler!)
    # ------------------------------------------------------------------
    uav_thumb = cv2.resize(uav_rgb, (160, 160), interpolation=cv2.INTER_AREA)
    sat_thumb = cv2.resize(sat_rgb, (160, 160), interpolation=cv2.INTER_AREA)

    # UAV thumbnail block
    ax.text(0.068, 0.855, "Ảnh truy vấn UAV", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#0f172a", zorder=4)
    ax.imshow(uav_thumb, extent=[0.024, 0.112, 0.640, 0.822], aspect="auto", zorder=3)
    ax.add_patch(Rectangle((0.024, 0.640), 0.088, 0.182, fill=False, edgecolor="#1e40af", lw=1.8, zorder=4))
    ax.text(0.068, 0.608, "224 × 224", ha="center", va="center", fontsize=8.4, color="#334155")

    # Satellite thumbnail block
    ax.text(0.068, 0.435, "Gallery Vệ tinh", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#0f172a", zorder=4)
    ax.imshow(sat_thumb, extent=[0.024, 0.112, 0.220, 0.402], aspect="auto", zorder=3)
    ax.add_patch(Rectangle((0.024, 0.220), 0.088, 0.182, fill=False, edgecolor="#047857", lw=1.8, zorder=4))
    ax.text(0.068, 0.188, "18,198 ảnh", ha="center", va="center", fontsize=8.4, color="#334155")

    # ------------------------------------------------------------------
    # Channel 1 modules (concise!)
    # ------------------------------------------------------------------
    # Siamese ViT-B/16 (UAV top, Sat bottom)
    ASP = 15.4 / 6.9
    _rbox(ax, 0.168, 0.770, 0.165, 0.132, fc="#e0edff", ec="#2563eb", lw=1.7, r=0.014, z=3)
    _draw_patch_icon(ax, 0.180, 0.796, 0.035, aspect_xy=ASP, z=4)
    ax.text(0.273, 0.858, "ViT-B/16 (UAV)", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#1e3a8a", zorder=4)
    ax.text(0.273, 0.808, "CLS + 14×14 patch\nC = 768", ha="center", va="center",
            fontsize=8.1, color="#334155", linespacing=1.25, zorder=4)

    _rbox(ax, 0.168, 0.558, 0.165, 0.132, fc="#e0edff", ec="#2563eb", lw=1.7, r=0.014, z=3)
    _draw_patch_icon(ax, 0.180, 0.584, 0.035, aspect_xy=ASP, z=4)
    ax.text(0.273, 0.646, "ViT-B/16 (Vệ tinh)", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#1e3a8a", zorder=4)
    ax.text(0.273, 0.596, "CLS + 14×14 patch\nC = 768", ha="center", va="center",
            fontsize=8.1, color="#334155", linespacing=1.25, zorder=4)

    # Double arrow shared weights
    ax.annotate("", xy=(0.242, 0.764), xytext=(0.242, 0.696),
                arrowprops=dict(arrowstyle="<->", color="#2563eb", lw=1.8), zorder=5)
    ax.text(0.252, 0.730, "Chia sẻ trọng số", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color="#1d4ed8", zorder=5)

    # RDR-Head card
    _header_card(ax, 0.362, 0.558, 0.162, 0.344, "RDR-Head (b = 2)",
                 header_fc="#c2410c", body_fc="#fff7ed", ec="#ea580c", header_h=0.062, title_fs=9.5)
    # Visually true circular concentric orange rings
    cx_r, cy_r = 0.443, 0.742
    for rx, fc_r, ec_r, ls_r, lw_r, zr in [
        (0.035, "#fed7aa", "#ea580c", "--", 1.2, 4),
        (0.024, "#fdba74", "#ea580c", "-", 1.3, 5),
        (0.013, "#f97316", "#9a3412", "-", 1.2, 6),
        (0.004, "#7c2d12", "none", "-", 0.0, 7),
    ]:
        ax.add_patch(Ellipse((cx_r, cy_r), width=2 * rx, height=2 * rx * ASP,
                             facecolor=fc_r, edgecolor=ec_r, lw=lw_r, ls=ls_r, zorder=zr))
    ax.text(0.443, 0.612, "2 vành tròn mềm + CLS\nĐặc trưng 1536-D",
            ha="center", va="center", fontsize=8.4, color="#7c2d12", linespacing=1.35, zorder=4)

    # Visual Retrieval card
    _header_card(ax, 0.554, 0.558, 0.192, 0.344, "Truy hồi Visual",
                 header_fc="#6d28d9", body_fc="#faf5ff", ec="#7c3aed", header_h=0.062, title_fs=9.5)
    # Vector bar icons
    bar_x0, bar_w = 0.602, 0.128
    bar_cols_q = ["#1d4ed8", "#3b82f6", "#60a5fa", "#2563eb", "#93c5fd", "#1e40af", "#3b82f6", "#60a5fa"]
    bar_cols_g = ["#0f766e", "#14b8a6", "#5eead4", "#0d9488", "#99f6e4", "#115e59", "#2dd4bf", "#0d9488"]
    ax.text(0.576, 0.790, "f_V(q)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1e3a8a", zorder=4)
    ax.text(0.576, 0.742, "f_V(g)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0f766e", zorder=4)
    cw = bar_w / len(bar_cols_q)
    for idx_b, (cq, cg) in enumerate(zip(bar_cols_q, bar_cols_g)):
        ax.add_patch(Rectangle((bar_x0 + idx_b * cw, 0.774), cw, 0.032, fc=cq, ec="white", lw=0.6, zorder=4))
        ax.add_patch(Rectangle((bar_x0 + idx_b * cw, 0.726), cw, 0.032, fc=cg, ec="white", lw=0.6, zorder=4))
    ax.text(0.650, 0.635, "Cosine s_V(q, g)\nLọc Top-20 ứng viên\nBiên m_V(q) = s_V^(1) - s_V^(7)",
            ha="center", va="center", fontsize=8.3, color="#4c1d95", linespacing=1.38, zorder=4)

    # ------------------------------------------------------------------
    # Channel 2 modules (concise!)
    # ------------------------------------------------------------------
    # Step 1: Building Mask
    _header_card(ax, 0.168, 0.068, 0.242, 0.340, "1. Tạo mặt nạ công trình",
                 header_fc="#047857", body_fc="#ffffff", ec="#059669", header_h=0.060, title_fs=9.4)
    # L-shaped mask icon
    mx, my, ms = 0.192, 0.165, 0.070
    ax.add_patch(Rectangle((mx, my), ms, ms * 1.65, fc="#0f172a", ec="#059669", lw=1.2, zorder=4))
    l_poly = np.array([
        [mx + 0.012, my + 0.018], [mx + 0.036, my + 0.018],
        [mx + 0.036, my + 0.065], [mx + 0.058, my + 0.065],
        [mx + 0.058, my + 0.098], [mx + 0.012, my + 0.098],
    ])
    ax.add_patch(Polygon(l_poly, closed=True, fc="#10b981", ec="none", zorder=5))
    ax.text(0.335, 0.222, "UNet++ (WHU)\n→ Mặt nạ mái B\n& độ tin cậy r(I)",
            ha="center", va="center", fontsize=8.6, color="#064e3b", linespacing=1.40, zorder=4)

    # Step 2: Lebesgue 24-D
    _header_card(ax, 0.456, 0.068, 0.290, 0.340, "2. Tích phân Lebesgue 24-D",
                 header_fc="#047857", body_fc="#ffffff", ec="#059669", header_h=0.060, title_fs=9.4)
    # Polar grid icon (visually true circular)
    px, py, pr = 0.525, 0.248, 0.035
    ax.add_patch(Rectangle((px - 0.025, py - 0.008), 0.026, 0.056, fc="#86efac", ec="#16a34a", alpha=0.65, lw=1.0, zorder=4))
    for k in range(1, 4):
        rk = pr * k / 3.0
        ax.add_patch(Ellipse((px, py), width=2 * rk, height=2 * rk * ASP,
                             fill=False, edgecolor="#047857", lw=1.1, ls="--", zorder=5))
    for j in range(8):
        th = j * math.pi / 4.0
        ax.plot([px, px + pr * math.cos(th)], [py, py + pr * ASP * math.sin(th)],
                color="#047857", lw=0.85, zorder=5)
    ax.add_patch(Ellipse((px, py), width=0.009, height=0.009 * ASP,
                         fc="#dc2626", ec="white", lw=0.7, zorder=6))

    ax.text(0.660, 0.240, "Góc neo 90° x*\nLưới cực 3 × 8\nXoay vòng 360°",
            ha="center", va="center", fontsize=8.5, color="#064e3b", linespacing=1.42, zorder=4)

    # 24-D descriptor bar strip
    vx0, vy0, vw, vh = 0.486, 0.118, 0.232, 0.026
    v_shades = ["#dcfce7", "#86efac", "#22c55e", "#15803d", "#bbf7d0", "#4ade80", "#16a34a", "#dcfce7",
                "#86efac", "#16a34a", "#22c55e", "#bbf7d0"]
    vcw = vw / len(v_shades)
    for idx_v, col_v in enumerate(v_shades):
        ax.add_patch(Rectangle((vx0 + idx_v * vcw, vy0), vcw, vh, fc=col_v, ec="white", lw=0.5, zorder=4))
    ax.add_patch(Rectangle((vx0, vy0), vw, vh, fill=False, ec="#047857", lw=0.9, zorder=5))
    ax.text(0.602, 0.094, "W(x*) ∈ R^24", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#065f46", zorder=4)

    # ------------------------------------------------------------------
    # Right column: Confidence Fusion & Margin Gate + Top-1 Output
    # ------------------------------------------------------------------
    _header_card(ax, 0.806, 0.365, 0.178, 0.560, "Confidence Fusion\n& Margin Gate",
                 header_fc="#b91c1c", body_fc="#fef2f2", ec="#dc2626", header_h=0.098, title_fs=9.5)

    # Inner box 1: Confident
    _rbox(ax, 0.818, 0.655, 0.154, 0.150, fc="#f8fafc", ec="#64748b", lw=1.2, r=0.012, z=4)
    ax.text(0.895, 0.768, "m_V(q) ≥ τ", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="#0f172a", zorder=5)
    ax.text(0.895, 0.706, "Giữ 100% thứ hạng s_V\n(g_m = 0)", ha="center", va="center",
            fontsize=8.1, color="#334155", linespacing=1.30, zorder=5)

    # Inner box 2: Ambiguous
    _rbox(ax, 0.818, 0.390, 0.154, 0.238, fc="#ffffff", ec="#dc2626", lw=1.3, r=0.012, z=4)
    ax.text(0.895, 0.592, "m_V(q) < τ", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="#991b1b", zorder=5)
    ax.text(0.895, 0.495, "Quality Gate c(q, g)\nα_eff = 1 - (1-α_0) c g_m\n\ns_H = α_eff·s̃_V\n     + (1-α_eff)·s̃_L",
            ha="center", va="center", fontsize=8.0, color="#334155", linespacing=1.32, zorder=5)

    # Top-1 Output box
    _header_card(ax, 0.806, 0.068, 0.178, 0.230, "Định vị Top-1 UAV",
                 header_fc="#0f172a", body_fc="#f8fafc", ec="#0f172a", header_h=0.068, title_fs=9.5)
    ax.text(0.895, 0.148, "Tái xếp hạng Top-20\nR@K, SDM@K, MA@Km",
            ha="center", va="center", fontsize=8.4, color="#1e293b", linespacing=1.40, zorder=4)

    # ------------------------------------------------------------------
    # Clean Arrows
    # ------------------------------------------------------------------
    # UAV -> Channel 1 & Channel 2
    _arrow(ax, (0.114, 0.790), (0.164, 0.835), color="#1e40af", lw=1.9)
    # UAV -> Channel 2 (clean routed path)
    ax.plot([0.114, 0.128, 0.128], [0.680, 0.680, 0.275], color="#047857", lw=1.7, zorder=4)
    _arrow(ax, (0.128, 0.275), (0.164, 0.275), color="#047857", lw=1.7)

    # Sat -> Channel 1 (routed cleanly) & Channel 2
    ax.plot([0.114, 0.136, 0.136], [0.355, 0.355, 0.625], color="#1e40af", lw=1.7, zorder=4)
    _arrow(ax, (0.136, 0.625), (0.164, 0.625), color="#1e40af", lw=1.7)
    _arrow(ax, (0.114, 0.240), (0.164, 0.220), color="#047857", lw=1.9)

    # Inside Channel 1
    _arrow(ax, (0.336, 0.835), (0.358, 0.775), color="#1e40af", lw=1.8)
    _arrow(ax, (0.336, 0.625), (0.358, 0.685), color="#1e40af", lw=1.8)
    _arrow(ax, (0.528, 0.730), (0.550, 0.730), color="#6d28d9", lw=1.9)

    # Top-20 shortlist arrow from Visual to Lebesgue
    _arrow(ax, (0.650, 0.552), (0.650, 0.415), color="#7c3aed", lw=1.9, ls="--")
    ax.text(0.660, 0.490, "Top-20", ha="left", va="center", fontsize=8.4, fontweight="bold", color="#6d28d9",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ddd6fe", lw=0.9), zorder=7)

    # Inside Channel 2
    _arrow(ax, (0.414, 0.238), (0.452, 0.238), color="#047857", lw=2.0)

    # Channel 1 -> Fusion
    ax.plot([0.750, 0.784, 0.784], [0.730, 0.730, 0.730], color="#dc2626", lw=1.9, zorder=5)
    _arrow(ax, (0.750, 0.730), (0.802, 0.730), color="#dc2626", lw=1.9)
    ax.text(0.776, 0.762, "s_V, m_V", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#fecaca", lw=0.8), zorder=7)

    # Channel 2 -> Fusion
    ax.plot([0.750, 0.784, 0.784], [0.238, 0.238, 0.510], color="#059669", lw=1.9, zorder=5)
    _arrow(ax, (0.784, 0.510), (0.802, 0.510), color="#059669", lw=1.9)
    ax.text(0.778, 0.370, "s_L, c", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#047857",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#a7f3d0", lw=0.8), zorder=7)

    # Fusion -> Top-1 Output
    _arrow(ax, (0.895, 0.360), (0.895, 0.304), color="#0f172a", lw=2.2)

    fig.tight_layout(pad=0.2)
    out_path = FIG_DIR / "overall_arch.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    uav_rgb, sat_rgb, fsra_mask_14 = load_real_002450_crops()
    make_head_pooling_comparison(uav_rgb, fsra_mask_14)
    make_augmentation_showcase(uav_rgb, sat_rgb)
    draw_clean_overall_arch(uav_rgb, sat_rgb)
    print("All 3 figures generated successfully.")
