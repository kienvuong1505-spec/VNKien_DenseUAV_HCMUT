"""Sinh hình cho báo cáo từ checkpoint + train.log đã có (không train lại).

Chạy từ thư mục gốc DenseUAV_unified:
    python report/scripts/make_figures.py

Đầu ra (report/figures/):
    ring_masks_learned.png   -- mặt nạ vành tròn đã học (lưới 14x14) + mặt nạ khởi tạo
    ring_profiles.png        -- trọng số theo bán kính r: khởi tạo vs đã học
    train_curves.png         -- các thành phần loss + độ chính xác phân loại theo epoch
    ring_params.tex          -- bảng tham số vành đã học (để \\input vào LaTeX)
"""
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import os
ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = Path(os.environ.get("DENSEUAV_M4_CKPT_DIR", str(ROOT / "results" / "M4")))
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 10})


def ring_params(centres_raw, log_width, log_decay):
    c = torch.sort(torch.sigmoid(centres_raw)).values
    w = F.softplus(log_width) + 0.03
    b = F.softplus(log_decay)
    return c, w, b


def masks_on_grid(c, w, b, side=14):
    axis = torch.linspace(-1, 1, side, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    r = torch.sqrt(xx ** 2 + yy ** 2).flatten() / math.sqrt(2)
    m = torch.exp(-0.5 * ((r[None] - c[:, None]) / w[:, None]) ** 2 - b[:, None] * r[None])
    m = m / m.sum(1, keepdim=True)
    return m.reshape(-1, side, side)


def profile(c, w, b, r):
    return torch.exp(-0.5 * ((r[None] - c[:, None]) / w[:, None]) ** 2 - b[:, None] * r[None])


# ---------------------------------------------------------------- ring masks
sd = torch.load(CKPT_DIR / "net_119.pth", map_location="cpu", weights_only=False)
if isinstance(sd, dict) and "model" in sd:
    sd = sd["model"]
key = lambda s: next(k for k in sd if k.endswith(s))
learned = ring_params(sd[key("centres")].double(), sd[key("log_width")].double(),
                      sd[key("log_decay")].double())
K = learned[0].numel()
init = ring_params(torch.logit(torch.linspace(0.2, 0.8, K, dtype=torch.float64)),
                   torch.full((K,), -1.0, dtype=torch.float64),
                   torch.zeros(K, dtype=torch.float64))

m_init, m_learn = masks_on_grid(*init), masks_on_grid(*learned)
fig, axes = plt.subplots(2, K, figsize=(2.6 * K, 5.0))
axes = axes.reshape(2, K)
for k in range(K):
    for row, (m, name) in enumerate([(m_init, "Khởi tạo"), (m_learn, "Sau huấn luyện")]):
        ax = axes[row, k]
        im = ax.imshow(m[k].numpy(), cmap="viridis")
        ax.set_title(f"{name} – vành {k + 1}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(OUT / "ring_masks_learned.png", dpi=300)
plt.close(fig)

r = torch.linspace(0, 1, 400, dtype=torch.float64)
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for k in range(K):
    ax.plot(r, profile(*init, r)[k], "--", label=f"Vành {k + 1} (khởi tạo)")
    ax.plot(r, profile(*learned, r)[k], "-", lw=2, label=f"Vành {k + 1} (đã học)")
ax.set_xlabel(r"Bán kính chuẩn hoá $\rho$")
ax.set_ylabel(r"$\tilde m_k(\rho)$ (chưa chuẩn hoá)")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "ring_profiles.png", dpi=300)
plt.close(fig)

with open(OUT / "ring_params.tex", "w", encoding="utf-8") as f:
    f.write("% Sinh tự động bởi report/scripts/make_figures.py từ net_119.pth\n")
    f.write("\\begin{tabular}{ccccccc}\n\\toprule\n")
    f.write("Vành & $\\mu_k^{(0)}$ & $\\mu_k$ & $\\sigma_k^{(0)}$ & $\\sigma_k$ & $\\beta_k^{(0)}$ & $\\beta_k$ \\\\\n\\midrule\n")
    for k in range(K):
        f.write(f"{k + 1} & {init[0][k]:.3f} & {learned[0][k]:.3f} & {init[1][k]:.3f} & "
                f"{learned[1][k]:.3f} & {init[2][k]:.3f} & {learned[2][k]:.3f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
print("ring params (mu, sigma, beta):", [t.tolist() for t in learned])

# ---------------------------------------------------------------- train curves
pat = re.compile(r"Loss: ([\d.]+) Cls_Loss:([\d.]+) KL_Loss:([\d.]+) Triplet_Loss ([\d.]+) "
                 r"Cont_Loss:([\d.]+) Satellite_Acc: ([\d.]+)\s+Drone_Acc: ([\d.]+)")
rows = [tuple(map(float, m.groups())) for m in
        (pat.search(l) for l in (CKPT_DIR / "train.log").read_text(encoding="utf-8", errors="ignore").splitlines())
        if m]
if rows:
    cols = list(zip(*rows))
    ep = range(len(rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    for idx, name in [(0, r"$\mathcal{L}_{total}$"), (1, r"$\mathcal{L}_{cls}$"), (3, r"$\mathcal{L}_{tri}$"),
                      (2, r"$\mathcal{L}_{KL}$"), (4, r"$\mathcal{L}_{cont}$")]:
        a1.plot(ep, cols[idx], label=name)
    a1.set_yscale("log"); a1.set_xlabel("Epoch"); a1.set_ylabel("Giá trị loss (log)")
    a1.axvline(70, color="gray", ls=":"); a1.axvline(110, color="gray", ls=":")
    a1.legend(fontsize=8, ncol=2); a1.grid(alpha=0.3)
    a2.plot(ep, cols[5], label="Vệ tinh"); a2.plot(ep, cols[6], label="UAV")
    a2.set_xlabel("Epoch"); a2.set_ylabel("Độ chính xác phân loại (train)")
    a2.axvline(70, color="gray", ls=":"); a2.axvline(110, color="gray", ls=":")
    a2.legend(fontsize=8); a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "train_curves.png", dpi=300)
    plt.close(fig)
    print(f"parsed {len(rows)} epochs; last:", rows[-1])

# ---------------------------------------------------------------- SDM@K and MA@K curves
import json
m_rdr = json.loads((CKPT_DIR / "metrics_mode_1.json").read_text(encoding="utf-8"))
m_fsra_sdm_path = Path(os.environ.get("DENSEUAV_M0_DIR", str(ROOT / "results" / "baseline_vit_s_fsra_b2"))) / "SDM@K(1,100).json"
m_fsra_sdm = json.loads(m_fsra_sdm_path.read_text(encoding="utf-8")) if m_fsra_sdm_path.exists() else {}
m_fsra_base_path = ROOT / "results" / "baseline_vit_s_fsra_b2" / "metrics.json"
m_fsra_base = json.loads(m_fsra_base_path.read_text(encoding="utf-8")) if m_fsra_base_path.exists() else {}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
ks = list(range(1, 101))
ax1.plot(ks, [m_rdr["sdm"][str(k)] * 100 for k in ks], "-", lw=2.0, color="#1f77b4",
         label="ViT-B + RDR-Head + $\\mathcal{L}_{cont}$ (Đề xuất)")
if m_fsra_sdm:
    ax1.plot(ks, [m_fsra_sdm[str(k)] * 100 for k in ks], "--", lw=1.6, color="#d62728",
             label="ViT-S + FSRA ($K=2$, Baseline)")
ax1.set_xlabel("Số ứng viên vệ tinh $K$")
ax1.set_ylabel("SDM@$K$ (%)")
ax1.set_xlim(1, 100)
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)

ax2.plot(ks, [m_rdr["top1_accuracy_by_metres"][str(k)] * 100 for k in ks], "-", lw=2.0, color="#1f77b4",
         label="ViT-B + RDR-Head + $\\mathcal{L}_{cont}$ (Đề xuất)")
if m_fsra_base:
    pts_x = [5, 10, 20, 50, 100]
    pts_y = [m_fsra_base[f"ma@{x}m"] * 100 for x in pts_x]
    ax2.plot(pts_x, pts_y, "o--", lw=1.6, color="#d62728",
             label="ViT-S + FSRA ($K=2$, Baseline)")
ax2.set_xlabel("Ngưỡng sai số định vị $K$ (mét)")
ax2.set_ylabel("MA@$K$m (%)")
ax2.set_xlim(1, 100)
ax2.set_ylim(75, 100)
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "sdm_ma_curves.png", dpi=300)
plt.close(fig)
print("done ->", OUT)
