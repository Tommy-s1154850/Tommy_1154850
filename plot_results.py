"""
把 MNIST 與 Fashion-MNIST 兩組實驗畫在一起比較（s1154850 蕭竣）

輸出到 results/compare/：
- loss_curves.png        ：Loss_D / Loss_G（移動平均）
- d_outputs.png          ：D(x) 與 D(G(z))，觀察 D 與 G 的拉鋸
- epoch_metrics.png      ：逐 epoch 的 IS、FID、類別熵、分類器信心
- progress_grid.png      ：同一組固定雜訊在不同 epoch 的生成結果
- progress_<dataset>.gif ：生成過程動畫
- summary.csv            ：最終數字總表

用法：python plot_results.py
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

RUNS = {"mnist": "results/mnist", "fashion": "results/fashion"}
LABEL = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}
COLOR = {"mnist": "#1c7ed6", "fashion": "#d9480f"}
OUT = "results/compare"


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def ema(x, a=0.98):
    out, s = np.empty_like(x), x[0]
    for i, v in enumerate(x):
        s = a * s + (1 - a) * v
        out[i] = s
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = {k: v for k, v in RUNS.items() if os.path.exists(os.path.join(v, "metrics.csv"))}
    m = {k: read_csv(os.path.join(v, "metrics.csv")) for k, v in runs.items()}
    ipe = {k: json.load(open(os.path.join(v, "train_summary.json")))["iters_per_epoch"] for k, v in runs.items()}

    # 1. loss
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for ax, key, title in zip(axes, ["loss_D", "loss_G"], ["Discriminator loss", "Generator loss"]):
        for k in runs:
            ep = m[k]["global_iter"] / ipe[k]
            ax.plot(ep, m[k][key], color=COLOR[k], alpha=0.15, lw=0.5)
            ax.plot(ep, ema(m[k][key]), color=COLOR[k], lw=1.8, label=LABEL[k])
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "loss_curves.png"), dpi=130)
    plt.close(fig)

    # 2. D outputs
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, k in zip(axes, runs):
        ep = m[k]["global_iter"] / ipe[k]
        ax.plot(ep, ema(m[k]["D_x"]), label="D(x)  real", color="#2b8a3e", lw=1.8)
        ax.plot(ep, ema(m[k]["D_G_z1"]), label="D(G(z))  fake, before D step", color="#c92a2a", lw=1.8)
        ax.plot(ep, ema(m[k]["D_G_z2"]), label="D(G(z))  fake, after D step", color="#e8590c", lw=1.2, ls="--")
        ax.axhline(0.5, color="k", lw=0.8, ls=":")
        ax.set_title(f"{LABEL[k]}: discriminator outputs")
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "d_outputs.png"), dpi=130)
    plt.close(fig)

    # 3. epoch metrics
    em = {k: read_csv(os.path.join(v, "epoch_metrics.csv")) for k, v in runs.items()
          if os.path.exists(os.path.join(v, "epoch_metrics.csv"))}
    ev = {k: json.load(open(os.path.join(v, "eval_summary.json"))) for k, v in runs.items()
          if os.path.exists(os.path.join(v, "eval_summary.json"))}
    if em:
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
        specs = [("IS", "Inception Score (classifier) ↑"), ("FID", "FID (classifier features) ↓"),
                 ("class_entropy", "class entropy ↑ (1 = uniform)"), ("cls_conf", "classifier confidence ↑")]
        for ax, (key, title) in zip(axes, specs):
            for k in em:
                ax.plot(em[k]["epoch"], em[k][key], "o-", color=COLOR[k], label=LABEL[k], ms=4)
                if k in ev:
                    ax.axhline(ev[k]["real_test"][key], color=COLOR[k], ls="--", lw=1, alpha=0.7)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
            if key == "FID":
                ax.set_yscale("log")
        axes[0].legend(fontsize=8)
        fig.text(0.5, -0.02, "dashed line = same metric on the real test set (ideal value)", ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "epoch_metrics.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

    # 4. 生成過程：固定雜訊前 16 張在第 1/2/3/5/10 epoch 的樣子
    for k, v in runs.items():
        files = sorted(os.listdir(os.path.join(v, "samples")))
        frames = [Image.open(os.path.join(v, "samples", f)).convert("RGB") for f in files]
        labeled = []
        for f, fr in zip(files, frames):
            fr = fr.copy()
            ImageDraw.Draw(fr).rectangle([0, 0, 82, 14], fill="white")
            ImageDraw.Draw(fr).text((3, 2), f"epoch {int(f[11:14])}", fill="black")
            labeled.append(fr.resize((fr.width * 2, fr.height * 2), Image.NEAREST))
        labeled[0].save(os.path.join(OUT, f"progress_{k}.gif"), save_all=True, append_images=labeled[1:] + [labeled[-1]] * 3,
                        duration=600, loop=0)

    pick = [1, 2, 3, 5, 10]
    tiles = []
    for k, v in runs.items():
        row = []
        for e in pick:
            p = os.path.join(v, "samples", f"fake_epoch_{e:03d}.png")
            if os.path.exists(p):
                im = Image.open(p).convert("RGB")
                # 取左上 4x4 = 16 張（每張 32px + 2px padding）
                row.append(im.crop((0, 0, 2 + 4 * 34, 2 + 4 * 34)))
        tiles.append((k, row))
    if tiles and tiles[0][1]:
        tw, th = tiles[0][1][0].size
        s = 2
        W, H = 110 + len(pick) * (tw * s + 10), 30 + len(tiles) * (th * s + 10)
        canvas = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(canvas)
        for j, e in enumerate(pick):
            d.text((110 + j * (tw * s + 10) + tw * s // 2 - 20, 8), f"epoch {e}", fill="black")
        for i, (k, row) in enumerate(tiles):
            d.text((8, 30 + i * (th * s + 10) + th * s // 2), LABEL[k], fill="black")
            for j, im in enumerate(row):
                canvas.paste(im.resize((tw * s, th * s), Image.NEAREST), (110 + j * (tw * s + 10), 30 + i * (th * s + 10)))
        canvas.save(os.path.join(OUT, "progress_grid.png"))

    # 5. 總表
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "set", "IS", "FID", "class_entropy", "cls_conf", "min_class_frac", "max_class_frac",
                    "classifier_test_acc", "train_minutes"])
        for k in runs:
            tr = json.load(open(os.path.join(runs[k], "train_summary.json")))
            if k in ev:
                for name, d in [("real test set", ev[k]["real_test"]), ("DCGAN final", ev[k]["final"])]:
                    w.writerow([LABEL[k], name] + [f"{d[x]:.4f}" for x in
                               ["IS", "FID", "class_entropy", "cls_conf", "min_class_frac", "max_class_frac"]]
                               + [f"{ev[k]['classifier_test_acc']:.4f}", f"{tr['total_minutes']:.1f}"])
    print("saved to", OUT)


if __name__ == "__main__":
    main()
