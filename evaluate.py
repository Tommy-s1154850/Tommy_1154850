"""
DCGAN 生成結果評估（s1154850 蕭竣）

GAN 沒有「準確率」可以看，所以這裡用一個在真實資料上訓練好的小型 CNN 分類器當作「裁判」，
對生成圖片做量化評估（概念同 Inception Score / FID，但分類器換成適合 28x28 灰階圖的小 CNN，CPU 也跑得動）：

- cls_conf     ：分類器對生成圖的平均最高信心值，越高表示圖越「像某一類」
- class_entropy：生成圖被判成各類別的分布熵 / log(10)，1.0 = 10 類平均分布，越低代表 mode collapse 越嚴重
- IS (classifier Inception Score)：exp(E[KL(p(y|x) || p(y))])，同時看清楚程度與多樣性，最大值 10
- FID (classifier features)：分類器倒數第二層 128 維特徵上，生成圖與真實測試集的 Fréchet 距離，越低越好

注意：這兩個分數是用「各資料集自己的分類器」算的，數值不能直接跨資料集比，
所以每個資料集都會另外算「真實訓練集 vs 真實測試集」當作理想值（基準線）。

另外輸出：
- 每個 epoch 的分數（epoch_metrics.csv）→ 觀察訓練過程
- 生成圖的類別分布、依類別整理的生成圖、信心最低的生成圖（失敗案例）
- latent vector 內插、最近鄰（檢查是不是背下訓練資料）

用法：
    python evaluate.py --dataset mnist   --run results/mnist
    python evaluate.py --dataset fashion --run results/fashion
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
from scipy import linalg

from dcgan_experiments import Generator, load_dataset
import torchvision.datasets as dset

CLASS_NAMES = {
    "mnist": [str(i) for i in range(10)],
    "fashion": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"],
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["mnist", "fashion"])
    p.add_argument("--run", default=None, help="dcgan_experiments.py 的輸出資料夾")
    p.add_argument("--dataroot", default="./data")
    p.add_argument("--n-gen", type=int, default=10000, help="每次評估生成幾張圖")
    p.add_argument("--clf-epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--threads", type=int, default=0)
    return p.parse_args()


# ----------------------------------------------------------------------------
# 「裁判」分類器
# ----------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),   # 16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),  # 4x4
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 16, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, 10)

    def forward(self, x, return_feat=False):
        f = self.features(x)
        out = self.head(f)
        return (out, f) if return_feat else out


def load_test_set(name, root, image_size=32):
    cls = dset.MNIST if name == "mnist" else dset.FashionMNIST
    ds = cls(root=root, train=False, download=True)
    x = ds.data.float().div(255.0).unsqueeze(1)
    x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False, antialias=True)
    return x.clamp(0, 1).sub(0.5).div(0.5), ds.targets.clone()


def train_classifier(dataset, xtr, ytr, xte, yte, epochs, path):
    clf = SmallCNN()
    if os.path.exists(path):
        clf.load_state_dict(torch.load(path))
        clf.eval()
        acc = (predict(clf, xte)[0].argmax(1) == yte).float().mean().item()
        print(f"loaded classifier {path}  test acc={acc:.4f}")
        return clf, acc
    opt = torch.optim.Adam(clf.parameters(), 1e-3)
    g = torch.Generator().manual_seed(0)
    for ep in range(epochs):
        clf.train()
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(clf(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        clf.eval()
        acc = (predict(clf, xte)[0].argmax(1) == yte).float().mean().item()
        print(f"[classifier {dataset}] epoch {ep + 1}/{epochs} test acc={acc:.4f}", flush=True)
    torch.save(clf.state_dict(), path)
    return clf, acc


@torch.no_grad()
def predict(clf, x, bs=1000):
    probs, feats = [], []
    for i in range(0, len(x), bs):
        out, f = clf(x[i:i + bs], return_feat=True)
        probs.append(F.softmax(out, 1))
        feats.append(f)
    return torch.cat(probs), torch.cat(feats)


# ----------------------------------------------------------------------------
# 指標
# ----------------------------------------------------------------------------
def frechet_distance(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    # ReLU 後有些特徵維度恆為 0，共變異矩陣會奇異；對角線加一點點值讓矩陣開根號穩定（pytorch-fid 也這樣處理）
    eps = 1e-6 * np.eye(s1.shape[0])
    s1, s2 = s1 + eps, s2 + eps
    covmean = linalg.sqrtm(s1.dot(s2))  # 新版 scipy 已移除 disp 參數
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def compute_metrics(probs, feats, ref_feats):
    p = probs.numpy().astype(np.float64)
    py = p.mean(0, keepdims=True)
    kl = (p * (np.log(p + 1e-12) - np.log(py + 1e-12))).sum(1)
    hist = np.bincount(p.argmax(1), minlength=10) / len(p)
    ent = -(hist[hist > 0] * np.log(hist[hist > 0])).sum() / np.log(10)
    return dict(
        cls_conf=float(p.max(1).mean()),
        class_entropy=float(ent),
        IS=float(np.exp(kl.mean())),
        FID=frechet_distance(feats.numpy().astype(np.float64), ref_feats),
        min_class_frac=float(hist.min()),
        max_class_frac=float(hist.max()),
    ), hist


@torch.no_grad()
def generate(netG, n, nz, seed, bs=1000):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, n, bs):
        z = torch.randn(min(bs, n - i), nz, 1, 1, generator=g)
        out.append(netG(z))
    return torch.cat(out)


def load_G(path, args_json):
    a = args_json
    netG = Generator(a["nz"], a["ngf"], 1, a["imageSize"])
    netG.load_state_dict(torch.load(path, map_location="cpu"))
    return netG.eval()


# ----------------------------------------------------------------------------
# 圖
# ----------------------------------------------------------------------------
def save_grid(x, path, nrow):
    x = F.interpolate(x, scale_factor=2, mode="nearest")  # 放大 2 倍，README 上比較看得清楚
    vutils.save_image(x, path, normalize=True, value_range=(-1, 1), nrow=nrow, padding=2, pad_value=1.0)


@torch.no_grad()
def interpolation(netG, nz, path, rows=8, steps=10, seed=7):
    """在兩個隨機 z 之間做球面線性內插 (slerp)，觀察 latent space 是否連續。"""
    g = torch.Generator().manual_seed(seed)
    z0, z1 = torch.randn(rows, nz, generator=g), torch.randn(rows, nz, generator=g)
    omega = torch.acos((F.normalize(z0, dim=1) * F.normalize(z1, dim=1)).sum(1).clamp(-1, 1)).unsqueeze(1)
    zs = []
    for t in torch.linspace(0, 1, steps):
        zs.append((torch.sin((1 - t) * omega) * z0 + torch.sin(t * omega) * z1) / torch.sin(omega))
    z = torch.stack(zs, 1).reshape(rows * steps, nz, 1, 1)
    save_grid(netG(z), path, nrow=steps)


def nearest_neighbors(gen, xtr, path, k=3, n=8):
    """每張生成圖找訓練集中 L2 距離最近的 k 張真圖：如果幾乎一模一樣，代表模型在背資料。"""
    q = gen[:n].reshape(n, -1)
    db = xtr.reshape(len(xtr), -1)
    d = torch.cdist(q, db)
    idx = d.topk(k, largest=False).indices
    rows = []
    for i in range(n):
        rows.append(gen[i:i + 1])
        rows.append(xtr[idx[i]])
    save_grid(torch.cat(rows), path, nrow=k + 1)
    return d.min(1).values.mean().item()


def main():
    args = get_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    run = args.run or os.path.join("results", args.dataset)
    with open(os.path.join(run, "train_summary.json")) as f:
        tr = json.load(f)
    targs = tr["args"]
    names = CLASS_NAMES[args.dataset]

    xtr, ytr = load_dataset(args.dataset, args.dataroot, targs["imageSize"])
    xte, yte = load_test_set(args.dataset, args.dataroot, targs["imageSize"])
    os.makedirs("results/classifiers", exist_ok=True)
    clf, clf_acc = train_classifier(args.dataset, xtr, ytr, xte, yte, args.clf_epochs,
                                    f"results/classifiers/classifier_{args.dataset}.pt")
    clf.eval()

    # 基準線：真實測試集 (10000 張) 的分數，FID 參考特徵用真實「訓練」集中隨機 10000 張
    ref_idx = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0))[:10000]
    _, ref_feats = predict(clf, xtr[ref_idx])
    ref_feats = ref_feats.numpy().astype(np.float64)
    p_real, f_real = predict(clf, xte)
    real_m, real_hist = compute_metrics(p_real, f_real, ref_feats)
    print("real test set:", real_m)

    # 逐 epoch 評估
    rows = []
    ckpts = sorted(glob.glob(os.path.join(run, "checkpoints", "netG_epoch_*.pth")))
    for ck in ckpts:
        ep = int(os.path.basename(ck).split("_")[-1].split(".")[0])
        netG = load_G(ck, targs)
        gen = generate(netG, args.n_gen, targs["nz"], args.seed)
        p, f = predict(clf, gen)
        m, _ = compute_metrics(p, f, ref_feats)
        m["epoch"] = ep
        rows.append(m)
        print(f"epoch {ep:3d}: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items() if k != "epoch"), flush=True)
    with open(os.path.join(run, "epoch_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "cls_conf", "class_entropy", "IS", "FID", "min_class_frac", "max_class_frac"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})

    # 最終模型的詳細分析
    netG = load_G(os.path.join(run, "netG_final.pth"), targs)
    gen = generate(netG, args.n_gen, targs["nz"], args.seed)
    p, f = predict(clf, gen)
    final_m, gen_hist = compute_metrics(p, f, ref_feats)
    conf, pred = p.max(1)

    # (a) 類別分布
    fig, ax = plt.subplots(figsize=(8, 3.6))
    xs = np.arange(10)
    ax.bar(xs - 0.2, real_hist, 0.4, label="real test set", color="#9aa5b1")
    ax.bar(xs + 0.2, gen_hist, 0.4, label="DCGAN samples", color="#d9480f")
    ax.axhline(0.1, color="k", lw=0.8, ls="--")
    ax.set_xticks(xs, names, rotation=30 if args.dataset == "fashion" else 0)
    ax.set_ylabel("fraction")
    ax.set_title(f"{args.dataset}: predicted class distribution of {args.n_gen} generated images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(run, "class_histogram.png"), dpi=130)
    plt.close(fig)

    # (b) 依預測類別整理：每類挑信心最高的 10 張
    rows_img = []
    for c in range(10):
        idx = (pred == c).nonzero().squeeze(1)
        idx = idx[conf[idx].argsort(descending=True)][:10]
        imgs = gen[idx]
        if len(imgs) < 10:
            imgs = torch.cat([imgs, -torch.ones(10 - len(imgs), *gen.shape[1:])])
        rows_img.append(imgs)
    save_grid(torch.cat(rows_img), os.path.join(run, "samples_by_class.png"), nrow=10)

    # (c) 失敗案例：分類器最沒把握的 32 張
    worst = conf.argsort()[:32]
    save_grid(gen[worst], os.path.join(run, "least_confident.png"), nrow=8)

    # (d) latent 內插、(e) 最近鄰
    interpolation(netG, targs["nz"], os.path.join(run, "interpolation.png"))
    nn_dist = nearest_neighbors(gen, xtr, os.path.join(run, "nearest_neighbors.png"))
    # 對照：真實測試圖到訓練集的最近距離（判斷 nn_dist 大小的基準）
    real_nn = torch.cdist(xte[:8].reshape(8, -1), xtr.reshape(len(xtr), -1)).min(1).values.mean().item()

    out = dict(dataset=args.dataset, classifier_test_acc=clf_acc, n_generated=args.n_gen,
               real_test=real_m, final=final_m,
               final_class_fraction={names[i]: float(gen_hist[i]) for i in range(10)},
               nn_l2_generated=nn_dist, nn_l2_real_test=real_nn,
               best_epoch_by_FID=min(rows, key=lambda r: r["FID"])["epoch"] if rows else None)
    with open(os.path.join(run, "eval_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
