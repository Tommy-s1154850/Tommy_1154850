"""
DCGAN 實驗腳本（s1154850 蕭竣）

以 PyTorch 官方範例 pytorch/examples/dcgan/main.py（BSD-3-Clause）為基礎改寫。
網路結構、權重初始化、損失函數、優化器設定都和原版相同，修改的地方：

1. --imageSize 32：Generator / Discriminator 各少一層，讓只有 CPU 也能在合理時間內訓練。
   （--imageSize 64 時結構和原版完全一樣。）
2. --dataset mnist | fashion：同一套超參數比較兩個資料集。
3. 每個 iteration 把 Loss_D、Loss_G、D(x)、D(G(z)) 寫進 metrics.csv，方便畫訓練曲線。
4. 每個 epoch 存一張固定雜訊 (fixed noise) 的生成圖與 Generator 權重，之後用 evaluate.py 逐 epoch 評估。
5. 資料一次載入記憶體並固定 seed，結果可重現。

用法：
    python dcgan_experiments.py --dataset mnist   --niter 10 --outf results/mnist
    python dcgan_experiments.py --dataset fashion --niter 10 --outf results/fashion
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.datasets as dset
import torchvision.utils as vutils


# ----------------------------------------------------------------------------
# 參數
# ----------------------------------------------------------------------------
def get_args(argv=None):
    p = argparse.ArgumentParser(description="DCGAN experiments (MNIST vs Fashion-MNIST)")
    p.add_argument("--dataset", required=True, choices=["mnist", "fashion"])
    p.add_argument("--dataroot", default="./data")
    p.add_argument("--imageSize", type=int, default=32, choices=[32, 64])
    p.add_argument("--batchSize", type=int, default=128)
    p.add_argument("--nz", type=int, default=100, help="latent vector z 的維度")
    p.add_argument("--ngf", type=int, default=64)
    p.add_argument("--ndf", type=int, default=64)
    p.add_argument("--niter", type=int, default=10, help="epoch 數")
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--beta1", type=float, default=0.5)
    p.add_argument("--manualSeed", type=int, default=1)
    p.add_argument("--outf", default=None, help="輸出資料夾（預設 results/<dataset>）")
    p.add_argument("--threads", type=int, default=0, help="CPU 執行緒數，0 = PyTorch 預設")
    p.add_argument("--accel", action="store_true", help="使用 GPU：NVIDIA CUDA、AMD ROCm、Apple MPS")
    p.add_argument("--directml", action="store_true", help="Windows + 不支援 ROCm 的 AMD/Intel 顯卡，需先 pip install torch-directml")
    p.add_argument("--max-iters", type=int, default=0, help="每個 epoch 最多跑幾個 iteration（0 = 全部，測試用）")
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args(argv)


# ----------------------------------------------------------------------------
# 資料
# ----------------------------------------------------------------------------
def load_dataset(name, root, image_size):
    """把整個訓練集讀進記憶體，縮放到 image_size，並正規化到 [-1, 1]（對應 Generator 的 Tanh 輸出）。"""
    cls = dset.MNIST if name == "mnist" else dset.FashionMNIST
    ds = cls(root=root, train=True, download=True)
    x = ds.data.float().div(255.0).unsqueeze(1)  # (N,1,28,28), 0~1
    # 原版用 transforms.Resize(imageSize)（雙線性插值），這裡對整批做同樣的事
    x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False, antialias=True)
    x = x.clamp(0, 1).sub(0.5).div(0.5)  # Normalize((0.5,), (0.5,)) -> [-1, 1]
    return x, ds.targets.clone()


# ----------------------------------------------------------------------------
# 模型（與官方範例相同的 DCGAN 設計）
# ----------------------------------------------------------------------------
def weights_init(m):
    """論文建議：卷積權重 ~ N(0, 0.02)，BatchNorm gamma ~ N(1, 0.02)、beta = 0。"""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


class Generator(nn.Module):
    """z (nz x 1 x 1) --ConvTranspose--> 4x4 --> 8x8 --> 16x16 --> 32x32 (--> 64x64)"""

    def __init__(self, nz=100, ngf=64, nc=1, image_size=32):
        super().__init__()
        if image_size == 64:
            layers = [
                nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False), nn.BatchNorm2d(ngf * 8), nn.ReLU(True),       # 4x4
                nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf * 4), nn.ReLU(True),  # 8x8
                nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf * 2), nn.ReLU(True),  # 16x16
                nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf), nn.ReLU(True),          # 32x32
                nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False), nn.Tanh(),                                        # 64x64
            ]
        else:  # 32x32：拿掉一層上採樣
            layers = [
                nn.ConvTranspose2d(nz, ngf * 4, 4, 1, 0, bias=False), nn.BatchNorm2d(ngf * 4), nn.ReLU(True),       # 4x4
                nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf * 2), nn.ReLU(True),  # 8x8
                nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf), nn.ReLU(True),          # 16x16
                nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False), nn.Tanh(),                                        # 32x32
            ]
        self.main = nn.Sequential(*layers)

    def forward(self, z):
        return self.main(z)


class Discriminator(nn.Module):
    """影像 --strided Conv--> ... --> 1 個機率值（是真圖的機率）"""

    def __init__(self, ndf=64, nc=1, image_size=32):
        super().__init__()
        if image_size == 64:
            layers = [
                nn.Conv2d(nc, ndf, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, inplace=True),                                    # 32x32
                nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * 2), nn.LeakyReLU(0.2, inplace=True),      # 16x16
                nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * 4), nn.LeakyReLU(0.2, inplace=True),  # 8x8
                nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * 8), nn.LeakyReLU(0.2, inplace=True),  # 4x4
                nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False), nn.Sigmoid(),
            ]
        else:
            layers = [
                nn.Conv2d(nc, ndf, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, inplace=True),                                    # 16x16
                nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * 2), nn.LeakyReLU(0.2, inplace=True),      # 8x8
                nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * 4), nn.LeakyReLU(0.2, inplace=True),  # 4x4
                nn.Conv2d(ndf * 4, 1, 4, 1, 0, bias=False), nn.Sigmoid(),
            ]
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x).view(-1)


# ----------------------------------------------------------------------------
# 訓練
# ----------------------------------------------------------------------------
def main(argv=None):
    opt = get_args(argv)
    opt.outf = opt.outf or os.path.join("results", opt.dataset)
    os.makedirs(os.path.join(opt.outf, "samples"), exist_ok=True)
    os.makedirs(os.path.join(opt.outf, "checkpoints"), exist_ok=True)
    print(opt)

    random.seed(opt.manualSeed)
    np.random.seed(opt.manualSeed)
    torch.manual_seed(opt.manualSeed)
    if opt.threads > 0:
        torch.set_num_threads(opt.threads)

    if opt.directml:  # Windows 上較舊的 AMD / Intel 顯卡：pip install torch-directml
        import torch_directml
        device = torch_directml.device()
    elif opt.accel and torch.accelerator.is_available():
        # NVIDIA (CUDA)、AMD (ROCm，PyTorch 裡同樣顯示為 cuda)、Apple (MPS) 都走這裡
        device = torch.accelerator.current_accelerator()
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    x_all, _ = load_dataset(opt.dataset, opt.dataroot, opt.imageSize)
    n = x_all.size(0)
    print(f"Loaded {opt.dataset}: {tuple(x_all.shape)}  range=[{x_all.min():.2f}, {x_all.max():.2f}]")

    netG = Generator(opt.nz, opt.ngf, 1, opt.imageSize).to(device)
    netD = Discriminator(opt.ndf, 1, opt.imageSize).to(device)
    netG.apply(weights_init)
    netD.apply(weights_init)
    nparams = lambda m: sum(p.numel() for p in m.parameters())
    print(netG, netD, sep="\n")
    print(f"#params  G={nparams(netG):,}  D={nparams(netD):,}")

    criterion = nn.BCELoss()
    fixed_noise = torch.randn(64, opt.nz, 1, 1, device=device)
    torch.save(fixed_noise.cpu(), os.path.join(opt.outf, "fixed_noise.pt"))
    real_label, fake_label = 1.0, 0.0

    optimizerD = optim.Adam(netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))

    vutils.save_image(x_all[:64], os.path.join(opt.outf, "real_samples.png"), normalize=True, value_range=(-1, 1), nrow=8)

    log_f = open(os.path.join(opt.outf, "metrics.csv"), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["epoch", "iter", "global_iter", "loss_D", "loss_G", "D_x", "D_G_z1", "D_G_z2"])

    g = torch.Generator().manual_seed(opt.manualSeed)  # 控制 shuffle，可重現
    iters_per_epoch = (n + opt.batchSize - 1) // opt.batchSize
    if opt.max_iters:
        iters_per_epoch = min(iters_per_epoch, opt.max_iters)
    epoch_summary = []
    global_iter = 0
    t0 = time.time()

    for epoch in range(opt.niter):
        perm = torch.randperm(n, generator=g)
        sums = np.zeros(5)
        for i in range(iters_per_epoch):
            real = x_all[perm[i * opt.batchSize:(i + 1) * opt.batchSize]].to(device)
            b = real.size(0)

            ############################
            # (1) 更新 D：maximize log(D(x)) + log(1 - D(G(z)))
            ############################
            netD.zero_grad()
            label = torch.full((b,), real_label, device=device)
            output = netD(real)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            noise = torch.randn(b, opt.nz, 1, 1, device=device)
            fake = netG(noise)
            label.fill_(fake_label)
            output = netD(fake.detach())  # detach：這一步不更新 G
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            errD = errD_real + errD_fake
            optimizerD.step()

            ############################
            # (2) 更新 G：maximize log(D(G(z)))（non-saturating loss）
            ############################
            netG.zero_grad()
            label.fill_(real_label)  # 對 G 來說，希望 D 把假圖判成真
            output = netD(fake)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            optimizerG.step()

            row = [errD.item(), errG.item(), D_x, D_G_z1, D_G_z2]
            sums += row
            log.writerow([epoch, i, global_iter] + [f"{v:.5f}" for v in row])
            global_iter += 1
            if i % opt.log_every == 0:
                print("[%d/%d][%d/%d] Loss_D: %.4f Loss_G: %.4f D(x): %.4f D(G(z)): %.4f / %.4f  (%.0fs)"
                      % (epoch, opt.niter, i, iters_per_epoch, *row, time.time() - t0), flush=True)

        log_f.flush()
        # 每個 epoch：固定雜訊的生成圖 + Generator 權重
        netG.eval()
        with torch.no_grad():
            fake = netG(fixed_noise).cpu()
        netG.train()
        vutils.save_image(fake, os.path.join(opt.outf, "samples", f"fake_epoch_{epoch + 1:03d}.png"),
                          normalize=True, value_range=(-1, 1), nrow=8)
        torch.save(netG.state_dict(), os.path.join(opt.outf, "checkpoints", f"netG_epoch_{epoch + 1:03d}.pth"))
        mean = sums / iters_per_epoch
        epoch_summary.append(dict(epoch=epoch + 1, loss_D=mean[0], loss_G=mean[1], D_x=mean[2],
                                  D_G_z1=mean[3], D_G_z2=mean[4], elapsed_sec=time.time() - t0))
        print(f"== epoch {epoch + 1} done: " + ", ".join(f"{k}={v:.4f}" for k, v in epoch_summary[-1].items() if k != "epoch"), flush=True)

    log_f.close()
    torch.save(netG.state_dict(), os.path.join(opt.outf, "netG_final.pth"))
    torch.save(netD.state_dict(), os.path.join(opt.outf, "netD_final.pth"))
    with open(os.path.join(opt.outf, "train_summary.json"), "w") as f:
        json.dump(dict(args=vars(opt), params_G=nparams(netG), params_D=nparams(netD),
                       iters_per_epoch=iters_per_epoch, epochs=epoch_summary,
                       total_minutes=(time.time() - t0) / 60, device=str(device)), f, indent=2)
    print(f"Finished in {(time.time() - t0) / 60:.1f} min -> {opt.outf}")


if __name__ == "__main__":
    main()
