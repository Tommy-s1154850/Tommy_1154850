# DCGAN 影像生成：MNIST vs Fashion-MNIST

**EEB532 Pattern Recognition — Final Project｜Topic 3: Image Generation**
學生：蕭竣（s1154850）｜元智大學

本專題執行並解析 PyTorch 官方的 DCGAN 範例（[pytorch/examples/dcgan](https://github.com/pytorch/examples/tree/main/dcgan)），
在**同一組超參數**下分別用 **MNIST（手寫數字）** 與 **Fashion-MNIST（服飾）** 訓練，
比較兩個資料集的生成難度、訓練過程與失敗模式。因為只有 CPU，模型改成 32×32 版本（其他設定和原版相同）。
GAN 沒有「準確率」可看，所以另外訓練一個小型分類器當「裁判」，算出 Inception Score、FID、類別分布等量化指標。

<p align="center">
  <img src="results/compare/progress_mnist.gif" width="300"> &nbsp;
  <img src="results/compare/progress_fashion.gif" width="300"><br>
  <sub>同一組固定雜訊 z 在第 1 → 10 個 epoch 的生成結果（左：MNIST，右：Fashion-MNIST）</sub>
</p>

**主要結論（10 個 epoch、CPU 約 68 分鐘）**

| | IS ↑（真實測試集） | FID ↓（真實測試集） | 類別熵 ↑ | 分類器信心 ↑ |
|---|---|---|---|---|
| MNIST | **7.58**（9.74） | **62.5**（1.7） | 0.982 | 0.909 |
| Fashion-MNIST | **5.65**（7.90） | **47.1**（0.4） | 0.994 | 0.790 |

- 兩個資料集用完全相同的設定都能訓練成功，大約第 **5 個 epoch** 之後各項指標就趨於平穩。
- **Fashion-MNIST 比較難**：IS 只達到真實資料的 72%（MNIST 為 78%），生成圖被分類器判斷的信心也低很多，紋理與細節（印花、鞋帶、涼鞋鏤空）最容易失真。
- **MNIST 反而有比較明顯的類別不均**：生成的「4」只佔 4.7%、「0」佔 14.0%，是輕微的 mode 偏差；Fashion-MNIST 的十類分布更接近平均。
- 訓練過程**沒有收斂到理論平衡點**（D 輸出 0.5），D 一直略占上風，而且後期出現週期性震盪與一次瞬間崩潰再自我恢復，但生成品質沒有因此變差——**loss 不能代表生成品質**。
- 生成圖和訓練集中最像的圖並不相同，模型沒有在背資料。

---

## 目錄

1. [Repository 內容](#1-repository-內容)
2. [論文與方法理解](#2-論文與方法理解)
3. [原始碼解說（main.py）](#3-原始碼解說mainpy)
4. [我的修改與實驗設計](#4-我的修改與實驗設計)
5. [實驗結果](#5-實驗結果)
6. [分析與討論](#6-分析與討論)
7. [如何執行](#7-如何執行)
8. [參考文獻與致謝](#8-參考文獻與致謝)

---

## 1. Repository 內容

| 路徑 | 說明 |
|---|---|
| `main.py` | PyTorch 官方 DCGAN 範例，**未修改**（BSD-3-Clause，見 [第 8 節](#8-參考文獻與致謝)） |
| `dcgan_experiments.py` | 我的訓練腳本：32×32 版 DCGAN、MNIST / Fashion-MNIST、逐 iteration 記錄、每個 epoch 存圖與權重 |
| `evaluate.py` | 我的評估腳本：裁判分類器、IS / FID / 類別熵、逐 epoch 評估、latent 內插、最近鄰、失敗案例 |
| `plot_results.py` | 把兩個資料集的結果畫在一起比較 |
| `results/mnist/`、`results/fashion/` | 各資料集的輸出：`metrics.csv`（每個 iteration）、`epoch_metrics.csv`、`train_summary.json`、`eval_summary.json`、生成圖、最終模型權重 |
| `results/compare/` | 比較圖與總表 `summary.csv` |
| `results/classifiers/` | 評估用的裁判分類器權重 |
| `logs/` | 完整訓練過程的終端機輸出 |
| `papers/` | 參考論文 |
| `requirements.txt` | Python 套件 |

---

## 2. 論文與方法理解

### 2.1 GAN 的基本想法（Goodfellow et al., 2014）

GAN 由兩個網路互相競爭：

- **Generator G**：輸入一個隨機向量 **z**（latent vector），輸出一張假圖 G(z)。
- **Discriminator D**：輸入一張圖，輸出「這張是真圖」的機率 D(x) ∈ (0, 1)。

兩者玩一個 minimax 遊戲：

$$\min_G \max_D \; V(D,G) = \mathbb{E}_{x\sim p_{data}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1 - D(G(z)))]$$

D 想把真圖判成 1、假圖判成 0；G 想騙過 D。理論上達到平衡時 G 生成的分布等於真實分布，D 處處輸出 0.5。

**Non-saturating loss**：訓練初期 G 很爛，D 很容易判斷，$\log(1-D(G(z)))$ 的梯度幾乎為 0，G 學不動。
因此實作上 G 改成**最大化** $\log D(G(z))$，也就是把假圖的標籤當成「真」來算 BCE（`main.py` 第 254 行）。這是原論文就提出的技巧。

### 2.2 DCGAN 的貢獻（Radford et al., 2015）

原始 GAN 用全連接層，很難訓練。DCGAN 提出一組讓**卷積 GAN 穩定訓練**的架構準則：

| 準則 | 在程式中的對應 |
|---|---|
| 不用 pooling，D 用 **strided convolution** 下採樣、G 用 **transposed convolution**（fractional-strided）上採樣 | `nn.Conv2d(..., 4, 2, 1)`、`nn.ConvTranspose2d(..., 4, 2, 1)` |
| G 與 D 都用 **BatchNorm**（但 G 的輸出層和 D 的輸入層不用） | G 最後一層、D 第一層沒有 `BatchNorm2d` |
| 拿掉全連接隱藏層 | 整個網路都是卷積 |
| G 用 **ReLU**，輸出層用 **Tanh** | `nn.ReLU(True)`…`nn.Tanh()` |
| D 用 **LeakyReLU (0.2)** | `nn.LeakyReLU(0.2)` |
| 權重初始化 N(0, 0.02) | `weights_init()` |
| Adam，lr = 0.0002，β₁ = 0.5（預設 0.9 會震盪） | `optim.Adam(..., lr=0.0002, betas=(0.5, 0.999))` |

論文也展示 latent space 有**連續且有語意**的結構：在兩個 z 之間內插，生成圖會平滑地變化，而不是跳來跳去（本專題第 5.5 節有實驗）。

### 2.3 Latent vector z

z 是從標準常態分布 N(0, I) 取樣的 100 維向量，形狀 `(nz, 1, 1)`，可以把它看成 1×1 大小、100 個通道的「影像」，
G 的第一層 transposed conv 把它放大成 4×4。G 學到的是一個從「簡單分布」到「影像分布」的映射，所以不同的 z 會生成不同的圖。

### 2.4 為什麼 GAN 訓練不穩定

- **兩個網路互相追**：G 的目標隨 D 變化，不是固定的最小化問題，loss 不會像分類一樣穩定下降，**loss 曲線不能直接代表生成品質**。
- **D 太強**：D(G(z)) ≈ 0 時 G 的梯度變很小（non-saturating loss 就是為了減輕這點）。
- **Mode collapse**：G 發現某幾種圖特別容易騙過 D，就只生成那幾種，多樣性下降。本專題用「生成圖的類別分布」來偵測這件事（第 5.3 節）。
- **對超參數敏感**：學習率、β₁、BatchNorm 拿掉都可能讓訓練崩掉，DCGAN 的準則就是在處理這件事。

### 2.5 怎麼評估生成品質

| 指標 | 意義 | 來源 |
|---|---|---|
| Inception Score (IS) | exp(E[KL(p(y\|x) ‖ p(y))])。每張圖要被分類器**很有把握地**分到某一類（清楚），所有圖加起來的類別要**平均**（多樣），最大值 = 類別數 10 | Salimans et al., 2016 |
| FID | 在分類器特徵空間中，把真圖和假圖的特徵各當成高斯分布，算兩者的 Fréchet 距離，越低越好 | Heusel et al., 2017 |

原版 IS / FID 用 ImageNet 上的 Inception-v3，但它不適合 28×28 灰階圖，CPU 也跑不動。
所以我**用各資料集自己的小型 CNN 取代 Inception**（MNIST / Fashion-MNIST 的 GAN 研究常見的做法）。
這樣算出的數值不能和論文中的 IS / FID 直接比，**也不能跨資料集直接比**，所以每個資料集都附上「真實測試集」的分數當作理想值。

---

## 3. 原始碼解說（main.py）

以下行號對應本 repo 的 `main.py`（官方原檔）。

### 3.1 參數與環境（第 16–58 行）

| 參數 | 預設 | 意義 |
|---|---|---|
| `--batchSize` | 64 | 每次更新用幾張圖 |
| `--imageSize` | 64 | 圖片縮放的大小；網路結構寫死成 64×64 |
| `--nz` | 100 | latent vector z 的維度 |
| `--ngf` / `--ndf` | 64 | G / D 的基本通道數，各層通道是它的 1、2、4、8 倍 |
| `--niter` | 25 | epoch 數 |
| `--lr`, `--beta1` | 0.0002, 0.5 | Adam 設定（論文建議值） |
| `--manualSeed` | 隨機 | 隨機種子；不指定的話每次結果不同 |
| `--accel` | False | 有 GPU 時加上才會用 GPU |

`cudnn.benchmark = True`（第 51 行）讓 cuDNN 自動挑最快的卷積演算法。

### 3.2 資料（第 60–108 行）

依 `--dataset` 選資料集。以 MNIST 為例（第 92–99 行）：
`Resize(imageSize)` 把 28×28 放大到 64×64 → `ToTensor()` 轉成 [0, 1] → `Normalize((0.5,), (0.5,))` 變成 **[-1, 1]**。
這一步很重要：G 的最後一層是 **Tanh**，輸出範圍是 [-1, 1]，真圖也必須在同一個範圍，D 才不能靠「數值範圍」就分辨真假。
`nc` 是通道數：MNIST 灰階 = 1，CIFAR-10 / LSUN 彩色 = 3。

### 3.3 權重初始化 `weights_init`（第 117–123 行）

用 `m.__class__.__name__` 判斷層的種類：卷積層權重 ~ N(0, 0.02)；BatchNorm 的 γ ~ N(1, 0.02)、β = 0。
用 `netG.apply(weights_init)`（第 163 行）遞迴套用到每一層。這是 DCGAN 論文的設定。

### 3.4 Generator（第 126–159 行）

```
z: (nz) x 1 x 1
 ConvTranspose2d(nz,    ngf*8, k=4, s=1, p=0) + BN + ReLU  -> (ngf*8) x 4 x 4
 ConvTranspose2d(ngf*8, ngf*4, k=4, s=2, p=1) + BN + ReLU  -> (ngf*4) x 8 x 8
 ConvTranspose2d(ngf*4, ngf*2, k=4, s=2, p=1) + BN + ReLU  -> (ngf*2) x 16 x 16
 ConvTranspose2d(ngf*2, ngf,   k=4, s=2, p=1) + BN + ReLU  -> (ngf)   x 32 x 32
 ConvTranspose2d(ngf,   nc,    k=4, s=2, p=1) + Tanh       -> (nc)    x 64 x 64
```

Transposed conv 輸出大小 = (輸入 − 1) × stride − 2 × padding + kernel。
第一層：(1−1)×1 − 0 + 4 = **4**；之後每層 (n−1)×2 − 2 + 4 = **2n**，所以每層放大一倍、通道減半。
卷積後接 BatchNorm 所以 `bias=False`（BN 的 β 已經有偏移的作用）。
`forward` 裡的 `data_parallel` 是多 GPU 用的，單 GPU / CPU 直接呼叫 `self.main`。

### 3.5 Discriminator（第 169–200 行）

和 G 鏡像對稱：每層 `Conv2d(k=4, s=2, p=1)` 讓大小減半、通道加倍，64 → 32 → 16 → 8 → 4，
最後一層 `Conv2d(ndf*8, 1, 4, 1, 0)` 把 4×4 壓成 1×1，再接 **Sigmoid** 得到機率。
第一層不接 BatchNorm（論文準則）；激活用 LeakyReLU(0.2)，讓負值也有梯度，G 才能從 D 得到有用的訊號。
`output.view(-1, 1).squeeze(1)` 把輸出攤平成長度 = batch size 的向量。

### 3.6 損失與優化器（第 209–217 行）

- `nn.BCELoss()`：二元交叉熵，$-[y\log p + (1-y)\log(1-p)]$。標籤 y = 1 時等於 $-\log D(x)$，y = 0 時等於 $-\log(1-D(G(z)))$，正好對應 GAN 目標的兩項。
- `fixed_noise`：一組**固定不變**的 z，每次用它生成圖，才能看出「同一個 z」在訓練過程中怎麼變化。
- G、D 各有自己的 Adam 優化器，分開更新。

### 3.7 訓練迴圈（第 222–277 行）——最重要的部分

每個 batch 做兩步：

**(1) 更新 D：maximize log D(x) + log(1 − D(G(z)))**

```python
netD.zero_grad()
output = netD(real_cpu)                       # 真圖
errD_real = criterion(output, label=1)        # -log D(x)
errD_real.backward()
fake = netG(noise)                            # 假圖
output = netD(fake.detach())                  # detach！
errD_fake = criterion(output, label=0)        # -log(1 - D(G(z)))
errD_fake.backward()                          # 兩次 backward 的梯度會累加
optimizerD.step()
```

`fake.detach()` 把假圖從計算圖切斷，這一步的梯度**只流到 D，不會流到 G**。

**(2) 更新 G：maximize log D(G(z))**

```python
netG.zero_grad()
output = netD(fake)                           # 同一批假圖，這次不 detach，而且 D 剛更新過
errG = criterion(output, label=1)             # 假圖貼「真」標籤 → -log D(G(z))，non-saturating loss
errG.backward()                               # 梯度穿過 D 流回 G
optimizerG.step()                             # 只更新 G 的參數（D 的梯度下一輪會被 zero_grad 清掉）
```

**終端機輸出的意義**：

| 數值 | 意義 | 理想狀態 |
|---|---|---|
| `Loss_D` | errD_real + errD_fake | 不會趨近 0（趨近 0 代表 D 完全贏了，G 學不到東西） |
| `Loss_G` | −log D(G(z)) | 不會一直上升 |
| `D(x)` | D 對真圖的平均輸出 | 剛開始接近 1，之後往 0.5 靠近 |
| `D(G(z))` 第一個 | D 更新**前**對假圖的平均輸出 | 剛開始接近 0，之後往 0.5 靠近 |
| `D(G(z))` 第二個 | D 更新**後**對同一批假圖的輸出 | 通常比第一個小一點（D 剛學會抓這批假圖） |

每 100 個 iteration 存一張真圖與 `fixed_noise` 生成的圖，每個 epoch 結束存 G、D 的權重。

---

## 4. 我的修改與實驗設計

### 4.1 和原版的差異（`dcgan_experiments.py`）

| 項目 | 原版 `main.py` | 本專題 | 原因 |
|---|---|---|---|
| 影像大小 | 64×64（5 層） | **32×32（4 層）**，`--imageSize 64` 可切回原版結構 | 只有 CPU：64×64 每個 epoch 約 19 分鐘，32×32 約 7 分鐘 |
| batch size | 64 | 128 | CPU 上大 batch 效率較好 |
| 資料集 | mnist / cifar10 / lsun … | **mnist / fashion** | 比較不同難度的資料 |
| 隨機種子 | 不指定就隨機 | 固定 1（含資料 shuffle） | 結果可重現 |
| 記錄 | 只印在終端機 | 每個 iteration 寫進 `metrics.csv` | 畫訓練曲線 |
| 存檔 | 每 100 iteration 覆蓋同一張圖 | 每個 epoch 一張圖 + 一份 G 權重 | 觀察生成過程、逐 epoch 評估 |
| 資料載入 | DataLoader 逐張做 transform | 一次讀進記憶體並縮放 | CPU 上快很多，數值等價 |

**不變的部分**：DCGAN 的層設計（strided conv / transposed conv、BN 位置、ReLU / LeakyReLU / Tanh / Sigmoid）、
權重初始化、BCE loss、non-saturating G loss、Adam (lr = 0.0002, β₁ = 0.5)、nz = 100、ngf = ndf = 64、D 與 G 交替更新的順序。

32×32 版本就是把 64×64 版的「4×4 → 8×8 → 16×16 → 32×32 → 64×64」少一層：

```
G: z(100x1x1) -> 256x4x4 -> 128x8x8 -> 64x16x16 -> 1x32x32 (Tanh)        參數 1,066,880
D: 1x32x32 -> 64x16x16 -> 128x8x8 -> 256x4x4 -> 1x1x1 (Sigmoid)          參數   661,248
```

### 4.2 實驗設定

| 設定 | 值 |
|---|---|
| 資料 | MNIST 訓練集 60,000 張；Fashion-MNIST 訓練集 60,000 張（皆 10 類、28×28 灰階，縮放成 32×32） |
| epoch | 10（每個 epoch 469 iterations，共 4,690 次更新） |
| 其他 | batch 128、nz 100、ngf = ndf = 64、Adam lr 0.0002 β₁ 0.5、seed 1 |
| 硬體 | 雲端 CPU，每個實驗只用 1 個執行緒（兩個實驗同時跑） |

**兩個資料集的超參數完全相同**，唯一的變因是資料本身。

### 4.3 評估方法（`evaluate.py`）

1. **裁判分類器**：每個資料集各訓練一個小 CNN（3 層卷積 + 全連接，3 個 epoch）。
2. **逐 epoch 評估**：載入每個 epoch 的 G，用固定 seed 生成 10,000 張圖，算：
   - **IS**（越高越好，最大 10）
   - **FID**（分類器 128 維特徵，參考集是 10,000 張真實訓練圖，越低越好）
   - **類別熵**：生成圖被判成各類的分布熵 ÷ log 10（1 = 十類一樣多；越低 = mode collapse 越嚴重）
   - **分類器信心**：平均最高類別機率（越高 = 越像某一類、越清楚）
3. **基準線**：同樣的指標套在 10,000 張真實測試圖上，當作理想值。
4. **質性分析**：依預測類別整理的生成圖、信心最低的生成圖（失敗案例）、latent 內插、訓練集最近鄰。

---

## 5. 實驗結果

所有數字都來自本 repo 的 `results/`，可用第 7 節的指令重現（固定 seed = 1）。

### 5.1 總表

| 資料集 | 評估對象 | IS ↑ | FID ↓ | 類別熵 ↑ | 分類器信心 ↑ | 最少類別佔比 | 最多類別佔比 |
|---|---|---|---|---|---|---|---|
| MNIST | 真實測試集（理想值） | 9.74 | 1.66 | 0.999 | 0.992 | 8.9% | 11.4% |
| MNIST | **DCGAN（第 10 epoch）** | **7.58** | **62.52** | **0.982** | **0.909** | 4.7%（數字 4） | 14.0%（數字 0） |
| Fashion-MNIST | 真實測試集（理想值） | 7.90 | 0.37 | 1.000 | 0.914 | 9.3% | 10.7% |
| Fashion-MNIST | **DCGAN（第 10 epoch）** | **5.65** | **47.12** | **0.994** | **0.790** | 6.7%（Sandal） | 12.8%（Bag） |

- 評估用 10,000 張生成圖；裁判分類器在真實測試集上的準確率：MNIST **99.05%**、Fashion-MNIST **91.32%**。
- 訓練時間：MNIST 67.9 分鐘、Fashion-MNIST 68.3 分鐘（每個 1 個 CPU 執行緒）。
- 兩個資料集的 FID 用的是不同分類器的特徵，**數值不能互相比較**（詳見 2.5 節）。
- Fashion-MNIST 真實測試集的 IS 只有 7.90，是因為裁判分類器本身也常分不清 T-shirt / Shirt / Pullover / Coat。

### 5.2 訓練過程

**生成圖的演變**（同一組固定雜訊）：

![progress](results/compare/progress_grid.png)

第 1 個 epoch 只有模糊的輪廓，MNIST 是一團團白色筆畫，Fashion-MNIST 出現明顯的**棋盤格紋**（transposed convolution 常見的 checkerboard artifact）；
第 2–3 個 epoch 形狀已經正確；之後主要是在修細節。同一個 z 在整個訓練中大致維持同一個類別（例如 MNIST 右上角一直是 2、Fashion-MNIST 右下角一直是靴子），代表 G 的映射是逐步微調，而不是一直重來。

**逐 epoch 量化指標**（虛線 = 真實測試集的值）：

![epoch metrics](results/compare/epoch_metrics.png)

| epoch | 1 | 2 | 3 | 5 | 7 | 10 |
|---|---|---|---|---|---|---|
| MNIST IS | 4.82 | 5.98 | 6.97 | 7.33 | 7.51 | 7.58 |
| MNIST FID | 449.1 | 226.4 | 106.5 | 78.9 | 69.8 | 62.5 |
| Fashion IS | 3.38 | 4.65 | 4.82 | 5.49 | 5.55 | 5.65 |
| Fashion FID | 261.2 | 122.1 | 93.8 | 52.5 | 54.0 | 47.1 |

前 3–5 個 epoch 進步最快，之後幾乎持平（FID 有小幅上下跳動，例如 MNIST 第 8 epoch 74.4、第 10 epoch 62.5）。

**Loss 與 D 的輸出**：

![loss](results/compare/loss_curves.png)
![D outputs](results/compare/d_outputs.png)

### 5.3 每一類生成得如何

依裁判分類器的判斷把生成圖分類，每一列是一個類別中信心最高的 10 張（上 → 下：0–9 / T-shirt … Ankle boot）：

| MNIST | Fashion-MNIST |
|---|---|
| ![](results/mnist/samples_by_class.png) | ![](results/fashion/samples_by_class.png) |

生成圖的類別分布：

![](results/mnist/class_histogram.png)
![](results/fashion/class_histogram.png)

### 5.4 失敗案例：裁判最沒把握的生成圖

| MNIST | Fashion-MNIST |
|---|---|
| ![](results/mnist/least_confident.png) | ![](results/fashion/least_confident.png) |

MNIST 的失敗案例多是**筆畫斷掉或混合兩個數字**（像 4 又像 9、像 3 又像 5）；
Fashion-MNIST 的失敗案例多是**上衣類的四不像**與**糊掉的涼鞋 / 包包**，輪廓對了但內部紋理是雜訊。

### 5.5 Latent space 內插

每一列是兩個隨機 z 之間做球面內插（slerp）的 10 張圖：

| MNIST | Fashion-MNIST |
|---|---|
| ![](results/mnist/interpolation.png) | ![](results/fashion/interpolation.png) |

變化是**平滑連續**的，例如 MNIST 中 4 慢慢收口變成 9、6 慢慢變成 3、9 經過 5 變成 0；Fashion-MNIST 中長褲變成套頭衫、運動鞋變成長褲。
這和 DCGAN 論文第 6.1 節的觀察一致：G 沒有只是記住一張張圖，而是學到一個連續的 latent space。
不過 Fashion-MNIST 的類別之間差異很大（鞋子 vs 衣服），內插中段常出現不屬於任何類別的過渡圖。

### 5.6 有沒有在背訓練資料？

每列最左邊是生成圖，右邊 3 張是訓練集中像素 L2 距離最近的真圖：

| MNIST | Fashion-MNIST |
|---|---|
| ![](results/mnist/nearest_neighbors.png) | ![](results/fashion/nearest_neighbors.png) |

生成圖和最近鄰長得像但**不一樣**。生成圖到訓練集最近距離的平均：MNIST 8.91、Fashion 8.62；
作為對照，**真實測試圖**到訓練集的最近距離是 6.73、6.08。生成圖離訓練集比真實的新圖還遠，表示模型沒有直接複製訓練資料。

---

## 6. 分析與討論

### 6.1 Fashion-MNIST 為什麼比較難

1. **資訊量**：MNIST 是黑底白色細筆畫，大部分像素是 0；Fashion-MNIST 的物體填滿大半個畫面，有灰階漸層、印花、鞋帶、扣子等紋理。
   32×32、4 層的 G 能畫出正確輪廓，但紋理細節不足，所以分類器信心只有 0.79（真實圖 0.91）。
2. **類間相似**：T-shirt、Shirt、Pullover、Coat 的輪廓很像，G 生成的上衣常常介於兩類之間（5.4 節），連裁判分類器對真圖都只有 91% 準確率。
3. **類內差異大**：同樣是「Bag」，有手提包、側背包、托特包，形狀差很多；涼鞋 (Sandal) 有細帶與鏤空，是最難生成、也是生成數量最少的一類（6.7%）。

### 6.2 MNIST 的輕微 mode 偏差

MNIST 生成圖中「0」太多（14.0%）、「4」太少（4.7%）。從內插圖可以看到 4 和 9 之間是連續過渡的，
G 生成的許多「4」上方是封閉的，比較像 9，被裁判判成 9；而「0」形狀簡單、容易騙過 D，因此偏多。
這是 **mode collapse 的輕微版本**：沒有完全缺類，但分布不平均。Fashion-MNIST 反而比較平均（類別熵 0.994 vs 0.982），
可能是因為 Fashion 各類的外形差異大（鞋 vs 褲 vs 包），D 能分辨「全部生成上衣」這種偏差，G 被迫照顧到每一類。

### 6.3 訓練不穩定的現象

- **沒有到達 0.5 的平衡**：理論上 D(x) 和 D(G(z)) 最後都應該是 0.5，實際上 D(x) 一直在 0.75–0.95、D(G(z)) 在 0.05–0.25，D 始終略占上風。
- **週期性震盪**：D(x) 與 D(G(z)) 呈現「D 慢慢變強 → 突然被 G 追上」的鋸齒狀循環，越到後期振幅越大（d_outputs 圖）。
- **一次瞬間崩潰與恢復**：第 10 個 epoch 前，兩個實驗都有大一百多個 iteration D 幾乎完勝（D(G(z)) ≈ 0.01，Loss_G ≈ 5）。
  接著 MNIST 在第 4,536 次更新時 D 突然把**真圖和假圖都判成 0**（D(x) = 0.000，Loss_D = 16.3），3 步後又變成**全部判成 1**，
  約 15 個 iteration 後才回到正常範圍；Fashion-MNIST 也在差不多的時間點出現 D(G(z)) 從 0.01 跳回 0.2 的轉折。
  這種 D 與 G 互相「過衝」的行為就是 GAN 不穩定的典型例子。
  （兩個實驗用同一個 seed，所以雜訊 z 與 shuffle 順序相同，可能和兩者剛好在差不多的時間發生有關，但只跑一個 seed 無法確認。）
- **Loss 不能代表品質**：這次崩潰前後，生成圖品質沒有變差，第 10 epoch 反而是 FID 最好的時候；
  而 Loss_G 在後期是**上升**的（2.3 → 3.8），如果只看 loss 會誤以為 G 變差了。所以 GAN 要靠固定雜訊的生成圖和 IS / FID 來監控。

### 6.4 DCGAN 設計準則的作用

這次沒有出現完全崩壞（全部生成同一張圖或全黑），我認為主要歸功於 DCGAN 的設計：
BatchNorm 讓 G 的輸出分布穩定、LeakyReLU 讓 D 給 G 的梯度不會消失、Adam 的 β₁ = 0.5 降低動量造成的震盪、
non-saturating loss 讓 G 在 D 很強時（D(G(z)) ≈ 0.01）仍有足夠的梯度可學。

### 6.5 限制

- 每個設定只跑 **1 個 seed**，上面的數字差異（特別是類別比例）可能有隨機成分。
- 只訓練 **10 個 epoch**、32×32，比原版 64×64 / 25 epoch 小；用 GPU 跑原版設定應該會有更好的細節。
- IS / FID 是用**小型分類器**算的，不能和論文中用 Inception-v3 的數值比較，也不能跨資料集比較 FID。
- 最近鄰只用像素 L2 距離，對平移不敏感，只能作為「有沒有直接複製」的粗略檢查。

**未來可以做的**：多跑幾個 seed 取平均；用 GPU 跑 64×64 原版結構與更多 epoch；
加入 label smoothing、拿掉 BatchNorm 等消融實驗觀察穩定性；改成條件式 GAN (cGAN) 指定要生成的類別。

---

## 7. 如何執行

已在 Python 3.13、PyTorch 2.15（CPU）上測試；Windows / macOS / Linux 都可以。

### 7.1 安裝

```bash
git clone https://github.com/<你的帳號>/s1154850.git
cd s1154850
python -m venv .venv
# Windows PowerShell： .venv\Scripts\Activate.ps1
# macOS / Linux：      source .venv/bin/activate
pip install -r requirements.txt
```

（有 NVIDIA 顯卡的話，先到 https://pytorch.org 依指示安裝 CUDA 版的 PyTorch，再裝 requirements.txt。）

### 7.2 執行官方原版（確認環境可以跑）

```bash
python main.py --dataset mnist --dataroot ./data --dry-run            # 只跑 1 個 batch，確認可以執行
python main.py --dataset mnist --dataroot ./data --niter 1 --outf out_original   # 原版跑 1 個 epoch（CPU 約 20 分鐘）
```

第一次執行會自動下載 MNIST 到 `./data`。

### 7.3 重現本專題的實驗

```bash
# 1. 訓練（CPU 每個約 70 分鐘；兩個可以開兩個終端機同時跑）
python dcgan_experiments.py --dataset mnist   --niter 10 --threads 1
python dcgan_experiments.py --dataset fashion --niter 10 --threads 1

# 2. 評估（每個約 5–10 分鐘）
python evaluate.py --dataset mnist
python evaluate.py --dataset fashion

# 3. 畫比較圖
python plot_results.py
```

**用 GPU**：在 `dcgan_experiments.py` 後面加 `--accel`（NVIDIA CUDA 或 Apple MPS 都可以），每個實驗只要幾分鐘。
也可以加 `--imageSize 64` 改用和原版完全相同的 64×64 結構。

**快速測試**（每個 epoch 只跑 20 個 iteration，1 分鐘內跑完）：

```bash
python dcgan_experiments.py --dataset mnist --niter 2 --max-iters 20 --outf results/test
```

### 7.4 主要參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `--dataset` | （必填） | `mnist` 或 `fashion` |
| `--imageSize` | 32 | 32 或 64 |
| `--niter` | 10 | epoch 數 |
| `--batchSize` | 128 | |
| `--nz` | 100 | latent vector 維度 |
| `--ngf` / `--ndf` | 64 | G / D 的基本通道數 |
| `--lr` / `--beta1` | 0.0002 / 0.5 | Adam |
| `--manualSeed` | 1 | 隨機種子 |
| `--accel` | 關 | 使用 GPU / MPS |
| `--threads` | 0 | CPU 執行緒數（0 = 自動） |
| `--max-iters` | 0 | 每個 epoch 最多幾個 iteration（測試用） |
| `--outf` | `results/<dataset>` | 輸出資料夾 |

`results/*/checkpoints/`（每個 epoch 的 G 權重，共約 85 MB）沒有上傳，重新訓練就會產生；
最終模型 `netG_final.pth`、`netD_final.pth` 有附上，可以直接拿來生成圖片。

---

## 8. 參考文獻與致謝

1. A. Radford, L. Metz, S. Chintala. *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.* ICLR 2016. [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)
2. I. Goodfellow et al. *Generative Adversarial Nets.* NeurIPS 2014. [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)
3. T. Salimans et al. *Improved Techniques for Training GANs.* NeurIPS 2016. [arXiv:1606.03498](https://arxiv.org/abs/1606.03498)
4. M. Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS 2017. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)
5. H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* 2017. [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)
6. Y. LeCun et al. *Gradient-Based Learning Applied to Document Recognition.* Proc. IEEE, 1998.

**致謝與授權**

- `main.py` 與 DCGAN 的網路設計來自 [pytorch/examples](https://github.com/pytorch/examples/tree/main/dcgan)，Copyright (c) 2017 PyTorch contributors，BSD 3-Clause License。
  `dcgan_experiments.py` 中的 Generator / Discriminator、`weights_init` 與訓練迴圈改寫自該檔案。
- 實驗設計、32×32 版本、評估方法（`evaluate.py`）、比較圖（`plot_results.py`）、結果分析為本人完成。
- MNIST 與 Fashion-MNIST 透過 torchvision 下載；Fashion-MNIST 為 MIT License。
- 本專題使用 AI 工具（Claude）協助撰寫程式與文件，內容皆已由本人理解並確認。
