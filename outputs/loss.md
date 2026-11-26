# Stage 1：Edge Generation Loss

生成器 $G_1$ 的總損失函數：

$$\begin{aligned} \mathcal L_{G_1} ={}& \lambda_{wbce}\mathcal L_{WBCE} \\ &+ \lambda_{dice}\mathcal L_{Dice} \\ &+ \lambda_{fm}\mathcal L_{FM} \\ &+ \lambda_{adv}\mathcal L_{Adv} \end{aligned}$$

| Loss | 功能 | Fixed 權重 |
| :--- | :--- | :--- |
| Weighted BCE Loss | 改善邊緣與非邊緣像素不平衡 | 1.0 |
| Dice Loss | 提高邊緣重疊程度 | 1.0 |
| Feature Matching Loss | 改善邊緣結構與特徵一致性 | 0.1 |
| Adversarial Loss | 提高生成邊緣的真實性 | 0.01 |

判別器 $D_1$ 則使用 Hinge Discriminator Loss：

$$\mathcal L_{D_1} = \frac{1}{2}\left[ \mathbb E[\max(0,1-D(e))] + \mathbb E[\max(0,1+D(\hat e))] \right]$$

---

# Weighted BCE Loss

## 1. 為什麼需要 Weighted BCE Loss
Weighted BCE Loss（Weighted Binary Cross-Entropy Loss，加權二元交叉熵損失）是在一般 BCE Loss 的基礎上，針對不同類別給予不同的懲罰權重，主要用來解決**類別不平衡（Class Imbalance）**的問題。

在 Edge-Guided Diffusion 專案中，Stage 1 的邊緣生成就是非常典型的應用情境。在一張 512 × 512 的邊緣影像中，每個像素可以分為兩種類別：
- **Positive ($y = 1$)**：邊緣像素。
- **Negative ($y = 0$)**：非邊緣像素。

![alt text](files/image.png)

假設一張影像的邊緣像素占 5%，非邊緣像素占 95%。

![alt text](files/image-1.png)

如果模型將所有像素都預測為非邊緣（0），仍然可以得到 95% 的 Accuracy，但是：

| 評估指標 | 結果 |
| :--- | :--- |
| Accuracy | 95% |
| Recall | 0% |
| F1-score | 0 |
| IoU | 0 |

也就是說，模型看似準確，實際上卻完全沒有生成任何邊緣。Weighted BCE Loss 的目的，就是讓模型更加重視數量較少的邊緣像素。

## 2. 一般 BCE Loss 公式
Binary Cross-Entropy Loss：

$$\mathcal L_{BCE} = -\frac{1}{N}\sum_{i=1}^{N} \left[ y_i\log(p_i) + (1-y_i)\log(1-p_i) \right]$$

其中：

| 符號 | 定義 |
| :--- | :--- |
| $N$ | 像素總數 |
| $y_i$ | Ground Truth，0 或 1 |
| $p_i$ | 模型預測為邊緣的機率 |
| $1-p_i$ | 模型預測為非邊緣的機率 |

根據 Ground Truth 的不同，可以簡化為：

$$
\mathcal L_{BCE} = 
\begin{cases} 
-\log(p_i), & y_i=1 \\\\ 
-\log(1-p_i), & y_i=0 
\end{cases}
$$





![alt text](files/image-2.png)

## 3. Weighted BCE Loss 公式
在 BCE 中加入正類別權重 $w_{pos}$：

$$\mathcal L_{WBCE} = -\frac{1}{N}\sum_{i=1}^{N} \left[ w_{pos}y_i\log(p_i) + (1-y_i)\log(1-p_i) \right]$$

目前 Stage 1 設定為 `pos_weight: 5.0`，因此：

$$
\mathcal L_{WBCE} = 
\begin{cases} 
-5\log(p_i), & y_i=1 \\\\ 
-\log(1-p_i), & y_i=0 
\end{cases}
$$


代表當 Ground Truth 為邊緣像素時，其 Loss 及對應的梯度貢獻會放大為原本的 5 倍。

## 4. 實際數學計算範例
假設某個像素實際上是邊緣（$y = 1$），但是模型只預測出 0.2 的機率。

一般 BCE：

$$\mathcal L_{BCE} = -\ln(0.2) = 1.6094$$

Weighted BCE：

$$\mathcal L_{WBCE} = -5\ln(0.2) = 8.0472$$

兩者的差異可以透過下面的互動圖觀察。

![alt text](files/image-3.png)

## 5. Stage 1 使用的是 Masked Weighted BCE Loss
由於研究目標是影像修補，而不是整張影像的邊緣偵測，因此只需要針對 Mask 遮罩區域計算 Loss。

完整公式為：

$$\mathcal L_{MWBCE} = -\frac{ \sum_{i=1}^{N}m_i \left[ w_{pos}y_i\log(p_i) + (1-y_i)\log(1-p_i) \right] }{ \sum_{i=1}^{N}m_i + \epsilon }$$



| 符號 | 說明 |
| :--- | :--- |
| $m_i=1$ | 缺失區域，需要計算 Loss |
| $m_i=0$ | 已知區域，不計算 Loss |
| $w_{pos}$ | 邊緣像素的權重，目前為 5.0 |
| $\epsilon$ | 避免分母為 0 的極小值 |

---

# Dice Loss

## 1. 理論背景
Dice Loss（戴斯損失函數）是一種衡量預測結果與 Ground Truth 重疊程度的損失函數，廣泛應用於醫學影像分割、語意分割、邊緣偵測及類別不平衡的像素分類任務。

在 Edge-Guided Diffusion Stage 1 中，WBCE Loss 主要負責像素層級的分類正確性，而 Dice Loss 則負責提高整體邊緣的重疊程度與完整性。

Dice Loss 的理論基礎來自 Dice Similarity Coefficient（DSC），最早由 Lee R. Dice 於 1945 年提出。在深度學習影像分割領域，最具代表性的參考文獻是 2016 年的 V-Net，該研究將 Dice coefficient 延伸為可用於神經網路訓練的目標函數，以改善前景與背景像素數量不平衡的問題。

## 2. Dice Similarity Coefficient（DSC）
假設有兩個集合：
- $A$：模型預測的邊緣像素集合。
- $B$：Ground Truth 的邊緣像素集合。

Dice Coefficient 的公式為：

$$DSC = \frac{2\vert{}A\cap B\vert{}}{\vert{}A\vert{}+\vert{}B\vert{}}$$

![alt text](files/image-4.png)

## 3. Dice Loss 轉換
由於神經網路訓練的目標是最小化 Loss，因此將 Dice Coefficient 轉換為：

$$\mathcal L_{Dice} = 1 - DSC$$

也就是：

$$\mathcal L_{Dice} = 1 - \frac{2\vert{}A\cap B\vert{}}{\vert{}A\vert{}+\vert{}B\vert{}}$$

![alt text](files/image-5.png)

## 4. 實際數學計算範例
假設有一張 5 × 5 的邊緣影像，Ground Truth 與模型預測結果如下：

![alt text](files/image-6.png)

第一步，計算重疊程度：

$$DSC = \frac{2\times 6}{9+8} = \frac{12}{17} = 0.7059$$

第二步，計算 Dice Loss：

$$\mathcal L_{Dice} = 1 - 0.7059$$

$$\boxed{\mathcal L_{Dice} = 0.2941}$$

## 5. Soft Dice Loss
上述 Dice Coefficient 是使用二值化結果計算，但在神經網路訓練過程中，不能直接使用 Threshold 將模型輸出轉換成 0 或 1