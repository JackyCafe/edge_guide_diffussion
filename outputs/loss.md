# Stage 1：Edge Generation Loss
生成器 G1 的總損失函數：
$$
\begin{aligned}
\mathcal L_{G_1}={}&
\lambda_{wbce}\mathcal L_{WBCE}\\
&+\lambda_{dice}\mathcal L_{Dice}\\
&+\lambda_{fm}\mathcal L_{FM}\\
&+\lambda_{adv}\mathcal L_{Adv}
\end{aligned}
$$

Loss	  |              功能	       |             Fixed 權重 
| :--- | :--- | :--- |
Weighted BCE Loss|	    改善邊緣與非邊緣像素不平衡|	    1.0 
Dice Loss|	            提高邊緣重疊程度|	           1.0 
Feature Matching Loss|	改善邊緣結構與特徵一致性|	    0.1
Adversarial Loss|	    提高生成邊緣的真實性|	        0.01 

判別器 D1 則使用 Hinge Discriminator Loss
$$
\mathcal L_{D_1}=
\frac{1}{2}\left[
\mathbb E[\max(0,1-D(e))]
+
\mathbb E[\max(0,1+D(\hat e))]
\right]$$



# Weighted BCE Loss
## 1 為什麼需要 Weighted BCE Loss
Weighted BCE Loss (Weighted Binary Cross-Entropy Loss，加權二元交叉熵損失） 是在一般 BCE Loss 的基礎上，針對不同類別給予不同的懲罰權重，主要用來解決**類別不平衡（Class Imbalance）**的問題。

在 Edge-Guided Diffusion 專案中，Stage 1 的邊緣生成就是非常典型的應用情境
在一張 512 × 512 的邊緣影像中，每個像素可以分為兩種類別：
- Positive（y = 1）：邊緣像素。
- Negative（y = 0）：非邊緣像素。

![alt text](files\image.png)
假設一張影像的邊緣像素占 5%，非邊緣像素占 95%。

![alt text](files\image-1.png)
如果模型將所有像素都預測為非邊緣（0），仍然可以得到 95% 的 Accuracy，但是：

評估指標|	結果
|:---|:---|
Accuracy|	95%
Recall|	0%
F1-score|	0
IoU	|0

也就是說，模型看似準確，實際上卻完全沒有生成任何邊緣。
Weighted BCE Loss 的目的，就是讓模型更加重視數量較少的邊緣像素。

# 2 一般 BCE Loss 公式
Binary Cross-Entropy Loss：
$$
\
\mathcal L_{BCE}=
-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]

$$

其中：
符號|	定義
|:---|:---|
$N$	| 像素總數 
$y_{\mathrm{i}}$ |	Ground Truth，0 或 1
$p_{\mathrm{i}}$ |	模型預測為邊緣的機率
$1-p_{\mathrm{i}} $|	模型預測為非邊緣的機率

根據 Ground Truth 的不同，可以簡化為：
$$
\mathcal L_{BCE}=
\begin{cases}
-\log(p_i),&y_i=1\\
-\log(1-p_i),&y_i=0
\end{cases} $$

![alt text](files\image-2.png)

# 3. Weighted BCE Loss 公式
在 BCE 中加入正類別權重 \(w_{pos}\)：
$$
{
\mathcal L_{WBCE}=
-\frac{1}{N}\sum_{i=1}^{N}
[w_{pos}y_i\log(p_i)
+(1-y_i)\log(1-p_i)]
}
$$

目前 Stage 1 設定為：pos_weight: 5.0
因此：
$$
\mathcal L_{WBCE}=
\begin{cases}
-5\log(p_i),&y_i=1\\
-\log(1-p_i),&y_i=0
\end{cases}
$$

代表當 Ground Truth 為邊緣像素時，其 Loss 及對應的梯度貢獻會放大為原本的 5 倍。

# 4. 實際數學計算範例
假設某個像素實際上是邊緣（y = 1），但是模型只預測出 0.2 的機率。

一般 BCE：
$$
\mathcal L_{BCE}=-\ln(0.2)=1.6094
$$

Weighted BCE：
$$
\mathcal L_{WBCE}=-5\ln(0.2)=8.0472
$$

兩者的差異可以透過下面的互動圖觀察。

![alt text](files\image-3.png)

#5 Stage 1 使用的是 Masked Weighted BCE Loss
由於你的研究是影像修補，而不是整張影像的邊緣偵測，因此我們只需要針對 Mask 遮罩區域計算 Loss。

完整公式為：
$$
\
\mathcal L_{MWBCE}=
-\frac{
\sum_{i=1}^{N}m_i
\left[
w_{pos}y_i\log(p_i)
+(1-y_i)\log(1-p_i)
\right]
}{
\sum_{i=1}^{N}m_i+\epsilon
}

$$

符號 |	說明
|:---|:---|
$m_i=1$|	缺失區域，需要計算 Loss
$m_i=0$|	已知區域，不計算 Loss
$w_{pos}$|	邊緣像素的權重，目前為 5.0
$\epsilon$|	避免分母為 0 的極小值

---

# Dice Loss
Dice Loss（戴斯損失函數） 是一種衡量預測結果與 Ground Truth 重疊程度的損失函數，廣泛應用於醫學影像分割、語意分割、邊緣偵測及類別不平衡的像素分類任務。

在Edge-Guided Diffusion Stage 1 中，WBCE Loss 主要負責像素層級的分類正確性，而 Dice Loss 則負責提高整體邊緣的重疊程度與完整性。

Dice Loss 的理論基礎來自 Dice Similarity Coefficient（DSC），最早由 Lee R. Dice 於 1945 年提出。

在深度學習影像分割領域，最具代表性的參考文獻是 2016 年的 V-Net，該研究將 Dice coefficient 延伸為可用於神經網路訓練的目標函數，以改善前景與背景像素數量不平衡的問題。

V-Net 將基於 Dice coefficient 的目標函數應用於 MRI 三維影像分割，以改善前景與背景體素數量不平衡的問題


2. Dice Similarity Coefficient（DSC）
假設有兩個集合：
- \(A\)：模型預測的邊緣像素集合。
- \(B\)：Ground Truth 的邊緣像素集合。
Dice Coefficient 的公式為：
$$
{
DSC=\frac{2|A\cap B|}{|A|+|B|}
}
$$

![alt text](files\image-4.png)

由於神經網路訓練的目標是最小化 Loss，因此將 Dice Coefficient 轉換為：
$$
\mathcal L_{Dice}=1-DSC
$$

也就是：
$$
\mathcal L_{Dice}=
1-\frac{2|A\cap B|}{|A|+|B|}
$$

![alt text](files\image-5.png)

#4 實際數學計算範例
假設有一張 5 × 5 的邊緣影像，Ground Truth 與模型預測結果如下：

![alt text](files\image-6.png)

第一步，計算重疊程度：
$$
DSC=\frac{2\times6}{9+8}
=\frac{12}{17}=0.7059
$$

第二步，計算 Dice Loss：
$$
\mathcal L_{Dice}=1-0.7059
$$

$$
\boxed{\mathcal L_{Dice}=0.2941}
$$

5. Soft Dice Loss
上述 Dice Coefficient 是使用二值化結果計算，但在神經網路訓練過程中，不能直接使用 Threshold 將模型輸出轉換成 0 或 1，否則無法透過一般反向傳播有效更新模型。

因此需要使用 Soft Dice Loss。

模型 G1 輸出 logits：
$$
z_i=G_1(x)_i
$$

經過 Sigmoid 轉換為機率：
$$
p_i=\sigma(z_i)=\frac{1}{1+e^{-z_i}}
$$

Soft Dice Loss 的常見公式：
$$

\mathcal L_{SoftDice}
=1-\frac{2\sum_{i=1}^{N}p_i y_i+\epsilon}
{\sum_{i=1}^{N}p_i+\sum_{i=1}^{N}y_i+\epsilon}

$$

其中：
符號|	定義
|:---|:---|
$z_i$|	模型輸出的 logits
$p_i$|	Sigmoid 後的邊緣機率
$y_i$|	Ground Truth（0 或 1）
$N$|	像素總數
$\epsilon$|	平滑項，避免除以 0

V-Net 原始公式與 Soft Dice 的差異
V-Net 原始的 Dice coefficient 採用平方分母形式：
$$
D=\frac{2\sum_{i=1}^{N}p_i y_i}
{\sum_{i=1}^{N}p_i^2+\sum_{i=1}^{N}y_i^2}
$$

而目前專案所採用的常見 Soft Dice 形式為：
$$
D=\frac{2\sum_{i=1}^{N}p_i y_i}
{\sum_{i=1}^{N}p_i+\sum_{i=1}^{N}y_i}
$$

兩種公式在二值化情況下等價，但在連續機率情況下，其 Loss 數值與梯度並不相同。因此撰寫論文時應說明是參考 V-Net 的 Dice-based objective，而非完全沿用原始公式。

Stage 1 是進行缺失邊緣生成（Edge Completion），所以 Dice Loss 應限制在 Mask 區域。

完整公式：
$$

\mathcal L_{MDice}=
1-
\frac{
2\sum_{i=1}^{N}m_i p_i y_i+\epsilon
}{
\sum_{i=1}^{N}m_i p_i+
\sum_{i=1}^{N}m_i y_i+\epsilon
}
$$

其中：
- $m_i=1$：缺失區域，參與 Loss 計算。
- $m_i=0$：已知區域，不參與 Loss 計算。 

這樣可以避免已知區域的正確邊緣掩蓋缺失區域的生成誤差。

# 為什麼同時使用 WBCE 與 Dice Loss？

Stage 1 Loss 設計中很重要的一個研究問題。


比較項目 |	WBCE Loss |	Dice Loss
|:---|:---|:---|
計算方式 |	Pixel-wise |	Region-wise
主要目的 |	像素分類正確性 |	邊緣重疊程度
類別不平衡 |	透過正類別加權 |	透過前景重疊比例
是否直接考慮 TN	| 是，透過負類別項 |	否
機率預測的約束 |	較直接	| 較間接
與 F1 的關係 |	間接	| 直接相關
是否需要 pos_weight |	是 |	否

![alt text](files\image-7.png)

$$
mathcal L_{Pixel}=
\lambda_{WBCE}\mathcal L_{WBCE}
+\lambda_{Dice}\mathcal L_{Dice}
$$

# Feature Matching Loss
其中 FM Loss 參考 EdgeConnect：
\[
\mathcal L_{FM}=
\sum_{l=1}^{L}\frac{1}{N_l}
\left\|
D_1^{(l)}(e_{gt})-
D_1^{(l)}(e_{pred})
\right\|_1
\]
--- 


[1]S. Xie and Z. Tu, “Holistically-Nested Edge Detection,” in Proceedings of the IEEE International Conference on Computer Vision (ICCV), 2015, pp. 1395–1403, doi: 10.1109/ICCV.2015.164.

[2]L. R. Dice, “Measures of the Amount of Ecologic Association Between Species,” Ecology, vol. 26, no. 3, pp. 297–302, 1945 

[3] F. Milletari, N. Navab, and S. A. Ahmadi, “V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation,” 2016. 3DV 2016, pp. 565–571.<a href="https://arxiv.org/pdf/1606.04797?utm_source=chatgpt.com"> 論文下載 </a>

[4] Improved Techniques for Training GANs	2016	Feature Matching 概念
[5] Perceptual Losses for Real-Time Style Transfer and Super-Resolution	2016	預訓練網路特徵損失
[6] pix2pixHD	2018	多層判別器 Feature Matching
[7] EdgeConnect	2019	邊緣生成 Feature Matching
[8] Denoising Diffusion Probabilistic Models	2020	Diffusion 噪聲預測