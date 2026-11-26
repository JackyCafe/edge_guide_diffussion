從這張 Edge-Diffusion Stage 1 訓練至 Epoch 161 的結果來看，目前 Cosine 權重調整策略有一個值得注意的問題：Generator 的 Total Loss 持續上升，但 Validation F1 並沒有明顯改善，而且部分生成邊緣出現過度預測的現象。應優先檢查 GAN 的對抗訓練平衡

評估項目	初期	Epoch 161	趨勢
Generator Total Loss	1.30	1.275	先下降後上升
Discriminator Loss	0.90 左右	0.89	幾乎不變
WBCE Loss	0.417	0.376	後期回升
Dice Loss	0.884	0.796	持續改善
Feature Matching Loss	0	0.032	持續上升
Adversarial Loss	約 0	10.8	持續上升
Pixel-wise F1	0.30	0.34	趨於停滯
Tolerance F1 (2px)	0.64	0.71	趨於停滯
IoU	0.18	0.20	趨於停滯
![alt text](image.png)

二、Generator Total Loss 為什麼持續上升？
目前 Stage 1 的 Loss 設計為：
$$
\begin{aligned}
\mathcal L_{G_1}={}&
\lambda_{\mathrm{WBCE}}\mathcal L_{\mathrm{WBCE}}\\
&+\lambda_{\mathrm{Dice}}\mathcal L_{\mathrm{Dice}}\\
&+\lambda_{\mathrm{FM}}\mathcal L_{\mathrm{FM}}\\
&+\lambda_{\mathrm{Adv}}\mathcal L_{\mathrm{Adv}}
\end{aligned}

$$
從 Weighted Loss Contributions 圖表來看，主要造成 Total Loss 上升的原因是 Adversarial Loss 的加權貢獻不斷增加。
![alt text](dashboard_latest.png)

Generator 使用 Hinge GAN Loss：
$$
\mathcal L_{\mathrm{Adv}}=-\mathbb E[D_1(E_{\mathrm{fake}})]
$$
當 Adversarial Loss 從接近 0 上升至 10.8，代表 Discriminator 對生成邊緣的平均輸出分數變得愈來愈負。
![alt text](image-1.png)
可能的原因包括：
Discriminator 相對於 Generator 過強。
1.D1 對真實邊緣與生成邊緣的輸入資料範圍不一致。
2.D1 的輸出分數持續漂移。
3.Cosine Learning Rate 逐漸下降，使 Generator 後期難以修正。
4.Feature Matching 權重不足以改善生成邊緣的結構。


#ToDo
1.在目前 Fixed 與 Cosine 比較之外，增加以下實驗。
實驗	WBCE	Dice	FM	Adv
A：Pixel Baseline	1.0	1.0	0	0
B：Pixel + FM	1.0	1.0	0.1	0
C：Low Adversarial	1.0	1.0	0.1	0.001
D：Fixed Full Loss	1.0	1.0	0.1	0.01
E：Cosine Full Loss	1.0	1.0	動態	動態

2.增加的 TensorBoard 指標
指標	用途
D(real).mean()	判斷 D1 對真實邊緣的分數
D(fake).mean()	判斷 D1 對生成邊緣的分數
D(real) - D(fake)	觀察真假分數差距
Generator Gradient Norm	判斷 G1 梯度穩定性
Discriminator Gradient Norm	判斷 D1 梯度穩定性
Validation Precision	觀察過度預測
Validation Recall	觀察邊緣漏判
Best Threshold	觀察最佳閾值變化
Pred / GT Edge Ratio	觀察邊緣密度偏差
Edge Ratio 特別適合你目前的問題：
$$
R_{\mathrm{edge}}=
\frac{\sum M\odot\hat E}
{\sum M\odot E_{\mathrm{GT}}+\epsilon}
$$

- $R_{\mathrm{edge}}=1$：預測與真實邊緣數量相同，但不代表位置正確。
- $R_{\mathrm{edge}}>1$：預測邊緣數量過多。
- $R_{\mathrm{edge}}<1$：預測邊緣數量不足。