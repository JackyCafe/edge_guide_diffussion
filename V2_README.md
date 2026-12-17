# Stage 1 V2 使用說明

保留舊 YAML 的四個標準殘差模組與原始 Canny；新設定才啟用八個 Multi-Dilation 模組。第一層 dilation 依序 1,2,4,8,1,2,4,8，第二層固定 1。局部卷積路徑 RF 約 356 px，非實測有效感受野。

## 建議順序（在專案根目錄執行）

1. 比較 Canny，不需訓練：
   `python -m scripts.compare_canny --limit 50`
2. 固定 8 張影像及 Mask，測試新版：
   `python -m scripts.train_stage1 --config configs/stage1_v2_overfit.yaml --run-dir outputs/stage1_v2/overfit`
   此模式 train/val 使用同一批快取樣本，只用於診斷，不能當正式驗證結果。
3. 僅使用新版感受野、保留原 Canny 的候選設定：
   `python -m scripts.train_stage1 --config configs/stage1_v2_rf.yaml --run-dir outputs/stage1_v2/rf`
4. 選定 Canny 後，正式新版 baseline：
   `python -m scripts.train_stage1 --config configs/stage1_v2.yaml --run-dir outputs/stage1_v2/baseline`
5. Stage 2 使用 `configs/stage2_v2.yaml`，若修改 Canny 或 G1 架構，須同步更新該設定。

新版 baseline 暫定 Gaussian 5×5 sigma=1、Canny 100/200、WBCE=Dice=1、FM=ADV=0、pos_weight=3。正式訓練 Mask 每 epoch 變化，驗證 Mask 固定；preview 固定 index 0。舊 checkpoint 必須搭配舊設定，dilation 不會記錄於 state_dict 的張量形狀中，請保存 resolved_config.yaml。

## 注意
- 原 ZIP 未包含實際影像或模型權重，需自行放回資料並確認 manifest 路徑。
- 保留原 Canny uint8 轉換方式，以避免改變舊實驗。
- 新增原本缺少的 inference 模組，使用 masked image 擷取已知邊緣以避免 GT 洩漏；與訓練使用完整影像 Canny 後遮罩的方式在孔洞邊界可能不同，需後續評估。Stage 2 完整訓練及實際推論尚未驗證。
- D1、Stage 2 loss 與舊消融設定未重新設計。
- CPU pytest：20 passed，含灰階/RGB 512×512 forward/backward（base=4）、Canny、舊架構載入與固定快取測試。另以正式 base=32 完成灰階與 RGB 512×512 forward/backward，梯度皆有限。未執行完整 GPU 訓練。
