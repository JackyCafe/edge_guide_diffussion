# Stage 2 V2

- 修復原 ZIP 中 base.yaml 自我 include，依對話提供的 base.yaml 還原。
- G1 使用共用 builder，8 blocks / dilations 1,2,4,8,1,2,4,8；仍需用真實 checkpoint 驗證。
- G2 depth=4；舊版 depth=1 仍可指定。新版 G2 權重不相容舊版。
- Stage 2 known_edge_source=masked，與 inference 一致；Stage 1 預設 original 不變。此變更可能影響既有 G1 品質，應重新驗證。Canny Gaussian 預設依原 ZIP 的選定實驗設定（未啟用）；請核對實際 resolved_config.yaml。
- 修正 overfit 層級、G2 accumulation、GAN gate、驗證頻率、CSV 與 checkpoint。非驗證 epoch 的取樣指標為 NaN；preview 仍每 epoch 產生。
- 保留原 reconstruction SNR 定義；未加入 noise Min-SNR、validation loss、AMP 或 TensorBoard。D2 仍初始化，noise-only 不更新 D2。
- 測試：CPU pytest 19 passed；合成 32x32 灰階資料、隨機 G1 權重完成一個 epoch 與輸出。未測實際 GPU、真實資料或 G1 checkpoint。

## 執行（專案根目錄）

```bash
python -m pytest -q
python -m scripts.train_stage2 --config configs/stage2_smoke.yaml --run-dir outputs/experiments/stage2_v2_smoke
python -m scripts.train_stage2 --config configs/stage2_overfit.yaml --run-dir outputs/experiments/stage2_v2_overfit
python -m scripts.train_stage2 --config configs/stage2_baseline.yaml --run-dir outputs/experiments/stage2_v2_baseline
```

請保留本機 datasets、outputs 與 checkpoint，使用新 run-dir，避免舊 CSV 欄位不相容。Smoke 使用兩張影像、兩個 DDIM steps，僅檢查流程。
