# V1H — Dual-Context Seq2Seq

Notebook: `Store_Sales_V1H_DualContext_Seq2Seq.ipynb` (pure PyTorch).

## Động lực

Phân tích output DL-V8.3 (public 0.37862):

- Tương quan sai số giữa các nhóm flat/patch/recent/hier là 0.94–0.98.
- Nhóm hier có trọng số 0.05–0.10. Bỏ nhóm này thì RMSLE từng fold chỉ đổi khoảng 0.0001.
- Fold 2017-07-30 có RMSLE 0.42–0.47, trong khi các fold khác ở mức 0.37–0.39. Fold này lệch chủ yếu do SCHOOL AND OFFICE SUPPLIES (0.85) và LADIESWEAR (0.87).
- Tập test (16–31/08) rơi đúng mùa tựu trường. Lookback 112 ngày không thấy được mùa vụ năm trước.

## Kiến trúc

```
112 ngày gần nhất ── Linear ── GRU 2 lớp ──┐
72 ngày năm trước (lag 364, 728) ── BiGRU ──┴── memory (184 token)
16 ngày tương lai (known-future) ── Linear ── Decoder x2 (self-attn, cross-attn, FFN)
log1p(sales) = base + scale·resid + g1·sd1 + g2·sd2
```

- `base`: 0.7 × trung bình cùng thứ của 8 tuần gần nhất + 0.3 × mức trung bình 28 ngày.
- `sd1`, `sd2`: log-sales của ngày tương ứng lag 364/728, trừ đi baseline của chính năm đó.
- `g1`, `g2`: cổng sigmoid, học riêng cho từng chuỗi và từng horizon.
- `scale = clip(sqrt(std28² + 0.5), 0.75, 2)`. Head residual khởi tạo bằng 0.
- Static context gồm embedding store/family/city/state/type/cluster và 16 thống kê chuỗi.
- `d_model` 128, 4 head, dropout 0.1, khoảng 0.77M tham số.

| Nhóm input | Kênh |
|---|---|
| Gần nhất (23) | log-sales chuẩn hóa, mask, promo, tổng store/family, transactions, holiday/event/workday, oil, 11 kênh lịch |
| Năm trước (21) | log-sales lag 364 và 728 chuẩn hóa theo mức của năm đó, mask, promo, holiday, cờ "đoạn tương lai", lịch |
| Tương lai (25) | promo, promo store/family, holiday/event/workday, sd1/sd2 và mask, hình dạng baseline, promo năm trước, horizon, lịch |
| Tĩnh (16) | mức, độ lệch chuẩn, xu hướng, tỉ lệ ngày bán 0, chênh lệch so với năm trước, promo, mức store/family/transactions, tuổi chuỗi |

Sự kiện động đất (Terremoto) không được dùng làm input tương lai.

## Huấn luyện

- Panel được giữ trên GPU, batch được gather trực tiếp trên GPU.
- Mỗi epoch rút 524 288 cặp (origin, series).
- Trọng số rút origin: recency với half-life 365 ngày, sàn 0.3. Origin có khoảng dự báo rơi vào 15/7–30/9 được nhân ×1.5.
- Loss: MSE trên `log1p`.
- AdamW, lr 1e-3, warmup 4% rồi cosine xuống 5%, weight decay 1e-4, grad clip 1.0, AMP fp16 (GRU chạy fp32), EMA 0.998.
- Train 20 epoch. Epoch `E*` được chọn trên đường validation trung bình (làm trơn ±1, chỉ xét từ epoch 8). Dự đoán là trung bình các epoch `E*−1..E*+1`. Fit cuối dùng cùng lịch train.
- FULL: 4 seed, chạy theo vòng, mỗi vòng ghi output. Giới hạn thời gian 10.5 giờ.

## Validation

- Các fold: 2016-08-15, 2017-06-12, 2017-06-28, 2017-07-14, 2017-07-30. Bốn fold 2017 trùng với V7/V8.3.
- Fold origin `o` chỉ train trên các origin `≤ o − 16`.
- `audit()` thay toàn bộ doanh số, transactions và giá dầu sau origin bằng giá trị bất thường, rồi kiểm tra mọi input giữ nguyên.

## Blend với V8.3

Bước này chỉ chạy khi input có `dl_v83_oof_predictions.npz`, `dl_v83_manifest.json` và `submission_v83_candidate_4.csv`.

1. Dựng lại OOF của công thức `recency` (0.27 / 0.18 / 0.45 / 0.10, mix 0.25). Kết quả khớp ablation V8.3: 0.38088 / 0.36996 / 0.39009 / 0.42890.
2. Chọn `w` trên 4 fold chung, bước 0.02, blend trong không gian `log1p`.

## Chế độ

| Mode | Fold | Seed | Epoch |
|---|---|---|---|
| SMOKE | 07-30 | 1 | 2 (mô hình nhỏ) |
| FAST | 06-28, 07-30 | 1 | 6 |
| FULL | 5 | 4 | 20 |
| MAX | 5 | 6 | 24 |

## Output

| File | Nội dung |
|---|---|
| `submission.csv` | blend V1H + V8.3 (hoặc V1H thuần nếu thiếu V8.3) |
| `submission_v1h_blend_v83.csv`, `submission_v1h_pure.csv` | hai bản blend và thuần |
| `dl_v1h_manifest.json` | config, epoch được chọn, điểm từng fold, trọng số blend |
| `dl_v1h_fold_scores.csv` | RMSLE từng fold: V1H, baseline, từng seed, V8.3, blend, tương quan sai số |
| `dl_v1h_epoch_curve.csv`, `dl_v1h_training_log.csv` | learning curve |
| `dl_v1h_family_errors.csv`, `dl_v1h_horizon_errors.csv` | sai số theo family và theo horizon |
| `dl_v1h_gates_by_family.csv` | giá trị cổng mùa vụ trung bình theo family |
| `dl_v1h_oof_predictions.npz`, `dl_v1h_test_predictions.npz` | dự đoán `log1p` |

## Kết quả

| | 2016-08-15 | 06-12 | 06-28 | 07-14 | 07-30 | Public |
|---|---|---|---|---|---|---|
| V8.3 candidate_4 | — | 0.38088 | 0.36996 | 0.39009 | 0.42890 | 0.37862 |
| V1H | | | | | | |
| Blend | — | | | | | |
