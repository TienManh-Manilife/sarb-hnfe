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
- Train 20 epoch. Epoch `E*` được chọn trên đường validation trung bình của 4 fold 2017 (làm trơn ±1, chỉ xét từ epoch 8). Dự đoán là trung bình các epoch `E*−1..E*+1`. Fit cuối dùng cùng lịch train.
- FULL: 4 seed, chạy theo vòng, mỗi vòng ghi output. Giới hạn thời gian 10.5 giờ.

## Validation

- Các fold: 2016-08-15, 2017-06-12, 2017-06-28, 2017-07-14, 2017-07-30. Bốn fold 2017 trùng với V7/V8.3.
- Fold 2016-08-15 chỉ để tham khảo, không dùng để chọn epoch: store 18 và 25 đóng cửa trong cửa sổ này và chiếm 69% sai số của fold.
- Fold origin `o` chỉ train trên các origin `≤ o − 16`.
- `audit()` thay toàn bộ doanh số, transactions và giá dầu sau origin bằng giá trị bất thường, rồi kiểm tra mọi input giữ nguyên.

## Blend với V8.3

Bước này chỉ chạy khi input có `dl_v83_oof_predictions.npz`, `dl_v83_manifest.json` và `submission_v83_candidate_4.csv`.

1. Dựng lại OOF của công thức `recency` (0.27 / 0.18 / 0.45 / 0.10, mix 0.25). Kết quả khớp ablation V8.3: 0.38088 / 0.36996 / 0.39009 / 0.42890.
2. Blend trong không gian `log1p` với 3 trọng số: `wfold` (tốt nhất trên 4 fold chung, bước 0.02), 0.50 và 0.35. `submission.csv` là bản 0.50.
3. Ngày có khuyến mãi bất thường chỉ dùng V8.3. Một (ngày, family) bị coi là bất thường khi số cửa hàng có khuyến mãi vượt mức cao nhất của 365 ngày trước đó quá 3 cửa hàng. Trong test chỉ có 2017-08-16 (SCHOOL AND OFFICE SUPPLIES, LAWN AND GARDEN, LINGERIE, BEAUTY: 54 cửa hàng). Không có ngày nào bị đánh dấu trong 4 cửa sổ fold.

## Chế độ

| Mode | Fold | Seed | Epoch |
|---|---|---|---|
| SMOKE | 07-30 | 1 | 2 (mô hình nhỏ) |
| FAST | 06-28, 07-30 | 1 | 6 |
| FULL | 5 | 4 | 20 |
| MAX | 5 | 6 | 24 |
| REBUILD | như FULL | các seed có sẵn trong cache | không train |

`REBUILD` đọc `dl_v1h_fit_cache` từ output của lần chạy trước (gắn làm input), chọn lại epoch, blend lại và ghi output mới. Ở FULL/MAX, cache trong input cũng được dùng lại nếu khớp cấu hình.

## Output

| File | Nội dung |
|---|---|
| `submission.csv` | blend 0.50 (hoặc V1H thuần nếu thiếu V8.3) |
| `submission_v1h_blend_{wfold,w50,w35}.csv`, `submission_v1h_pure.csv` | các bản blend và bản thuần |
| `dl_v1h_manifest.json` | config, epoch được chọn, điểm từng fold, trọng số blend, ngày bị chặn |
| `dl_v1h_fold_scores.csv` | RMSLE từng fold: V1H, baseline, từng seed, V8.3, các bản blend, tương quan sai số |
| `dl_v1h_epoch_curve.csv`, `dl_v1h_training_log.csv` | learning curve |
| `dl_v1h_family_errors.csv`, `dl_v1h_horizon_errors.csv` | sai số theo family và theo horizon |
| `dl_v1h_gates_by_family.csv` | giá trị cổng mùa vụ trung bình theo family |
| `dl_v1h_oof_predictions.npz`, `dl_v1h_test_predictions.npz` | dự đoán `log1p` |
| `dl_v1h_fit_cache/` | dự đoán theo từng epoch của mọi fit |

## Kết quả

Lần chạy FULL đầu tiên trên Kaggle (T4, 478 phút) hoàn tất 3 seed (1501, 1777, 2024) rồi dừng vì giới hạn thời gian. Khi đó epoch được chọn theo trung bình cả 5 fold nên rơi vào epoch 20. REBUILD dùng lại đúng các fit này và chọn epoch theo 4 fold 2017.

| | 2016-08-15 | 06-12 | 06-28 | 07-14 | 07-30 | TB 4 fold 2017 | Public |
|---|---|---|---|---|---|---|---|
| V8.3 candidate_4 | — | 0.38088 | 0.36996 | 0.39009 | 0.42890 | 0.39246 | 0.37862 |
| V1H, E* = 20 | 0.67992 | 0.37891 | 0.37065 | 0.39236 | 0.39048 | 0.38310 | 0.39840 |
| Blend w = 0.70, E* = 20, không chặn ngày | — | 0.37596 | 0.36695 | 0.38835 | 0.39184 | 0.38078 | 0.38534 |
| V1H, E* = 11 (REBUILD) | 0.70082 | 0.37615 | 0.36718 | 0.38845 | 0.38961 | 0.38035 | |
| Blend wfold = 0.84 (REBUILD) | — | 0.37547 | 0.36605 | 0.38747 | 0.39066 | 0.37991 | |
| Blend w = 0.50 (REBUILD) | — | 0.37585 | 0.36564 | 0.38695 | 0.39978 | 0.38206 || 0.37437 |
| Blend w = 0.35 (REBUILD) | — | 0.37680 | 0.36632 | 0.38741 | 0.40666 | 0.38430 | |

Phân tích sau lần nộp đầu:

- Trên validation V1H tốt hơn V8.3 (0.38310 so với 0.39246), nhưng trên LB lại kém hơn (0.39840 so với 0.37862).
- Khác biệt lớn nhất nằm ở ngày 2017-08-16. Ở ngày này, chênh lệch RMS giữa V1H và V8.3 là 0.41, trong khi ở các fold chỉ khoảng 0.10. Riêng SCHOOL AND OFFICE SUPPLIES, V1H dự đoán cao hơn V8.3 1.38 log; LAWN AND GARDEN cao hơn 0.81.
- Có một tiền lệ trong lịch sử. Ngày 2016-10-28, LINGERIE, MAGAZINES và PLAYERS AND ELECTRONICS có khuyến mãi đồng loạt đúng một ngày (từ 0 lên 19–25 cửa hàng rồi về 0). Doanh số các nhóm này khi đó còn thấp hơn hai tuần kề cận 0.19–0.27 log.
- Trọng số tốt nhất theo fold (0.70–0.84) chủ yếu do fold 07-30, nơi V8.3 lệch vì mùa tựu trường. Bản thuần trên LB cho thấy trọng số này quá cao với tập test.
