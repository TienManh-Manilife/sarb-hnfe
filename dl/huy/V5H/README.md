# V5H — Mạng direct trên thống kê trượt, blend với mọi phiên bản DL

Notebook: `Store_Sales_V5H_Tabular_Direct_Stack.ipynb` (pure PyTorch).

## Động lực

- Public tốt nhất hiện có: V4H 0.37389, V2H 0.37414, V1H 0.37437. Mỗi phiên bản mới chỉ cải thiện vài phần chục nghìn.
- Sai số OOF trên 4 fold tương quan rất cao:

  | Cặp | Tương quan |
  |---|---|
  | V1H, V2H, V3H với nhau | 0.987–0.994 |
  | V1H, V2H, V3H với V8.3 | 0.95 |

  Thêm seed hoặc thêm biến thể seq2seq gần như không thêm thông tin mới.
- Notebook công khai "Store Sales - Neural Demand Forecasts" (public 0.36999) dự báo bằng các mạng direct, không dùng mô hình chuỗi. V5H dùng lại các ý chính, với đặc trưng và mã tự viết:
  - học trên từng cặp (ngày đích, chuỗi) từ các thống kê trượt;
  - chỉ học trên ngày cửa hàng mở cửa;
  - lấy mẫu nghiêng về dữ liệu gần.

## Mô hình

- **Mẫu train:** một cặp (origin `o`, ngày đích `t = o + h`, chuỗi `s`), với `h` từ 1 đến 16.
  - `t` được rút trong 1000 ngày trước cutoff, 42% mẫu nằm trong 300 ngày gần nhất.
  - Chỉ giữ ngày cửa hàng mở cửa (tổng doanh số của cửa hàng > 0).
  - Mỗi lần fit dùng khoảng 1.5M mẫu.
- **Đặc trưng (88 kênh):** mọi thống kê chỉ dùng dữ liệu đến hết ngày `o`.
  - mức log-sales trên các cửa sổ 3–364 ngày;
  - trung bình cùng thứ với ngày đích, 2–26 tuần, và 4 lag cùng thứ;
  - độ lệch chuẩn, tỉ lệ ngày có bán;
  - mức khi có và khi không có khuyến mãi (co về mức chung);
  - khuyến mãi ngày đích: so với lịch sử, ngày trước và sau, theo family/store;
  - mức của family, của giỏ hàng chính trong store, và của nhóm type/state/cluster;
  - cửa sổ ±3 và ±10 ngày quanh `t − 364` và `t − 728`, so với mức của năm đó;
  - số ngày kể từ lần cuối store mở cửa;
  - lịch (payday, Fourier năm, đầu/cuối tháng, Giáng sinh), ngày lễ quốc gia/địa phương, ngày trước và sau lễ.
- **Khuyến mãi** được sửa theo quy tắc của V3H, cả theo ngày lẫn theo (ngày, family).
- **Mạng:**
  - Input: đặc trưng chuẩn hóa cùng embedding store, family, chuỗi, thứ, tháng, type, cluster.
  - Thân: 3 khối residual (rộng 256, FFN 512), mỗi khối được điều biến FiLM theo family.
  - Đầu ra là phần dư so với `anchor`, với `anchor = mức 28 ngày + 0.4·(cùng thứ 4 tuần − mức 28) + 0.6·(cùng thứ 16 tuần − mức 112)`.
- **Huấn luyện:** MSE trên `log1p`, AdamW (lr 1.5e-3, weight decay 0.01), warmup rồi cosine, 4000 bước, batch 2048, EMA 0.999.
- **Biến thể:**

  | Tên | Cửa sổ train | Gần đây | Tỉ lệ mẫu gần đây |
  |---|---|---|---|
  | `a` | 1000 ngày | 300 ngày | 0.42 |
  | `b` | 1450 ngày | 120 ngày | 0.30 |

- `audit()` thay toàn bộ log-sales sau origin bằng giá trị ngẫu nhiên, rồi kiểm tra đặc trưng không đổi.

## Kiểm tra trên CPU

Cấu hình: rộng 128, 2000 bước, 2 seed, biến thể `a`.

| | 06-12 | 06-28 | 07-14 | 07-30 | TB |
|---|---|---|---|---|---|
| V8.3 candidate_4 | 0.38088 | 0.36996 | 0.39009 | 0.42890 | 0.39246 |
| V2H | 0.37561 | 0.36612 | 0.38921 | 0.38913 | 0.38002 |
| V5H (CPU, 2 seed) | 0.38019 | 0.36623 | 0.38918 | 0.39817 | 0.38344 |

Tương quan sai số của V5H với V1H/V2H/V3H là 0.97 và với V8.3 là 0.95. Blend tốt nhất của V8.3 + V1H + V2H + V3H trên fold giảm từ 0.37916 xuống 0.37840 khi thêm V5H, khi đó V5H nhận trọng số 0.30.

## Blend

- Các thành viên:
  - `v5h_a`, `v5h_b`;
  - V1H, V2H, V3H, V4H (đọc từ các file `dl_v*h_oof_predictions.npz` / `dl_v*h_test_predictions.npz` có trong input);
  - V8.3.
- Các bản blend: `global`, `family` (co 50% về `global`), `anchor50`, `anchor35`, `anchor20` (V8.3 cố định 0.50 / 0.35 / 0.20).
- `submission.csv` là `anchor35`.
- Ngày 2017-08-16 chỉ chặn V1H và V2H.

## Chế độ

| Mode | Fold | Seed | Biến thể |
|---|---|---|---|
| SMOKE | 07-30 | 1 | `a`, mô hình nhỏ |
| FAST | 06-28, 07-30 | 1 | `a`, `b` |
| FULL | 4 | ≤ 20, giới hạn 8 giờ | `a`, `b` |
| MAX | 4 | ≤ 40, giới hạn 11 giờ | `a`, `b` |
| REBUILD | như FULL | các seed có trong cache | không train |

Cache nằm trong `dl_v5h_fit_cache`. Mỗi file chứa dự đoán `[1782, 16]` của một lần fit.

## Output

| File | Nội dung |
|---|---|
| `submission.csv` | blend `anchor35` |
| `submission_v5h_blend_{global,family,anchor50,anchor35,anchor20}.csv`, `submission_v5h_pure.csv` | các bản blend và bản thuần |
| `dl_v5h_manifest.json` | config, điểm fold, trọng số và điểm LOFO từng bản blend |
| `dl_v5h_fold_scores.csv`, `dl_v5h_error_correlation.csv` | điểm từng fold và tương quan sai số giữa các thành viên |
| `dl_v5h_family_errors.csv`, `dl_v5h_horizon_errors.csv`, `dl_v5h_training_log.csv` | sai số theo family, theo horizon và log train |
| `dl_v5h_oof_predictions.npz`, `dl_v5h_test_predictions.npz` | dự đoán `log1p` (`v5h`, `v5h_a`, `v5h_b`) |

## Kết quả

| | 06-12 | 06-28 | 07-14 | 07-30 | TB | Public |
|---|---|---|---|---|---|---|
| V4H (bài tốt nhất) | | | | | | 0.37389 |
| V5H | | | | | | |
| Blend anchor35 | | | | | | |
| Blend anchor50 | | | | | | |
| Blend anchor20 | | | | | | |
| Blend global | | | | | | |
