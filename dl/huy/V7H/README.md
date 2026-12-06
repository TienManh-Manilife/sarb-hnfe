# V7H — Store-level hurdle, structural và adaptive networks, blend với mọi phiên bản

Notebook: `Store_Sales_V7H_StoreHurdle_Structural_Stack.ipynb` (pure PyTorch, chạy được trên CPU).

## Nguồn tham khảo

Các họ mô hình lấy theo notebook công khai "Store Sales - Neural Demand Forecasts" của Rouaa Naim (public 0.36999). Mã được viết lại trong khung của nhóm. Phần V7H làm thêm so với bản tham khảo:

- **Validation:** chạy trên 4 fold out-of-time. Bản tham khảo không có validation.
- **Trọng số blend:** học trên fold. Bản tham khảo ghi cứng 231 trọng số.
- **Thành viên blend:** gồm cả các mô hình của nhóm (V1H–V6H) và V8.3.
- **Khuyến mãi:** sửa theo quy tắc của V3H.

## Mô hình

Mọi mô hình chỉ học trên ngày cửa hàng mở cửa (tổng doanh số của cửa hàng > 0). Thống kê đầu vào chỉ dùng dữ liệu trước origin.

| Tên | Một mẫu | Mô tả |
|---|---|---|
| `store` | (origin, ngày đích, cửa hàng): 33 family | Khoảng 50 thống kê cho mỗi family: mức nhiều cửa sổ, trung bình cùng thứ, lag cùng thứ, khi có/không khuyến mãi, ±7 ngày quanh năm trước, nhóm cửa hàng cùng type. Mạng local cho từng family, cộng context toàn cửa hàng (tín hiệu của cả 33 family, lịch, ngày lễ), readout chung và riêng từng family. |
| `hurdle` | như `store` | Thêm tỉ lệ ngày có bán, mức khi có bán, hình dạng lịch khuyến mãi quanh ngày đích. Đầu ra là `σ(occ) · softplus(μ)`. Loss gồm MSE + 0.22·BCE(có bán) + 0.14·MSE(mức khi có bán) + 0.12·MSE(traffic của 8 family chủ lực). |
| `hurdle_matched` | như `hurdle` | Thêm thống kê theo 8 mức cường độ khuyến mãi (42 và 182 ngày). |
| `factor` | (ngày, cửa hàng): 33 family | Mô hình cấu trúc. Mức nền học được tại các knot cách nhau 27 ngày (nội suy tuyến tính), hồ sơ theo thứ, nhân tố traffic của cửa hàng × loading của từng chuỗi, hệ số khuyến mãi, mạng phản ứng khuyến mãi. Phạt độ trơn của mức nền. |
| `adaptive` | (origin, ngày đích, cửa hàng) | Một mô hình lịch cấu trúc (knot 21 ngày, hồ sơ theo thứ, mạng lịch và khuyến mãi) được fit trước. Sau đó một mạng thứ hai học trên phần dư của nó: mức dư nhiều cửa sổ, cùng thứ, năm trước, khuyến mãi lân cận. |

Mỗi mô hình được fit lại cho từng origin: 4 fold và origin cuối 2017-08-16.

## Kiểm tra trên CPU

Mỗi mô hình mới 1 seed. `row` là mạng dòng của V5H (rộng 128, 2 seed).

| | 06-12 | 06-28 | 07-14 | 07-30 | TB |
|---|---|---|---|---|---|
| V8.3 | 0.38088 | 0.36996 | 0.39009 | 0.42890 | 0.39246 |
| V2H (7 seed) | 0.37561 | 0.36612 | 0.38921 | 0.38913 | 0.38002 |
| hurdle | 0.37819 | 0.36944 | 0.38433 | 0.39139 | 0.38084 |
| hurdle_matched | 0.37817 | 0.36690 | 0.38585 | 0.39299 | 0.38098 |
| store | 0.37988 | 0.36960 | 0.38717 | 0.39630 | 0.38324 |
| adaptive | 0.38189 | 0.36838 | 0.38514 | 0.40060 | 0.38400 |
| factor | 0.38335 | 0.37167 | 0.39349 | 0.41788 | 0.39160 |
| row (V5H) | 0.38019 | 0.36623 | 0.38918 | 0.39817 | 0.38344 |

Blend trên fold. LOFO nghĩa là trọng số học trên 3 fold rồi chấm fold còn lại.

| Thành viên | Fit | LOFO |
|---|---|---|
| V8.3 + V1H + V2H + V3H | 0.37932 | 0.37971 |
| 6 mô hình mới | 0.37715 | 0.37730 |
| Tất cả | 0.37602 | 0.37620 |
| Tất cả, V8.3 cố định 0.20 | 0.37663 | 0.37677 |
| Tất cả, V8.3 cố định 0.35 | 0.37806 | 0.37817 |

Tương quan sai số:

| Cặp | Tương quan |
|---|---|
| mô hình mới với V1H–V3H | 0.93–0.97 |
| `factor` với V8.3 | 0.909 |
| các bản seq2seq với nhau | 0.987–0.994 |

## Blend

- Các thành viên:
  - `v7h_hurdle`, `v7h_hurdle_matched`, `v7h_store`, `v7h_factor`, `v7h_adaptive`;
  - V1H–V6H, đọc từ các file `dl_v*h_oof_predictions.npz` / `dl_v*h_test_predictions.npz` có trong input;
  - V8.3.
- Trọng số học bằng quy hoạch toàn phương trên đơn hình (projected gradient), không dò lưới.
- Các bản blend:

  | Bản | Thành viên và trọng số |
  |---|---|
  | `pure` | chỉ 5 mô hình V7H |
  | `global` | tất cả |
  | `family` | trọng số riêng theo family, co 50% về `global` |
  | `anchor35`, `anchor20` | tất cả, V8.3 cố định 0.35 / 0.20 |

- `submission.csv` là `anchor20`. Trên fold, tỉ lệ V8.3 tối ưu là khoảng 0.08. Trước đây tỉ lệ tối ưu trên LB luôn cao hơn trên fold (0.5 so với 0.2 với V1H), nên chọn 0.20 để cân bằng.
- Ngày 2017-08-16: V1H và V2H nhận trọng số 0.

## Chế độ

| Mode | Fold | Seed |
|---|---|---|
| SMOKE | 07-30, mô hình rút gọn | 1 |
| FAST | 06-28, 07-30 | 1 |
| FULL | 4 | ≤ 6, giới hạn 9 giờ |
| MAX | 4 | ≤ 10, giới hạn 11 giờ |
| REBUILD | như FULL | các seed có trong cache |

Mỗi seed fit 5 mô hình × 5 origin. Trên CPU 4–5 luồng, một seed mất khoảng 35 phút.

## Kết quả

| | 06-12 | 06-28 | 07-14 | 07-30 | TB | Public |
|---|---|---|---|---|---|---|
| Bài tốt nhất trước (V4H) | | | | | | 0.37389 |
| V7H pure | | | | | | |
| Blend anchor20 | | | | | | |
| Blend global | | | | | | |
| Blend anchor35 | | | | | | |
