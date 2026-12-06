# V6H — Mạng direct theo cửa hàng (attention giữa các family), blend với mọi phiên bản

Notebook: `Store_Sales_V6H_StoreJoint_Stack.ipynb` (pure PyTorch).

## Động lực

- Sai số của blend hiện tại phân bố đều:
  - các dòng doanh số 0 chiếm khoảng 20%;
  - mỗi family bán ít (SCHOOL, LADIESWEAR, LINGERIE, GROCERY II...) chỉ chiếm 5–10%;
  - không cửa hàng nào chiếm quá 3.5%;
  - không horizon nào nổi bật.

  Vì không còn nhóm lỗi nào lớn để sửa riêng, cải thiện chỉ có thể đến từ các mô hình có sai số khác nhau.
- Mạng direct theo dòng của V5H có tương quan sai số 0.97 với các bản seq2seq. V6H thêm một cấu trúc khác: dự báo cùng lúc cả 33 family của một cửa hàng cho một ngày đích.

## Mô hình

| | `a` (như V5H) | `j` (mới) |
|---|---|---|
| Một mẫu | (origin, ngày đích, chuỗi) | (origin, ngày đích, cửa hàng): 33 family |
| Đặc trưng | 88 thống kê trượt của V5H | cùng 88 thống kê cho từng family |
| Mạng | MLP residual 3 khối, FiLM theo family | MLP 2 lớp nhúng mỗi family thành một token, cộng embedding family/store/thứ, rồi Transformer encoder 2 lớp (attention giữa 33 family) |
| Loss | MSE trên phần dư so với anchor | MSE có trọng số, chỉ tính các family hợp lệ của cửa hàng đang mở |
| Mẫu mỗi lần fit | 1.5M dòng | 150k cặp (cửa hàng, ngày), tức khoảng 5M dòng |

Thông số còn lại của `j`:

- `d_model` 128, 4 head.
- 4000 bước, batch 256, lr 1e-3, EMA 0.999.

Khuyến mãi được sửa và `audit()` chạy như ở V5H.

## Kiểm tra trên CPU

Cấu hình nhỏ: mạng dòng rộng 128 với 2 seed; mạng chung `d_model` 96, 60k mẫu, 1 seed.

| | 06-12 | 06-28 | 07-14 | 07-30 | TB |
|---|---|---|---|---|---|
| V8.3 | 0.38088 | 0.36996 | 0.39009 | 0.42890 | 0.39246 |
| V2H | 0.37561 | 0.36612 | 0.38921 | 0.38913 | 0.38002 |
| Mạng dòng (`a`) | 0.38019 | 0.36623 | 0.38918 | 0.39817 | 0.38344 |
| Mạng chung (`j`) | 0.38005 | 0.36744 | 0.39073 | 0.39500 | 0.38331 |

- Tương quan sai số của `j`: 0.983 với `a`, 0.966–0.969 với V1H/V2H/V3H, 0.951 với V8.3.
- Blend tốt nhất trên fold:

  | Thành viên | RMSLE |
  |---|---|
  | V8.3 + V1H + V2H + V3H | 0.37916 |
  | thêm `a` | 0.37840 |
  | thêm `a` và `j` | 0.37810 |

## Blend

- Các thành viên:
  - `v6h_j` và `v6h_a`;
  - V1H–V5H, đọc từ các file `dl_v*h_oof_predictions.npz` và `dl_v*h_test_predictions.npz` có trong input;
  - V8.3.
- Các bản blend: `global`, `family`, `anchor50`, `anchor35`, `anchor20`. `submission.csv` là `anchor35`.

## Chế độ

| Mode | Biến thể | Seed |
|---|---|---|
| SMOKE | `j`, `a` (mô hình nhỏ, fold 07-30) | 1 |
| FAST | `j`, `a` (2 fold) | 1 |
| FULL | `j`, `a` | ≤ 15, giới hạn 6 giờ |
| MAX | `j`, `a`, `b` | ≤ 40, giới hạn 11 giờ |
| REBUILD | như FULL | các seed có trong cache, không train |

Cache nằm trong `dl_v6h_fit_cache`.

## Kết quả

| | 06-12 | 06-28 | 07-14 | 07-30 | TB | Public |
|---|---|---|---|---|---|---|
| V4H (bài tốt nhất trước đó) | | | | | | 0.37389 |
| V6H j | | | | | | |
| V6H a | | | | | | |
| Blend anchor35 | | | | | | |
| Blend anchor50 | | | | | | |
| Blend anchor20 | | | | | | |
