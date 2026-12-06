# V2H — Dual-Context Seq2Seq, khuyến mãi đã làm sạch

Notebook: `Store_Sales_V2H_DualContext_PromoClean.ipynb` (pure PyTorch).

## Động lực

Kết quả V1H (xem `../V1H/README.md`):

- OOF trên 4 fold 2017 tốt hơn V8.3 (0.38035 so với 0.39246), nhưng bản thuần chỉ đạt 0.39840 trên LB, kém V8.3 (0.37862).
- Ngày 2017-08-16 trong `test.csv`, bốn family có khuyến mãi ở cả 54 cửa hàng:

  | Family | Cao nhất trước đó |
  |---|---|
  | SCHOOL AND OFFICE SUPPLIES | 36 cửa hàng |
  | LAWN AND GARDEN | 28 cửa hàng |
  | LINGERIE | 30 cửa hàng |
  | BEAUTY | 49 cửa hàng |

  Từ 17/08 trở đi, số cửa hàng có khuyến mãi trở về 1–36. Ở mức từng chuỗi, 52/54 chuỗi SCHOOL và 54/54 chuỗi LAWN có mức khuyến mãi vượt mức cao nhất của chính chuỗi đó trong 365 ngày.
- V1H phản ứng mạnh với input này:
  - Ngày 16/08, dự đoán SCHOOL cao hơn V8.3 1.38 log.
  - Các horizon sau cũng bị lệch: ở h2–16, LAWN AND GARDEN cao hơn V8.3 0.15 log, trong khi ở các fold chỉ khoảng 0.03.
- Fold 2016-08-15 bị chi phối bởi việc store 18 và 25 đóng cửa, làm lệch việc chọn epoch.
- Các fold 2017 đạt tốt nhất ở epoch 10–12 của lịch 20 epoch, sau đó overfit.
- Trung bình 3 seed tốt hơn từng seed riêng lẻ khoảng 0.0026.

## Thay đổi so với V1H

| | V1H | V2H |
|---|---|---|
| Khuyến mãi bất thường | giữ nguyên | thay bằng ngày `d−7`, cả train và test |
| Uplift khuyến mãi | không | thêm vào input tĩnh và input tương lai |
| Fold | 5 (có 2016-08-15) | 4 fold 2017 |
| Epoch | 20, chọn từ epoch 8 | 12, chọn từ epoch 6 |
| Seed (FULL) | 4 | tối đa 8, dừng theo giới hạn 10.5 giờ (dự kiến 7) |
| Input dims (gần nhất / năm trước / tương lai / tĩnh) | 23 / 21 / 25 / 16 | 23 / 21 / 26 / 18 |

Kiến trúc, loss, optimizer, cách lấy mẫu origin, EMA và snapshot giống V1H.

## Làm sạch khuyến mãi

- Với mỗi cặp (ngày `d`, family `f`), đếm số cửa hàng có `onpromotion > 0`. Nếu số này vượt mức cao nhất của 365 ngày trước đó quá 3 cửa hàng, toàn bộ khuyến mãi của `f` ngày `d` được thay bằng ngày `d−7`.
- Quy tắc chỉ dùng cột `onpromotion`, vốn có sẵn cho cả tập test. Doanh số không được dùng.
- Quy tắc áp dụng giống nhau cho train và test:
  - Từ 2015 đến 15/08/2017 có 44 cặp (ngày, family) bị thay, khoảng 0.14%.
  - Không có cặp nào nằm trong 4 cửa sổ fold.
  - Trong test chỉ có ngày 2017-08-16, với 4 family nêu trên.
- Tổng khuyến mãi theo store và theo family được tính lại từ dữ liệu đã làm sạch.
- Tiền lệ ngày 2016-10-28: LINGERIE, MAGAZINES và PLAYERS AND ELECTRONICS có khuyến mãi đồng loạt đúng một ngày (từ 0 lên 19–25 cửa hàng rồi về 0). Doanh số không tăng mà còn thấp hơn hai tuần kề cận 0.19–0.27 log.

## Uplift khuyến mãi

Uplift được tính trên 112 ngày gần nhất của từng chuỗi:

```
uplift = (mean log-sales ngày có KM − mean log-sales ngày không KM) · n / (n + 14)
n = min(số ngày có KM, số ngày không KM)
```

- Giá trị được giới hạn trong [−3, 3].
- Chuỗi luôn có, hoặc luôn không có, khuyến mãi thì uplift = 0.
- Input tĩnh thêm `uplift` và tỉ lệ ngày có khuyến mãi.
- Input tương lai thêm `uplift · 1[promo > 0]`.

## Blend với V8.3

Cách blend giống V1H:

- Dựng lại OOF của công thức `recency` trong V8.3.
- Blend trong không gian `log1p` với 3 trọng số: `wfold`, 0.50 và 0.35. `submission.csv` là bản 0.50.
- Ngày bị đánh dấu (2017-08-16) chỉ dùng V8.3.

## Chế độ

| Mode | Fold | Seed | Epoch |
|---|---|---|---|
| SMOKE | 07-30 | 1 | 2 (mô hình nhỏ) |
| FAST | 06-28, 07-30 | 1 | 4 |
| FULL | 4 | ≤ 8 (giới hạn 10.5 giờ) | 12 |
| MAX | 4 | ≤ 12 (giới hạn 11 giờ) | 14 |
| REBUILD | như FULL | các seed có sẵn trong cache | không train |

Cache trong input (thư mục `dl_v2h_fit_cache` của lần chạy trước) được dùng lại nếu khớp cấu hình. Nhờ vậy có thể chạy tiếp để thêm seed.

## Output

Giống V1H, với tiền tố `dl_v2h_` và `submission_v2h_`. Danh sách (ngày, family) bị làm sạch trong test nằm ở khóa `test_promo_anomalies` của `dl_v2h_manifest.json`.

## Kết quả

| | 06-12 | 06-28 | 07-14 | 07-30 | TB | Public |
|---|---|---|---|---|---|---|
| V8.3 candidate_4 | 0.38088 | 0.36996 | 0.39009 | 0.42890 | 0.39246 | 0.37862 |
| V1H, E* = 11 (3 seed) | 0.37615 | 0.36718 | 0.38845 | 0.38961 | 0.38035 | |
| V2H | | | | | | |
| Blend wfold | | | | | | |
| Blend w = 0.50 | | | | | | 0.37414 |
| Blend w = 0.35 | | | | | | 0.37483 |
