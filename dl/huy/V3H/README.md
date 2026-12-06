# V3H — Dual-Context Seq2Seq, hurdle output, blend nhiều mô hình

Notebook: `Store_Sales_V3H_Hurdle_MultiBlend.ipynb` (pure PyTorch).

## Động lực

- V1H REBUILD blend 0.50 với V8.3 đạt public **0.37437**. Bản 0.35 đạt 0.37484, bản V8.3 thuần đạt 0.37862, nên trọng số tối ưu nằm quanh 0.5.
- Ngày 2017-08-16, tổng khuyến mãi là 30 539, gấp khoảng 1.6 lần mức trung vị của 8 ngày cùng thứ trước đó. Bốn family đã được V2H xử lý, nhưng các family còn lại cũng bị đẩy lên.
- Doanh số 0 chiếm 14.5% số dòng nhưng tới 22% sai số của V8.3.
- Trên LB, công thức `recency` của V8.3 thắng công thức tốt nhất theo validation. Điều này gợi ý tập test ưu tiên dữ liệu gần.
- Sai số của V1H và V8.3 tương quan 0.91–0.97. Blend thêm mô hình khác loại là nguồn cải thiện chính.

## Thay đổi so với V2H

| | V2H | V3H |
|---|---|---|
| Sửa khuyến mãi | thay theo (ngày, family), dùng `d−7` | thêm sửa theo cả ngày; phần theo (ngày, family) giữ nguyên |
| Đầu ra | `base + scale·resid + g·sd` | `σ(occ) · (base_pos + scale·resid + g·sd)` |
| Loss | MSE trên `log1p` | MSE + 0.2 · BCE(có bán) |
| Origin train | từ 2014-03-10, half-life 365, sàn 0.30 | từ 2015-01-01, half-life 180, sàn 0.15 |
| Blend | V2H + V8.3 | V3H + V2H + V1H + V8.3 (các output có sẵn trong input) |

Kiến trúc encoder/decoder, input uplift, 4 fold, 12 epoch, số seed và giới hạn thời gian giống V2H.

## Sửa khuyến mãi theo ngày

- Một ngày bị sửa khi thỏa cả hai điều kiện:
  - có ít nhất một family vượt mức cao nhất của 365 ngày trước đó quá 3 cửa hàng (quy tắc của V2H);
  - tổng khuyến mãi lớn hơn 1.45 lần trung vị của 8 ngày cùng thứ trước đó.
- Khuyến mãi của mọi chuỗi trong ngày đó được thay bằng trung vị của các ngày `d±7`, `d±14` không bị đánh dấu.
- Từ 2014 có 26 ngày bị sửa. Trong test chỉ có 2017-08-16: tổng giảm từ 30 539 xuống 16 709 (ngày 08-09 là 16 117, ngày 08-23 là 16 500).

## Hurdle output

- `base_pos`: baseline theo thứ trong tuần, chỉ tính trên các ngày có bán.
- `occ`: logit xác suất có bán, bằng tiên nghiệm `logit((n_pos + 0.5)/(n_obs + 1))` của 28 ngày gần nhất cộng với head của decoder. Head khởi tạo bằng 0.
- Dự đoán là `σ(occ) · μ`. Với log-sales, đây là kỳ vọng khi doanh số 0 cho `log1p = 0`.
- Lúc khởi tạo, `σ(occ) · base_pos` xấp xỉ mức trung bình 28 ngày, nên đầu ra ban đầu gần với V2H.

## Blend

- Notebook tự tìm trong input các file `dl_v1h_oof_predictions.npz`/`dl_v1h_test_predictions.npz` và `dl_v2h_*` tương ứng, kiểm tra nhãn từng fold, rồi lấy bản có OOF tốt nhất.
- Cùng với V8.3, mọi mô hình được blend trong không gian `log1p` trên các fold chung. Có 3 bản:

  | Bản | Trọng số |
  |---|---|
  | `global` | một bộ trọng số trên đơn hình (bước 0.02) |
  | `family` | trọng số riêng cho từng family, co 50% về `global` |
  | `anchor50` | V8.3 cố định 0.50, phần còn lại chia giữa các mô hình DL theo fold |

- `submission.csv` là `anchor50`, vì LB cho thấy 0.50 là tỉ lệ V8.3 tốt nhất.
- Mỗi bản có điểm trung bình fold và điểm leave-one-fold-out (LOFO), để đánh giá độ ổn định của trọng số.
- Ngày bị đánh dấu (2017-08-16): V1H và V2H nhận trọng số 0, các mô hình còn lại được chuẩn hóa lại.
- Nếu input chỉ có V1H REBUILD và V8.3, bản `anchor50` trùng với bài 0.37437. Sai khác tối đa là 8e-7 trong log; đã kiểm tra trên máy.

## Chế độ

Giống V2H: SMOKE, FAST, FULL (≤ 8 seed, giới hạn 10.5 giờ), MAX và REBUILD. Cache nằm trong `dl_v3h_fit_cache`.

## Kết quả

| | 06-12 | 06-28 | 07-14 | 07-30 | TB | Public |
|---|---|---|---|---|---|---|
| V8.3 candidate_4 | 0.38088 | 0.36996 | 0.39009 | 0.42890 | 0.39246 | 0.37862 |
| V1H, E* = 11 | 0.37615 | 0.36718 | 0.38845 | 0.38961 | 0.38035 | |
| V1H + V8.3, w = 0.50 | 0.37585 | 0.36564 | 0.38695 | 0.39978 | 0.38206 | 0.37437 |
| V3H | | | | | | |
| Blend anchor50 | | | | | | |
| Blend global | | | | | | |
| Blend family | | | | | | |
