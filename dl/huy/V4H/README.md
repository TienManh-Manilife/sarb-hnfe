# V4H — Patch-Transformer và blend tất cả các phiên bản

Notebook: `Store_Sales_V4H_PatchTransformer_Stack.ipynb` (pure PyTorch).

## Động lực

- Public hiện có:

  | Bài nộp | Public |
  |---|---|
  | V1H + V8.3, w = 0.50 | 0.37437 |
  | V1H + V8.3, w = 0.35 | 0.37484 |
  | V2H + V8.3, w = 0.50 | **0.37414** |
  | V2H + V8.3, w = 0.35 | 0.37483 |

  Sửa khuyến mãi và tăng số seed có giúp, nhưng mức cải thiện nhỏ.
- Mọi bản V1H–V3H đều dùng encoder GRU. GRU chiếm phần lớn thời gian (80 s/epoch trên T4) và các bản này có sai số tương quan cao với nhau.
- Test nhỏ trên CPU (fold 07-30, `d_model` 32, 5 epoch; chỉ để so sánh tương đối):

  | Cấu hình | RMSLE |
  |---|---|
  | GRU, toàn bộ lịch sử (V2H) | 0.4546 |
  | GRU, 2015+ và hurdle (V3H) | 0.4609 |
  | Patch, toàn bộ lịch sử | **0.4527** |
  | Patch, 2015+ | 0.4619 |
  | Patch, toàn bộ lịch sử và hurdle | 0.4769 |
  | Patch, 2015+ và hurdle | 0.4704 |

  Đầu ra hurdle làm kết quả kém đi ở cả hai loại encoder, nên V4H không dùng hurdle mặc định.

## Kiến trúc

Pipeline dữ liệu giữ nguyên như V3H: sửa khuyến mãi theo cả ngày và theo (ngày, family), input uplift, cùng nhóm input. Encoder đổi thành Transformer trên patch tuần:

```
112 ngày gần nhất → 16 patch × 7 ngày ─┐
72 ngày năm trước → 9 patch × 8 ngày ──┴── Transformer encoder 2 lớp (pre-norm) → memory 25 token
16 ngày tương lai ── Decoder x2 (self-attn, cross-attn, FFN), query cộng trung bình các patch gần nhất
log1p(sales) = base + scale·resid + g1·sd1 + g2·sd2
```

- `d_model` 128, 4 head, dropout 0.1, khoảng 0.74M tham số.
- Một bước train nhanh hơn encoder GRU khoảng 3.3 lần (đo trên CPU).

## Biến thể

Mỗi seed train lần lượt các biến thể trong `variants`. Mỗi biến thể chọn epoch riêng và là một thành viên riêng trong blend.

| Tên | Encoder | Hurdle | Origin train | Half-life | Mặc định |
|---|---|---|---|---|---|
| `pf` | patch | không | từ 2014-03-10 | 365, sàn 0.30 | có |
| `pn` | patch | không | từ 2015-01-01 | 180, sàn 0.15 | có |
| `ph` | patch | có | từ 2014-03-10 | 365 | |
| `pr` | patch | có | từ 2015-01-01 | 180 | |
| `gr` | GRU | có | từ 2015-01-01 | 180 | |

## Blend

- Các thành viên gồm `v4h_pf`, `v4h_pn`, cộng với V1H, V2H, V3H và V8.3 nếu output của chúng được gắn vào input.
- Notebook đọc các file `dl_v{1,2,3}h_oof_predictions.npz` và `dl_v{1,2,3}h_test_predictions.npz`, kiểm tra nhãn của từng fold, và lấy bản có OOF tốt nhất.
- Có ba cách blend, cùng cách tính như V3H; bản chính (`submission.csv`) là `anchor50`:
  - `global`: một bộ trọng số chung cho mọi family;
  - `family`: trọng số riêng từng family, co 50% về `global`;
  - `anchor50`: V8.3 cố định 0.50, phần còn lại chia cho các mô hình DL theo fold.
- Lưới trọng số có bước 0.02 khi có tối đa 4 trọng số tự do, và 0.05 khi nhiều hơn.
- Ngày 2017-08-16, V1H và V2H nhận trọng số 0.

## Chế độ

| Mode | Fold | Seed | Epoch |
|---|---|---|---|
| SMOKE | 07-30 | 1 | 2 (mô hình nhỏ) |
| FAST | 06-28, 07-30 | 1 | 4 |
| FULL | 4 | ≤ 10 (giới hạn 10.5 giờ) | 12 |
| MAX | 4 | ≤ 14 (giới hạn 11 giờ) | 14 |
| REBUILD | như FULL | các seed có sẵn trong cache | không train |

Cache nằm trong `dl_v4h_fit_cache`, tên file gồm cả tên biến thể. Có thể chạy tiếp để thêm seed.

## Output

Giống V3H, với tiền tố `dl_v4h_` và `submission_v4h_`. File `dl_v4h_oof_predictions.npz` và `dl_v4h_test_predictions.npz` chứa:

- `v4h`: trung bình của các biến thể;
- `v4h_pf`, `v4h_pn`: từng biến thể riêng.

## Kết quả

| | 06-12 | 06-28 | 07-14 | 07-30 | TB | Public |
|---|---|---|---|---|---|---|
| V8.3 candidate_4 | 0.38088 | 0.36996 | 0.39009 | 0.42890 | 0.39246 | 0.37862 |
| V2H + V8.3, w = 0.50 | | | | | | 0.37414 |
| V4H pf | | | | | | |
| V4H pn | | | | | | |
| Blend anchor50 | | | | | | |
| Blend global | | | | | | |
| Blend family | | | | | | |
