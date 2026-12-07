# V8H — V7H + mạng graph giữa các cửa hàng, thêm seed, blend chỉ gồm mô hình của nhóm

Notebook: `Store_Sales_V8H_Graph_TeamStack.ipynb` (pure PyTorch, chạy trên CPU).

## Động lực

Public của V7H:

| Bản | Public |
|---|---|
| `global` (V8.3 khoảng 0.08) | **0.36826** |
| `anchor20` (V8.3 0.20) | 0.36852 |
| `anchor35` (V8.3 0.35) | 0.36930 |
| V5H `submission.csv` | 0.37121 |

- **V8.3 gần như không còn giúp.** Một đường cong bậc hai qua 3 điểm V7H cho tỉ lệ V8.3 tối ưu khoảng 0.04. Với tỉ lệ 0, điểm ước tính khoảng 0.36827, chỉ chênh vài phần trăm nghìn so với bản tốt nhất.
- **Trọng số tối ưu trên fold gần như chia đều** giữa các mô hình (0.08–0.11 mỗi mô hình). Mỗi mô hình đều đóng góp, nên thêm seed còn giúp.
- **Mô hình `graph`** của bản tham khảo chưa có trong V7H. Nó cho các cửa hàng "nhìn" lẫn nhau trong cùng một family, trong khi `store` và `hurdle` cho các family nhìn lẫn nhau trong cùng một cửa hàng.

## Thay đổi so với V7H

| | V7H | V8H |
|---|---|---|
| Mô hình | `store`, `hurdle`, `hurdle_matched`, `factor`, `adaptive` | thêm `graph` |
| Seed | tối đa 6 | seed mới (tối đa 8), cộng với seed của V7H khi gắn output V7H |
| Bản chính | `anchor20` (có V8.3) | `noV83`: chỉ V1H–V8H, trọng số học trên fold |

## Mô hình `graph`

- **Mẫu:** một cặp (origin, ngày đích, family). 54 cửa hàng là 54 token.
- **Đặc trưng của mỗi token:**
  - mức log-sales và tỉ lệ ngày có bán trên các cửa sổ 3–365 ngày;
  - cùng thứ 2–26 tuần;
  - khi có/không khuyến mãi;
  - 3 cửa sổ quanh `t − 364` và `t − 728`;
  - khuyến mãi của family và giỏ 14 family chính;
  - hiệp phương sai giữa doanh số và khuyến mãi;
  - pha mùa tựu trường của năm trước;
  - ngày lễ.
- **Kiến trúc:** embedding cửa hàng và embedding (family, cửa hàng). Attention 4 head giữa 54 cửa hàng, cộng một bias học được cho từng cặp cửa hàng. Context lịch theo family.
- **Đầu ra:** `σ(p) · m + c`. Hai đại lượng p và m được dịch theo một hỗn hợp có trọng số học được của các mức lịch sử. Loss gồm MSE + 0.09·BCE + 0.09·MSE(mức khi có bán).
- **Huấn luyện:** 52k mẫu, 4000 bước, batch 44. Có 5% mẫu được thay khuyến mãi bằng mức cao (bậc 90%) để mô hình chịu được khuyến mãi bất thường.

## Kiểm tra trên CPU

Mỗi mô hình 1 seed.

| | 06-12 | 06-28 | 07-14 | 07-30 | TB |
|---|---|---|---|---|---|
| graph | 0.38187 | 0.37006 | 0.38527 | 0.39353 | 0.38268 |
| hurdle | 0.37819 | 0.36944 | 0.38433 | 0.39139 | 0.38084 |
| store | 0.37988 | 0.36960 | 0.38717 | 0.39630 | 0.38324 |

Blend, chấm LOFO (trọng số học trên 3 fold, chấm fold còn lại):

| Thành viên | LOFO |
|---|---|
| V1H–V3H + mô hình V7H + mạng dòng V5H, không V8.3 | 0.37604 |
| như trên + `graph` | **0.37571** |
| như trên + `graph` + V8.3 | 0.37591 |

Chronos-2 (Amazon, zero-shot, có biến khuyến mãi và ngày lễ) đạt 0.41131 trên fold 07-30. Thêm vào blend chỉ giảm từ 0.38534 xuống 0.38531, nên không đưa vào V8H.

## Blend

| Bản | Thành viên |
|---|---|
| `noV83` (`submission.csv`) | V8H + V1H–V7H, không V8.3 |
| `noV83_family` | như `noV83`, trọng số riêng theo family, co 50% về chung |
| `global` | có V8.3 |
| `anchor20` | V8.3 cố định 0.20 |
| `pure` | chỉ 6 mô hình V8H |

Khi output V7H được gắn vào input, mỗi mô hình V7H được gộp với seed mới của chính mô hình đó trong V8H, theo tỉ lệ số seed. Khi đó V7H không còn là một thành viên riêng trong blend.

## Chế độ

| Mode | Seed |
|---|---|
| SMOKE | 1 (rút gọn, fold 07-30) |
| FAST | 1 (2 fold) |
| FULL | ≤ 8, giới hạn 5.5 giờ |
| MAX | ≤ 12, giới hạn 11 giờ |
| REBUILD | các seed có trong cache |

## Kết quả

| | Public |
|---|---|
| V7H global (bài tốt nhất trước đó) | 0.36826 |
| V8H noV83 | **0.36820** |
| V8H noV83_family | |
| V8H global | |
