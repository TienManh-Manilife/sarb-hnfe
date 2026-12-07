# V9H — Blend trọng số đều cho mô hình của nhóm, kèm hậu xử lý nhân quả

Notebook: `Store_Sales_V9H_Uniform_PostProcess.ipynb` (pure PyTorch, chạy trên CPU).

## Động lực

Mọi kiểm tra trong phần này dùng OOF của 10 mô hình trên 4 fold, mỗi mô hình 1 seed: V1H, V2H, V3H, mạng dòng của V5H, và 6 mô hình V7H/V8H. Kết quả:

| Cách blend | RMSLE trên 4 fold |
|---|---|
| Trọng số học trên fold, LOFO | 0.37571 |
| Như trên, co 25% / 50% / 75% về trọng số đều | 0.37569 / 0.37566 / 0.37564 |
| **Trọng số đều** | **0.37561** |
| Bỏ bớt thành viên, chọn tập con trên 3 fold rồi chấm fold thứ 4 | 0.37612 (tệ hơn) |

Trọng số đều thắng trọng số học trên fold. Đây là "forecast combination puzzle": khi các thành viên tương quan cao và số fold ít, sai số ước lượng trọng số lớn hơn phần được lợi. Trong blend của V7H, các trọng số tối ưu đã gần đều, khoảng 0.08–0.11.

**Hậu xử lý.** Các quy tắc được chấm trên 3 fold 06-28, 07-14, 07-30, dùng phần dư của fold liền trước:

| Quy tắc | Thay đổi trung bình | Fold 07-30 | Kết luận |
|---|---|---|---|
| Hiệu chỉnh mức theo phần dư fold trước, λ = 0.25–1 | +0.00001 đến +0.00099 | +0.0006 đến +0.0041 | loại |
| Sàn cho SCHOOL AND OFFICE SUPPLIES đang trong chiến dịch | +0.0001 đến +0.0009 | tệ hơn | loại |
| Momentum `β·(log(1+ȳ7) − log(1+ȳ28))`, β = 0.03–0.05 | −0.00007 đến −0.00008 | khoảng 0 | giữ, β = 0.04 |
| Về 0 nếu chuỗi không bán được gì trong 365 ngày (cửa hàng mở ≥ 365 ngày) | −0.00001 | 0 | giữ |

Kết quả trên 4 fold:
- trọng số đều: 0.37561;
- trọng số đều + momentum 0.04 + luật 365 ngày: **0.37556**;
- trọng số học trên fold (LOFO): 0.37571.

**Cửa sổ train.** Đổi cửa sổ train của `hurdle` sang 1100 ngày với 25% mẫu gần đây làm kết quả tệ hơn: trung bình 0.38143 so với 0.38084, fold 07-30 là 0.39533 so với 0.39139. V9H giữ cấu hình của V7H.

## Thay đổi so với V8H

| | V8H | V9H |
|---|---|---|
| Bản chính | `noV83`, trọng số học trên fold | `noV83_uniform_pp`: trọng số đều + momentum + luật 365 ngày |
| Seed | seed mới + V7H | seed mới (211–251) + V7H + V8H, gộp theo số seed và không đếm trùng phần V7H đã nằm trong V8H |
| REBUILD | cần cache V8H | chạy được chỉ với output V7H/V8H gắn vào: không train, vài phút |

Các mô hình và đặc trưng giữ nguyên như V8H: `store`, `hurdle`, `hurdle_matched`, `factor`, `adaptive`, `graph`.

## Hậu xử lý

```
P' = P + 0.04 · (log(1 + ȳ7) − log(1 + ȳ28))
P' = 0  nếu doanh số 365 ngày trước origin bằng 0 và chuỗi đã có từ ≥ 365 ngày
```

- `ȳk` là doanh số trung bình trên k ngày gần nhất mà cửa hàng mở cửa.
- Mọi đại lượng chỉ dùng dữ liệu trước origin.
- β = 0.04 được chọn trên fold. Hệ số này nhỏ hơn mức 0.052 mà đội amoogle công bố.

## Blend

| Bản | Thành viên | Trọng số |
|---|---|---|
| `noV83_uniform_pp` (`submission.csv`) | 6 mô hình V9H + V1H–V6H | đều, có hậu xử lý |
| `noV83_uniform` | như trên | đều, không hậu xử lý |
| `noV83` | như trên | học trên fold |
| `noV83_family` | như trên | theo family, co 50% |
| `global`, `anchor20` | có V8.3 | học trên fold / V8.3 cố định 0.20 |
| `pure` | chỉ 6 mô hình V9H | đều |

## Chế độ

| Mode | Ghi chú |
|---|---|
| FULL | train 6 mô hình với tối đa 8 seed mới, giới hạn 5.5 giờ |
| REBUILD | không train. Dùng cache V9H nếu có, nếu không thì dùng output V7H/V8H gắn vào. |
| SMOKE / FAST | kiểm tra kỹ thuật |

## Kết quả

| | Public |
|---|---|
| V7H global | 0.36826 |
| V8H noV83 | **0.36820** |
| V9H noV83_uniform_pp (REBUILD từ output V7H/V8H) | 0.36841 |
| V9H noV83_uniform | |

Trên LB, trọng số đều + hậu xử lý kém trọng số học trên fold 0.0002, ngược với kết quả fold (chênh 0.00015, trong mức nhiễu). Bản FULL nên ưu tiên `noV83`.
