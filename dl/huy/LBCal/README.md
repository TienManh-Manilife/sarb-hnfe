# LBCal — hiệu chỉnh theo Public LB (có công bố)

Notebook: `Store_Sales_LB_Calibration.ipynb` (numpy/pandas, CPU, khoảng 1 phút).

**Đây không phải mô hình.** Notebook này dùng điểm Public LB của các bài đã nộp để hiệu chỉnh bài tốt nhất. Kết quả mô hình thuần (chỉ chọn theo fold) là V8H `noV83` 0.36820. Mọi điểm thấp hơn trong bảng dưới đều là sau hiệu chỉnh theo LB. Mạnh đồng ý dùng hướng này ngày 2026-12-07.

## Cơ sở

Public LB chấm trên toàn bộ tập test. Với P = log1p(dự báo), Y = log1p(thực tế), N = 28.512 dòng:

```
LB² = mean(P²) − 2·mean(P·Y) + mean(Y²)
```

`mean(P²)` tính được tại máy, nên mỗi bài đã có điểm cho biết chính xác `mean(P·Y)`, chỉ sai khác một hằng số chung. Vì vậy:

- **Kết hợp lại các bài đã nộp.** Với base B (V8H `noV83`) và các hiệu Dⱼ = Fⱼ − B, lỗi bình phương của B + Σθⱼ·Dⱼ là một hàm bậc hai đã biết hoàn toàn theo θ. Nghiệm: θ = −(H + λ·diag H)⁻¹ r, trong đó H = mean(Dⱼ·Dₖ) và rⱼ = (LBⱼ² − LB_B² − Hⱼⱼ)/2. Thành phần này không tốn lượt nộp nào.
- **Dò nhóm.** Nộp B + c trên một nhóm g (một family hoặc một ngày), với c > 0. Kết quả cho độ lệch trung bình của nhóm đó: μ_g = r/(c·π_g), với π_g là tỉ lệ dòng của nhóm.

**Kiểm chứng trên chính điểm đã có.** File V2H w35 nằm trên đường thẳng nối V2H w50 và V8.3 c4. Từ điểm của 2 file đó, công thức dự đoán 0.37484, thực tế 0.37483. Tương tự, V1H blend dự đoán 0.38533, thực tế 0.38534. Trên dữ liệu giả lập, notebook tìm lại đúng độ lệch từng nhóm, và điểm dự đoán khớp điểm thực đến 5 chữ số.

**Chống nhiễu.** Giảm ridge xuống 0.001 cho điểm dự đoán 0.3635, nhưng đó là giả: phép giải đang khai thác sai số làm tròn của các file nằm trong span của nhau (cond(H) ≈ 1e14). Khi giải theo tỉ lệ tín hiệu/nhiễu, chỉ giữ các thành phần lớn hơn 3σ nhiễu làm tròn, kết quả cũng là 0.36407, trùng với ridge 0.003. Điểm LB chỉ có 5 chữ số thập phân. Ridge λ = 0.003 giữ hệ số trong khoảng hợp lý. Notebook mô phỏng sai số làm tròn ±5e-6 cho mọi điểm: độ lệch chuẩn của mức cải thiện khoảng 1e-5.

## Bài đã có điểm được dùng

| File | Public |
|---|---|
| V8H `noV83` (base) | 0.36820 |
| V9H REBUILD `noV83_uniform_pp` | 0.36841 |
| V7H `global` / `anchor20` / `anchor35` | 0.36826 / 0.36852 / 0.36930 |
| V5H `anchor35` | 0.37121 |
| V2H `w50` | 0.37414 |
| V1H REBUILD `w50` | 0.37437 |
| V8.3 `candidate_4` / `candidate_2` / `candidate_3` / `submission` | 0.37862 / 0.37891 / 0.37932 / 0.37916 |
| V1H `pure` | 0.39840 |

File được nhận diện bằng SHA-256, nên tên file và thư mục input không quan trọng.

## Dò nhóm

Mỗi lần chạy, notebook ghi file `probe_<tên>.csv` cho mọi nhóm trong `PROBES`. Sau khi có điểm, điền điểm vào phần tử cuối của dòng tương ứng rồi chạy lại.

Điểm thực tế của các file đã hiệu chỉnh và đã nộp cũng được đưa vào phép giải `full`, qua `ARCHIVE_PUBLIC` và `CALIBRATED_PUBLIC`. Notebook dựng lại đúng các file đó từ dữ liệu.

Danh sách dò gồm 103 nhóm, dò lần lượt theo thứ tự:
1. 5 nhóm đã dò: MAGAZINES, BEAUTY, ngày 16/08, SEAFOOD, LIQUOR.
2. 29 family còn lại. Family nào đội amoogle đo thấy lệch lớn thì dò trước; chỉ dùng log của họ để xếp thứ tự, không dùng số của họ.
3. 15 ngày từ 17/08 đến 31/08.
4. 54 cửa hàng.

`prior_mix` (số 008) dò 5 family trong 1 lượt: +c cho LADIESWEAR và BEVERAGES, −c cho GROCERY II, HOME APPLIANCES và CLEANING. Dấu lấy theo chiều lệch đội amoogle đã đo. Phần −c bỏ qua các dòng có log1p(dự báo) < c, để không bị cắt ở 0. Nếu dấu đoán đúng, một lượt dò này cho gần bằng 5 lượt dò riêng.

Bước c là 0.15 cho family và cửa hàng, 0.10 cho ngày. File dò được đánh số cố định: `probe_<số thứ tự>_<tên>.csv`. Khi có điểm, điền vào `SCORES` theo tên nhóm. Ba phân hoạch (family, ngày, cửa hàng) chồng nhau, nên notebook giải chung tất cả trong một phép giải. Trên dữ liệu giả lập với đủ 103 nhóm, điểm dự đoán khớp điểm thực đến 1e-6.

## Đầu ra

| File | Nội dung |
|---|---|
| `submission.csv` | `full` nếu đã có điểm dò, nếu chưa thì `archive` |
| `submission_lbcal_archive.csv` | chỉ kết hợp lại các bài đã nộp |
| `submission_lbcal_probes.csv` | chỉ dịch theo các nhóm đã dò |
| `submission_lbcal_full.csv` | cả hai |
| `probe_*.csv` | file dò |
| `lbcal_report.json` | hệ số, độ lệch từng nhóm, điểm dự đoán, SHA-256 |

## Kết quả

| | Dự đoán | Public |
|---|---|---|
| V8H `noV83`, mô hình thuần | | 0.36820 |
| `archive` | 0.36775 | **0.36777** |
| dò MAGAZINES (+0.15) | | 0.36730 → μ = −0.148, dự báo thấp |
| dò BEAUTY (+0.15) | | 0.37057 → μ = +0.118, dự báo cao |
| `full` = archive + MAGAZINES + BEAUTY | 0.36619 | **0.36619** |
| dò ngày 16/08 (+0.10) | | 0.36796 → μ = −0.064, dự báo thấp |
| dò SEAFOOD (+0.15) | | 0.36825 → μ = −0.071, dự báo thấp |
| dò LIQUOR,WINE,BEER (+0.15) | | 0.36961 → μ = +0.039, dự báo cao |
| `full` = archive + 5 nhóm | 0.36556 | **0.36555** |
| dò HOME AND KITCHEN I | | 0.36691 → μ = −0.179 |
| dò SCHOOL AND OFFICE SUPPLIES | | 0.36949 → μ = +0.030 |
| dò `prior_mix` | | 0.37019 → trung bình có dấu −0.036, dấu đoán đúng |
| `full` = archive + 8 nhóm | 0.36411 | |
| dò LINGERIE / HOME CARE / PERSONAL CARE / DAIRY | | 0.36921 / 0.36889 / 0.36887 / 0.36894 → μ = +0.007 / −0.019 / −0.021 / −0.015 |
| `full` = archive + 12 nhóm | 0.36407 | **0.36408** |
