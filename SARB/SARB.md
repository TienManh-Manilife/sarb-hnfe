# Giải pháp SARB - DỰ BÁO DOANH SỐ BÁN HÀNG — STORE SALES TIME SERIES FORECASTING

**Báo cáo môn Học máy (INT3405) — Giải pháp Non-Deep Learning: Seasonal Analogue Residual Boosting (SARB)**

**Phạm vi:** Bài toán, phân tích dữ liệu, tiền xử lý và trích xuất đặc trưng, ý tưởng, kiến trúc, thực nghiệm và XAI.

**Kết quả RMSLE trên Kaggle:** 0.40233

## Tóm tắt

SARB kết hợp Seasonal Analogue Baseline với hai nhánh LightGBM (direct và residual), một nhánh CatBoost residual và ensemble thích nghi theo nhóm sản phẩm. Bộ dữ liệu gồm 3.000.888 bản ghi train, 54 cửa hàng, 33 nhóm sản phẩm và 1.782 chuỗi. Mô hình sử dụng 142 đặc trưng, dự báo trực tiếp 16 ngày. RMSLE trung bình ba Development fold của cấu hình family là **0,377077**; đánh giá LOFO là **0,377680**; Audit độc lập với chọn trọng số đạt **0,400890**, giảm **20,59%** so với baseline (0,504823). TreeSHAP cho thấy nhánh direct phụ thuộc mạnh vào seasonal analogue và thống kê trượt, trong khi nhánh residual sử dụng khuyến mãi, mùa vụ và lag để điều chỉnh mức cơ sở. XAI toàn hệ thống xác nhận vai trò lớn của baseline trong hàm dự báo; đây là giải thích hành vi mô hình, không phải bằng chứng nhân quả.

## Mục lục

- [1. Bài toán](#1-bài-toán)
- [2. Phân tích dữ liệu](#2-phân-tích-dữ-liệu)
- [3. Tiền xử lý và trích xuất đặc trưng](#3-tiền-xử-lý-và-trích-xuất-đặc-trưng)
- [4. Ý tưởng Non-DL](#4-ý-tưởng-non-dl)
- [5. Kiến trúc Non-DL](#5-kiến-trúc-non-dl)
- [6. Phân tích kết quả và XAI](#6-phân-tích-kết-quả-và-xai)

# 1. Bài toán

Dự án nghiên cứu dự báo doanh số bán hàng hằng ngày của chuỗi siêu thị Corporación Favorita tại Ecuador. Đơn vị dự báo là cặp cửa hàng và nhóm sản phẩm, thay vì tổng doanh số toàn hệ thống. Dữ liệu chuẩn gồm 54 cửa hàng, 33 nhóm sản phẩm và thời hạn dự báo 16 ngày. Với lưới đầy đủ, hệ thống cần xử lý 1.782 chuỗi thời gian và tạo 28.512 dự báo cho một cửa sổ tương lai.

Bài toán thuộc nhóm dự báo đa chuỗi, đa bước và có biến ngoại sinh (multi-series, multi-horizon forecasting with exogenous variables). Các chuỗi có thể khác nhau về mức nhu cầu, tính mùa vụ, sự biến động và tỷ lệ doanh số bằng 0. Một mô hình học riêng từng chuỗi có thể thiếu dữ liệu để nhận dạng các quy luật hiếm; ngược lại, mô hình toàn cục cần phân biệt được ngữ cảnh riêng của mỗi cửa hàng và nhóm sản phẩm. Đặc biệt, doanh số trong tương lai là không quan sát được tại thời điểm dự báo, trong khi một số thông tin lịch và khuyến mãi được cung cấp trước. Sự phân biệt này quyết định cách xây dựng dữ liệu để tránh rò rỉ.

Ký hiệu $y_{t,s,f}\geq 0$ là doanh số ngày $t$, cửa hàng $s$, nhóm sản phẩm $f$. Tại thời điểm gốc dự báo $o$, với $h\in\{1,\ldots,16\}$, mô hình ước lượng:

$$\widehat y_{o+h,s,f}=F_\theta(\mathcal H_{\leq o},\mathcal C_{o+h},\mathcal M_{s,f},h),$$

trong đó $\mathcal H$ là lịch sử quan sát, $\mathcal C$ là ngữ cảnh tương lai hợp lệ, $\mathcal M$ là metadata tĩnh. Đầu ra là một vector dự báo có thứ tự theo lưới thời gian–chuỗi. SARB học trong không gian $z=\log(1+y)$, sau đó khôi phục $\widehat y=\exp(\max(0,\widehat z))-1$.

| Thành phần      | Nội dung                                                                  |
| --------------- | ------------------------------------------------------------------------- |
| Input lịch sử   | Doanh số, khuyến mãi, giao dịch, giá dầu đến forecast origin              |
| Input tương lai | Ngày dự báo, horizon, lịch ngày lễ/sự kiện và khuyến mãi được cung cấp    |
| Input tĩnh      | Cửa hàng, nhóm sản phẩm, thành phố, tỉnh, loại và cụm cửa hàng            |
| Output mô hình  | Giá trị doanh số dự báo không âm                                          |
| Output cuộc thi | `submission.csv` gồm `id` và `sales`, khớp thứ tự các ID trong `test.csv` |
| Độ đo chính     | RMSLE                                                                     |

# 2. Phân tích dữ liệu

## 2.1. Tổng quan dữ liệu và mối quan hệ

Bộ dữ liệu được chia thành các bảng sự kiện theo thời gian và các bảng mô tả. Bảng `train` là nguồn nhãn; bảng `test` xác định đối tượng cần dự báo. Các nguồn ngoại sinh bổ sung ngữ cảnh thay vì được xem là biến mục tiêu.

![Hình 2.1. ERD logic từ notebook; các đường nối là quan hệ khóa logic, không phải ràng buộc vật lý.](figures/erd.png)

_Hình 2.1. ERD logic từ notebook; các đường nối là quan hệ khóa logic, không phải ràng buộc vật lý.._

| Tệp                     | Các trường nghiệp vụ chính                                            | Khóa liên kết logic                                      |
| ----------------------- | --------------------------------------------------------------------- | -------------------------------------------------------- |
| `train.csv`             | `id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion`           | `(date, store_nbr, family)`                              |
| `test.csv`              | `id`, `date`, `store_nbr`, `family`, `onpromotion`                    | `(date, store_nbr, family)`                              |
| `stores.csv`            | `store_nbr`, `city`, `state`, `type`, `cluster`                       | `store_nbr`                                              |
| `transactions.csv`      | `date`, `store_nbr`, `transactions`                                   | `(date, store_nbr)`                                      |
| `oil.csv`               | `date`, `dcoilwtico`                                                  | `date`                                                   |
| `holidays_events.csv`   | `date`, `type`, `locale`, `locale_name`, `description`, `transferred` | ngày và phạm vi địa lý; một ngày có thể có nhiều sự kiện |
| `sample_submission.csv` | `id`, `sales`                                                         | `id`; dùng tham khảo định dạng nếu tồn tại               |

### Kích thước và phạm vi thời gian

| table             |    rows | columns | MB tệp |  MB RAM | date_min   | date_max   |
| :---------------- | ------: | ------: | -----: | ------: | :--------- | :--------- |
| train             | 3000888 |       6 |  121.8 | 452.407 | 2013-01-01 | 2017-08-15 |
| test              |   28512 |       5 |  1.022 |    4.07 | 2017-08-16 | 2017-08-31 |
| stores            |      54 |       5 |  0.001 |    0.01 | —          | —          |
| oil               |    1218 |       2 |  0.021 |   0.082 | 2013-01-01 | 2017-08-31 |
| holidays_events   |     350 |       6 |  0.022 |   0.105 | 2012-03-02 | 2017-12-26 |
| transactions      |   83488 |       3 |  1.553 |   6.262 | 2013-01-01 | 2017-08-15 |
| sample_submission |   28512 |       2 |  0.342 |   0.456 | —          | —          |

Train có 1.684 ngày thực sự quan sát; toàn bộ trục lịch train gồm 1.688 ngày. Tập test có đầy đủ 16 ngày × 1.782 chuỗi. Metadata gồm 22 thành phố, 16 tỉnh, 5 loại cửa hàng và 17 cluster. Các cột ID, mã cửa hàng, số khuyến mãi và giao dịch đọc ở kiểu int64; sales và giá dầu float64; ngày, family, city, state, type đọc ở object trước chuyển kiểu; transferred là bool. Dung lượng RAM ở bảng là dung lượng DataFrame ghi nhận, không phải peak RAM quá trình huấn luyện.

## 2.2. Chất lượng dữ liệu

Cần phân biệt lỗi dữ liệu với sự kiện kinh doanh thật. Phân tích chất lượng dùng toàn bộ train/test, trong khi EDA ở mục 2.3–2.6 chỉ sử dụng doanh số đến 12/06/2017.

| table             | missing_cells | duplicate_rows | duplicate_key_rows |
| :---------------- | ------------: | -------------: | :----------------- |
| train             |             0 |              0 | 0                  |
| test              |             0 |              0 | 0                  |
| stores            |             0 |              0 | 0                  |
| oil               |            43 |              0 | 0                  |
| holidays_events   |             0 |              0 | —                  |
| transactions      |             0 |              0 | 0                  |
| sample_submission |             0 |              0 | 0                  |

- Chỉ `oil.dcoilwtico` có 43 giá trị thiếu (3,5304% trên 1.218 hàng). Mọi cột còn lại trong các bảng đều không thiếu ở mức ô.
- Không phát hiện hàng trùng; không có khóa trùng ở các bảng có kiểm tra khóa. Holidays có thể chứa nhiều sự kiện cùng ngày nên không dùng ngày làm khóa duy nhất.
- Tất cả các kiểm tra số âm, số vô cực, giá trị số không parse được và ngày không parse được đều trả về 0.
- Không có cửa hàng nằm ngoài metadata, family test ngoài train, ngày/ID trùng train–test hoặc ID test không khớp sample submission. Test bắt đầu đúng một ngày sau train.
- Bốn ngày 25/12 trong các năm 2013–2016 thiếu toàn bộ 1.782 cặp: 7.128 ô doanh số chưa quan sát trên lưới train. Không tự động coi chúng là doanh số 0; nguyên nhân thực tế không được xác nhận bằng artifact.
- Train có 939.130 giá trị sales bằng 0 (31,2951% số bản ghi). Đây là quan sát hợp lệ, khác với ngày không có bản ghi.

### Kiểm tra ngoại lai theo IQR

| table             | column       |     q1 |      q3 |    lower |   upper | outliers | observed |
| :---------------- | :----------- | -----: | ------: | -------: | ------: | -------: | -------: |
| train             | sales        |      0 | 195.847 | -293.771 | 489.618 |   447105 |  3000888 |
| train             | onpromotion  |      0 |       0 |        0 |       0 |   611329 |  3000888 |
| test              | onpromotion  |      0 |       6 |       -9 |      15 |     3325 |    28512 |
| oil               | dcoilwtico   | 46.405 |   95.66 |  -27.477 | 169.542 |        0 |     1175 |
| transactions      | transactions |   1046 |    2079 |   -503.5 |  3628.5 |     4583 |    83488 |
| sample_submission | sales        |      0 |       0 |        0 |       0 |        0 |    28512 |

Có 447.105 doanh số vượt ngưỡng IQR (14,8991% train). Với onpromotion ở train, Q1=Q3=0 nên IQR đánh dấu toàn bộ 611.329 giá trị dương. Đây là hạn chế của tiêu chí trên phân phối nhiều zero, không phải bằng chứng các khuyến mãi đó sai. Các doanh số lớn có thể phản ánh cửa hàng lớn, family phổ biến hoặc sự kiện thực. Do đó notebook chỉ dùng IQR để chẩn đoán, không xóa hoặc winsorize các mẫu.

## 2.3. Phân phối doanh số

Phân tích khám phá sử dụng **2.886.840 bản ghi**, từ 01/01/2013 đến 12/06/2017, tức trước cửa sổ validation đầu tiên. Cách chọn này tránh dùng kết quả EDA trên các nhãn Audit để giải thích thiết kế ban đầu.

| Không gian |       count |    mean |     std | min | 25% |    50% |    75% |    95% |     99% |     max | skewness | zero_ratio |
| :--------- | ----------: | ------: | ------: | --: | --: | -----: | -----: | -----: | ------: | ------: | -------: | ---------: |
| sales      | 2.88684e+06 | 353.243 | 1093.34 |   0 |   0 |     10 | 192.85 |   1935 | 5441.01 |  124717 |   7.4838 |     0.3196 |
| log_sales  | 2.88684e+06 |  2.8994 |  2.6978 |   0 |   0 | 2.3979 | 5.2671 | 7.5684 |  8.6019 | 11.7338 |   0.4199 |     0.3196 |

![Hình 2.2. Phân phối sales và log1p(sales). Nguồn: analysis/sales_distribution.png](figures/sales_distribution.png)

_Hình 2.2. Phân phối sales và log1p(sales). Nguồn: analysis/sales_distribution.png._

Trung bình sales là 353,24 nhưng trung vị chỉ 10; P95 là 1.935, P99 là 5.441,01 và cực đại 124.717. Chênh lệch lớn giữa trung bình và trung vị cho thấy đuôi phải dài. Skewness giảm từ 7,4838 xuống 0,4199 sau log1p; tỷ lệ zero vẫn giữ nguyên 31,9587%. Log1p không loại bỏ doanh số thấp, đồng thời giảm ảnh hưởng của những giá trị rất lớn lên mục tiêu hồi quy. Điều này phù hợp với RMSLE của cuộc thi. Không khẳng định log-sales có phân phối chuẩn chỉ dựa vào skewness.

## 2.4. Xu hướng và mùa vụ theo thời gian

![Hình 2.3. Tổng doanh số theo ngày, tháng, thứ và tháng trong năm.](figures/sales_over_time.png)

_Hình 2.3. Tổng doanh số theo ngày, tháng, thứ và tháng trong năm.._

![Hình 2.4. Tự tương quan của tổng doanh số theo ngày.](figures/sales_acf.png)

_Hình 2.4. Tự tương quan của tổng doanh số theo ngày.._

Tổng doanh số bình quân ngày tăng từ khoảng 385.767 (2013) lên 790.834 (2016); năm 2017 đến 12/06 đạt 860.899. Các mức này là tổng toàn hệ thống, có thể chịu ảnh hưởng của quy mô hoạt động và sự xuất hiện của cửa hàng/sản phẩm mới, không nhất thiết là tăng trưởng của từng chuỗi. Chủ nhật có trung bình 815.729, thứ Bảy 763.550; thứ Năm thấp nhất 499.160. Trung bình Chủ nhật cao hơn thứ Năm khoảng 63,42%. Tháng 12 có mức bình quân 808.565, cao nhất trong bảng tháng; không tách riêng tác động lễ và thay đổi theo năm.

| lag | autocorrelation |
| --: | --------------: |
|   1 |          0.7638 |
|   7 |          0.8431 |
|  14 |          0.8169 |
|  28 |          0.7742 |
|  56 |          0.7422 |

ACF tại lag 7 (0,8431) cao hơn lag 1 (0,7638), các lag 14, 28, 56 vẫn cao. Đây là bằng chứng mô tả rõ ràng cho chu kỳ tuần ở cấp tổng doanh số. ACF tính trên chuỗi tổng chưa loại hết xu hướng nên không được xem là bằng chứng mùa vụ của mọi family. SARB sử dụng cùng thứ trong tuần, lag theo origin và thống kê nhiều cửa sổ để khai thác cả tính tuần lẫn mức hiện tại. Các mốc 364/728 ngày bảo toàn thứ trong tuần; không có thực nghiệm STL riêng trong artifact.

## 2.5. Khác biệt theo cửa hàng và nhóm sản phẩm

![Hình 2.5. Tổng doanh số theo cửa hàng.](figures/sales_by_store.png)

_Hình 2.5. Tổng doanh số theo cửa hàng.._
| store_nbr | city | type | total_sales | mean_sales |
|------------:|:-------|:-------|--------------:|-------------:|
| 44 | Quito | A | 5.92474e+07 | 1108.26 |
| 45 | Quito | A | 5.18774e+07 | 970.4 |
| 47 | Quito | A | 4.85257e+07 | 907.7 |
| 3 | Quito | D | 4.81674e+07 | 901 |
| 49 | Quito | A | 4.12101e+07 | 770.86 |

Cửa hàng 44, 45, 47, 3 và 49 đều ở Quito, dẫn đầu tổng doanh số trong EDA. Cửa hàng 52 ở Manta chỉ đạt khoảng 1,265 triệu, so với 59,247 triệu ở cửa hàng 44. Chênh lệch này ủng hộ việc cung cấp ID, loại, cluster và đặc trưng tổng hợp cửa hàng thay vì áp dụng một mức nhu cầu chung. Không đủ dữ liệu để quy nguyên nhân chỉ cho địa lý hay loại cửa hàng.

![Hình 2.6. Doanh số và tỷ lệ zero theo nhóm sản phẩm.](figures/sales_by_family.png)

_Hình 2.6. Doanh số và tỷ lệ zero theo nhóm sản phẩm.._
| family | total_sales | mean_sales | log_sales_mean | zero_ratio |
|:-------------|--------------:|-------------:|-----------------:|-------------:|
| GROCERY I | 3.27668e+08 | 3745.63 | 7.4635 | 0.0838 |
| BEVERAGES | 2.04772e+08 | 2340.78 | 6.8969 | 0.0838 |
| PRODUCE | 1.14543e+08 | 1309.36 | 4.3671 | 0.2948 |
| CLEANING | 9.31135e+07 | 1064.4 | 6.3306 | 0.0838 |
| DAIRY | 6.14471e+07 | 702.413 | 5.775 | 0.0838 |
| BREAD/BAKERY | 4.02446e+07 | 460.043 | 5.4708 | 0.0838 |
| POULTRY | 3.05351e+07 | 349.053 | 5.0414 | 0.084 |
| MEATS | 2.97806e+07 | 340.427 | 5.0914 | 0.0838 |

GROCERY I, BEVERAGES và PRODUCE chiếm 63,44% tổng doanh số EDA. BOOKS có tỷ lệ zero 96,92%, BABY CARE 94,37%, SCHOOL AND OFFICE SUPPLIES 74,81%, HOME APPLIANCES 73,54%. Sự phân hóa này gợi ý mô hình cần nhận diện nhu cầu gián đoạn và cho phép kết hợp nhánh dự báo theo family. Một sai số tuyệt đối nhỏ trên sản phẩm ít bán vẫn có thể lớn trên thang tương đối; vì vậy không đánh giá bằng duy nhất MAE.

## 2.6. Các yếu tố ngoại sinh

![Hình 2.7. Khuyến mãi, giao dịch, giá dầu và sự kiện quốc gia.](figures/exogenous_analysis.png)

_Hình 2.7. Khuyến mãi, giao dịch, giá dầu và sự kiện quốc gia.._
| promotion_active | count | mean | median | sum |
|:-------------------|--------:|---------:|---------:|------------:|
| False | 2325166 | 161.081 | 3 | 3.7454e+08 |
| True | 561674 | 1148.73 | 382.575 | 6.45215e+08 |

Doanh số trung bình của các dòng có khuyến mãi đạt 1.148,74, gấp khoảng 7,13 lần 161,08 của các dòng không khuyến mãi. Trung vị tương ứng 382,575 và 3. Đây là mối liên hệ quan sát, có thể do family/cửa hàng và lựa chọn thời điểm khuyến mãi; không suy ra khuyến mãi gây tăng đúng 7,13 lần.

| Biến         |   sales | onpromotion | transactions |     oil |
| :----------- | ------: | ----------: | -----------: | ------: |
| sales        |       1 |       0.568 |       0.6719 | -0.6982 |
| onpromotion  |   0.568 |           1 |       0.1923 | -0.6283 |
| transactions |  0.6719 |      0.1923 |            1 | -0.2954 |
| oil          | -0.6982 |     -0.6283 |      -0.2954 |       1 |

Tương quan Pearson giữa tổng doanh số ngày với giao dịch là +0,6719, với khuyến mãi +0,5680 và giá dầu −0,6982. Tương quan giá dầu có thể đồng biến với xu hướng thời gian theo chiều ngược, không chứng minh tác động nhân quả. Traffic và dầu tương lai không có sẵn tại forecast origin nên chỉ dùng lịch sử. Ngày lễ và sự kiện có nhiều loại:

| type       | days | mean_sales | mean_other_days |
| :--------- | ---: | ---------: | --------------: |
| Holiday    |   40 |     614994 |          629845 |
| Transfer   |    6 |     848426 |          628664 |
| Bridge     |    3 |     796110 |          629169 |
| Additional |   29 |     929777 |          624004 |
| Event      |   55 |     757394 |          624983 |
| Work Day   |    5 |     663185 |          629374 |

Additional, Transfer, Bridge và Event có mức doanh số trung bình cao hơn ngày khác trong bảng; Holiday thông thường thấp hơn nhẹ. Nhóm Bridge chỉ có ba ngày, Transfer sáu ngày nên không kết luận quy luật ổn định. Event được mã hóa cùng phạm vi địa lý; ngày làm bù không đồng nhất với nghỉ lễ.

## 2.7. Tổng hợp phát hiện và định hướng mô hình

| Phát hiện từ EDA                  | Hệ quả đối với SARB                                                             |
| --------------------------------- | ------------------------------------------------------------------------------- |
| Phân phối lệch phải, nhiều zero   | Log1p, mục tiêu RMSLE, đặc trưng nhu cầu gián đoạn                              |
| Chu kỳ tuần mạnh và xu hướng tăng | Same-weekday analogue, lag, rolling mean, annual level adjustment               |
| Khác biệt lớn theo store/family   | Global model với categorical và hierarchical features, family-specific blending |
| Khuyến mãi liên hệ mạnh với sales | Giữ promo_raw, thêm promo_ref/cờ và uplift lịch sử                              |
| Traffic/oil có liên hệ với sales  | Chỉ sử dụng thống kê đến origin, không đưa tương lai chưa biết                  |
| Bốn ngày thiếu toàn bộ bản ghi    | Panel NaN, thống kê bỏ qua NaN, không gán zero                                  |

Các phát hiện là cơ sở thiết kế; hiệu quả nhân quả của từng nhóm đặc trưng cần thực nghiệm loại bỏ riêng.

# 3. Tiền xử lý và trích xuất đặc trưng

## 3.1. Tiền xử lý

Pipeline gốc không thực hiện chuẩn hóa Z-score, nội suy doanh số, loại ngoại lai theo IQR hoặc tạo dữ liệu tổng hợp. Các bước:

**Đồng bộ thời gian và định danh chuỗi.** Cột ngày ở train/test/oil/holidays/transactions được chuyển sang datetime. Trục ngày liên tục được xây dựng từ ngày train nhỏ nhất tới ngày test lớn nhất. Cửa hàng và family được sắp xếp, ánh xạ thành chỉ số. Với $N_f$ family, chỉ số chuỗi là $q=sN_f+f$. Panel doanh số và khuyến mãi có kích thước $D\times S$ với $S=N_sN_f$. Các ô chưa quan sát ban đầu là `NaN`, không phải 0.

**Doanh số và giao dịch.** Doanh số huấn luyện được biến đổi log1p; giao dịch của cửa hàng cũng được biến đổi log1p và lưu trong panel $D\times N_s$. Nhãn test không được điền. Notebook kiểm tra các nhãn train đã quan sát hữu hạn và không âm sau biến đổi, khóa train/test không trùng và test liền sau train đúng horizon.

**Khuyến mãi.** Giữ giá trị gốc cho cả train và test trong panel; không ghi đè toàn bộ khuyến mãi bất thường. Tại bước tạo đặc trưng, xây dựng một phiên bản tham chiếu riêng, đồng thời giữ giá trị gốc và cờ bất thường (chi tiết Phần 2).

**Giá dầu.** Loại bản ghi trùng ngày bằng `drop_duplicates('date')`, reindex theo trục ngày và forward-fill. Giá trị thiếu đầu chuỗi nếu chưa có quan sát trước đó vẫn có thể là NaN. Không dùng backward-fill. Feature block chỉ đọc giá dầu đến origin.

**Metadata.** `series`, `store`, `family` là chỉ số nguyên; `city`, `state`, `type`, `cluster` được mã hóa bằng `pd.Categorical(...).codes`. Các trường này được truyền dưới dạng categorical features cho các mô hình cây, không phải thứ tự định lượng có ý nghĩa.

**Ngày lễ và sự kiện.** Xây dựng tensor bốn kênh `[holiday, event, workday, earthquake]` theo ngày và cửa hàng. Sự kiện quốc gia áp dụng cho mọi cửa hàng, Regional dựa trên state, các phạm vi còn lại dựa trên city. Holiday/Transfer/Bridge/Additional chỉ bật cờ nếu không đánh dấu transferred; Work Day có kênh riêng và triệt cờ holiday; sự kiện có mô tả chứa `terremoto` đi vào kênh earthquake. Đây là mã hóa thực tế, không phải loại bỏ mọi ngày lễ khỏi tập train.

**Dữ liệu thiếu.** Giá trị lịch sử NaN được giữ trong panel và các thống kê dùng hàm nan-aware. `feature_block` thay vô cực thành NaN; mẫu train chỉ giữ nhãn hữu hạn. Các cây hỗ trợ xử lý các giá trị thiếu số. Không có observation-mask tensor riêng được đưa vào SARB; mask hữu hạn được sử dụng trong các phép tính.

Notebook có chức năng xuất snapshot `preprocessed/panel.npz`; thư mục snapshot không nằm trong hai ZIP đã gửi. Panel theo trục lịch đầy đủ có 1.704 ngày × 1.782 chuỗi; train thiếu 7.128 ô và 28.512 nhãn test chưa biết.

## 3.2. Trích xuất đặc trưng

Tại mỗi origin $o$, feature block tạo một hàng cho mỗi bộ `(horizon, store, family)`, với $16S$ hàng, tương ứng 28.512 hàng trên lưới chuẩn. Các đặc trưng lịch sử chỉ dùng dữ liệu đã biết đến $o$; lịch và khuyến mãi của ngày đích được phép sử dụng theo thiết lập cuộc thi.

| Nhóm              | Đặc trưng đại diện                                                                       |
| ----------------- | ---------------------------------------------------------------------------------------- |
| Định danh         | series, store, family, city, state, type, cluster                                        |
| Lịch              | horizon, dow, month, dom, doy, weekend, month_end, payday_distance, sin_year, cos_year   |
| Ngoại sinh        | oil_last, oil_mean28, traffic_7/28/91                                                    |
| Sự kiện           | holiday/event/workday/earthquake, cờ ngày trước và sau (giới hạn horizon)                |
| Khuyến mãi        | promo_raw, promo_ref, promo_flag, promo_day_flag, breadth, uplift, conditional_on/off    |
| Thống kê lịch sử  | mean/std/zero/promo_mean với cửa sổ 7,14,28,56,112,365 ngày; median, q90 ở 28,112 ngày   |
| Lag               | origin_lag0/1/2/6/7/13/27/55/83                                                          |
| Xu hướng          | trend7_28, trend28_112, relative_family_level                                            |
| Phân cấp          | family/store/global mean; family/store volume                                            |
| Nhu cầu gián đoạn | zero ratios, age_since_first_positive, days_since_positive                               |
| Mùa vụ            | weekday_lag/mean/std, matched_analogue/support, anniversary_365/366/730, year364/year728 |
| Baseline          | base, base_vs_recent                                                                     |

Ma trận $X_o\in\mathbb R^{(16S)\times p}$ có cột số float32 và categorical int32; vector $b_o$ chứa seasonal baseline và $z_o$ chứa nhãn log-sales nếu có. Theo manifest và feature schema, $p=142$ gồm 7 cột categorical int32 và 135 cột số float32. Mỗi origin tạo ma trận 28.512 × 142. Training cuối có 2.560.734 mẫu từ 90 origin. Các công thức của baseline và promotion-aware được trình bày tại Mục 5.

## 3.3. Quy trình thẩm định và kiểm soát leakage

Random split không phù hợp do các mẫu gần nhau theo thời gian có thể chia sẻ thông tin và train có thể chứa nhãn tương lai so với validation. Notebook sử dụng rolling-origin backtesting với horizon cố định 16 ngày, ba development folds và một audit fold tách riêng khỏi việc chọn ensemble.

![Hình 3.1. Rolling-origin, Development, LOFO, Audit và Final Fit.](figures/validation_pipeline.png)

_Hình 3.1. Rolling-origin, Development, LOFO, Audit và Final Fit.._

| Giai đoạn     | Cutoff/origin | Cửa sổ dự báo    |
| ------------- | ------------- | ---------------- |
| Development 1 | 12/06/2017    | 13/06–28/06/2017 |
| Development 2 | 28/06/2017    | 29/06–14/07/2017 |
| Development 3 | 14/07/2017    | 15/07–30/07/2017 |
| Audit         | 30/07/2017    | 31/07–15/08/2017 |
| Final         | 15/08/2017    | 16/08–31/08/2017 |

Trong FULL, training anchor cách nhau 14 ngày, lùi từ `cutoff - H`, không sớm hơn `max(379, did('2014-03-01'))`. Chỉ giữ hàng có nhãn hữu hạn; nhãn cuối của mỗi anchor không muộn hơn cutoff. Vì bước 14 nhỏ hơn horizon 16, cửa sổ train có thể chồng 2 ngày; đây là đặc điểm thiết kế, không phải trùng khóa ở dữ liệu gốc. Cửa sổ development theo bảng trên không chồng nhau.

Sau khi thu được dự báo ba fold development, notebook tìm trọng số global và family. Leave-one-fold-out (LOFO) dùng hai fold còn lại để fit trọng số và đánh giá trên fold bị giữ lại. Lựa chọn `global` hay `family` dựa trên RMSLE LOFO trung bình. Sau đó trọng số fit trên cả ba development fold được khóa để đánh giá audit và dự báo final. LOFO ở đây dùng để kiểm tra mức khái quát hóa của cơ chế ensemble trên development, **không phải** forward-chaining thuần túy cho trọng số: có thể dùng một development fold muộn hơn để chấm trọng số của fold sớm. Audit độc lập với chọn trọng số trong notebook, nhưng không có bằng chứng rằng toàn bộ hyperparameter đã được chọn mà chưa từng tham khảo audit trong quá trình nghiên cứu trước đó.

**Kiểm soát rò rỉ.** Notebook tạm thay toàn bộ sales, traffic và oil sau AUDIT origin bằng 999; dựng lại feature block với `labels=False`, rồi so sánh DataFrame đặc trưng và baseline bằng assertion. Dữ liệu gốc được khôi phục trong `finally`. Kiểm tra này đánh giá bất biến của các đặc trưng đối với ba nguồn tương lai không được phép, không phải chứng minh tuyệt đối cho mọi dạng leakage. Không dùng nhãn test. Artifact `metadata/leakage_audit.json` xác nhận `passed: true` tại origin 30/07/2017, kích thước feature block 28.512 × 142.

## 3.4. Độ đo đánh giá

Với $n$ mẫu có nhãn hữu hạn, $e_i=\widehat y_i-y_i$:

$$RMSLE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(\log(1+\widehat y_i)-\log(1+y_i))^2}.$$

Vì mô hình học trên log1p, hàm `rmsle(z,y)` tính RMSE giữa dự báo log đã clip không âm và nhãn log. Độ đo nhạy với sai lệch tương đối hơn RMSE gốc, không yêu cầu chia cho doanh số từng mẫu nên vẫn xác định khi doanh số bằng 0.

$$MAE=\frac{1}{n}\sum_i|e_i|,\quad RMSE=\sqrt{\frac{1}{n}\sum_i e_i^2}.$$

$$WAPE=\frac{\sum_i |e_i|}{\sum_i y_i},\quad Bias=\frac{1}{n}\sum_i e_i.$$

MAE và RMSE đo sai lệch trên đơn vị doanh số; RMSE phạt sai lệch lớn mạnh hơn. WAPE không xác định nếu tổng doanh số thực bằng 0; notebook trả NaN trong trường hợp này. Bias dương biểu thị dự báo thừa trung bình, âm biểu thị dự báo thiếu. Các độ đo phụ được tính cho từng nhóm trong error analysis, không sử dụng để thay thế RMSLE trong tối ưu ensemble.

# 4. Ý tưởng Non-DL

## 4.1. Động cơ và phương pháp đề xuất

Phương pháp được đặt tên **Seasonal Analogue Residual Boosting (SARB)** theo notebook thực tế. Ý tưởng trung tâm là kết hợp một tham chiếu mùa vụ có thể giải thích bằng công thức với các mô hình boosting học toàn cục. Một nhánh dự báo trực tiếp có thể học những quy luật không được thể hiện tốt bởi baseline; hai nhánh phần dư điều chỉnh những sai lệch của baseline. Các đặc trưng khai thác nhiều mức thời gian, cấp cửa hàng/family và trạng thái khuyến mãi, nhằm cung cấp ngữ cảnh đầy đủ cho mô hình.

Thay vì huấn luyện 33 mô hình Family Experts, SARB huấn luyện các nhánh global dùng chung cho mọi family. Chuyên biệt hóa ở giai đoạn kết hợp: trọng số địa phương của mỗi family được co về trọng số toàn cục để hạn chế quá khớp. Một lựa chọn global/family duy nhất được quyết định qua LOFO. Đây không phải neural gating, không có Expert Validation Gate riêng cho từng family và không có mạng học sâu trong kiến trúc.

SARB giải quyết ba mâu thuẫn trong dự báo bán lẻ: (i) khai thác quy luật lặp lại mà vẫn thích nghi với xu hướng mới; (ii) chia sẻ dữ liệu giữa nhiều chuỗi mà vẫn giữ khác biệt của family; (iii) giảm phụ thuộc vào một mô hình duy nhất. Baseline đưa tri thức mùa vụ vào dự báo, residual học phần sai khác còn lại, direct học trực tiếp mức nhu cầu khi giả định mùa vụ không đủ, còn ensemble chọn cách phối hợp. CatBoost và LightGBM cung cấp hai kiểu cây và cách xử lý categorical khác nhau. Những cơ chế này bổ sung cho nhau, không phải sáu hay 33 mô hình chuyên biệt độc lập.

## 4.2. Cơ sở lý thuyết

### Cây quyết định và Gradient Boosting

Cây hồi quy chia không gian đặc trưng thành các miền bằng các phép tách, sau đó ước lượng giá trị ở lá. Ưu điểm là biểu diễn tương tác phi tuyến và điều kiện ngưỡng mà không yêu cầu chuẩn hóa tuyến tính. Một cây đơn có thể có phương sai lớn; boosting phối hợp nhiều cây nhỏ theo trình tự để giảm sai số.

Với hàm mất mát $L$, Gradient Boosting xây dựng hàm $F_m(x)=F_{m-1}(x)+\eta g_m(x)$, trong đó $g_m$ được fit vào tín hiệu gradient âm của hàm mất mát. Khi dùng bình phương sai số, tín hiệu này tỷ lệ với phần dư hiện tại. Cần phân biệt phần dư nội tại của boosting với phần dư $z-b$ của SARB: phần dư SARB là mục tiêu của cả một nhánh, được xác định trước khi huấn luyện chuỗi cây.

### LightGBM

LightGBM xây dựng cây gradient boosting dựa trên histogram và tăng trưởng theo lá. Histogram gom các giá trị đặc trưng vào bins, giúp giảm chi phí tìm split. Leaf-wise ưu tiên mở rộng lá có mức giảm loss lớn, cho phép khai thác quan hệ phi tuyến mạnh nhưng cần kiểm soát `num_leaves`, `min_child_samples` và regularization. SARB sử dụng hai mô hình LightGBM toàn cục với mục tiêu và trọng số thời gian khác nhau.

### CatBoost

CatBoost là gradient boosting trên cây, hỗ trợ biến phân loại. Trong cấu hình SARB, CatBoost đóng vai trò nhánh học phần dư bổ sung. Không diễn giải CatBoost như neural network hoặc mô hình riêng cho từng family; notebook truyền danh sách categorical features vào cùng một mô hình toàn cục. Cơ chế boosting và xử lý categorical cụ thể phụ thuộc phiên bản thư viện và tham số mặc định; phiên bản thực tế được ghi trong `metadata/environment.json`.

### Seasonal baseline, residual learning và ensemble

Seasonal baseline tạo ước lượng từ những quan sát lịch sử tương đồng theo lịch và khuyến mãi. Residual learning dự báo sai lệch so với ước lượng cơ sở, thay vì buộc mọi nhánh học lại toàn bộ mức nhu cầu. Ensemble kết hợp các dự báo với trọng số không âm tổng bằng 1; lợi ích tiềm năng đến từ các kiểu sai số khác nhau giữa nhánh. Hiệu quả phải được kiểm chứng trên dữ liệu ngoài huấn luyện.

## 4.3. Đóng góp ở cấp phương pháp

- Seasonal analogue sử dụng 16 ngày cùng thứ, khớp mức khuyến mãi và ưu tiên quan sát gần, thay vì chỉ sao chép một lag 7 ngày.
- Mốc mùa vụ 364/728 ngày kết hợp hiệu chỉnh mức doanh số; baseline dùng 364 ngày.
- Phối hợp direct target và residual target, với các half-life khác nhau để cân bằng lịch sử dài và gần.
- Chuyên biệt hóa trọng số theo family có shrinkage, lựa chọn qua LOFO, khóa trước Audit.
- XAI đa cấp giúp tách việc giải thích đặc trưng, điều chỉnh residual và đóng góp của các nhánh trong dự báo cuối.

Đây là đóng góp thiết kế trong phạm vi bài tập; không khẳng định phương pháp là mới trong toàn bộ tài liệu khoa học hay mỗi thành phần đều cải thiện độc lập.

# 5. Kiến trúc Non-DL

## 5.1. Kiến trúc tổng thể

![Hình 5.1. Kiến trúc SARB theo feature_block, fit_predict, get_weights và blend.](figures/sarb.png)

_Hình 5.1. Kiến trúc SARB theo feature_block, fit_predict, get_weights và blend.._

| Nhánh             | Target huấn luyện    | Đầu ra trên log-space |
| ----------------- | -------------------- | --------------------- |
| Seasonal baseline | Không huấn luyện cây | $b$                   |
| LightGBM Recent   | $z$                  | $\max(0,F_D(X))$      |
| LightGBM Residual | $z-b$                | $\max(0,b+F_R(X))$    |
| CatBoost Residual | $z-b$                | $\max(0,b+F_C(X))$    |

CatBoost được bật mặc định nhưng có thể tắt bằng `USE_CATBOOST`. Số nhánh của ensemble thay đổi theo cấu hình này. Baseline là một ứng viên dự báo độc lập đồng thời là đặc trưng trong $X$ và thành phần khôi phục của hai nhánh residual.

## 5.2. Kiến trúc chi tiết

### Promotion-aware feature construction

Gọi $p_{t,s,f}$ là số sản phẩm đang khuyến mãi. Notebook đếm số cửa hàng có khuyến mãi cho từng family:

$$c_{t,f}=\sum_s\mathbf 1(p_{t,s,f}>0).$$

Cờ bất thường family-day được bật nếu $c_{t,f}$ vượt cực đại trong cửa sổ 365 ngày trước đó hơn 3 cửa hàng; cửa sổ yêu cầu ít nhất 60 quan sát. Cờ toàn ngày được bật khi có ít nhất một family bị gắn cờ và tổng khuyến mãi ngày vượt 1,45 lần median tổng khuyến mãi của 8 ngày cùng thứ trước đó (median phải dương). Với ngày đích, tham chiếu khuyến mãi cho từng chuỗi là median của 8 ngày cùng thứ không muộn hơn origin. Khi có cờ bất thường, `promo_ref` dùng tham chiếu này nếu hữu hạn; nếu không dùng giá trị gốc.

Quan trọng: `promo_raw` và `promo_ref` cùng tồn tại, `promo_flag`/`promo_day_flag` được cung cấp riêng, còn seasonal analogue khớp theo `promo_raw`. Vì vậy phương pháp không xóa dữ liệu gốc và không khẳng định ngày bị gắn cờ là dữ liệu sai. Cờ toàn ngày có thể dùng lịch sử khuyến mãi đã biết trong horizon (khuyến mãi là future-known input), còn tham chiếu repair trong feature block chỉ dùng ngày đến origin. Artifact `analysis/promotion_flags.csv` ghi nhận bốn family bị gắn cờ trong test tại ngày 16/08/2017: BEAUTY, LAWN AND GARDEN, LINGERIE và SCHOOL AND OFFICE SUPPLIES; cả bốn có day_flag=True. Đây là cờ chẩn đoán theo quy tắc của mô hình, không phải nhãn dữ liệu lỗi.

Đặc trưng uplift dựa trên chênh lệch trung bình log-sales giữa ngày có và không có khuyến mãi trong 112 ngày lịch sử. Với số quan sát $n_+$, $n_-$, đặt $n=\min(n_+,n_-)$:

$$u=\operatorname{clip}\left((\bar z_+-\bar z_-)\frac{n}{n+14},-3,3\right).$$

Hệ số co giảm tác động của chênh lệch có ít quan sát; `uplift_future` nhân uplift với cờ khuyến mãi ngày đích. Đây là đặc trưng liên hệ thống kê, không phải ước lượng causal uplift từ thí nghiệm ngẫu nhiên.

### Multi-resolution và đặc trưng phân cấp

Các cửa sổ 7–365 ngày cung cấp mức gần, mức trung hạn, mức dài hạn, độ lệch chuẩn, tỷ lệ zero và lịch sử khuyến mãi. Ví dụ $m_w(o)=\operatorname{mean}_{t=o-w+1}^{o}z_t$ trên quan sát hữu hạn. Hai đặc trưng trend là $m_7-m_{28}$ và $m_{28}-m_{112}$. Ngoài lag theo origin, mô hình sử dụng lag cùng thứ với ngày đích. Thông tin family/store được tổng hợp từ trung bình log-sales và log của tổng doanh số gốc; hai đại lượng không được coi là tương đương.

### Seasonal Analogue Baseline

Với origin $o$, ngày đích $t=o+h$, chọn 16 ngày lịch sử cùng thứ:

$$d_j=t-7\left(\left\lceil\frac{h}{7}\right\rceil+j\right),\qquad j=0,\ldots,15.$$

Mọi $d_j\leq o$. Đặt $z_j=\log(1+y_{d_j})$, $l_j=\log(1+p_{d_j})$ và $l_t=\log(1+p_t)$. Trọng số analogue gồm độ gần thời gian và độ tương đồng khuyến mãi:

$$\omega_j=\exp(-j/8)\exp(-|l_j-l_t|/0.85).$$

$$a=\frac{\sum_{j\in J}\omega_jz_j}{\sum_{j\in J}\omega_j},$$

với $J$ chỉ giữ cặp có doanh số và trọng số hữu hạn. Nếu không tính được $a$, dùng mức recent. Recent $r$ là trung bình log-sales của tám ngày cùng thứ gần nhất, fallback về mean28 và sau cùng là 0 nếu thiếu.

Ngữ cảnh năm được xây dựng từ các mốc 364 và 728 ngày, tương ứng 52 và 104 tuần, cùng các offset $-14,-7,0,7,14$ ngày quanh ngày tương ứng. Điều chỉnh mức bằng chênh lệch mean28 hiện tại và mean28 tại origin lịch sử, clip phần điều chỉnh trong $[-2,2]$. Nếu thiếu dữ liệu năm, fallback về recent. Đặc trưng anniversary 365/366/730 ngày cũng được đưa vào $X$, nhưng baseline chỉ dùng annual adjusted 364 ngày.

$$s=\operatorname{mean}(z_{t-364+u}:u\in\{-14,-7,0,7,14\})+\operatorname{clip}(m_{28}(o)-m_{28}(o-364),-2,2).$$

Áp dụng các fallback nêu trên trước khi tổng hợp:

$$b=\max(0,0.45a+0.35r+0.20s).$$

Trọng số 0,45/0,35/0,20 là hằng số thiết kế trong mã, không phải tỷ lệ đóng góp SHAP hay trọng số được tối ưu bằng validation. Baseline cung cấp tham chiếu tương đối bền vững, nhưng độ hữu ích thực tế cần kiểm tra qua RMSLE baseline và các nhánh.

### Global Direct — LightGBM Recent

Nhánh direct học $z=\log(1+y)$ trực tiếp từ $X$. Hàm dự báo $\hat z_D=\max(0,F_D(X))$. Trọng số mẫu phụ thuộc số ngày $a_i$ từ training origin đến cutoff:

$$w_i^D=0.10+0.90\,2^{-a_i/150}.$$

Half-life 150 ngày tạo ưu tiên mạnh hơn cho dữ liệu gần so với LightGBM Residual. Tuy vậy, trọng số giảm không có nghĩa dữ liệu cũ bị loại bỏ: thành phần floor đảm bảo vẫn có đóng góp.

### Global Residual — LightGBM và CatBoost

Hai nhánh cùng học target $r_i=z_i-b_i$. Với $F_R,F_C$ là hai mô hình đã fit:

$$\hat z_R=\max(0,b+F_R(X)),\qquad \hat z_C=\max(0,b+F_C(X)).$$

Trọng số tương ứng:

$$w_i^R=0.30+0.70\,2^{-a_i/365},\qquad w_i^C=0.20+0.80\,2^{-a_i/240}.$$

Sự đa dạng đến từ thư viện boosting, cấu hình cây và tốc độ giảm trọng số lịch sử, không phải huấn luyện những family riêng biệt. Giá trị phần dư âm là hợp lệ; chỉ đầu ra sau cộng baseline bị clip không âm. Khi đánh giá XAI, cần giải thích đầu ra residual trước bước cộng baseline, không đồng nhất với doanh số cuối.

### Adaptive Ensemble

Với $K$ nhánh đã clip không âm, đặt $P_{ki}$ là dự báo log của nhánh $k$ cho mẫu validation $i$. Trọng số toàn cục được tìm trên simplex rời rạc:

$$\mathcal W=\{w\geq0:\sum_kw_k=1,\;w_k\in\{0,0.1,\ldots,1\}\}.$$

Notebook dùng ma trận sai số $E_{ki}=P_{ki}-z_i$, $G=EE^T/n$, rồi chọn:

$$w^*=\arg\min_{w\in\mathcal W}w^TGw.$$

Do trọng số không âm và các dự báo nhánh đã clip không âm, bình phương sai số của ensemble trên log-space là đại lượng cần tối thiểu hóa tương đương RMSLE gộp trên tập dùng để fit trọng số. Với bốn nhánh, lưới có $\binom{13}{3}=286$ tổ hợp. Hàm `solve` dùng các nhãn hữu hạn.

Với từng family $f$, tìm $w_f^{local}$ trên các mẫu family đó, sau đó co về global:

$$w_f=0.7w^*+0.3w_f^{local}.$$

Các trọng số sau co không nhất thiết còn nằm trên lưới 0,1, nhưng vẫn không âm và tổng bằng 1. Shrinkage nhằm giảm sự nhạy cảm với tập validation nhỏ của từng family. Notebook chọn một trong hai phương án global/family theo trung bình RMSLE LOFO, không chọn lại trên audit. Nếu hai phương án bằng nhau, thứ tự dictionary trong code ưu tiên global. Ensemble cuối:

$$\hat z_i=\sum_{k=1}^{K}w_{k,f(i)}P_{ki}\quad\text{hoặc}\quad \sum_k w_k^*P_{ki}.$$

### Output Module

Dự báo tổng hợp được reshape thành ma trận $H\times S$. Mỗi dòng test được ánh xạ theo ngày và chỉ số chuỗi gốc, lấy giá trị tương ứng, áp dụng expm1 sau clip rồi ghi `id,sales`. Mọi phương án nhánh/global/family đều được xuất riêng để phân tích; `submission.csv` ở `/kaggle/working/` dùng phương án `primary` đã chọn từ development.

## 5.3. Cơ chế học và tối ưu hóa

LightGBM dùng mục tiêu regression mặc định (bình phương sai số), CatBoost đặt `loss_function='RMSE'`; target là log-sales hoặc phần dư log-sales tùy nhánh. Hàm mất mát huấn luyện có trọng số thời gian, khác với RMSLE validation không trọng số của notebook. Cấu hình mặc định FULL giữ số cây cố định, không dùng early stopping và không truyền validation set vào `fit()` để chọn checkpoint. Vì vậy không được mô tả mô hình là dừng ở vòng có RMSLE validation thấp nhất.

| Tham số FULL          |    LightGBM Residual |      LightGBM Recent |    CatBoost Residual |
| --------------------- | -------------------: | -------------------: | -------------------: |
| Số cây cấu hình       |                 1600 |                 1600 |                 1100 |
| Learning rate         |                0,035 |                0,035 |                0,055 |
| num_leaves            |                   63 |                   95 |        Không áp dụng |
| min_child_samples     |                  100 |                  160 |        Không áp dụng |
| depth                 | Không đặt trong code | Không đặt trong code |                    8 |
| L2                    |                    4 |                    4 |                    6 |
| L1                    |                  0,1 |                  0,1 | Không đặt trong code |
| Subsample / frequency |             0,85 / 1 |             0,85 / 1 | Không đặt trong code |
| colsample_bytree      |                 0,80 |                 0,80 | Không đặt trong code |
| max_bin               |                  127 |                  127 | Không đặt trong code |
| Seed                  |                 2026 |                 2027 |                 2028 |
| Half-life / floor     |           365 / 0,30 |           150 / 0,10 |           240 / 0,20 |

Cấu hình chung: CatBoost CPU; `THREADS=min(4, os.cpu_count() or 1)`; horizon 16; anchor stride 14; start 01/03/2014 với chặn chỉ số tối thiểu 379. FAST và SMOKE là cấu hình rút gọn, không dùng để báo cáo hiệu quả FULL nếu chưa có căn cứ. Các tham số nêu trên là giá trị khai báo, không đồng nghĩa mọi tham số mặc định của thư viện đã được liệt kê.

## 5.4. Thuật toán tổng thể

```text
Input: train/test, metadata, oil, holidays, transactions
1. Dựng panel và lịch; xác định cờ khuyến mãi.
2. Với mỗi development cutoff:
   a. Tạo anchors có nhãn kết thúc không muộn hơn cutoff.
   b. Tạo feature block, baseline và target; lọc nhãn không hữu hạn.
   c. Fit LightGBM Residual, LightGBM Recent và CatBoost nếu bật.
   d. Dự báo 16 ngày kế tiếp, lưu nhánh và nhãn validation.
3. Tìm global/family weights từ development.
4. LOFO chọn primary; khóa trọng số fit trên cả ba fold.
5. Fit tại audit cutoff; đánh giá trên cửa sổ audit.
6. Fit tại final cutoff với toàn bộ lịch sử hợp lệ.
7. Tạo dự báo từng nhánh, áp dụng primary, expm1, ánh xạ test ID.
8. Lưu submission, model, thông tin train và artifact.
9. XAI hậu huấn luyện trên model đã lưu; không sửa submission.
```

Các đóng góp thiết kế là baseline khớp ngày cùng thứ và khuyến mãi, hai mục tiêu direct/residual, trọng số lịch sử khác nhau, tích hợp ngữ cảnh phân cấp, và ensemble shrinkage theo family. Đây là mô tả phương pháp được xây dựng, không khẳng định tính mới so với toàn bộ nghiên cứu trước đây hoặc mức cải thiện chưa được đo.

# 6. Phân tích kết quả và XAI

## 6.1. Thiết lập thực nghiệm và tính tái lập

Thực nghiệm ghi nhận chế độ FULL, seed 2026, CPU 4 luồng, Linux, Python 3.13.18; LightGBM 4.6.0, CatBoost 1.2.10, NumPy 2.1.3, pandas 2.3.3, SHAP 0.54.1 và Matplotlib 3.10.0. CatBoost sử dụng CPU. Các mốc validation, hyperparameter và số cây giữ nguyên như Mục 3 và 5. `environment.json` chứa SHA-256 các tệp dữ liệu. `run_summary.json` ghi 28.512 dòng submission; SHA-256 tính lại từ `Results(3).zip` trùng khớp chính xác với run summary (`3bf551b25b6acde00fac25bd347e5333215f60098897f2f88bf5c8a51f6c826d`). Điều này liên kết hai ZIP với cùng một file dự báo. Không có model binary trong hai ZIP; không thể tái chạy model từ artifact này, nhưng có thể kiểm tra dự báo đã lưu và kết quả tính điểm trên nhãn validation.

## 6.2. Kết quả tổng thể và lựa chọn ensemble

RMSLE càng thấp càng tốt. Ba cột Development của bảng validation dùng trọng số fit trên toàn bộ development; do đó điểm ensemble tại đây không phải ước lượng độc lập của cơ chế chọn trọng số. Audit sử dụng trọng số đã khóa.

| method       | 2017-06-12 | 2017-06-28 | 2017-07-14 | dev_mean |    audit |
| :----------- | ---------: | ---------: | ---------: | -------: | -------: |
| baseline     |    0.42899 |   0.406469 |   0.420628 | 0.418696 | 0.504823 |
| lgb_residual |   0.381946 |   0.370999 |   0.390068 | 0.381004 | 0.409288 |
| lgb_recent   |    0.38183 |   0.373194 |   0.389702 | 0.381575 | 0.403802 |
| cat_residual |   0.381245 |   0.369687 |   0.385624 | 0.378852 | 0.404166 |
| global       |   0.378989 |   0.368196 |   0.385255 |  0.37748 | 0.401272 |
| family       |   0.378593 |   0.367854 |   0.384784 | 0.377077 |  0.40089 |

![Hình 6.1. RMSLE theo phương pháp và cửa sổ.](figures/validation_scores.png)

_Hình 6.1. RMSLE theo phương pháp và cửa sổ.._

Family đạt RMSLE thấp nhất ở cả ba development và Audit trong bảng này. So với baseline, family giảm 9,94% RMSLE trung bình development và 20,59% trên Audit. CatBoost residual là nhánh đơn tốt nhất trung bình development (0,378852), còn LightGBM Recent tốt nhất trong các nhánh đơn trên Audit (0,403802). Ensemble family tốt hơn nhánh đơn tốt nhất trên Audit khoảng 0,72% tương đối. Family tốt hơn global trên Audit khoảng 0,095% tương đối (chênh tuyệt đối 0,000382). Điều này cho thấy lợi ích kết hợp có thật trên cửa sổ đã quan sát, nhưng độ lớn của cá nhân hóa family khá nhỏ; không đủ cơ sở để khẳng định lợi ích có ý nghĩa thống kê.

### Thẩm định LOFO

| fold       |   global |   family |
| :--------- | -------: | -------: |
| 2017-06-12 | 0.379235 | 0.379256 |
| 2017-06-28 | 0.368396 | 0.368343 |
| 2017-07-14 | 0.385541 | 0.385441 |

Trung bình LOFO global = 0.377724; family = 0.377680. Chênh lệch chỉ 0.000044. Family thắng hai fold, thua nhẹ một fold. Quy tắc trong notebook chọn family vì mean thấp hơn, không phải vì luôn tốt hơn global. Audit tăng RMSLE khoảng 6.15% so với mean LOFO; baseline cũng suy giảm mạnh, cho thấy cửa sổ cuối khó hơn đối với các phương pháp đã thử. Không suy ra nguyên nhân chính xác từ điểm số đơn thuần.

## 6.3. Phân tích sai số và khả năng dự báo

### Theo thời gian và horizon

![Hình 6.2. Doanh số thực và dự báo tổng theo ngày trên Audit](figures/audit_daily_actual.png)

_Hình 6.2. Tính lại từ family_row_errors.csv; tổng theo ngày không phản ánh đầy đủ sai số từng chuỗi._

![Hình 6.3. Sai số theo horizon](figures/audit_horizon.png)

_Hình 6.3. RMSLE theo từng bước 1–16, tính từ metrics_by_slice.csv._

| group |    n |  rmsle |     mae |     bias |   wape |
| ----: | ---: | -----: | ------: | -------: | -----: |
|     1 | 1782 | 0.3859 |  54.577 |  -5.3151 | 0.1098 |
|     2 | 1782 | 0.3724 | 74.1908 | -39.4259 | 0.1337 |
|     3 | 1782 | 0.3893 | 65.0388 | -15.4615 | 0.1201 |
|     4 | 1782 | 0.3869 | 51.0009 |  12.8227 | 0.1248 |
|     5 | 1782 | 0.4117 | 77.5056 |  38.5986 | 0.1669 |
|     6 | 1782 | 0.3782 | 72.7379 |  51.1622 | 0.1342 |
|     7 | 1782 | 0.3902 | 74.2354 |  42.4963 |  0.126 |
|     8 | 1782 | 0.4032 | 57.3181 |  27.2159 | 0.1281 |
|     9 | 1782 | 0.4136 | 48.1558 |    9.473 | 0.1196 |
|    10 | 1782 | 0.3886 | 51.8976 |  17.0777 |  0.126 |
|    11 | 1782 | 0.3997 | 48.5152 |   -7.328 | 0.1327 |
|    12 | 1782 | 0.4282 | 91.6047 |  30.9228 | 0.1975 |
|    13 | 1782 | 0.4091 | 86.4353 |  46.3404 | 0.1943 |
|    14 | 1782 | 0.4212 | 115.894 |   99.383 | 0.2386 |
|    15 | 1782 | 0.4199 |  55.182 |  19.3181 | 0.1292 |
|    16 | 1782 |  0.411 | 50.9855 | -14.8185 | 0.1191 |

Horizon 2 đạt RMSLE thấp nhất 0,372439, horizon 12 cao nhất 0,428208. Horizon 1 là 0,385858, horizon 16 là 0,410994. Sai số không tăng đơn điệu: ngày 6 tốt hơn ngày 5, ngày 10 tốt hơn ngày 9. Độ khó phụ thuộc ngày cụ thể và nhu cầu; kiến trúc direct multi-horizon không dùng dự báo ngày trước như input ngày sau nên không có cơ chế lan truyền lỗi autoregressive bắt buộc. Một fold Audit chưa đủ để phân tách ảnh hưởng horizon với ngày lịch.

### Theo cửa hàng và family

| group |   n |  rmsle |     mae |   wape |
| ----: | --: | -----: | ------: | -----: |
|    47 | 528 |  0.524 | 156.034 | 0.1416 |
|    19 | 528 |   0.52 | 32.2213 |  0.113 |
|    48 | 528 | 0.5132 | 111.002 | 0.1452 |
|    50 | 528 | 0.5033 | 95.2033 |  0.154 |
|    25 | 528 | 0.4873 | 79.1996 | 0.2699 |

Store 47 (0,524009), 19 (0,519993), 48 (0,513194), 50 (0,503265) là các cửa hàng khó nhất theo RMSLE; store 3 và 6 khoảng 0,302–0,303. Mỗi store có 528 mẫu. Store 47 có MAE lớn nhưng store 19 vẫn khó trên log-space dù MAE thấp hơn, nên độ lớn cửa hàng không quyết định hoàn toàn sai số tương đối.

| group                      |   n |  rmsle |     mae |     bias |   wape |
| :------------------------- | --: | -----: | ------: | -------: | -----: |
| SCHOOL AND OFFICE SUPPLIES | 864 | 0.8036 | 43.2889 | -42.1287 | 0.7221 |
| LINGERIE                   | 864 | 0.6238 |  3.9021 |  -1.0315 |  0.502 |
| GROCERY II                 | 864 |  0.617 | 11.0042 |    4.241 | 0.3798 |
| LADIESWEAR                 | 864 |   0.55 |  4.7645 |    2.272 | 0.4726 |
| CELEBRATION                | 864 | 0.5412 |  4.8156 |  -0.6034 | 0.3864 |
| HARDWARE                   | 864 | 0.5231 |  1.0453 |  -0.2485 | 0.7213 |

SCHOOL AND OFFICE SUPPLIES có RMSLE 0,803593 và bias −42,13, là trường hợp dự báo thiếu nổi bật; LINGERIE 0,623796 và GROCERY II 0,616953 đứng tiếp theo. Ngược lại BOOKS 0,116633, PRODUCE 0,135908, DAIRY 0,145002, GROCERY I 0,148773. BOOKS có WAPE 7,7696 (776,96%) do tổng doanh số thực rất nhỏ, dù RMSLE thấp và MAE 0,0809. PRODUCE có MAE 219,45 dù RMSLE thấp. Hai ví dụ minh họa cần dùng nhiều độ đo và không đánh đồng RMSE/RMSLE với WAPE. Mỗi family có 864 mẫu.

### Theo điều kiện bán hàng

| dimension | group |     n |  rmsle |     mae |    bias |   wape |
| :-------- | ----: | ----: | -----: | ------: | ------: | -----: |
| promotion |     0 | 16031 | 0.4451 |   8.825 |  0.0995 | 0.1602 |
| promotion |     1 | 12481 | 0.3357 | 142.189 | 44.4846 | 0.1427 |
| holiday   |     0 | 26664 | 0.3987 | 65.4576 | 18.6938 |   0.14 |
| holiday   |     1 |  1848 | 0.4308 | 92.4133 | 31.5772 | 0.2008 |

Có khuyến mãi: RMSLE 0,335745, thấp hơn nhóm không khuyến mãi 0,445055; MAE lại lớn hơn nhiều do mức bán hàng cao hơn. Ngày lễ có RMSLE 0,430826, cao hơn ngày không lễ 0,398732; WAPE tương ứng 20,08% và 14,00%. Các phân nhóm không được cân bằng theo family và store; không khẳng định khuyến mãi làm mô hình dễ dự báo hơn theo nghĩa nhân quả.

### Phân phối sai số và chỉ số bổ trợ

![Hình 6.4. Phân phối sai số log trên Audit](figures/audit_error_log.png)

_Hình 6.4. Sai số là log dự báo trừ log thực tế._

| Origin     | Loại                |  RMSLE |     MAE |    RMSE |     Bias | WAPE (%) |
| :--------- | :------------------ | -----: | ------: | ------: | -------: | -------: |
| 2017-06-12 | Development LOFO    | 0.3793 | 53.3139 | 216.813 |   5.7904 |  11.6816 |
| 2017-06-28 | Development LOFO    | 0.3683 | 47.6003 | 189.771 |  -3.5461 |   9.8185 |
| 2017-07-14 | Development LOFO    | 0.3854 | 54.1409 | 204.855 | -14.2004 |  11.2381 |
| 2017-07-30 | Audit khóa trọng số | 0.4009 | 67.2047 | 233.101 |  19.5289 |  14.3863 |

Trên Audit, SARB có MAE 67,2047; RMSE 233,1006; WAPE 14,3863%; bias +19,5289. 60,57% dự báo thừa, 39,09% dự báo thiếu, 0,34% bằng đúng theo artifact. Median sai số log là +0,04365; phân vị 5%/95% là −0,61838/+0,65274. Bias dương chỉ cho thấy khuynh hướng dự báo thừa ở cửa sổ này, không phải ở mọi fold: hai Development LOFO sau có bias âm. Cần tránh kết luận từ tổng doanh số mà bỏ qua sai số ở các chuỗi bán thấp.

Lưu ý: `error_analysis` đối với family/global ở development sử dụng dự báo LOFO (đối chiếu RMSLE với `lofo_scores.csv`); vì thế các số liệu không trùng cột development của `validation.csv` dùng trọng số fit trên ba fold. Audit là cùng phương án trọng số khóa ở cả hai bảng.

## 6.4. Phân tích loại bỏ nhánh — bổ sung từ artifact

Dùng `validation/oof.npz`, loại từng dự báo thành phần khỏi ensemble, tìm lại trọng số simplex và shrinkage trên Development, chọn phương án qua LOFO rồi đánh giá Audit. Không train lại, không đổi submission; đây là phân tích hậu nghiệm về việc bỏ nhánh ở bước kết hợp, không phải feature/module ablation của quá trình học. Dữ liệu Audit không được dùng để tìm trọng số.

| Loại bỏ             | Phương án | LOFO global | LOFO family | Audit RMSLE | Delta Audit |
| :------------------ | :-------- | ----------: | ----------: | ----------: | ----------: |
| Không (SARB đầy đủ) | family    |    0.377724 |     0.37768 |     0.40089 |           0 |
| baseline            | family    |    0.377724 |    0.377667 |    0.400839 |    -5.1e-05 |
| lgb_residual        | global    |    0.377622 |    0.377663 |     0.40083 |    -5.9e-05 |
| lgb_recent          | family    |      0.3783 |    0.378277 |    0.402835 |    0.001946 |
| cat_residual        | global    |    0.379439 |    0.379685 |    0.404244 |    0.003354 |

Bảng trên cho biết độ nhạy của ensemble khi một nhánh không còn được dùng và các nhánh còn lại được phép tối ưu lại trọng số. Bỏ CatBoost làm Audit RMSLE tăng 0,003354 lên 0,404244 (khoảng 0,84% tương đối); bỏ LightGBM Recent làm tăng 0,001946 lên 0,402835. Bỏ nhánh baseline độc lập hoặc LightGBM Residual lại làm Audit RMSLE giảm rất nhẹ (lần lượt 0,000051 và 0,000059); do đó không có bằng chứng rằng tất cả bốn nhánh đều cần thiết trong ensemble. Trên LOFO, phương án bỏ LightGBM Residual cũng có mean global 0,377622, thấp hơn family đầy đủ 0,377680. Các chênh lệch nhỏ cần được xác nhận trên nhiều cửa sổ mới trước khi đề xuất đơn giản hóa. Chênh RMSLE Audit dương nghĩa là bỏ nhánh làm kết quả xấu đi; âm nghĩa là bỏ nhánh giúp cửa sổ Audit cụ thể. Không dùng bảng hậu nghiệm này để chọn lại kiến trúc đã báo cáo. Đặc biệt, bỏ nhánh baseline khỏi ensemble vẫn giữ baseline làm đặc trưng và mục tiêu residual, nên không phải ablation toàn bộ Seasonal Analogue. Muốn đánh giá việc bỏ seasonal baseline, promotion repair, feature hierarchy hoặc annual feature trong quá trình học phải huấn luyện lại trên cùng protocol; hai ZIP không chứa các thực nghiệm đó.

## 6.5. Hội tụ và chi phí tính toán

| stage      | branch       | trees | train_rows | fit_seconds | validation_rmsle |
| :--------- | :----------- | ----: | ---------: | ----------: | :--------------- |
| 2017-06-12 | lgb_residual |  1600 |    2416392 |     498.361 | 0.3819           |
| 2017-06-12 | lgb_recent   |  1600 |    2416392 |       550.8 | 0.3818           |
| 2017-06-12 | cat_residual |  1100 |    2416392 |      3446.2 | 0.3812           |
| 2017-06-28 | lgb_residual |  1600 |    2446686 |     511.468 | 0.3710           |
| 2017-06-28 | lgb_recent   |  1600 |    2446686 |     565.698 | 0.3732           |
| 2017-06-28 | cat_residual |  1100 |    2446686 |     3546.86 | 0.3697           |
| 2017-07-14 | lgb_residual |  1600 |    2475198 |      571.64 | 0.3901           |
| 2017-07-14 | lgb_recent   |  1600 |    2475198 |     793.472 | 0.3897           |
| 2017-07-14 | cat_residual |  1100 |    2475198 |     3624.15 | 0.3856           |
| 2017-07-30 | lgb_residual |  1600 |    2503710 |     581.801 | 0.4093           |
| 2017-07-30 | lgb_recent   |  1600 |    2503710 |     654.733 | 0.4038           |
| 2017-07-30 | cat_residual |  1100 |    2503710 |     3649.24 | 0.4042           |
| final      | lgb_residual |  1600 |    2560734 |     591.361 | —                |
| final      | lgb_recent   |  1600 |    2560734 |     814.774 | —                |
| final      | cat_residual |  1100 |    2560734 |     3775.52 | —                |

Final Fit có 2.560.734 mẫu, 142 đặc trưng; LightGBM Residual fit 591,36 s, LightGBM Recent 814,77 s, CatBoost 3.775,52 s. Tổng ba lệnh fit là 5.181,65 s (86,36 phút). Cộng 15 lần fit (3 Development, 1 Audit, 1 Final cho mỗi nhánh) đạt 24.176,08 s (~6,72 giờ); CatBoost chiếm khoảng 74,63% tổng thời gian fit. Các thời gian này không gồm tạo đặc trưng, suy luận, ghi file hoặc XAI, không phải tổng wall-clock. Không có số đo peak RAM/VRAM hoặc latency infer đủ để báo cáo.

![Hình 6.5 (lgb_residual). Đường cong checkpoint trên Audit.](figures/convergence_audit_lgb_residual.png)

_Hình 6.5 (lgb_residual). Đường cong checkpoint trên Audit.._

![Hình 6.5 (lgb_recent). Đường cong checkpoint trên Audit.](figures/convergence_audit_lgb_recent.png)

_Hình 6.5 (lgb_recent). Đường cong checkpoint trên Audit.._

![Hình 6.5 (cat_residual). Đường cong checkpoint trên Audit.](figures/convergence_audit_cat_residual.png)

_Hình 6.5 (cat_residual). Đường cong checkpoint trên Audit.._

| Nhánh        | RMSLE vòng 1 | RMSLE cuối | Checkpoint tốt nhất đã đo | Train forecast RMSLE cuối |
| :----------- | -----------: | ---------: | ------------------------: | ------------------------: |
| lgb_residual |      0.50167 |   0.409288 |                      1600 |                  0.350663 |
| lgb_recent   |      2.45007 |   0.403802 |                      1600 |                  0.352203 |
| cat_residual |     0.500687 |   0.404166 |                      1100 |                  0.374941 |

Cả ba nhánh cải thiện mạnh từ checkpoint đầu; điểm cuối là thấp nhất trong các checkpoint Audit đã ghi. LightGBM Recent giảm từ 2,450066 xuống 0,403802; hai nhánh residual bắt đầu khoảng 0,50 do đã có baseline. Train sample gồm 8.192 hàng, không phải toàn bộ tập train; curve là post-fit replay. Không có early stopping, do đó không diễn giải điểm cuối như kết quả chọn checkpoint bằng Audit. CatBoost có native learning history riêng cho target residual và trọng số huấn luyện; không so trực tiếp native loss với RMSLE dự báo trên validation. Khoảng cách train/validation còn tồn tại nhưng chưa đủ để kết luận mô hình quá khớp nghiêm trọng.

## 6.6. Explainable AI — cơ sở và thiết kế

SHAP phân bổ sự khác nhau giữa dự báo và giá trị tham chiếu thành đóng góp từng đặc trưng. Với tập đặc trưng $N$, giá trị Shapley của $j$ là:

$$\phi_j=\sum_{S\subseteq N\setminus\{j\}}\frac{|S|!(|N|-|S|-1)!}{|N|!}[v(S\cup\{j\})-v(S)].$$

Tính cộng tính: $f(x)=\phi_0+\sum_j\phi_j$. TreeSHAP của LightGBM/CatBoost giải thích hàm cây trước clip: LightGBM Recent là log-sales trực tiếp, hai nhánh residual là phần điều chỉnh trước khi cộng baseline. Không so trị tuyệt đối SHAP giữa direct/residual như thước đo chất lượng mô hình vì target khác nhau. Global importance dùng $I_j=\frac1n\sum_i|\phi_{ij}|$; grouped importance dùng $\frac1n\sum_i|\sum_{j\in G}\phi_{ij}|$, khác với tổng mean absolute SHAP (do triệt tiêu dấu). Dấu SHAP chỉ là tác động so với tham chiếu trong hàm đã học.

Mỗi Development sử dụng 512 mẫu ngẫu nhiên cho global; Audit và Final dùng 2.048 mẫu mỗi giai đoạn. Các case cực trị được thêm riêng, không làm thay đổi mẫu trung bình global. Chọn Audit làm trọng tâm vì có nhãn và không tham gia tối ưu trọng số. Final chỉ giải thích dự báo test chưa có nhãn. XAI sử dụng mô hình đã fit, không sửa kiến trúc hoặc dự báo.

## 6.7. Global Explanation — TreeSHAP từng nhánh

### lgb_residual

| feature            | group              | mean_abs_shap | mean_shap |
| :----------------- | :----------------- | ------------: | --------: |
| matched_analogue   | Seasonal analogue  |      0.049394 | -0.019881 |
| series             | Static identity    |      0.036842 | -0.005813 |
| promo_delta_ref    | Promotion          |      0.035488 | -0.005966 |
| base               | Baseline           |      0.031934 | -0.015686 |
| time_years         | Calendar           |      0.030357 |  0.030334 |
| trend7_28          | Trend              |      0.026705 |  -0.01099 |
| origin_lag0        | Historical lags    |      0.026013 |  0.013784 |
| year364_adjusted   | Annual seasonality |      0.024214 | -0.009215 |
| dom                | Calendar           |      0.022752 |  0.012724 |
| promo_horizon_mean | Promotion          |      0.021867 |  0.016814 |

![Hình 6.6 (lgb_residual). TreeSHAP beeswarm trên Audit.](figures/audit_lgb_residual_beeswarm.png)

_Hình 6.6 (lgb_residual). TreeSHAP beeswarm trên Audit.._

![Hình 6.7 (lgb_residual). SHAP theo nhóm đặc trưng.](figures/audit_lgb_residual_grouped.png)

_Hình 6.7 (lgb_residual). SHAP theo nhóm đặc trưng.._
| group | mean_abs_group_sum_shap | sum_mean_abs_feature_shap |
|:-------------------|--------------------------:|----------------------------:|
| Promotion | 0.089357 | 0.157488 |
| Weekly seasonality | 0.088189 | 0.103139 |
| Seasonal analogue | 0.058903 | 0.073575 |
| Static identity | 0.056925 | 0.067864 |
| Calendar | 0.055172 | 0.107581 |

### lgb_recent

| feature          | group              | mean_abs_shap | mean_shap |
| :--------------- | :----------------- | ------------: | --------: |
| matched_analogue | Seasonal analogue  |      0.873206 | -0.061647 |
| mean7            | Rolling statistics |        0.5769 |  0.221621 |
| origin_lag0      | Historical lags    |      0.197793 |  0.052895 |
| weekday_lag1     | Weekly seasonality |      0.182799 | -0.063391 |
| base             | Baseline           |      0.096302 |  0.033553 |
| origin_lag1      | Historical lags    |      0.090905 |  0.020747 |
| promo_raw        | Promotion          |      0.087455 |  0.080019 |
| family_volume7   | Hierarchy          |      0.069781 |  0.046988 |
| mean14           | Rolling statistics |      0.059724 |  0.024809 |
| family           | Static identity    |      0.047564 |  0.018922 |

![Hình 6.6 (lgb_recent). TreeSHAP beeswarm trên Audit.](figures/audit_lgb_recent_beeswarm.png)

_Hình 6.6 (lgb_recent). TreeSHAP beeswarm trên Audit.._

![Hình 6.7 (lgb_recent). SHAP theo nhóm đặc trưng.](figures/audit_lgb_recent_grouped.png)

_Hình 6.7 (lgb_recent). SHAP theo nhóm đặc trưng.._
| group | mean_abs_group_sum_shap | sum_mean_abs_feature_shap |
|:-------------------|--------------------------:|----------------------------:|
| Seasonal analogue | 0.871156 | 0.881037 |
| Rolling statistics | 0.644476 | 0.690458 |
| Historical lags | 0.263254 | 0.324695 |
| Weekly seasonality | 0.240613 | 0.267859 |
| Promotion | 0.211493 | 0.294487 |

### cat_residual

| feature             | group               | mean_abs_shap | mean_shap |
| :------------------ | :------------------ | ------------: | --------: |
| origin_lag0         | Historical lags     |        0.0996 |  0.053468 |
| matched_analogue    | Seasonal analogue   |      0.066987 | -0.007754 |
| base                | Baseline            |      0.050933 | -0.005364 |
| zero112             | Intermittent demand |      0.043819 | -0.019893 |
| year364_sales       | Annual seasonality  |      0.043687 |   -0.0293 |
| promo_delta_ref     | Promotion           |       0.04367 |  0.002635 |
| promo_horizon_mean  | Promotion           |      0.041966 |  0.005224 |
| days_since_positive | Intermittent demand |      0.036733 |  0.009359 |
| year364_local       | Annual seasonality  |      0.036169 | -0.015645 |
| promo_store_breadth | Promotion           |      0.034524 |  0.034124 |

![Hình 6.6 (cat_residual). TreeSHAP beeswarm trên Audit.](figures/audit_cat_residual_beeswarm.png)

_Hình 6.6 (cat_residual). TreeSHAP beeswarm trên Audit.._

![Hình 6.7 (cat_residual). SHAP theo nhóm đặc trưng.](figures/audit_cat_residual_grouped.png)

_Hình 6.7 (cat_residual). SHAP theo nhóm đặc trưng.._
| group | mean_abs_group_sum_shap | sum_mean_abs_feature_shap |
|:-------------------|--------------------------:|----------------------------:|
| Promotion | 0.145073 | 0.266421 |
| Historical lags | 0.112677 | 0.142647 |
| Annual seasonality | 0.09927 | 0.15115 |
| Weekly seasonality | 0.083038 | 0.099783 |
| Seasonal analogue | 0.074028 | 0.086869 |

**LightGBM Recent.** `matched_analogue` (0,873206) và `mean7` (0,576900) vượt xa các đặc trưng còn lại. Hai nhóm Seasonal analogue (0,871156) và Rolling statistics (0,644476) chi phối mức log-sales, phù hợp thiết kế direct. Historical lags, Weekly seasonality và Promotion bổ sung ngữ cảnh. Trên SHAP beeswarm, các quan sát ở mức lịch sử cao thường đóng góp dương; quan sát có lịch sử rất thấp có xu hướng kéo dự báo xuống. Đây là hành vi mô hình, không phải doanh số chắc chắn sẽ tăng.

**LightGBM Residual.** `matched_analogue` vẫn là đặc trưng đơn đứng đầu (0,049394), nhưng các nhóm Promotion (0,089357) và Weekly seasonality (0,088189) nổi bật nhất theo tổng SHAP có dấu trong nhóm. `series`, `promo_delta_ref`, `base` và `time_years` góp phần nhận diện sai lệch của baseline. Việc dùng baseline làm feature giúp nhánh residual học khi nào tham chiếu cần được điều chỉnh.

**CatBoost Residual.** `origin_lag0` đạt 0,099600, `matched_analogue` 0,066987, `base` 0,050933; nhóm Promotion (0,145073), Historical lags (0,112677) và Annual seasonality (0,099270) dẫn đầu. `zero112` và `days_since_positive` xuất hiện trong top đặc trưng, cho thấy mô hình chú ý tới tình trạng gián đoạn nhu cầu khi dự báo phần dư. Đây là khác biệt có thể hỗ trợ ensemble; không thể suy ra sự đa dạng sai số chỉ từ ranking SHAP.

### Sự ổn định qua các giai đoạn

| Giai đoạn  | Nhánh        | Top 1                    | Top 2              | Top 3                |
| :--------- | :----------- | :----------------------- | :----------------- | :------------------- |
| 2017-06-12 | lgb_residual | base                     | series             | matched_analogue     |
| 2017-06-12 | lgb_recent   | mean7                    | matched_analogue   | origin_lag0          |
| 2017-06-12 | cat_residual | matched_analogue         | base               | promo_family_breadth |
| 2017-06-28 | lgb_residual | matched_analogue         | series             | promo_delta_ref      |
| 2017-06-28 | lgb_recent   | weekday_lag1             | mean7              | origin_lag0          |
| 2017-06-28 | cat_residual | matched_analogue         | origin_lag0        | base                 |
| 2017-07-14 | lgb_residual | matched_analogue         | base               | promo_horizon_mean   |
| 2017-07-14 | lgb_recent   | weekday_lag1             | mean7              | matched_analogue     |
| 2017-07-14 | cat_residual | year364_sales            | matched_analogue   | origin_lag1          |
| 2017-07-30 | lgb_residual | matched_analogue         | series             | promo_delta_ref      |
| 2017-07-30 | lgb_recent   | matched_analogue         | mean7              | origin_lag0          |
| 2017-07-30 | cat_residual | origin_lag0              | matched_analogue   | base                 |
| final      | lgb_residual | age_since_first_positive | trend7_28          | series               |
| final      | lgb_recent   | mean7                    | matched_analogue   | origin_lag1          |
| final      | cat_residual | matched_analogue         | promo_horizon_mean | base                 |

Nhánh direct thường xuyên có mean7, matched_analogue hoặc weekday_lag1 ở đầu; residual có ranking thay đổi hơn theo thời điểm, phù hợp với chức năng điều chỉnh mức cơ sở. Final LightGBM Residual chuyển sang age_since_first_positive đứng đầu; đây là dấu hiệu hành vi dự báo thay đổi theo giai đoạn huấn luyện, không tự động là lỗi. Mẫu và model khác nhau giữa các fold, nên không so sánh ranking như phép kiểm định ổn định chính thức.

### Gain, Split và Dependence

![Hình 6.8. Gain importance của LightGBM Recent.](figures/audit_recent_gain.png)

_Hình 6.8. Gain importance của LightGBM Recent.._

![Hình 6.9. Dependence của matched_analogue đối với nhánh direct.](figures/audit_recent_dependence_analogue.png)

_Hình 6.9. Dependence của matched_analogue đối với nhánh direct.._

![Hình 6.10. Dependence của promo_raw đối với residual CatBoost.](figures/audit_cat_dependence_promo.png)

_Hình 6.10. Dependence của promo_raw đối với residual CatBoost.._

Gain đo mức cải thiện mục tiêu tại các split, Split đếm số lần sử dụng; SHAP đo đóng góp đối với dự báo mẫu. Chúng không đồng nghĩa, đặc biệt với đặc trưng liên quan nhau. Dependence plot cho biết quan hệ giữa một feature và attribution của nó, nhưng phân tán tại cùng giá trị feature có thể do tương tác/ngữ cảnh. Không diễn giải như đường phản ứng nhân quả của chính sách khuyến mãi.

### Phân tích theo nhóm điều kiện

![Hình 6.11. Nhóm đặc trưng × Horizon, nhánh direct.](figures/audit_recent_shap_horizon.png)

_Hình 6.11. Nhóm đặc trưng × Horizon, nhánh direct.._

![Hình 6.12. Nhóm đặc trưng × Family, CatBoost residual.](figures/audit_cat_shap_family.png)

_Hình 6.12. Nhóm đặc trưng × Family, CatBoost residual.._

Heatmap mô tả mức attribution trung bình theo từng nhóm trong mẫu global 2.048 hàng. Số mẫu của từng family, store và horizon không đồng nhất; không khẳng định ô có giá trị thấp nghĩa là feature không hữu ích. Các CSV `sample_count_by_*` và `group_shap_by_*` được cung cấp cho phân tích sâu hơn.

## 6.8. Local Explanation — phân tích dự báo cụ thể

| case            | date       | horizon | store | family                     | Actual sales | Predicted sales |
| :-------------- | :--------- | ------: | ----: | :------------------------- | -----------: | --------------: |
| high_prediction | 2017-08-06 |       7 |    45 | GROCERY I                  |        15190 |         16393.3 |
| low_prediction  | 2017-07-31 |       1 |    47 | HOME APPLIANCES            |            0 |               0 |
| promotion       | 2017-08-06 |       7 |    45 | GROCERY I                  |        15190 |         16393.3 |
| no_promotion    | 2017-08-01 |       2 |     3 | BEVERAGES                  |         8192 |         6391.36 |
| holiday         | 2017-08-11 |      12 |    45 | GROCERY I                  |        11088 |         12906.6 |
| horizon_1       | 2017-07-31 |       1 |    45 | GROCERY I                  |        11544 |         11653.7 |
| horizon_16      | 2017-08-15 |      16 |    45 | GROCERY I                  |         9287 |         9680.41 |
| zero_actual     | 2017-08-06 |       7 |    19 | GROCERY II                 |            0 |          22.315 |
| largest_error   | 2017-08-12 |      13 |    38 | SCHOOL AND OFFICE SUPPLIES |           48 |           0.087 |
| smallest_error  | 2017-07-31 |       1 |    47 | HOME APPLIANCES            |            0 |               0 |

Các case có thể trùng row, ví dụ high_prediction và promotion là cùng một hàng; không xem chúng là bằng chứng độc lập.

### Case A — GROCERY I, cửa hàng 45, 06/08/2017

![Hình 6.13. Waterfall của LightGBM Recent đối với dự báo cao.](figures/audit_case_high_waterfall.png)

_Hình 6.13. Waterfall của LightGBM Recent đối với dự báo cao.._

![Hình 6.14. Phân rã ensemble dự báo cao.](figures/audit_case_high_decomposition.png)

_Hình 6.14. Phân rã ensemble dự báo cao.._

Doanh số thực khoảng 15.190, SARB dự báo 16.393,30, cao hơn khoảng 7,92%. Baseline log 9,68547; LightGBM residual 9,72641; direct 9,66344; CatBoost residual 9,72866. Trọng số tương ứng 0; 0,22; 0,36; 0,42, tạo dự báo log 9,70469. Trong nhánh direct, matched_analogue (+2,03518), mean7 (+1,30189), weekday_lag1 (+0,60540), origin_lag0 (+0,49291) và promo_raw (+0,24951) kéo dự báo lên từ expected value 3,17845. Mẫu được giải thích có mức nhu cầu lịch sử cao, đồng thời khuyến mãi đóng góp dương. Đây không phải bằng chứng doanh số cao do duy nhất khuyến mãi.

### Case B — HOME APPLIANCES, cửa hàng 47, 31/07/2017

![Hình 6.15. Waterfall khi dự báo zero.](figures/audit_case_low_waterfall.png)

_Hình 6.15. Waterfall khi dự báo zero.._

Doanh số thực và SARB đều bằng 0. Baseline log 0,45254; các nhánh cây sau clip đều bằng 0. Direct trước clip là −0,05893. matched_analogue (−0,98905), mean7 (−0,81593), days_since_positive (−0,33360) và origin_lag0 (−0,24736) giải thích vì sao direct giảm dự báo. Trường hợp này minh họa năng lực xử lý nhu cầu gián đoạn và ràng buộc đầu ra không âm.

### Case C — SCHOOL AND OFFICE SUPPLIES, cửa hàng 38, 12/08/2017

![Hình 6.16. Waterfall của case sai số log lớn nhất.](figures/audit_case_error_waterfall.png)

_Hình 6.16. Waterfall của case sai số log lớn nhất.._

![Hình 6.17. Phân rã dự báo của case sai số lớn.](figures/audit_case_error_decomposition.png)

_Hình 6.17. Phân rã dự báo của case sai số lớn.._

Doanh số thực 48, SARB chỉ dự báo 0,08661; sai số log khoảng −3,80876. Baseline log 0,11427; cả ba nhánh sau clip đều dự báo thấp. Direct bị kéo xuống bởi mean7 = 0 (SHAP −1,03377), matched_analogue gần 0 (−0,98903), days_since_positive = 50 (−0,30459), origin_lag0 = 0 (−0,27220). Các tín hiệu lịch sử thể hiện chuỗi gần như không bán, khiến mô hình không nhận diện được đợt tăng đột ngột. Có thể cần thông tin về sự kiện nhu cầu hoặc lịch mùa tựu trường trong nghiên cứu tiếp theo; artifact không chứng minh nguyên nhân thực tế của 48 đơn vị bán. Đây là hạn chế quan trọng của SARB khi chuỗi thay đổi chế độ đột ngột.

## 6.9. Giải thích kiến trúc tổng thể

### Seasonal baseline và hiệu chỉnh phần dư

![Hình 6.18. Phân rã thành phần của Seasonal Analogue Baseline.](figures/audit_baseline_decomposition.png)

_Hình 6.18. Phân rã thành phần của Seasonal Analogue Baseline.._

![Hình 6.19. Phân phối điều chỉnh của hai nhánh residual.](figures/audit_residual_distribution.png)

_Hình 6.19. Phân phối điều chỉnh của hai nhánh residual.._
| branch | mean | std | positive_fraction | negative_fraction | zero_fraction |
|:-------------|---------:|---------:|--------------------:|--------------------:|----------------:|
| lgb_residual | 0.06705 | 0.237764 | 0.631629 | 0.358025 | 0.010347 |
| cat_residual | 0.069899 | 0.252824 | 0.597818 | 0.385662 | 0.016519 |

Trên toàn bộ 28.512 hàng Audit, baseline log trung bình 3,587605, gồm analogue 1,619194, recent 1,258049, annual 0,710262 và correction do clip 0,000101. Đây là giá trị đóng góp số học đã nhân trọng số, không phải mean absolute SHAP. LightGBM và CatBoost residual có điều chỉnh trung bình lần lượt +0,067050 và +0,069899; tỷ lệ điều chỉnh dương lần lượt 63,16% và 59,78%. Giá trị net adjustment tính sau clip, không nhất thiết bằng raw residual. Kết quả cho thấy hai nhánh có xu hướng nâng baseline ở Audit; không chứng minh mọi điều chỉnh dương đều đúng.

### Global và Family Ensemble

![Hình 6.20. Trọng số global khóa từ Development.](figures/audit_global_weights.png)

_Hình 6.20. Trọng số global khóa từ Development.._

![Hình 6.21. Heatmap trọng số family.](figures/audit_family_weights.png)

_Hình 6.21. Heatmap trọng số family.._

Global weights: baseline 0%; LightGBM Residual 10%; LightGBM Recent 30%; CatBoost Residual 60%. Family weights có phạm vi tương ứng 0–6%, 7–31%, 21–48%, 42–72%. CatBoost có trọng số lớn nhất hoặc đồng hạng lớn nhất ở phần lớn family; không diễn giải trọng số là xác suất đúng. Với GROCERY I, trọng số 0/0,22/0,36/0,42; SCHOOL AND OFFICE SUPPLIES 0/0,07/0,21/0,72. Mức khác biệt phản ánh tối ưu trên development, không phải lựa chọn model riêng cho từng family.

Baseline có trọng số global bằng 0 nhưng vẫn nằm trong feature và trong phép khôi phục hai nhánh residual. Do vậy không được kết luận baseline vô ích. Đóng góp số học trung bình trên log-space của bốn nhánh là 0,019547; 0,540556; 1,232375; 1,866484. Tổng bằng log dự báo ensemble (sai lệch tái tính tối đa khoảng 1,2×10⁻⁶ do làm tròn/float). Không lấy expm1 từng đóng góp rồi cộng để thu doanh số; expm1 là phi tuyến.

### Grouped Shapley của hàm dự báo hoàn chỉnh

![Hình 6.22. Grouped Shapley của toàn ensemble trên log-space.](figures/audit_ensemble_group_shap_log.png)

_Hình 6.22. Grouped Shapley của toàn ensemble trên log-space.._

![Hình 6.23. Grouped Shapley của toàn ensemble trên sales-space.](figures/audit_ensemble_group_shap_sales.png)

_Hình 6.23. Grouped Shapley của toàn ensemble trên sales-space.._

| group               | shap_log | shap_sales |
| :------------------ | -------: | ---------: |
| Baseline            |  2.12772 |    1243.46 |
| Rolling statistics  | 0.347423 |    537.971 |
| Seasonal analogue   |  0.26409 |    265.111 |
| Historical lags     | 0.238268 |    462.824 |
| Promotion           | 0.172379 |    168.795 |
| Weekly seasonality  | 0.136215 |    244.338 |
| Static identity     | 0.088818 |     166.09 |
| Annual seasonality  | 0.063367 |    30.1074 |
| Intermittent demand | 0.055507 |     15.996 |
| Calendar            | 0.052822 |     45.075 |
| Hierarchy           | 0.046447 |    18.0645 |
| Trend               | 0.030057 |    5.06684 |
| Holiday/event       | 0.014726 |    19.0382 |
| External context    | 0.005279 |    9.56662 |

Phép tính Monte Carlo grouped interventional Shapley dùng 20 mẫu giải thích, 8 background rows và 16 permutation. Hàm dự báo đóng băng bao gồm các nhánh, baseline, clip, trọng số theo family và expm1. Nhóm Baseline chiếm mean absolute attribution 2,127719 log-unit, cao hơn Rolling statistics 0,347423 và Seasonal analogue 0,264090. Trên sales-space, Baseline 1.243,46 đơn vị, Rolling statistics 537,97 và Historical lags 462,82. Sự khác biệt ranking là hệ quả của biến đổi phi tuyến và cách tổng hợp độ lớn. Đây là kết quả của mẫu nhỏ có chứa case chọn chủ đích, không phải ước lượng global đại diện 28.512 hàng. Perturbation đặc trưng đã trích xuất có thể tạo tổ hợp ngoài phân phối hoặc thiếu nhất quán (baseline, lag, seasonal analogue vốn liên hệ nhau); không dùng attribution như ablation causal.

## 6.10. Độ tin cậy và hạn chế của XAI

| Kiểm tra Audit             | Sai số cộng tính tối đa |
| -------------------------- | ----------------------: |
| LightGBM Residual TreeSHAP |            2,93 × 10⁻¹⁴ |
| LightGBM Recent TreeSHAP   |            5,68 × 10⁻¹⁴ |
| CatBoost Residual TreeSHAP |            8,44 × 10⁻¹⁵ |
| Grouped ensemble Shapley   |             7,44 × 10⁻⁵ |

Các sai lệch TreeSHAP rất nhỏ, xác nhận tái tạo raw output trên mẫu được giải thích. Grouped Shapley là xấp xỉ Monte Carlo; sai số additivity nhỏ không chứng minh các attribution ổn định hoặc có ý nghĩa nhân quả. `xai/status.csv` ghi 22 hạng mục ok và 6 unsupported. Hai nhánh LightGBM không chạy được interaction do backend categorical (`TreeEnsemble` thiếu thuộc tính `values`); CatBoost không vượt qua assertion kiểm tra tổng interaction so với SHAP (Audit: 24/1.136 phần tử vượt tolerance, sai số tuyệt đối lớn nhất trong phần vi phạm 0,00023042). Lỗi xảy ra ở Audit và Final, do đó không công bố SHAP Interaction như kết quả thành công. Các global/local, decomposition và grouped ensemble vẫn có artifact.

XAI hiện tại có ba tầng có giá trị khác nhau: (i) TreeSHAP giải thích từng nhánh trên raw target; (ii) phân rã số học tái tạo baseline và ensemble; (iii) grouped Shapley xấp xỉ giải thích đầu ra hoàn chỉnh. Không được cộng SHAP thô của direct và residual với trọng số rồi gọi đó là SHAP chính xác cho sales cuối.
