# Giải pháp HNFE – DỰ BÁO DOANH SỐ BÁN HÀNG — STORE SALES TIME SERIES FORECASTING

**Giải pháp Deep Learning: Heterogeneous Neural Forecasting Ensemble (HNFE)**

**Phạm vi:** Bài toán, phân tích dữ liệu, tiền xử lý và trích xuất đặc trưng, ý tưởng, kiến trúc, thực nghiệm và XAI.

## Tóm tắt

HNFE là phương pháp dự báo doanh số đa chuỗi, đa bước dựa trên tổ hợp các mạng neural dị thể. Phương pháp khai thác cấu trúc Store–Family, nhu cầu gián đoạn, mùa vụ, khuyến mãi và quan hệ giữa các cửa hàng thông qua sáu nhánh: HurdleNet, Matched HurdleNet, StoreNet, FactorNet, AdaptiveNet và FamilyGraph. Mỗi nhánh được huấn luyện với tám seed mới và kết hợp với các dự báo cùng loại từ những phiên bản trước; năm thành viên lịch sử độc lập bổ sung vào tổ hợp cuối. Bài toán gồm 54 cửa hàng, 33 nhóm sản phẩm, 1.782 chuỗi và thời hạn dự báo 16 ngày.

Trên bốn cửa sổ thẩm định, phương án chính Uniform Ensemble kết hợp hậu xử lý đạt RMSLE trung bình **0,375293**. Phương án Family-weighted đạt **0,373730** khi tối ưu trọng số trên cả bốn fold và **0,375022** khi đánh giá LOFO. Matched HurdleNet là thành viên có RMSLE trung bình thấp nhất trong 11 thành viên (0,376209). Phân tích XAI ở cấp kiến trúc cho phép phân rã dự báo log thành đóng góp của từng member, kiểm tra trọng số hiệu dụng và đánh giá độ nhạy khi loại bỏ một member. HNFE hoàn thành 240 lượt fit của sáu loại nhánh trong khoảng 276,5 phút; nhánh Adaptive sử dụng thêm CalendarNet, đưa tổng số mạng được huấn luyện lên 280.

## Mục lục

- [1. Bài toán](#1-bài-toán)
- [2. Phân tích dữ liệu](#2-phân-tích-dữ-liệu)
- [3. Tiền xử lý và trích xuất đặc trưng](#3-tiền-xử-lý-và-trích-xuất-đặc-trưng)
- [4. Ý tưởng Deep Learning](#4-ý-tưởng-deep-learning)
- [5. Kiến trúc Deep Learning](#5-kiến-trúc-deep-learning)
- [6. Phân tích kết quả và XAI](#6-phân-tích-kết-quả-và-xai)

# 1. Bài toán

Bài toán nghiên cứu dự báo doanh số hằng ngày của Corporación Favorita tại Ecuador. Đơn vị dự báo là một cặp cửa hàng và nhóm sản phẩm. Với $N_s=54$ cửa hàng, $N_f=33$ family và $H=16$ ngày, số chuỗi $S=N_sN_f=1782$; mỗi cửa sổ dự báo có $S H=28512$ giá trị.

Đây là bài toán multi-series, multi-horizon forecasting với biến ngoại sinh biết trước. Các chuỗi có sự khác biệt lớn về mức nhu cầu và xác suất phát sinh giao dịch. Việc dùng chung một mạng cho nhiều chuỗi tạo điều kiện chia sẻ thông tin, nhưng cần biểu diễn khác biệt theo store, family và thời gian. HNFE giải quyết bằng các nhánh có inductive bias khác nhau, thay vì chỉ mở rộng một mô hình duy nhất.

Ký hiệu $y_{t,s,f}$ là doanh số không âm, $o$ là ngày cuối cùng quan sát được, $h=1,\ldots,H$ là bước dự báo. Mục tiêu:

$$\widehat y_{o+h,s,f}=F_\theta(\mathcal H_{\le o},\mathcal C_{o+h},\mathcal M_{s,f},h).$$

Trong đó $\mathcal H$ biểu diễn lịch sử doanh số và khuyến mãi, $\mathcal C$ chứa lịch và khuyến mãi biết trước, $\mathcal M$ là metadata cửa hàng và nhóm sản phẩm. Các nhánh học trên không gian $z=\log(1+y)$; dự báo cuối được chặn trong $[0,15]$ trên không gian log rồi biến đổi ngược $\widehat y=\exp(\widehat z)-1$.

| Thành phần             | Nội dung                                                                 |
| ---------------------- | ------------------------------------------------------------------------ |
| Input lịch sử          | Doanh số, khuyến mãi, thống kê nhu cầu, mặt nạ quan sát                  |
| Input tương lai hợp lệ | Lịch, ngày lễ, horizon, chương trình khuyến mãi                          |
| Input tĩnh             | Store, Family, loại cửa hàng, tỉnh, cluster tùy nhánh                    |
| Biểu diễn              | Tensor lịch sử theo ngày, store, family; tensor đặc trưng theo kiến trúc |
| Output                 | Ma trận dự báo doanh số không âm cho 1.782 chuỗi × 16 ngày               |
| Độ đo chính            | RMSLE                                                                    |

# 2. Phân tích dữ liệu

## 2.1. Tổng quan và mối quan hệ

Dữ liệu doanh số có khóa logic `(date, store_nbr, family)`, metadata cửa hàng liên kết theo `store_nbr`, dữ liệu ngày lễ liên kết theo ngày và phạm vi quốc gia, tỉnh hoặc thành phố. Giá dầu và giao dịch cung cấp ngữ cảnh mô tả trong EDA; HNFE không đưa chúng vào đầu vào của các mạng dự báo.

![Hình 2.1. ERD logic của các bảng dữ liệu](hnfe_v9h/analysis/erd.png)

_Hình 2.1. ERD logic của các bảng dữ liệu._

| table           |    rows | columns |      MB | date_min   | date_max   |
| :-------------- | ------: | ------: | ------: | :--------- | :--------- |
| train           | 3000888 |       6 | 121.800 | 2013-01-01 | 2017-08-15 |
| test            |   28512 |       5 |   1.022 | 2017-08-16 | 2017-08-31 |
| stores          |      54 |       5 |   0.001 | nan        | nan        |
| oil             |    1218 |       2 |   0.021 | 2013-01-01 | 2017-08-31 |
| holidays_events |     350 |       6 |   0.022 | 2012-03-02 | 2017-12-26 |
| transactions    |   83488 |       3 |   1.553 | 2013-01-01 | 2017-08-15 |

Tập lịch sử có 3.000.888 dòng trên 1.684 ngày có quan sát. Trục ngày liên tục của phần lịch sử dài 1.688 ngày, trong khi trục đầy đủ dài 1.704 ngày. Mỗi ngày dự báo có đủ 1.782 chuỗi. Sự khác biệt giữa độ dài lịch và số ngày có dữ liệu là lý do phải quản lý mặt nạ quan sát thay vì coi mọi ô thiếu là doanh số bằng 0.

## 2.2. Chất lượng dữ liệu

| table           | missing_cells | duplicate_rows | duplicate_key_rows |
| :-------------- | ------------: | -------------: | -----------------: |
| train           |             0 |              0 |                  0 |
| test            |             0 |              0 |                  0 |
| stores          |             0 |              0 |                  0 |
| oil             |            43 |              0 |                  0 |
| holidays_events |             0 |              0 |                nan |
| transactions    |             0 |              0 |                  0 |

Không phát hiện bản ghi trùng hoặc khóa trùng ở các bảng có khóa kiểm tra. Giá dầu có 43 ô thiếu trên 1.218 dòng (3,53%). Bốn ngày 25/12 trong các năm 2013–2016 không có bản ghi doanh số, tương ứng 7.128 ô chưa quan sát. Trong 3.000.888 dòng train có 939.130 dòng doanh số bằng 0 (31,2951%); đây là giá trị quan sát hợp lệ, khác với ô không tồn tại. Kiểm tra tính nhất quán cho thấy không có store nằm ngoài metadata, family dự báo nằm ngoài tập lịch sử hoặc ID và ngày chồng giữa hai giai đoạn.

### Ngoại lai và nhu cầu gián đoạn

Tiêu chí IQR được dùng để mô tả phân phối, không phải quy tắc loại bỏ dữ liệu.

| table        | column       |       q1 |       q3 |    lower |    upper | outliers | observed |
| :----------- | :----------- | -------: | -------: | -------: | -------: | -------: | -------: |
| train        | sales        |    0.000 |  195.847 | -293.771 |  489.618 |   447105 |  3000888 |
| train        | onpromotion  |    0.000 |    0.000 |    0.000 |    0.000 |   611329 |  3000888 |
| test         | onpromotion  |    0.000 |    6.000 |   -9.000 |   15.000 |     3325 |    28512 |
| oil          | dcoilwtico   |   46.405 |   95.660 |  -27.477 |  169.542 |        0 |     1175 |
| transactions | transactions | 1046.000 | 2079.000 | -503.500 | 3628.500 |     4583 |    83488 |

Doanh số có 447.105 quan sát vượt ngưỡng IQR (14,90%). Vì cả Q1 và Q3 của khuyến mãi train đều bằng 0, IQR đánh dấu mọi mức khuyến mãi dương là ngoại lai. Điều này phản ánh giới hạn của IQR trên phân phối nhiều zero. HNFE giữ các mức bán lớn và dùng quy tắc riêng để phát hiện sự bất thường của diện khuyến mãi.

## 2.3. Phân phối doanh số

EDA định lượng sử dụng 2.886.840 quan sát đến 12/06/2017, trước cửa sổ thẩm định thứ nhất.

| Không gian |        count |     mean |       std |    min |    25% |     50% |      75% |       95% |       99% |         max | skewness | zero_ratio |
| :--------- | -----------: | -------: | --------: | -----: | -----: | ------: | -------: | --------: | --------: | ----------: | -------: | ---------: |
| sales      | 2886840.0000 | 353.2425 | 1093.3375 | 0.0000 | 0.0000 | 10.0000 | 192.8498 | 1935.0000 | 5441.0140 | 124717.0000 |   7.4838 |     0.3196 |
| log_sales  | 2886840.0000 |   2.8994 |    2.6978 | 0.0000 | 0.0000 |  2.3979 |   5.2671 |    7.5684 |    8.6019 |     11.7338 |   0.4199 |     0.3196 |

![Hình 2.2. Phân phối doanh số trước và sau log1p](hnfe_v9h/analysis/sales_distribution.png)

_Hình 2.2. Phân phối doanh số trước và sau log1p._

Doanh số trung bình là 353,24 nhưng trung vị chỉ 10, P95 đạt 1.935 và cực đại 124.717. Skewness giảm từ 7,4838 xuống 0,4199 sau log1p; tỷ lệ zero 31,96% không thay đổi. Log1p giảm độ lệch phải và phù hợp trực tiếp với RMSLE, nhưng không xóa nhu cầu gián đoạn. Đây là động cơ của nhánh Hurdle, nơi xác suất phát sinh nhu cầu và độ lớn nhu cầu dương được mô hình hóa riêng.

## 2.4. Xu hướng và mùa vụ

![Hình 2.3. Doanh số theo ngày, tháng và chu kỳ lịch](hnfe_v9h/analysis/sales_over_time.png)

_Hình 2.3. Doanh số theo ngày, tháng và chu kỳ lịch._

![Hình 2.4. Tự tương quan của tổng doanh số](hnfe_v9h/analysis/sales_acf.png)

_Hình 2.4. Tự tương quan của tổng doanh số._

|     lag | autocorrelation |
| ------: | --------------: |
|  1.0000 |          0.7638 |
|  7.0000 |          0.8431 |
| 14.0000 |          0.8169 |
| 28.0000 |          0.7742 |
| 56.0000 |          0.7422 |

Trung bình Chủ nhật đạt khoảng 815.729, cao hơn thứ Năm (499.160) khoảng 63,42%; tháng 12 có mức bình quân cao nhất. ACF tại lag 7 lớn hơn lag 1 và vẫn cao ở các bội số của 7. Những quan sát này hỗ trợ việc trích xuất thống kê cùng thứ, tham chiếu 364/728 ngày và sử dụng Fourier nhiều harmonic. ACF được tính trên tổng doanh số, vì vậy không thể suy ra mọi chuỗi đều có cùng mức độ mùa vụ. Xu hướng toàn hệ thống cũng có thể phản ánh thay đổi quy mô hoạt động.

## 2.5. Khác biệt giữa cửa hàng và family

![Hình 2.5. Tổng doanh số theo cửa hàng](hnfe_v9h/analysis/sales_by_store.png)

_Hình 2.5. Tổng doanh số theo cửa hàng._

| store_nbr | city  | type | total_sales | mean_sales |
| --------: | :---- | :--- | ----------: | ---------: |
|        44 | Quito | A    | 59247428.09 |    1108.26 |
|        45 | Quito | A    | 51877434.29 |     970.40 |
|        47 | Quito | A    | 48525713.11 |     907.70 |
|         3 | Quito | D    | 48167356.11 |     901.00 |
|        49 | Quito | A    | 41210145.91 |     770.86 |

![Hình 2.6. Doanh số và tỷ lệ zero theo nhóm sản phẩm](hnfe_v9h/analysis/sales_by_family.png)

_Hình 2.6. Doanh số và tỷ lệ zero theo nhóm sản phẩm._

| family       |    total_sales | mean_sales | zero_ratio |
| :----------- | -------------: | ---------: | ---------: |
| GROCERY I    | 327668098.6650 |  3745.6344 |     0.0838 |
| BEVERAGES    | 204771647.0000 |  2340.7824 |     0.0838 |
| PRODUCE      | 114542666.0745 |  1309.3583 |     0.2948 |
| CLEANING     |  93113541.0000 |  1064.3980 |     0.0838 |
| DAIRY        |  61447055.0000 |   702.4126 |     0.0838 |
| BREAD/BAKERY |  40244593.7632 |   460.0434 |     0.0838 |
| POULTRY      |  30535124.1489 |   349.0526 |     0.0840 |
| MEATS        |  29780589.1124 |   340.4274 |     0.0838 |

| family                     | zero_ratio |
| :------------------------- | ---------: |
| BOOKS                      |     0.9692 |
| BABY CARE                  |     0.9437 |
| SCHOOL AND OFFICE SUPPLIES |     0.7481 |
| HOME APPLIANCES            |     0.7354 |
| LADIESWEAR                 |     0.6107 |

Ba family GROCERY I, BEVERAGES và PRODUCE chiếm khoảng 63,44% doanh số EDA. BOOKS và BABY CARE có tỷ lệ zero đặc biệt cao; SCHOOL AND OFFICE SUPPLIES cũng có nhu cầu gián đoạn. Các cửa hàng có mức bán khác biệt lớn, nên việc kết hợp store embedding, family embedding, series embedding và ngữ cảnh liên cửa hàng giúp mạng phân biệt cấu trúc nhu cầu. FamilyGraph tập trung vào quan hệ giữa các store trong cùng family, trong khi StoreNet và HurdleNet khai thác thông tin giữa các family trong cùng store.

## 2.6. Các yếu tố ngoại sinh

![Hình 2.7. Khuyến mãi, giá dầu, giao dịch và sự kiện](hnfe_v9h/analysis/exogenous_analysis.png)

_Hình 2.7. Khuyến mãi, giá dầu, giao dịch và sự kiện._

| promotion_active |   count |     mean |  median |           sum |
| :--------------- | ------: | -------: | ------: | ------------: |
| False            | 2325166 |  161.081 |   3.000 | 374539839.901 |
| True             |  561674 | 1148.735 | 382.575 | 645214612.455 |

| Biến         |   sales | onpromotion | transactions |     oil |
| :----------- | ------: | ----------: | -----------: | ------: |
| sales        |  1.0000 |      0.5680 |       0.6719 | -0.6982 |
| onpromotion  |  0.5680 |      1.0000 |       0.1923 | -0.6283 |
| transactions |  0.6719 |      0.1923 |       1.0000 | -0.2954 |
| oil          | -0.6982 |     -0.6283 |      -0.2954 |  1.0000 |

| type       | days | mean_sales | mean_other_days |
| :--------- | ---: | ---------: | --------------: |
| Holiday    |   40 |  614994.44 |       629844.73 |
| Transfer   |    6 |  848425.57 |       628664.13 |
| Bridge     |    3 |  796110.02 |       629168.91 |
| Additional |   29 |  929776.72 |       624004.35 |
| Event      |   55 |  757393.54 |       624982.62 |
| Work Day   |    5 |  663184.71 |       629373.70 |

Doanh số trung bình tại các quan sát có khuyến mãi cao khoảng 7,13 lần nhóm không có khuyến mãi. Tương quan Pearson tổng doanh số ngày với khuyến mãi là 0,5680, với giao dịch 0,6719 và với giá dầu −0,6982. Đây là liên hệ mô tả, không phải hiệu ứng nhân quả. Sự khác biệt về family, store, lịch bán hàng và xu hướng thời gian có thể cùng ảnh hưởng đến các hệ số tương quan.

Các nhóm sự kiện Additional, Transfer và Bridge có doanh số bình quân cao hơn ngày khác trong EDA, nhưng số ngày của một số nhóm nhỏ. HNFE sử dụng thông tin lịch địa phương và quốc gia, không dùng loại Event trong bộ mã hóa ngày lễ của mạng.

## 2.7. Tổng hợp phát hiện và định hướng

| Phát hiện                              | Hệ quả thiết kế HNFE                                      |
| -------------------------------------- | --------------------------------------------------------- |
| Phân phối lệch phải                    | Log1p và mục tiêu bình phương sai số trên log-space       |
| Nhiều zero                             | Hurdle learning, xác suất nhu cầu dương, zero-demand rule |
| Chu kỳ tuần/năm                        | Same-weekday statistics, Fourier, annual reference        |
| Store và family không đồng nhất        | Embedding, biểu diễn nhân tố, attention liên store        |
| Khuyến mãi có liên hệ mạnh với nhu cầu | Promotion repair, binning, promotion context              |
| Thiếu quan sát                         | Seen mask và valid mask riêng biệt                        |
| Nhiều dạng cấu trúc nhu cầu            | Tổ hợp neural dị thể, multi-seed                          |

# 3. Tiền xử lý và trích xuất đặc trưng

## 3.1. Đồng bộ dữ liệu và mặt nạ

Dữ liệu được chuyển sang trục ngày liên tục $D=1704$, store và family được sắp xếp và mã hóa thành chỉ số. Panel có dạng $D\times54\times33$. Chỉ số chuỗi là $q=sN_f+f$ với chỉ số bắt đầu từ 0. Doanh số gốc được khởi tạo NaN; giá trị quan sát được chặn dưới ở 0. Panel khuyến mãi khởi tạo 0 và điền từ dữ liệu lịch sử và các ngày cần dự báo.

HNFE phân biệt ba mặt nạ:

$$M^{seen}_{t,s,f}=\mathbf{1}(y_{t,s,f}\text{ hữu hạn}),$$

$$M^{open}_{t,s}=\mathbf{1}\left(\sum_f y_{t,s,f}>0\right),\qquad M^{valid}_{t,s,f}=M^{seen}_{t,s,f}M^{open}_{t,s}.$$

Ở đây tổng bỏ qua NaN. Một store-day có tổng doanh số bằng 0 được quy ước là không hoạt động, không phải nhãn trạng thái đóng cửa được xác nhận độc lập.

Hai tensor log được xây dựng:

$$
Z^{label}_{t,s,f}=\begin{cases}\log(1+y_{t,s,f})&M^{seen}=1\\0&\text{ngược lại},\end{cases}\quad
Z^{hist}_{t,s,f}=M^{valid}_{t,s,f}Z^{label}_{t,s,f}.
$$

| Đại lượng                                 |   Giá trị |
| ----------------------------------------- | --------: |
| Ngày trên toàn trục                       |     1.704 |
| Store                                     |        54 |
| Family                                    |        33 |
| Chuỗi                                     |     1.782 |
| Ô doanh số quan sát (seen)                | 3.000.888 |
| Ô hợp lệ trong thống kê lịch sử (valid)   | 2.758.998 |
| Store-day có tổng doanh số dương          |    83.606 |
| Quan sát bị loại bởi quy ước opening mask |   241.890 |

Mặt nạ valid dùng trong thống kê lịch sử và loss của các nhánh; nhãn đánh giá sử dụng seen, nên các giá trị zero quan sát được vẫn được tính vào RMSLE thẩm định. Không áp dụng chuẩn hóa Z-score cho doanh số và không nội suy nhãn tương lai.

## 3.2. Phát hiện và hiệu chỉnh khuyến mãi

Đặt $p_{t,s,f}$ là khuyến mãi gốc, $c_{t,f}=\sum_s\mathbf{1}(p_{t,s,f}>0)$. Cờ bất thường family-day:

$$
A_{t,f}=\mathbf{1}\left(c_{t,f}-\max_{u=t-365}^{t-1}c_{u,f}>3\right).
$$

Cửa sổ yêu cầu tối thiểu 60 ngày lịch sử. Gọi $P_t=\sum_{s,f}p_{t,s,f}$, $R_t=\operatorname{median}(P_{t-7},P_{t-14},\ldots,P_{t-56})$. Cờ toàn ngày được bật khi có ít nhất một family bị gắn cờ, $R_t>0$ và $P_t>1,45R_t$.

- Với ngày bị gắn cờ toàn ngày, lấy median khuyến mãi gốc của các ngày $t-14,t-7,t+7,t+14$ nằm trong panel và không bị gắn cờ toàn ngày.
- Với family bị gắn cờ ở ngày không bất thường toàn ngày, sử dụng giá trị đã hiệu chỉnh của family ở ngày $t-7$ nếu có.
- Nếu không có ngày tham chiếu phù hợp ở bước toàn ngày, giữ giá trị hiện tại.

Tensor đưa vào mạng là $P^{log}=\log(1+p^{repair})$. Cờ family-day gốc được giữ để phục vụ Promotion Guard. Đây là quy tắc hiệu chỉnh theo mẫu quan sát, không xác nhận khuyến mãi bất thường là dữ liệu sai. Phép repair thực hiện trên panel và có thể sử dụng ngày sau origin; tính hợp lệ phụ thuộc giả định về lịch khuyến mãi có sẵn tại thời điểm dự báo.

## 3.3. Lịch và metadata

Metadata loại, tỉnh, cluster được mã hóa bằng chỉ số phân loại; tùy nhánh được chuyển thành embedding hoặc one-hot. Bộ lịch cơ sở có 13 biến, gồm ngày trong tháng chuẩn hóa, sin/cos annual với harmonic 1 và 2, sin/cos chu kỳ nửa tháng, ngày nhận lương, khoảng cách tới ngày 15/cuối tháng, đầu/cuối tháng và cờ giai đoạn cuối tháng 12/đầu tháng 1.

Ngày lễ tạo tensor $D\times N_s\times5$: cờ lễ quốc gia, lễ địa phương/vùng, ngày làm bù, cờ ngày sau lễ quốc gia và ngày trước lễ quốc gia. Sự kiện transferred và loại Event bị bỏ qua; Local ánh xạ city, Regional ánh xạ state. Ngày làm bù có kênh riêng. FactorData và CalendarData bổ sung các harmonic theo năm và nửa tháng, FamilyFrame bổ sung basis tuần hoàn và one-hot ngày.

## 3.4. Trích xuất đặc trưng đa biểu diễn

HNFE không dùng một ma trận feature chung cho mọi nhánh. Các biểu diễn được chuyên biệt hóa theo trục Store hoặc Family và mục tiêu của mạng.

| Khối                     | Nhánh sử dụng             | Đặc trưng số chính                             |
| ------------------------ | ------------------------- | ---------------------------------------------- |
| StoreFrame               | StoreNet                  | 46 kênh / family                               |
| StoreFrame hurdle        | HurdleNet                 | 73 kênh / family                               |
| StoreFrame matched       | Matched HurdleNet         | 83 kênh / family                               |
| FactorData               | FactorNet                 | Mức nền tại knot, 6 kênh promo, lịch, metadata |
| CalendarData / Residuals | CalendarNet / AdaptiveNet | Lịch, promo, phần dư; 35 kênh Adaptive         |
| FamilyFrame              | FamilyGraph               | 84 kênh / store                                |

Các số kênh không bao gồm mọi embedding hay vector ngữ cảnh riêng. Kích thước khác nhau là đặc điểm của thiết kế dị thể, không phải tiêu chí đánh giá trực tiếp chất lượng mô hình.

### 3.4.1. StoreFrame — thống kê lịch sử và khuyến mãi

Sử dụng prefix sums với bước 1 hoặc 7 để tính thống kê theo ngày và cùng thứ. Với origin biểu diễn ngày đầu chưa quan sát $a=o+1$, trung bình cửa sổ $w$ là:

$$\mu_w(a)=\frac{\sum_{t=a-w}^{a-1}M^{valid}_tZ_t}{\max(1,\sum_{t=a-w}^{a-1}M^{valid}_t)}.$$

Trung bình 28 ngày là mốc tham chiếu. Các cửa sổ 3, 7, 14, 56, 91, 182, 365 ngày được biểu diễn bằng chênh lệch với mức này; các thống kê cùng thứ dùng 2, 4, 8, 13, 26 tuần. Lag cùng thứ 1–4 tuần, độ lệch chuẩn 28/91 ngày, mức khuyến mãi, tỷ lệ ngày có khuyến mãi, trung bình doanh số log có khuyến mãi làm trơn, annual reference 364/728 ngày với cửa sổ 15 ngày cũng được khai thác. Thêm mức family toàn chuỗi và nhóm cửa hàng cùng loại, cờ tỷ lệ quan sát, khuyến mãi ngày lân cận giới hạn horizon.

Tensor số có dạng $B\times N_f\times46$; ngữ cảnh chung 19 chiều gồm 13 lịch, 5 cờ lễ và 1 horizon. Bốn ID đầu vào là store, thứ, tháng, loại cửa hàng.

### 3.4.2. Hurdle features và Promotion Matching

Hurdle bổ sung 27 kênh: xác suất dương và mức log-sales có điều kiện ở các cửa sổ 7, 28, 91 ngày, 8 tuần cùng thứ và các mốc 364/728 ngày; chênh lệch khuyến mãi tại các offset −7, −3, −1, +1, +3, +7; thống kê promo 4/14/28 ngày; thống kê cùng thứ; số family có nhu cầu và mức bán dương trung bình theo store.

Với matched variant, chia log1p(promotion) thành tám bin bằng các ngưỡng log1p của [0,5; 1,5; 3,5; 7,5; 15,5; 31,5; 63,5]. Với cửa sổ 42 và 182 ngày, lấy thống kê theo bin chứa mức promotion đích: số quan sát, tỷ lệ nhu cầu dương, mức dương có điều kiện, chênh lệch mức trung bình so với mean28 và độ lệch tần suất bin cao/thấp. Mỗi cửa sổ thêm năm kênh.

Nếu $n_b,n_b^+,s_b$ là số quan sát hợp lệ, số quan sát dương và tổng log-sales trong bin $b$, các đặc trưng tương ứng có dạng:

$$
\frac{n_b}{w},\quad\frac{n_b^+}{n_b+1},\quad\frac{s_b}{n_b^++1},\quad
\frac{s_b}{n_b+1}-\mu_{28},\quad \frac{n_{>b}-n_{<b}}{w}.
$$

Làm trơn mẫu số hạn chế mất ổn định khi bin ít quan sát. Khớp promotion ở HNFE là phân nhóm có điều kiện, không phải phép trọng số khoảng cách liên tục.

### 3.4.3. FactorData

FactorData lấy tối đa 760 ngày lịch sử, tạo temporal knots cách nhau 27 ngày. Mỗi knot được khởi tạo bằng trung bình log-sales trong lân cận lịch sử hợp lệ. Tọa độ thời gian được nội suy giữa knot; ngoài miền knot, tọa độ bị giữ tại biên. Các đặc trưng promotion gồm mức store–family, trung bình chuỗi cửa hàng theo family, trung bình cùng loại cửa hàng, trung bình các family của store và thống kê trượt 7/28 ngày. Lịch bổ sung annual harmonic 3, 4, 6, 9, 12 và semi-month harmonic 1, 2, 3.

### 3.4.4. CalendarData và Residuals

CalendarData lấy tối đa ba năm lịch sử, tạo knot cách 21 ngày, học mức nền, mùa vụ và hiệu ứng lịch/khuyến mãi. CalendarNet ước lượng hiệu ứng phi mức nền:

$$e_{t,s,f}=F_C(t,s,f)-\ell_{t,s,f}.$$

Residuals xây dựng $r_{t,s,f}=Z^{hist}_{t,s,f}-e_{t,s,f}$ tại ô hợp lệ. Đặc trưng Adaptive gồm residual mean35, hiệu ứng tại ngày đích, raw mean28, chênh lệch thống kê cửa sổ, mùa vụ tuần, độ lệch chuẩn, tỷ lệ dương, annual reference, lag phần dư, promotion và peer context. AdaptiveNet nhận 35 kênh số, học trực tiếp mục tiêu log-sales, chứ không đơn giản chỉ dự báo residual rồi cộng một baseline cố định ở ngoài mạng.

### 3.4.5. FamilyFrame

FamilyFrame chuyển trục lịch sử sang $D\times N_f\times N_s$. Một mẫu tương ứng một ngày đích và một family, chứa mọi store. Prefix sums khai thác mean, positive rate, standard deviation, promotion response, mức khuyến mãi, phương sai và hiệp phương sai log-sales–promotion. Annual reference dùng cửa sổ 7, 21, 49 ngày quanh mốc 364/728 ngày. Nhóm promotion basket gồm 14 family, cho phép quan sát bối cảnh khuyến mãi chéo sản phẩm. Lịch gồm basis Gaussian tuần hoàn cách 10 ngày, one-hot thứ và ngày trong tháng, cùng horizon và thống kê khuyến mãi cấp chuỗi.

Mỗi mẫu graph có 84 kênh số cho mỗi store, ngữ cảnh lịch riêng và metadata one-hot (state, type, cluster). Trong quá trình lấy mẫu train, xác suất 5% thay đổi một số đặc trưng promotion bằng quantile 90% giữa các store và đặt độ phân tán toàn ngày về 0, nhằm tạo sự đa dạng của ngữ cảnh promotion. Đây là nhiễu đặc trưng trong train, không phải thay đổi nhãn.

## 3.5. Quy trình thẩm định và chống rò rỉ

![Hình 3.1. Quy trình rolling-origin và final fit](hnfe_v9h/analysis/validation_pipeline.png)

_Hình 3.1. Quy trình rolling-origin và final fit._

| Fold      | Ngày cuối lịch sử | Cửa sổ dự báo    |
| --------- | ----------------- | ---------------- |
| 1         | 12/06/2017        | 13/06–28/06/2017 |
| 2         | 28/06/2017        | 29/06–14/07/2017 |
| 3         | 14/07/2017        | 15/07–30/07/2017 |
| 4         | 30/07/2017        | 31/07–15/08/2017 |
| Final Fit | 15/08/2017        | 16/08–31/08/2017 |

Mỗi fold huấn luyện trên lịch sử đến cutoff; các cửa sổ dự báo không chồng nhau. Bốn fold đều tham gia ước lượng trọng số đối với các candidate có trọng số học được. LOFO giữ lại một fold để đánh giá, fit trọng số trên ba fold còn lại. Đây là kiểm tra khái quát hóa của ensemble, không phải huấn luyện lại sáu mạng từ đầu tại mỗi lượt LOFO và không phải forward-chaining thuần túy của trọng số. Fold 4 không phải Audit độc lập.

Kiểm tra perturbation tại cutoff 30/07/2017 thay tensor log-sales từ ngày đầu dự báo trở đi bằng giá trị ngẫu nhiên 5–15, sau đó xây dựng lại matched hurdle features cho mọi store ở horizon 1 và 16. Các tensor trước/sau giống nhau chính xác; kiểm tra đã đạt. Phạm vi kiểm tra là đầu vào của StoreFrame matched, không phải toàn bộ mô hình. Hai vấn đề cần phân biệt: (i) rò rỉ nhãn doanh số sau cutoff và (ii) tính sẵn có của thông tin khuyến mãi tương lai. Repair toàn panel có thể nhìn sau cửa sổ đánh giá. CalendarNet của Adaptive được fit trên lịch sử đến cutoff rồi sinh residual cho các mẫu lịch sử, do đó ngữ cảnh nội bộ của residual không tương đương một chuỗi CalendarNet được fit riêng tại từng pseudo-origin; điều này không đồng nghĩa sử dụng nhãn của cửa sổ validation.

## 3.6. Độ đo

$$RMSLE=\sqrt{\frac{1}{n}\sum_i(\log(1+\widehat y_i)-\log(1+y_i))^2}.$$

Trên log-space, RMSLE là RMSE giữa dự báo log không âm và nhãn log. Chỉ các quan sát có seen mask mới tham gia. Mean RMSLE của các candidate là trung bình số học RMSLE bốn fold, không phải căn của trung bình bình phương RMSLE các fold.

$$
MAE=\frac{1}{n}\sum_i|e_i|,\quad RMSE=\sqrt{\frac1n\sum_i e_i^2},\quad
Bias=\frac1n\sum_i e_i,\quad WAPE=\frac{\sum_i|e_i|}{\sum_i y_i},\quad e_i=\widehat y_i-y_i.
$$

RMSLE là tiêu chí chính; MAE/RMSE đo độ lớn sai lệch tuyệt đối, WAPE đo tổng sai lệch tương đối theo tổng doanh số và Bias chỉ hướng sai lệch. WAPE không xác định khi tổng doanh số thực bằng 0.

# 4. Ý tưởng Deep Learning

## 4.1. Động cơ đề xuất

Nhu cầu bán lẻ đồng thời mang tính mùa vụ, phi tuyến, gián đoạn, phân cấp và phụ thuộc khuyến mãi. Một mô hình có thể học tốt mức nhu cầu nhưng kém ở xác suất phát sinh bán hàng; một mô hình khác có thể khai thác tốt quan hệ giữa các store nhưng không thích nghi nhanh với xu hướng. HNFE khai thác sự đa dạng về cách biểu diễn và objective để phối hợp các dự báo, thay vì giả định mọi chuỗi tuân theo một cơ chế duy nhất.

Ba hướng thiết kế chính là:

- **Đa dạng theo cơ chế học:** Hurdle learning cho nhu cầu gián đoạn, direct learning cho nhu cầu chung, factor learning cho cấu trúc mức nền, adaptive learning cho biến động và graph attention cho quan hệ liên store.
- **Đa dạng theo ngữ cảnh:** các nhánh lấy mẫu theo store hoặc family; embedding và thống kê phân cấp tạo chia sẻ thông tin giữa các chuỗi.
- **Đa dạng theo tham số và phiên bản:** huấn luyện nhiều seed, hợp nhất các dự báo cùng kiến trúc và phối hợp với các member lịch sử.

## 4.2. Cơ sở lý thuyết

### Mạng MLP, embedding và residual block

MLP kết hợp các phép biến đổi affine với hàm kích hoạt SiLU, $\operatorname{SiLU}(x)=x\sigma(x)$. Embedding ánh xạ các ID phân loại sang vector liên tục học được. Các nhánh store dùng embedding store, family, series, thứ, tháng và loại cửa hàng; nhánh khác dùng metadata phù hợp. Residual block dạng $h'=h+g(h)$ cho phép mạng học điều chỉnh biểu diễn thay vì xây dựng lại toàn bộ thông tin ở mỗi khối. Dropout và weight decay điều chỉnh độ phức tạp, không bảo đảm loại bỏ mọi overfitting.

### Hurdle learning

Với $I=\mathbf{1}(y>0)$, mô hình tách xác suất $p=\sigma(g)$ và độ lớn log nhu cầu dương $m=\operatorname{softplus}(u)$. Dự báo log kỳ vọng là $\widehat z=pm$. Đây là tổ hợp trên log-space; $\exp(pm)-1$ không đồng nhất với kỳ vọng doanh số gốc. Hurdle loss kết hợp lỗi dự báo tổng, phân loại sự xuất hiện và hồi quy mức dương.

### Factorized learning

Mức bán được biểu diễn bằng tổng mức nền biến thiên, hiệu ứng thứ, nhân tố store–family và phản ứng khuyến mãi. Cấu trúc nhân tố làm giảm việc học độc lập cho từng chuỗi và đưa prior về sự biến thiên trơn theo thời gian. HNFE học các hệ số này đồng thời với mạng phi tuyến.

### Adaptive residual learning

CalendarNet tách hiệu ứng lịch và khuyến mãi khỏi mức nền; AdaptiveNet nhận thống kê của phần dư cùng hiệu ứng ngày đích. Cơ chế này kết hợp mức nhu cầu gần với ngữ cảnh đã học, không phụ thuộc hoàn toàn vào tham chiếu mùa vụ cố định.

### Graph attention

Mỗi store là một nút trong ngữ cảnh của một family. Attention tính quan hệ phụ thuộc vào đặc trưng và bias cặp store, cho phép mỗi nút tổng hợp thông tin từ các nút khác. Đây là đồ thị đầy đủ có trọng số học được, không phải đồ thị địa lý cố định. Attention weights là thành phần tính toán của mạng, không tự động là giải thích nhân quả.

### Heterogeneous ensemble

Ensemble tuyến tính trên log-space kết hợp các dự báo có sai số khác nhau. Multi-seed giảm độ nhạy với khởi tạo và stochastic optimization, nhưng không tạo ra dữ liệu thẩm định độc lập. Global/family weighting là phương án so sánh với uniform weighting; family shrinkage hạn chế mức dao động trọng số khi số quan sát mỗi family nhỏ.

## 4.3. Đóng góp thiết kế

HNFE phối hợp sáu kiến trúc neural có vai trò bổ trợ, tái sử dụng dự báo đã học theo số seed, áp dụng guard theo khuyến mãi và hậu xử lý theo mức nhu cầu gần. Đóng góp là thiết kế tích hợp trong phạm vi bài toán, không khẳng định tính mới tuyệt đối của các kỹ thuật MLP, hurdle, attention, factorization hay ensemble.

# 5. Kiến trúc Deep Learning

## 5.1. Kiến trúc tổng thể

```mermaid
flowchart TD
    A["Dữ liệu lịch sử + lịch + promotion + metadata"] --> B["Panel / seen / valid / promotion repair"]
    B --> C["StoreFrame"]
    B --> D["FactorData"]
    B --> E["CalendarData"]
    B --> F["FamilyFrame"]
    C --> H["HurdleNet"]
    C --> M["Matched HurdleNet"]
    C --> S["StoreNet"]
    D --> K["FactorNet"]
    E --> L["CalendarNet"]
    L --> R["Residuals"]
    R --> AD["AdaptiveNet"]
    F --> G["FamilyGraph"]
    H --> V["Hợp nhất cùng loại theo seed"]
    M --> V
    S --> V
    K --> V
    AD --> V
    G --> V
    OLD["V7H / V8H cùng loại"] --> V
    V --> EN["11-member ensemble"]
    P["V1H–V5H độc lập"] --> EN
    EN --> PG["Promotion Guard + chuẩn hóa"]
    PG --> PP["Momentum + 365-day zero rule"]
    PP --> OUT["Clip + expm1"]
```

_Hình 5.1. Kiến trúc HNFE._

Sáu nhánh tạo dự báo log kích thước $S\times H$. CalendarNet là mạng phụ của AdaptiveNet, không phải member dự báo độc lập trong ensemble. HurdleNet và Matched HurdleNet có cùng lớp mạng nhưng số kênh đầu vào khác nhau. Các phiên bản V7H/V8H được hợp nhất vào nhánh tương ứng; V1H–V5H là năm member riêng. Tổng cộng 11 member của HNFE.

## 5.2. Kiến trúc chi tiết

### 5.2.1. StoreNet — direct global forecasting

Một mẫu biểu diễn một store, ngày đích và origin. Mỗi family có vector số 46 chiều, embedding family 12 và series 6 chiều. Khối local ánh xạ 64→64→48. Bốn đặc trưng chọn từ từng family được gom và chiếu thành vector 36 chiều. Vector này kết hợp ngữ cảnh lịch, horizon và embedding store (12), thứ (6), tháng (4), loại (4), qua MLP 64→48 để tạo ngữ cảnh dùng chung.

$$h_f^{(0)}=L([x_f,E_f,E_{s,f}])+C(c,E_s,E_{dow},E_{month},E_{type},S(X)),$$

$$
h_f=h_f^{(0)}+B(h_f^{(0)}),\qquad
\widehat z_f=l(x_f)+g(h_f)+\langle h_f,v_f\rangle.
$$

$B$ là LayerNorm và MLP 48→72→48 với dropout 0,05; $v_f$ là head embedding 48 chiều riêng family. Nhánh linear skip và nonlinear readout cùng học log-sales. Dự báo inference bị clip $[0,15]$.

### 5.2.2. HurdleNet và Matched HurdleNet

Hai nhánh dùng 73 hoặc 83 kênh số, embedding family 16, series 6, store 12, thứ 6, tháng 4, loại 4. Context MLP chiếu ngữ cảnh store và 4 tín hiệu mỗi family thành 48 chiều. Local MLP kết hợp embedding và vector số, qua khối residual 48→80→48 (dropout 0,04). Một scalar traffic ẩn được suy ra từ context; đây là tín hiệu nội sinh được học, không phải số giao dịch quan sát từ dữ liệu ngoại sinh.

Hai đầu ra gồm occurrence logit $g$ và độ lớn dương $m=\operatorname{softplus}(u)$; skip tuyến tính và family readout bổ sung vào hai đầu. Skip được khởi tạo sao cho kênh magnitude nhận đặc trưng đầu (mean28).

$$\widehat z=\sigma(g)m.$$

Với batch mask $v_i$, occurrence target $I_i=\mathbf{1}(z_i>0)$, $T$ là traffic head và $T^*$ là trung bình chênh lệch giữa log-sales và mean28 của tám family staple, objective:

$$L_H=L_{fit}+0,22L_{occ}+0,14L_{pos}+0,12L_{traffic},$$

$$
L_{fit}=\frac{\sum_i v_i(\widehat z_i-z_i)^2}{\sum_i v_i},\quad
L_{occ}=\frac{\sum_i v_i\,BCEWithLogits(g_i,I_i)}{\sum_i v_i},
$$

$$L_{pos}=\frac{\sum_i I_i(m_i-z_i)^2}{\max(1,\sum_i I_i)},\qquad L_{traffic}=\operatorname{mean}(T-T^*)^2.$$

Các nhãn không hợp lệ trong tensor lịch sử được đặt 0, nên $I_i$ cũng bằng 0 ở các vị trí đó. Matched HurdleNet thay đổi feature construction, không thay đổi công thức loss. Nó có khả năng đối chiếu nhu cầu với lịch sử promotion cùng bin thay vì chỉ dùng mức trung bình chung.

### 5.2.3. FactorNet — cấu trúc nhân tố

FactorNet học temporal level tại 28 knot cho mỗi store–family, tham số thứ trong tuần theo store–family và store, cùng năm nhân tố store-context. Với tọa độ knot liên tục $u=i+\alpha$:

$$\ell_{t,s,f}=(1-\alpha)L_{i,s,f}+\alpha L_{i+1,s,f}.$$

MLP store-context của FactorNet (khác nhánh StoreNet độc lập) cho vector $a_{t,s}\in\mathbb R^5$. Loading store–family và family được học:

$$T_{t,s,f}=a_{t,s,0}+\sum_{j=0}^{4}a_{t,s,j}(W_{s,f,j}+W_{f,j}).$$

Thành phần đầu đồng thời là intercept và một thành phần tích vô hướng. Một MLP khác sinh hiệu ứng family theo lịch và promotion chung; nhánh promotion sử dụng slope tuyến tính cho mức, cờ dương, chênh lệch với peer, cộng MLP phi tuyến.

$$\widehat z=\ell+w_{s,d,f}+w_{s,d}+T+F_{family}+F_{promo,lin}+F_{promo,MLP}.$$

Penalty của mô hình gồm regularization độ thay đổi knot, độ lệch so với initialization, weekly effects, slope và loading:

$$R_F=0,047\,\operatorname{mean}\sqrt{(\Delta L)^2+0,0025}+0,009\operatorname{MSE}(L,L_0)+0,08\operatorname{mean}(w^2)+0,075\operatorname{mean}(slope^2)+0,06\operatorname{mean}(W^2).$$

Objective là masked MSE cộng penalty. FactorData lấy mẫu store-day hợp lệ với trọng số $0,15+0,85\cdot2^{-age/110}$. Do đó dữ liệu gần được ưu tiên nhưng dữ liệu cũ vẫn có trọng số khác 0.

### 5.2.4. CalendarNet và AdaptiveNet

CalendarNet học 53 knot mức nền, weekly effect, slope promotion và hiệu ứng phi tuyến từ calendar/schedule/response MLP. Embedding store, loại, tỉnh, thứ cùng lịch và promotion tạo hidden 48 chiều. Đầu ra:

$$F_C=\ell_{t,s,f}+w_{s,d,f}+b_{s,f}p_{t,s,f}+g_C(h).$$

Penalty làm trơn sai phân bậc nhất và bậc hai giữa knot liên tiếp, cùng regularization weekly effect và promotion slope. Với $c=0,16$:

$$R_C=c\,(\operatorname{mean}((\Delta L)^2)+0,35\operatorname{mean}((\Delta^2 L)^2))+0,004\operatorname{mean}(w^2)+0,008\operatorname{mean}(b^2),$$

CalendarNet tạo $e=F_C-\ell$; residual lịch sử $r=z-e$ được tổng hợp theo cửa sổ thời gian. AdaptiveNet dùng vector 35 chiều, embedding family 10, series 5, store 8 và thứ 4; local và context MLP tạo hidden 48 chiều, sau đó residual block 48→64→48 và linear skip. Skip ban đầu nhận residual mean35 và calendar effect, nhưng hệ số được học lại.

$$\widehat z_A=l(X_A)+g_A(h)+\langle h,v_f\rangle.$$

AdaptiveNet học masked MSE trực tiếp với nhãn log-sales. Đây là cách kết hợp residual feature và direct target. Tập huấn luyện Adaptive có 62.000 mẫu store-day lấy có hoàn lại với trọng số $0,3+0,7\cdot2^{(day-n_t)/220}$, sau khi bỏ đoạn 160 ngày đầu của CalendarData.

### 5.2.5. FamilyGraph — attention trên các store

Với một family, toàn bộ 54 store trở thành tập nút. Đầu vào mỗi nút gồm vector 84 kênh số, metadata one-hot, store embedding 12, store–family embedding 6, family embedding 16. Local MLP tạo hidden 56 chiều. Clock MLP biến ngữ cảnh lịch và family embedding thành 32 chiều dùng chung.

Mạng dùng bốn attention head, mỗi head có query/key 6 chiều và value 12 chiều. Với bias cặp store $B^{(j)}$ học được:

$$
A^{(j)}=\operatorname{softmax}_{row}\left(\frac{Q^{(j)}(K^{(j)})^\top}{\sqrt6}+B^{(j)}\right),\qquad
N^{(j)}=A^{(j)}V^{(j)}.
$$

Concatenate bốn head thành vector 48 chiều, kết hợp local hidden và clock vector thành đầu vào 136 chiều của hidden block 96→56 (LayerNorm, SiLU, dropout 0,06). Mạng có ba đầu ra: probability logit, magnitude và direct correction. Selector softmax học trọng số trên năm mức historical level và năm positive rate tham chiếu, cho prior $l,r$. Rate được clip trong [0,025; 0,975], magnitude prior là $l/\max(r,0,08)$.

$$
g=g_{net}+g_{lin}+\operatorname{logit}(r),\quad
m=m_{net}+m_{lin}+\frac{l}{\max(r,0,08)},\quad
\widehat z=\sigma(g)m+c_{direct}.
$$

Không giống HurdleNet, magnitude ở đây không đi qua softplus; có direct correction và đầu ra cuối mới bị clip khi inference. Objective:

$$L_G=\frac{\sum_i v_i[(\widehat z_i-z_i)^2+0,09BCEWithLogits(g_i,I_i)+0,09I_i(m_i-z_i)^2]}{\max(1,\sum_i v_i)}.$$

Attention cho phép học quan hệ giữa store trong cùng family thay vì giả định các cạnh địa lý có sẵn.

## 5.3. Cơ chế học, cấu hình và multi-seed

Các mạng sử dụng PyTorch, AdamW, CosineAnnealingLR và gradient clipping. Với nhóm tham số có learning rate khởi tạo $\eta_0$ và giá trị tối thiểu $\eta_{\min}$, lịch cosine:

$$\eta_t=\eta_{\min}+\frac12(\eta_0-\eta_{\min})(1+\cos(\pi t/T)).$$

| Nhánh             | Steps | Batch | LR đầu         |  LR min | Weight decay   | Clip norm |
| ----------------- | ----: | ----: | -------------- | ------: | -------------- | --------: |
| StoreNet          | 3.800 |    80 | 0,0018         | 0,00011 | 0,004          |         3 |
| HurdleNet         | 3.800 |    80 | 0,0018         | 0,00010 | 0,005          |         3 |
| Matched HurdleNet | 3.800 |    80 | 0,0018         | 0,00010 | 0,005          |         3 |
| FactorNet         | 2.800 |   128 | 0,024 / 0,0018 | 0,00030 | 0,0002 / 0,007 |         4 |
| CalendarNet       | 2.000 |   144 | 0,0025 / 0,023 | 0,00025 | 0              |       2,5 |
| AdaptiveNet       | 2.000 |    96 | 0,0015         | 0,00009 | 0,006          |         2 |
| FamilyGraph       | 4.000 |    44 | 0,0016         | 0,00010 | 0,008          |         3 |

Store/Hurdle lấy 90.000 mẫu candidate store-day, ưu tiên đoạn gần 290 ngày với xác suất 0,48, cửa sổ chung tối đa 1.000 ngày, sau đó lọc store-day không hoạt động. Graph lấy 52.000 mẫu family-day, chia xác suất 0,5 cho cửa sổ gần 290 ngày hoặc dài 1.030 ngày; giới hạn chỉ số lịch sử tối thiểu 800. Calendar dùng 96 mẫu chung và 48 mẫu gần 250 ngày mỗi bước. Factor lấy mẫu theo xác suất tuổi. Các bước optimizer cố định; không chọn checkpoint bằng early stopping trên validation.

Tám seed mới là 211, 223, 227, 229, 233, 239, 241, 251. CalendarNet dùng seed $313+seed$ cho nhánh Adaptive. Mỗi seed hoàn thành bốn fold và final fit cho từng loại. Để hợp nhất dự báo cùng loại, gọi $n_k^{old}$ là số seed lịch sử, $n_k^{new}=8$:

$$P_k=\frac{n_k^{new}\bar P_k^{new}+n_k^{old}\bar P_k^{old}}{n_k^{new}+n_k^{old}}.$$

| Nhánh          | Seed mới | Seed lịch sử hợp nhất | Tổng |
| -------------- | -------: | --------------------: | ---: |
| Hurdle         |        8 |                    14 |   22 |
| Matched Hurdle |        8 |                    14 |   22 |
| Store          |        8 |                    14 |   22 |
| Factor         |        8 |                    14 |   22 |
| Adaptive       |        8 |                    14 |   22 |
| Graph          |        8 |                     8 |   16 |

Khi dự báo V8H đã chứa V7H, không cộng V7H thêm lần nữa. Các member V1H–V5H giữ riêng, không dùng chung trọng số theo số seed với sáu nhánh mới. Do đó đồng đều ở cấp member không đồng nghĩa đồng đều ở cấp từng mạng/seed.

## 5.4. Ensemble và hậu xử lý

### Global, uniform và family weighting

Với $X\in\mathbb R^{K\times S\times H}$ chứa dự báo log của các member và $K=11$, phương án uniform dùng $w_k=1/K$. Phương án global tối ưu:

$$\min_{w\ge0,\,\mathbf{1}^\top w=1} w^\top G w-2b^\top w,$$

$$
G_{ij}=\frac1F\sum_{f=1}^{F}\sum_{q,h}m_{f,q,h}X_{i,f,q,h}X_{j,f,q,h},\quad
b_i=\frac1F\sum_{f=1}^F\sum_{q,h}m_{f,q,h}X_{i,f,q,h}z_{f,q,h}.
$$

Ở đây $F$ là số fold, $m$ là seen mask. Hằng số không phụ thuộc trọng số được lược bỏ. Dùng projected gradient 3.000 bước với bước $1/(2\lambda_{\max}(G)+10^{-12})$, chiếu về simplex. Đây là tối ưu trên dự báo thành phần trước Promotion Guard, không phải tối ưu trực tiếp objective sau guard và hậu xử lý.

Với từng family $f$, tìm trọng số địa phương $w_f^{local}$ rồi co về global:

$$w_f=0,5w^{global}+0,5w_f^{local}.$$

Phương án pure chỉ dùng sáu nhánh V9H hợp nhất, uniform dùng 11 member, global và family là candidate học trọng số. Cấu hình chính được chỉ định trước là uniform + hậu xử lý; không tự động chuyển sang candidate có RMSLE validation thấp nhất.

### Promotion Guard

Đặt $g_h=1$ nếu có ít nhất một family bị gắn cờ promotion ở ngày đích của horizon $h$. V1H và V2H là hai member nhạy cảm được đặt trọng số 0 tại horizon bị guard. Trọng số của các member còn lại được chuẩn hóa:

$$
\tilde w_{k,q,h}=\frac{w_{k,q}\,a_{k,h}}{\sum_j w_{j,q}a_{j,h}},\quad
a_{k,h}=\begin{cases}0&g_h=1,\,k\in\{V1H,V2H\}\\1&\text{ngược lại}.\end{cases}
$$

Nếu tổng bằng 0, cơ chế fallback kích hoạt member đầu. Với uniform 11 member, horizon không guard có trọng số $1/11$; horizon guard có $1/9$ cho mỗi member còn lại. Đây là guard theo ngày toàn horizon, không chỉ family được gắn cờ.

$$z^{mix}_{q,h}=\sum_k\tilde w_{k,q,h}X_{k,q,h}.$$

### Momentum và Zero-demand Rule

Momentum sử dụng trung bình doanh số gốc trên các quan sát valid trong 7 và 28 ngày trước origin:

$$d_q=0,04[\log(1+\mu^{raw}_7(q))-\log(1+\mu^{raw}_{28}(q))].$$

Điều chỉnh cùng một $d_q$ cho 16 horizon. Nếu tổng doanh số hợp lệ 365 ngày gần nhất bằng 0 và khoảng cách từ chỉ số lần đầu có doanh số dương đến origin ít nhất 365 ngày, đặt dự báo chuỗi bằng 0. Đối với chuỗi chưa từng có doanh số dương, chỉ số `argmax` của mảng toàn False trả về 0, nên quy tắc cũng áp dụng khi origin đủ dài. Cuối cùng clip log-space về [0,15] và biến đổi ngược.

## 5.5. Thuật toán tổng thể

```text
Input: Sales history, promotion, calendar, store metadata
1. Tạo panel, seen/opened/valid mask; repair promotion.
2. Với mỗi seed và loại kiến trúc:
   a. Với mỗi cutoff trong bốn fold, dựng đặc trưng lịch sử.
   b. Huấn luyện mạng, dự báo 16 ngày và lưu dự báo OOF.
   c. Final fit trên toàn bộ lịch sử hợp lệ.
3. Hợp nhất dự báo cùng loại theo số seed, tránh tính trùng V7H/V8H.
4. Thêm năm member lịch sử độc lập.
5. Xây dựng pure, uniform, global, family candidate; đánh giá LOFO.
6. Áp dụng Promotion Guard và chuẩn hóa trọng số.
7. Phương án chính: uniform + momentum + zero-demand rule.
8. Clip và biến đổi ngược log1p để trả về doanh số.
9. Phân tích sai số, hội tụ và XAI cấp ensemble.
```

# 6. Phân tích kết quả và XAI

## 6.1. Thiết lập thực nghiệm

Thực nghiệm FULL chạy trên Linux x86_64, Python 3.13.18, PyTorch 2.11.0 CPU, NumPy 2.1.3, pandas 2.3.3, bốn luồng CPU. Hạn mức thời gian cấu hình là 5,5 giờ. Toàn bộ tám seed hoàn thành; 240 lượt fit được thực hiện mới, không tái sử dụng cache V9H. Mỗi loại có 40 lượt (8 seed × 5 giai đoạn). Riêng Adaptive có CalendarNet nội bộ, vì vậy tổng 280 lần tối ưu mạng.

## 6.2. Kết quả theo từng thành viên và ensemble

Mỗi fold có 28.512 nhãn quan sát, tổng 114.048 nhãn thẩm định. Bảng sau trình bày RMSLE từng member sau hợp nhất seed.

|                | 2017-06-12 | 2017-06-28 | 2017-07-14 | 2017-07-30 |     mean |
| :------------- | ---------: | ---------: | ---------: | ---------: | -------: |
| Hurdle         |   0.375322 |   0.363931 |   0.382113 |   0.384379 | 0.376436 |
| Matched Hurdle |   0.374837 |   0.364392 |   0.381809 |   0.383798 | 0.376209 |
| Store          |   0.377189 |   0.366945 |   0.385231 |   0.388709 | 0.379519 |
| Factor         |   0.380185 |   0.368336 |   0.391217 |   0.410083 | 0.387456 |
| Adaptive       |   0.377134 |   0.366929 |   0.383524 |   0.397180 | 0.381192 |
| Graph          |   0.379567 |   0.368000 |   0.384310 |   0.393687 | 0.381391 |
| V1H            |   0.376150 |   0.367184 |   0.388445 |   0.389612 | 0.380348 |
| V2H            |   0.375609 |   0.366118 |   0.389209 |   0.389129 | 0.380016 |
| V3H            |   0.377820 |   0.369126 |   0.392461 |   0.387810 | 0.381804 |
| V4H            |   0.375722 |   0.367351 |   0.395999 |   0.390358 | 0.382357 |
| V5H            |   0.377226 |   0.364669 |   0.383317 |   0.388126 | 0.378334 |

|              | 2017-06-12 | 2017-06-28 | 2017-07-14 | 2017-07-30 |     mean |
| :----------- | ---------: | ---------: | ---------: | ---------: | -------: |
| Pure         |   0.373676 |   0.362538 |   0.381126 |   0.386871 | 0.376053 |
| Uniform      |   0.372618 |   0.362175 |   0.382261 |   0.384384 | 0.375360 |
| Global       |   0.372618 |   0.362112 |   0.382027 |   0.384274 | 0.375258 |
| Family       |   0.372025 |   0.361390 |   0.380688 |   0.380819 | 0.373730 |
| Uniform + PP |   0.372647 |   0.361905 |   0.382283 |   0.384339 | 0.375293 |

![Hình 6.1. RMSLE của các phương án ensemble theo fold](hnfe_v9h/validation/validation_by_fold.png)

_Hình 6.1. RMSLE của các phương án ensemble theo fold._

Matched Hurdle có mean 0,376209, thấp hơn Hurdle 0,376436 khoảng 0,000227 (0,06%). Mức cải thiện không đồng đều: Matched Hurdle tốt hơn ở ba fold nhưng kém Hurdle tại fold 2. Factor có mean cao nhất trong 11 member (0,387456), đặc biệt khó ở fold 4 (0,410083). Tuy vậy, một member có điểm riêng cao hơn vẫn có thể hữu ích nếu kiểu sai số bổ trợ cho member khác.

Uniform + PP đạt mean 0,375293, thấp hơn pure 0,376053 khoảng 0,20% tương đối; thấp hơn member đơn tốt nhất khoảng 0,24%. Pure tốt hơn Uniform tại fold 3, cho thấy việc thêm member lịch sử không cải thiện mọi cửa sổ. Family có điểm thấp nhất khi fit và đánh giá trọng số trên cùng bốn fold, nhưng đây là kết quả in-sample của lớp ensemble.

### Thẩm định LOFO

| origin     |     Pure |  Uniform |   Global |   Family | Uniform + PP |
| :--------- | -------: | -------: | -------: | -------: | -----------: |
| 2017-06-12 | 0.373676 | 0.372618 | 0.372658 | 0.372405 |     0.372647 |
| 2017-06-28 | 0.362538 | 0.362175 | 0.362138 | 0.361837 |     0.361905 |
| 2017-07-14 | 0.381126 | 0.382261 | 0.382237 | 0.382334 |     0.382283 |
| 2017-07-30 | 0.386871 | 0.384384 | 0.384537 | 0.383511 |     0.384339 |
| Mean       | 0.376053 | 0.375360 | 0.375392 | 0.375022 |     0.375293 |

Family đạt LOFO mean 0,375022, thấp hơn Uniform + PP 0,000272 (khoảng 0,072%). Khoảng cách giữa Family fit-all (0,373730) và LOFO (0,375022) là 0,001291, lớn hơn khoảng cách của Global (0,000134). Điều này cho thấy trọng số theo family có độ nhạy cao hơn với tập fold dùng để tối ưu. Global LOFO 0,375392 hơi cao hơn Uniform 0,375360. Uniform và Uniform + PP có trọng số cố định, nên LOFO score trùng mean thông thường. Chênh lệch nhỏ giữa các phương án không đủ để khẳng định ưu thế có ý nghĩa thống kê; phương án chính vẫn là Uniform + PP theo cấu hình.

## 6.3. Phân tích sai số

### Theo fold

| Origin     |     n |    RMSLE |       MAE |       RMSE |       Bias |  WAPE (%) |
| :--------- | ----: | -------: | --------: | ---------: | ---------: | --------: |
| 2017-06-12 | 28512 | 0.372647 | 52.776778 | 217.432194 |   9.095076 | 11.563944 |
| 2017-06-28 | 28512 | 0.361904 | 44.599802 | 177.450269 |   0.072517 |  9.199589 |
| 2017-07-14 | 28512 | 0.382283 | 53.796557 | 208.666164 | -22.552084 | 11.166601 |
| 2017-07-30 | 28512 | 0.384339 | 59.912524 | 210.422357 |  13.431649 | 12.825308 |

Fold 2 có RMSLE thấp nhất (0,361904); fold 4 cao nhất (0,384339). Bias thay đổi dấu: fold 3 dự báo thiếu trung bình −22,55, fold 4 dự báo thừa +13,43. WAPE của fold 2 khoảng 9,20%, fold 4 khoảng 12,83%. Điều này phản ánh độ khó thay đổi theo giai đoạn, không thể giải thích chỉ bằng horizon.

### Theo horizon — fold 4

| group |    n |  rmsle |     mae |     rmse |     bias |   wape |
| ----: | ---: | -----: | ------: | -------: | -------: | -----: |
|     1 | 1782 | 0.3797 | 51.5286 | 189.9189 | -21.6286 | 0.1037 |
|     2 | 1782 | 0.3648 | 63.9690 | 239.9565 | -28.5912 | 0.1153 |
|     3 | 1782 | 0.3728 | 55.3636 | 219.5191 | -15.5958 | 0.1023 |
|     4 | 1782 | 0.3723 | 49.5723 | 153.1682 |  15.9672 | 0.1213 |
|     5 | 1782 | 0.3965 | 61.6239 | 207.7995 |  14.1159 | 0.1327 |
|     6 | 1782 | 0.3561 | 57.2112 | 174.0947 |  27.2835 | 0.1056 |
|     7 | 1782 | 0.3719 | 64.3148 | 221.3257 |  16.9964 | 0.1092 |
|     8 | 1782 | 0.3864 | 47.2582 | 137.3362 |  15.1007 | 0.1056 |
|     9 | 1782 | 0.4035 | 50.0353 | 157.1227 |  17.1210 | 0.1242 |
|    10 | 1782 | 0.3727 | 46.8746 | 138.7586 |  18.7867 | 0.1138 |
|    11 | 1782 | 0.3799 | 48.4421 | 157.3501 |   1.0301 | 0.1325 |
|    12 | 1782 | 0.4010 | 74.0789 | 231.3206 |  15.4316 | 0.1597 |
|    13 | 1782 | 0.3972 | 92.7071 | 334.4309 |  55.9641 | 0.2084 |
|    14 | 1782 | 0.3981 | 96.3378 | 338.0706 |  77.3693 | 0.1983 |
|    15 | 1782 | 0.3987 | 48.3554 | 156.0128 |   6.3204 | 0.1132 |
|    16 | 1782 | 0.3939 | 50.9273 | 170.6525 |  -0.7651 | 0.1190 |

Horizon 6 có RMSLE thấp nhất (0,356083), horizon 9 cao nhất (0,403485). Ngày 13 và 14 có MAE khoảng 92,71 và 96,34; Bias tương ứng +55,96 và +77,37. RMSLE không tăng đơn điệu theo horizon. Các nhánh HNFE dự báo trực tiếp theo ngữ cảnh của từng ngày, không bắt buộc dùng dự báo ngày trước làm đầu vào ngày sau, nên không có chuỗi lan truyền lỗi autoregressive bắt buộc.

### Theo cửa hàng và nhóm sản phẩm — fold 4

| group |   n |  rmsle |      mae |     bias |   wape |
| ----: | --: | -----: | -------: | -------: | -----: |
|    19 | 528 | 0.4876 |  29.9102 |  -0.1333 | 0.1049 |
|    50 | 528 | 0.4585 |  85.6335 |  48.9729 | 0.1385 |
|    14 | 528 | 0.4518 |  50.5760 |  -8.1173 | 0.1954 |
|    22 | 528 | 0.4481 |  45.1836 | -14.3276 | 0.1960 |
|    47 | 528 | 0.4457 | 136.3112 |  76.4775 | 0.1237 |

| group                      |   n |  rmsle |     mae |     bias |   wape |
| :------------------------- | --: | -----: | ------: | -------: | -----: |
| SCHOOL AND OFFICE SUPPLIES | 864 | 0.6920 | 38.9586 | -37.9778 | 0.6499 |
| LINGERIE                   | 864 | 0.6099 |  3.7622 |  -0.9486 | 0.4840 |
| GROCERY II                 | 864 | 0.5691 |  9.7962 |   1.2597 | 0.3381 |
| CELEBRATION                | 864 | 0.5307 |  4.7309 |  -0.5535 | 0.3796 |
| LADIESWEAR                 | 864 | 0.5294 |  4.2680 |   1.7153 | 0.4233 |
| HARDWARE                   | 864 | 0.5193 |  1.0391 |  -0.2661 | 0.7171 |
| MAGAZINES                  | 864 | 0.5015 |  2.7314 |  -1.5306 | 0.3840 |
| AUTOMOTIVE                 | 864 | 0.4980 |  2.7534 |  -0.7069 | 0.3728 |

| group     |   n |  rmsle |      mae |    bias |   wape |
| :-------- | --: | -----: | -------: | ------: | -----: |
| BOOKS     | 864 | 0.0766 |   0.0292 |  0.0095 | 2.8040 |
| PRODUCE   | 864 | 0.1228 | 184.3019 | 62.9648 | 0.0805 |
| GROCERY I | 864 | 0.1347 | 456.4275 | 94.5192 | 0.0991 |
| DAIRY     | 864 | 0.1351 |  86.2292 | 55.5014 | 0.1033 |
| DELI      | 864 | 0.1614 |  33.7084 | 12.4472 | 0.1112 |

Store 19 có RMSLE cao nhất (0,487625), dù MAE chỉ 29,91; store 47 có MAE lớn hơn đáng kể. SCHOOL AND OFFICE SUPPLIES khó nhất theo RMSLE (0,691952), với bias −37,98. LINGERIE và GROCERY II đứng tiếp theo. BOOKS có RMSLE 0,076613 nhưng WAPE 280,40% do tổng nhu cầu thực rất nhỏ. GROCERY I có RMSLE 0,134650 nhưng MAE 456,43 do quy mô doanh số lớn. Những kết quả này minh họa vì sao cần kết hợp RMSLE với độ đo tuyệt đối và WAPE.

### Theo điều kiện khuyến mãi và ngày lễ — fold 4

| dimension | group |     n |  rmsle |      mae |    bias |   wape |
| :-------- | :---- | ----: | -----: | -------: | ------: | -----: |
| promotion | False | 16031 | 0.4341 |   7.8937 | -0.1498 | 0.1433 |
| promotion | True  | 12481 | 0.3088 | 126.7271 | 30.8761 | 0.1272 |
| holiday   | False | 26664 | 0.3830 |  58.9103 | 13.2679 | 0.1260 |
| holiday   | True  |  1848 | 0.4026 |  74.3730 | 15.7949 | 0.1616 |

Nhóm có khuyến mãi đạt RMSLE 0,308830, thấp hơn nhóm không có khuyến mãi (0,434128), nhưng MAE cao hơn do mức doanh số lớn. Ngày lễ có RMSLE 0,402642, so với 0,383039 ở ngày không lễ. Các nhóm có cấu trúc store/family khác nhau nên đây chỉ là so sánh mô tả, không phải tác động nhân quả của promotion hoặc holiday. Cờ promotion được xác định trên tensor đã hiệu chỉnh; cờ holiday dùng hai kênh lễ quốc gia/địa phương.

### Tương quan sai số

Sai số log của 11 member được nối qua bốn fold và tính tương quan Pearson. Các tương quan đều dương mạnh, từ 0,9442 đến 0,9989. Điều này cho thấy các nhánh thường gặp chung những trường hợp khó; ensemble không thể loại bỏ hoàn toàn sai số hệ thống.

**Năm cặp tương quan thấp nhất**

| Member A   | Member B  | Correlation |
| :--------- | :-------- | ----------: |
| v9h_factor | v3h       |    0.944238 |
| v9h_factor | v2h       |    0.945769 |
| v9h_factor | v1h       |    0.946853 |
| v9h_factor | v9h_graph |    0.947243 |
| v9h_factor | v4h       |    0.947685 |

**Năm cặp tương quan cao nhất**

| Member A           | Member B           | Correlation |
| :----------------- | :----------------- | ----------: |
| v9h_hurdle         | v9h_hurdle_matched |    0.998949 |
| v1h                | v2h                |    0.994330 |
| v9h_hurdle         | v9h_store          |    0.993363 |
| v9h_hurdle_matched | v9h_store          |    0.992689 |
| v2h                | v4h                |    0.991997 |

Hurdle và Matched Hurdle có tương quan 0,998949, phù hợp với kiến trúc gần như giống nhau. Factor có tương quan thấp hơn với nhiều member khác, nhưng vẫn trên 0,94. Tính đa dạng tương đối của Factor không tự động bảo đảm cải thiện ensemble; cần xem độ nhạy loại member.

## 6.4. Ablation hậu nghiệm — Leave-one-member-out

Giữ nguyên các dự báo thành phần đã học, bỏ lần lượt một member khỏi uniform ensemble, chuẩn hóa lại các trọng số còn lại theo đúng guard, rồi áp dụng cùng momentum và zero rule. Không huấn luyện lại hoặc fit lại trọng số trên fold đánh giá. Gọi $\Delta_k=RMSLE_{-k}-RMSLE_{full}$; giá trị dương cho thấy bỏ member làm sai số tăng.

| member_removed     | 2017-06-12 | 2017-06-28 | 2017-07-14 | 2017-07-30 | Mean delta |
| :----------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| v9h_hurdle_matched |   0.000061 |   0.000096 |   0.000348 |   0.000557 |   0.000265 |
| v9h_hurdle         |   0.000032 |   0.000142 |   0.000327 |   0.000486 |   0.000247 |
| v9h_adaptive       |   0.000131 |   0.000269 |   0.000595 |  -0.000542 |   0.000113 |
| v5h                |  -0.000043 |   0.000060 |   0.000345 |   0.000077 |   0.000110 |
| v9h_factor         |   0.000442 |   0.000437 |   0.000137 |  -0.000611 |   0.000101 |
| v9h_graph          |  -0.000223 |  -0.000076 |   0.000397 |  -0.000006 |   0.000023 |
| v2h                |   0.000059 |   0.000010 |  -0.000246 |   0.000194 |   0.000004 |
| v1h                |   0.000078 |  -0.000055 |  -0.000188 |   0.000164 |  -0.000000 |
| v9h_store          |  -0.000143 |  -0.000094 |   0.000051 |   0.000077 |  -0.000027 |
| v3h                |  -0.000018 |  -0.000152 |  -0.000437 |   0.000409 |  -0.000049 |
| v4h                |   0.000106 |  -0.000146 |  -0.000797 |  -0.000047 |  -0.000221 |

![Hình 6.2. Độ nhạy khi loại từng member trên fold 4](hnfe_v9h/xai/2017-07-30/member_removal_sensitivity.png)

_Hình 6.2. Độ nhạy khi loại từng member trên fold 4._

Matched Hurdle và Hurdle có mean delta dương lớn nhất (0,000265 và 0,000247), cho thấy hai member giúp cải thiện điểm trung bình của tổ hợp cố định. Bỏ V4H cải thiện mean khoảng 0,000221; bỏ V3H và Store cũng cải thiện rất nhẹ. Factor và Adaptive có mean delta dương nhưng bỏ chúng ở fold 4 lại làm giảm RMSLE. Các dấu thay đổi theo fold là bằng chứng rằng đóng góp không ổn định tuyệt đối và không nên kết luận toàn bộ 11 member đều cần thiết.

Phân tích này chỉ loại member khỏi phép blend; không loại embedding, binning, attention, calendar hoặc một loss term trong huấn luyện. Vì thế không dùng nó để khẳng định hiệu quả riêng của các module bên trong mạng.

### Hậu xử lý

So sánh cùng uniform ensemble trước và sau momentum + zero rule:

| origin     |  Uniform | Uniform + PP |  Delta PP |
| :--------- | -------: | -----------: | --------: |
| 2017-06-12 | 0.372618 |     0.372647 |  0.000029 |
| 2017-06-28 | 0.362175 |     0.361905 | -0.000270 |
| 2017-07-14 | 0.382261 |     0.382283 |  0.000022 |
| 2017-07-30 | 0.384384 |     0.384339 | -0.000045 |
| Mean       | 0.375360 |     0.375293 | -0.000066 |

Mean giảm 0,000066 (khoảng 0,018% tương đối). Hậu xử lý cải thiện fold 2 và 4, làm tăng nhẹ RMSLE ở fold 1 và 3. Hai quy tắc được áp dụng cùng nhau; kết quả trên là hiệu ứng kết hợp chứ không phải ablation tách biệt momentum và zero rule.

## 6.5. Hội tụ và chi phí tính toán

### Số tham số

| kind           | class       |    min |    max | count |
| :------------- | :---------- | -----: | -----: | ----: |
| adaptive       | AdaptiveNet |  30297 |  30297 |    40 |
| adaptive       | CalendarNet | 152164 | 152164 |    40 |
| factor         | FactorNet   | 112879 | 112879 |    40 |
| graph          | FamilyGraph |  78083 |  78083 |    40 |
| hurdle         | HurdleNet   |  55441 |  55441 |    40 |
| hurdle_matched | HurdleNet   |  56261 |  56261 |    40 |
| store          | StoreNet    |  43442 |  43442 |    40 |

AdaptiveNet có 30.297 tham số, nhưng tổng nhánh Adaptive bao gồm CalendarNet 152.164 tham số, đạt 182.461 tham số cho một lần fit của cả cặp. FactorNet có 112.879 tham số; FamilyGraph 78.083. Matched Hurdle có nhiều hơn Hurdle 820 tham số do thêm 10 đặc trưng promotion binning. Số tham số này đo từng kiến trúc mới, không đại diện cho tổng số tham số của các member lịch sử hoặc toàn bộ tổ hợp nhiều seed.

### Thời gian huấn luyện

| kind           | count |     sum |   mean |    min |    max |
| :------------- | ----: | ------: | -----: | -----: | -----: |
| adaptive       |    40 | 2130.90 |  53.27 |  50.80 |  70.90 |
| factor         |    40 | 1432.70 |  35.82 |  33.40 |  47.70 |
| graph          |    40 | 4429.30 | 110.73 | 107.50 | 118.30 |
| hurdle         |    40 | 3003.90 |  75.10 |  72.00 |  85.70 |
| hurdle_matched |    40 | 3133.00 |  78.33 |  76.00 |  84.30 |
| store          |    40 | 2314.60 |  57.86 |  56.00 |  61.40 |

Tổng thời gian ghi nhận qua 240 lượt fit là 16.444,4 giây (274,07 phút, khoảng 4,57 giờ). Thời gian của vòng lặp thực nghiệm là 276,5 phút. Hai đại lượng có phạm vi khác nhau; thời gian fit của từng nhánh bao gồm các bước xây dựng đặc trưng và dự báo tương ứng với vòng fit, không phải chỉ thời gian optimizer. FamilyGraph chiếm khoảng 26,94% tổng thời gian fit và có thời gian trung bình 110,73 giây/lượt, cao nhất. FactorNet có trung bình 35,82 giây/lượt, thấp nhất. Adaptive tính cả CalendarNet trong cùng lượt fit.

### Đường cong objective

Loss ghi theo các bước optimizer. Bảng sử dụng median của loss bước đầu và bước cuối, cùng median của trung bình 10 điểm loss cuối trên 40 lần fit của từng role.

| role           |   n |       steps |     first |     last |   tail10 |
| :------------- | --: | ----------: | --------: | -------: | -------: |
| adaptive       |  40 | 2000.000000 |  0.248628 | 0.147751 | 0.150335 |
| calendar       |  40 | 2000.000000 |  0.327479 | 0.143010 | 0.143540 |
| factor         |  40 | 2800.000000 |  0.258287 | 0.132864 | 0.133216 |
| graph          |  40 | 4000.000000 |  0.267998 | 0.178240 | 0.173777 |
| hurdle         |  40 | 3800.000000 |  4.930298 | 0.186459 | 0.188771 |
| hurdle_matched |  40 | 3800.000000 |  5.342659 | 0.188824 | 0.189945 |
| store          |  40 | 3800.000000 | 16.004564 | 0.146444 | 0.151210 |

![Hình 6.3 (store). Batch loss tại fold 4, seed 211](hnfe_v9h/training/2017-07-30/store/seed_211/store_loss.png)

_Hình 6.3 (store). Batch loss tại fold 4, seed 211._

![Hình 6.3 (hurdle). Batch loss tại fold 4, seed 211](hnfe_v9h/training/2017-07-30/hurdle/seed_211/hurdle_loss.png)

_Hình 6.3 (hurdle). Batch loss tại fold 4, seed 211._

![Hình 6.3 (hurdle_matched). Batch loss tại fold 4, seed 211](hnfe_v9h/training/2017-07-30/hurdle_matched/seed_211/hurdle_matched_loss.png)

_Hình 6.3 (hurdle_matched). Batch loss tại fold 4, seed 211._

![Hình 6.3 (factor). Batch loss tại fold 4, seed 211](hnfe_v9h/training/2017-07-30/factor/seed_211/factor_loss.png)

_Hình 6.3 (factor). Batch loss tại fold 4, seed 211._

![Hình 6.3 (calendar). Batch loss tại fold 4, seed 211](hnfe_v9h/training/2017-07-30/adaptive/seed_211/calendar_loss.png)

_Hình 6.3 (calendar). Batch loss tại fold 4, seed 211._

![Hình 6.3 (adaptive). Batch loss tại fold 4, seed 211](hnfe_v9h/training/2017-07-30/adaptive/seed_211/adaptive_loss.png)

_Hình 6.3 (adaptive). Batch loss tại fold 4, seed 211._

![Hình 6.3 (graph). Batch loss tại fold 4, seed 211](hnfe_v9h/training/2017-07-30/graph/seed_211/graph_loss.png)

_Hình 6.3 (graph). Batch loss tại fold 4, seed 211._

Store và Hurdle giảm mạnh objective so với bước đầu. Factor, Calendar, Adaptive và Graph cũng có median loss cuối thấp hơn median bước đầu. Do mỗi bước lấy batch ngẫu nhiên, đường loss có dao động, không nhất thiết giảm đơn điệu. Hurdle và Graph chứa các term phân loại/hồi quy phụ, Factor và Calendar có penalty; vì vậy không xếp hạng mô hình bằng giá trị train loss tuyệt đối giữa các nhánh. Loss trên batch không phải full-train RMSLE; kết quả validation là căn cứ đánh giá khái quát hóa. Cosine schedule giảm learning rate đến giá trị cấu hình, không dùng validation để dừng sớm.

## 6.6. Explainable AI — giải thích ở cấp ensemble

Đối tượng được giải thích là dự báo tổ hợp trên log-space. Với member $k$, dự báo $P_{k,q,h}$ và trọng số hiệu dụng $\widetilde w_{k,q,h}$, định nghĩa đóng góp số học:

$$
C_{k,q,h}=\widetilde w_{k,q,h}P_{k,q,h},\qquad
\widehat z^{mix}_{q,h}=\sum_k C_{k,q,h}.
$$

Đặt $\Delta^{PP}=\widehat z^{final}-\widehat z^{mix}$, ta có:

$$\widehat z^{final}_{q,h}=\sum_k C_{k,q,h}+\Delta^{PP}_{q,h}.$$

Đây là decomposition chính xác theo phép tổng hợp, không phải Shapley value, SHAP hay attribution ở cấp feature của mạng neural. Mean contribution lớn có thể chỉ do member dự báo mức log cao hơn, không đồng nghĩa member có khả năng dự báo tốt hơn. Leave-one-member-out cung cấp một góc nhìn bổ trợ về độ nhạy của RMSLE. Các phân tích đều giữ nguyên kiến trúc và tham số học.

## 6.7. Global Explanation — đóng góp các member

Trên bốn cửa sổ validation, không có horizon kích hoạt guard; trọng số hiệu dụng của mỗi member là 1/11 = 9,09%. Guard vẫn là thành phần của hàm dự báo. Bảng dưới trình bày trung bình đóng góp log theo từng member và fold.

| member             | 2017-06-12 | 2017-06-28 | 2017-07-14 | 2017-07-30 |     Mean |
| :----------------- | ---------: | ---------: | ---------: | ---------: | -------: |
| v1h                |   0.325784 |   0.328726 |   0.326754 |   0.332031 | 0.328324 |
| v2h                |   0.325709 |   0.329439 |   0.325941 |   0.331599 | 0.328172 |
| v3h                |   0.325137 |   0.329007 |   0.325551 |   0.330770 | 0.327616 |
| v4h                |   0.326044 |   0.330384 |   0.325793 |   0.332891 | 0.328778 |
| v5h                |   0.323736 |   0.329124 |   0.325742 |   0.332256 | 0.327714 |
| v9h_adaptive       |   0.326300 |   0.332514 |   0.330436 |   0.333219 | 0.330617 |
| v9h_factor         |   0.325202 |   0.329959 |   0.326325 |   0.331923 | 0.328352 |
| v9h_graph          |   0.324947 |   0.328883 |   0.328256 |   0.332625 | 0.328678 |
| v9h_hurdle         |   0.324973 |   0.329768 |   0.327930 |   0.332790 | 0.328865 |
| v9h_hurdle_matched |   0.325140 |   0.330101 |   0.327660 |   0.332977 | 0.328969 |
| v9h_store          |   0.325382 |   0.330367 |   0.327326 |   0.333172 | 0.329062 |

![Hình 6.4. Trọng số hiệu dụng các member trên fold 4](hnfe_v9h/xai/2017-07-30/effective_weights.png)

_Hình 6.4. Trọng số hiệu dụng các member trên fold 4._

![Hình 6.5. Trọng số hiệu dụng theo horizon trên fold 4](hnfe_v9h/xai/2017-07-30/effective_weight_heatmap.png)

_Hình 6.5. Trọng số hiệu dụng theo horizon trên fold 4._

Vì trọng số validation đồng đều, khác biệt mean contribution giữa các member chủ yếu phản ánh mức log dự báo, không phải cơ chế ưu tiên thành viên. Các candidate có học trọng số được phân tích riêng để làm rõ mức chuyên biệt hóa.

### Global và Family weights của các candidate

| branch             |   weight |
| :----------------- | -------: |
| v9h_hurdle         | 0.102100 |
| v9h_hurdle_matched | 0.103081 |
| v9h_store          | 0.087322 |
| v9h_factor         | 0.088998 |
| v9h_adaptive       | 0.092754 |
| v9h_graph          | 0.089225 |
| v1h                | 0.089144 |
| v2h                | 0.089422 |
| v3h                | 0.085971 |
| v4h                | 0.076771 |
| v5h                | 0.095211 |

Global tối ưu cho 11 member có trọng số cao nhất ở Matched Hurdle và Hurdle; V4H có trọng số thấp nhất. Các giá trị này không phải trọng số thực tế của phương án uniform chính. Family shrinkage tạo trọng số theo family, phối hợp global và nghiệm địa phương với tỷ lệ 50:50.

| Member             |     Mean |      Min |      Max | GROCERY I | SCHOOL AND OFFICE SUPPLIES |
| :----------------- | -------: | -------: | -------: | --------: | -------------------------: |
| v9h_hurdle         | 0.116937 | 0.051050 | 0.307055 |  0.096502 |                   0.200267 |
| v9h_hurdle_matched | 0.111078 | 0.051541 | 0.215332 |  0.096834 |                   0.215332 |
| v9h_store          | 0.079740 | 0.043661 | 0.138032 |  0.088609 |                   0.043661 |
| v9h_factor         | 0.099690 | 0.044499 | 0.240296 |  0.091412 |                   0.044499 |
| v9h_adaptive       | 0.091155 | 0.046377 | 0.136149 |  0.091913 |                   0.046377 |
| v9h_graph          | 0.079091 | 0.044613 | 0.231603 |  0.089290 |                   0.231603 |
| v1h                | 0.090345 | 0.044572 | 0.311430 |  0.090193 |                   0.044572 |
| v2h                | 0.090322 | 0.044711 | 0.206852 |  0.089818 |                   0.044711 |
| v3h                | 0.080988 | 0.042986 | 0.112807 |  0.089000 |                   0.042986 |
| v4h                | 0.072849 | 0.038386 | 0.138954 |  0.083104 |                   0.038386 |
| v5h                | 0.087804 | 0.047606 | 0.149859 |  0.093325 |                   0.047606 |

Hai family minh họa cách nghiệm địa phương điều chỉnh trọng số: SCHOOL AND OFFICE SUPPLIES dành khoảng 20,03% cho Hurdle và 21,53% cho Matched Hurdle, cao hơn trọng số global tương ứng. Tuy nhiên, các trọng số này được tối ưu từ bốn fold và chỉ thuộc candidate Family; không phải tầm quan trọng nhân quả của mô hình.

## 6.8. Local Explanation — các dự báo cụ thể

Các case được chọn theo dự báo lớn nhất, nhỏ nhất và sai số log tuyệt đối lớn nhất của mỗi fold. Bảng tập trung vào fold 4, tương ứng ngày 31/07–15/08/2017.

| Case            | Date       | Store | Family                     | Horizon |       Actual |    Predicted | Log error | Log pred |  PP delta |
| :-------------- | :--------- | ----: | :------------------------- | ------: | -----------: | -----------: | --------: | -------: | --------: |
| high_prediction | 2017-08-06 |    45 | GROCERY I                  |       7 | 15189.994100 | 16265.781200 |  0.068422 | 9.696880 | -0.000029 |
| large_error     | 2017-08-12 |    38 | SCHOOL AND OFFICE SUPPLIES |      13 |    48.000008 |     0.142920 | -3.758234 | 0.133586 |  0.000000 |
| low_prediction  | 2017-07-31 |     1 | BABY CARE                  |       1 |     0.000000 |     0.000000 |  0.000000 | 0.000000 | -0.010655 |

| member             | high_prediction | large_error | low_prediction |
| :----------------- | --------------: | ----------: | -------------: |
| v1h                |        0.882146 |    0.023236 |       0.001884 |
| v2h                |        0.880130 |    0.027602 |       0.001396 |
| v3h                |        0.878493 |    0.003593 |       0.000016 |
| v4h                |        0.876698 |    0.030314 |       0.001605 |
| v5h                |        0.878547 |    0.002895 |       0.001804 |
| v9h_adaptive       |        0.888924 |    0.016714 |       0.000557 |
| v9h_factor         |        0.881039 |    0.001028 |       0.000715 |
| v9h_graph          |        0.884811 |    0.004077 |       0.000332 |
| v9h_hurdle         |        0.882195 |    0.006654 |       0.000354 |
| v9h_hurdle_matched |        0.883578 |    0.006986 |       0.000265 |
| v9h_store          |        0.880348 |    0.010488 |       0.001728 |

![Hình 6.6. Phân rã case dự báo lớn nhất](hnfe_v9h/xai/2017-07-30/local_high_prediction.png)

_Hình 6.6. Phân rã case dự báo lớn nhất._

**Case A — GROCERY I, store 45, 06/08/2017.** Doanh số thực khoảng 15.190; HNFE dự báo 16.265,78, cao hơn khoảng 7,08%. Các member đóng góp tương đối đồng đều, mỗi giá trị khoảng 0,877–0,889 log-unit; Adaptive có đóng góp số học lớn nhất trong case này. Momentum/hậu xử lý chỉ thay đổi dự báo log khoảng −0,000029. Mức độ đồng thuận cao không bảo đảm dự báo chính xác hoàn toàn.

![Hình 6.7. Phân rã case dự báo bằng zero](hnfe_v9h/xai/2017-07-30/local_low_prediction.png)

_Hình 6.7. Phân rã case dự báo bằng zero._

**Case B — BABY CARE, store 1, 31/07/2017.** Doanh số thực và dự báo đều bằng 0. Các member vẫn đóng góp một mức log dương rất nhỏ; tổng điều chỉnh hậu xử lý khoảng −0,010655 đưa kết quả về 0. Đây là ví dụ hậu xử lý đóng vai trò quan trọng hơn khác biệt dự báo giữa các member.

![Hình 6.8. Phân rã case sai số log lớn nhất](hnfe_v9h/xai/2017-07-30/local_large_error.png)

_Hình 6.8. Phân rã case sai số log lớn nhất._

**Case C — SCHOOL AND OFFICE SUPPLIES, store 38, 12/08/2017.** Thực tế khoảng 48, dự báo 0,14292, sai số log −3,75823. Mọi member dự báo rất thấp, V4H có đóng góp lớn nhất nhưng vẫn chỉ 0,030314 log-unit; Factor đóng góp 0,001028. Điều chỉnh hậu xử lý gần bằng 0. Đây là sai số đồng thuận: tổ hợp không thể khắc phục cú tăng đột ngột khi mọi thành viên đều ước lượng thấp. Phân rã chỉ xác nhận hành vi dự báo, không xác định nguyên nhân thực tế của sự gia tăng nhu cầu.

## 6.9. Giải thích hậu xử lý và kiểm tra cộng tính

| Fold       | Mean delta | Mean abs delta | Tăng (%) | Giảm (%) | Max blend error | Max final error |
| :--------- | ---------: | -------------: | -------: | -------: | --------------: | --------------: |
| 2017-06-12 |  -0.002163 |       0.004854 |    35.09 |    64.91 |       5.329e-15 |       0.000e+00 |
| 2017-06-28 |  -0.002833 |       0.004885 |    27.79 |    72.19 |       5.329e-15 |       0.000e+00 |
| 2017-07-14 |  -0.001590 |       0.004409 |    33.40 |    66.59 |       3.553e-15 |       0.000e+00 |
| 2017-07-30 |  -0.000824 |       0.004523 |    42.47 |    57.52 |       5.329e-15 |       0.000e+00 |

![Hình 6.9. Phân phối điều chỉnh hậu xử lý tại fold 4](hnfe_v9h/xai/2017-07-30/postprocessing_delta.png)

_Hình 6.9. Phân phối điều chỉnh hậu xử lý tại fold 4._

Hậu xử lý có mean delta âm trên cả bốn fold; mean absolute delta nằm khoảng 0,0044–0,0049 log-unit. Dấu âm trung bình không chứng minh giảm bias ở mọi cửa sổ: momentum có thể dương hoặc âm theo chuỗi, và zero rule có thể đặt toàn horizon bằng 0. Kiểm tra tái tạo dự báo từ tổng các đóng góp và từ tổng cộng hậu xử lý đều đạt. Sai lệch số học tối đa của tổng member trước hậu xử lý vào khoảng $5,33\times10^{-15}$ trên log-space; phép cộng lại delta tái tạo đúng kết quả đã tính. Không biến đổi expm1 từng đóng góp rồi cộng, vì expm1 là hàm phi tuyến.

## 6.10. Thảo luận và kết luận

HNFE khai thác đồng thời tính gián đoạn nhu cầu, cấu trúc mùa vụ, khuyến mãi, mức nền thời gian và quan hệ phân cấp. Sáu loại mạng cùng các member lịch sử tạo tổ hợp có RMSLE trung bình 0,375293 cho phương án chính. Family weighting đạt LOFO thấp hơn nhẹ, song độ chênh nhỏ và khoảng cách giữa fit-all với LOFO lớn hơn Global cho thấy cần thận trọng với độ phức tạp của cơ chế học trọng số.

Matched Hurdle và Hurdle có điểm riêng tốt và độ nhạy loại member dương nhất trung bình. FamilyGraph mở rộng góc nhìn liên store nhưng có chi phí tính toán cao nhất. Factor và Adaptive có vai trò bổ trợ không đồng nhất giữa các fold; tương quan sai số lớn giữa các member đặt giới hạn cho lợi ích ensemble.

Các giới hạn phương pháp cần chú ý gồm phạm vi thẩm định của bốn fold, độ sẵn có của khuyến mãi khi repair toàn panel, quy ước store opening suy ra từ doanh số, và residual feature nội bộ của Adaptive. Phân rã XAI giải thích phép phối hợp member và hậu xử lý, không phải tác động nhân quả của các biến đầu vào. Một hướng nghiên cứu tiếp theo là kiểm định forward-only cho promotion repair, thực nghiệm loại bỏ module có huấn luyện lại và mở rộng attribution cho từng mạng neural trên các cửa sổ thẩm định mới.
