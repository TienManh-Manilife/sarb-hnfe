<div align="center">

# 🛒 STORE SALES

## TIME SERIES FORECASTING

### 🚀 Machine Learning for Retail Sales Prediction

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Research-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

---

<div align="center">

**Data Analysis · Machine Learning · Deep Learning · Explainable AI**

_Transforming historical data into intelligent forecasts._

![Data Science](https://img.shields.io/badge/Data-Science-0969DA?style=flat-square)
![Time Series](https://img.shields.io/badge/Time%20Series-Forecasting-2EA44F?style=flat-square)
![XAI](https://img.shields.io/badge/Explainable-AI-8957E5?style=flat-square)

</div>

---

_Đề xuất và nghiên cứu các phương pháp Machine Learning_
<br>
_giải quyết bài toán dự báo doanh số bán hàng trên dữ liệu chuỗi thời gian._

[![Competition](https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

</div>

---

## 📑 Mục lục

- [Giới thiệu dự án](#-giới-thiệu-dự-án)
- [Thành viên nhóm](#-thành-viên-nhóm)
- [Nội dung nghiên cứu](#-nội-dung-nghiên-cứu)
- [Cuộc thi](#-cuộc-thi)
- [Phần 1. Phân tích, tiền xử lý dữ liệu và quy trình kiểm thử](#1-phân-tích-tiền-xử-lý-dữ-liệu-và-quy-trình-kiểm-thử)
- [Phần 2. Giải pháp Non-Deep Learning](#2-giải-pháp-non---deep-learning)
- [Phần 3. Giải pháp Deep Learning](#3-giải-pháp-deep-learning)
- [Phần 4. Phân tích kết quả thực nghiệm và giải thích mô hình (XAI)](#4-phân-tích-kết-quả-thực-nghiệm-và-giải-thích-mô-hình-xai)

---

## 📖 Giới thiệu dự án

Dự án tập trung nghiên cứu, xây dựng và đánh giá các phương pháp
**Machine Learning** và **Deep Learning** nhằm giải quyết bài toán
**Store Sales — Time Series Forecasting** của chuỗi siêu thị
Corporación Favorita tại Ecuador.

Thông qua quá trình phân tích dữ liệu, xây dựng đặc trưng,
thiết kế mô hình và thực nghiệm, dự án hướng tới nâng cao
độ chính xác dự báo, đồng thời giải thích kết quả bằng
**Explainable Artificial Intelligence (XAI)**.

## 👥 Thành viên nhóm

<div align="center">

| STT | Thành viên            |
| :-: | :-------------------- |
| 01  | **Nguyễn Tiến Mạnh**  |
| 02  | **Đinh Quang Huy**    |
| 03  | **Triệu Tuấn Thành**  |
| 04  | **Nguyễn Phúc Thịnh** |

</div>

## 🎯 Nội dung nghiên cứu

|  Phần  | Nội dung                                               | Trọng tâm                   |
| :----: | :----------------------------------------------------- | :-------------------------- |
| **01** | 📊 Phân tích, tiền xử lý dữ liệu và quy trình kiểm thử | Data Analysis & Engineering |
| **02** | 🌳 Phương pháp Non-Deep Learning                       | Machine Learning            |
| **03** | 🧠 Phương pháp Deep Learning                           | Neural Networks             |
| **04** | 🔍 Phân tích kết quả và XAI                            | Evaluation & Explainability |

## 🔗 Cuộc thi

> **Store Sales — Time Series Forecasting**
>
> Nền tảng: Kaggle  
> Bộ dữ liệu: Corporación Favorita  
> Độ đo đánh giá: Root Mean Squared Logarithmic Error (RMSLE)

🔗 [Truy cập cuộc thi trên Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

---

# 1. Phân tích, tiền xử lý dữ liệu và quy trình kiểm thử

## Xác định bài toán

- Bài toán
- Đặc điểm
- Thách thức
- Phát biểu toán học
- Input, output

## Tổng quan dữ liệu trên Kaggle

- Nguồn gốc, phạm vi
- Các file dữ liệu: train.csv, test.csv, stores.csv, transactions.csv, oil.csv, holidays_events.csv, sample_submission.csv
- Mối quan hệ giữa các bảng dữ liệu (Sơ đồ ERD)
- Thống kê kích thước, số lượng bản ghi và kiểu dữ liệu.
- Phạm vi thời gian của từng tập dữ liệu.

## Phân tích chất lượng dữ liệu

- Giá trị thiếu
- Bản ghi trùng lặp
- Giá trị không hợp lệ
- Các ngày không có dữ liệu
- Tính liên tục của chuỗi thời gian
- Các giá trị doanh số bằng 0
- Giá trị ngoại lai
- Kiểm tra tính nhất quán giữa các tập dữ liệu

## Phân tích khám phá dữ liệu (EDA)

#### Phân tích phân phối doanh số

- Phân phối doanh số gốc.
- Giá trị trung bình, trung vị, phương sai.
- Phân vị P25, P50, P75, P95, P99.
- Độ lệch phân phối (Skewness).
- Hiện tượng nhu cầu gián đoạn (Intermittent Demand).
- So sánh phân phối trước và sau biến đổi Log1p.

#### Phân tích doanh số theo thời gian

- Xu hướng doanh số tổng thể (Trend).
- Biến động doanh số theo ngày, tháng, năm.
- Tính mùa vụ theo tuần.
- Tính mùa vụ theo năm.
- Phân rã chuỗi thời gian bằng STL.
- Phân tích tự tương quan ACF.
- Xác định các độ trễ thời gian tiềm năng.

#### Phân tích doanh số theo cửa hàng

- Phân bố doanh số giữa các cửa hàng.
- So sánh theo thành phố và khu vực.
- So sánh theo loại cửa hàng.
- So sánh theo cụm cửa hàng (Cluster).
- Sự khác biệt về quy mô và hành vi bán hàng.

#### Phân tích doanh số theo nhóm sản phẩm

- Phân bố doanh số giữa 33 nhóm sản phẩm.
- Các nhóm sản phẩm có doanh số cao và thấp.
- Tỷ lệ doanh số bằng 0 theo nhóm.
- Tính mùa vụ đặc trưng của từng nhóm.
- Mối quan hệ giữa cửa hàng và nhóm sản phẩm.

#### Phân tích các yếu tố ngoại sinh

- Mối liên hệ giữa khuyến mãi và doanh số.
- Mối tương quan giữa số lượng giao dịch và doanh số.
- Mối tương quan giữa giá dầu và doanh số.
- Mối liên hệ giữa ngày lễ và doanh số.
- Ảnh hưởng của ngày làm bù, ngày nghỉ và sự kiện đặc biệt.
- Phân tích tương quan giữa các thuộc tính.

## Tiền xử lý dữ liệu (Data Preprocessing)

- Chuẩn hóa định dạng và kiểu dữ liệu.
- Kiểm tra và xử lý bản ghi trùng lặp.
- Kiểm tra và xử lý giá trị không hợp lệ.
- Xử lý dữ liệu doanh số bị thiếu.
- Xử lý dữ liệu khuyến mãi bị thiếu.
- Xử lý dữ liệu giao dịch bị thiếu.
- Xử lý dữ liệu giá dầu bị thiếu bằng Causal Forward Fill.
- Xử lý các ngày lễ chuyển lịch và ngày làm bù.
- Chiến lược xử lý giá trị ngoại lai.
- Phân biệt giá trị bằng 0 và giá trị không quan sát được bằng Observation Mask.
- Biến đổi doanh số bằng Log1p.
- Mã hóa các thuộc tính phân loại.
- Đồng bộ dữ liệu theo trục thời gian.
- Xây dựng cấu trúc dữ liệu đa chuỗi (Time-series Panel).
- Kiểm tra chất lượng dữ liệu sau tiền xử lý.

## Xây dựng đặc trưng (Feature Engineering)

- Đặc trưng thời gian (Calendar Features).
- Đặc trưng độ trễ (Lag Features).
- Đặc trưng thống kê trượt (Rolling Statistics).
- Đặc trưng xu hướng và tốc độ tăng trưởng.
- Đặc trưng mùa vụ (Seasonal Features).
- Đặc trưng tuần hoàn Fourier.
- Đặc trưng khuyến mãi.
- Đặc trưng ngày lễ và sự kiện.
- Đặc trưng cửa hàng và nhóm sản phẩm.
- Đặc trưng tổng hợp phân cấp (Hierarchical Features).
- Đặc trưng biểu diễn mức độ thiếu dữ liệu.
- Phân nhóm đặc trưng theo khả năng quan sát.

## Biểu diễn dữ liệu đầu vào mô hình

- Xây dựng cửa sổ lịch sử (Historical Window).
- Xây dựng cửa sổ dự báo 16 ngày.
- Biểu diễn dữ liệu dạng bảng cho Non-DL.
- Biểu diễn dữ liệu dạng tensor cho DL.
- Xây dựng nhãn huấn luyện.
- Chuẩn hóa đặc trưng theo tập huấn luyện.
- Cấu trúc dữ liệu đầu vào và đầu ra sau cùng.

## Thiết kế quy trình kiểm thử

- Hạn chế của Random Train–Test Split đối với chuỗi thời gian.
- Chiến lược phân chia dữ liệu theo thời gian.
- Rolling-origin Cross-validation.
- Thiết kế các cửa sổ Backtesting.
- Quy trình lựa chọn siêu tham số trên Validation.
- Quy trình lựa chọn trọng số Ensemble.
- Kiểm định trên các cửa sổ ngoài quá trình tối ưu.
- Kiểm soát Data Leakage.
- Quy trình huấn luyện cuối cùng.
- Quy trình dự báo và nộp kết quả lên Kaggle.

## Các độ đo đánh giá

- Root Mean Squared Logarithmic Error (RMSLE) — độ đo chính thức.
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Weighted Absolute Percentage Error (WAPE).
- Forecast Bias.
- Lý do lựa chọn RMSLE làm mục tiêu tối ưu chính.
- Hạn chế và ý nghĩa của từng độ đo.

## Tổng kết quy trình xử lý dữ liệu

- Sơ đồ Pipeline tiền xử lý tổng thể.
- Bảng so sánh dữ liệu trước và sau tiền xử lý.
- Những phát hiện quan trọng từ EDA.
- Cơ sở lựa chọn và thiết kế mô hình Non-DL, DL.

# 2. Giải pháp Non - Deep learning

## Cơ sở lý thuyết

- Decision Tree
- Gradient Boosting
- LightGBM
  - Histogram-based Learning
  - Leaf-wise Tree Growth
  - Gradient-based Optimization
- Seasonal Baseline
- Residual Learning
- Ensemble Learning

## Ý tưởng phương pháp đề xuất

- Động cơ xây dựng phương pháp SARB
- Ý tưởng kết hợp học trực tiếp và học phần dư
- Khai thác mức doanh số cơ sở theo mùa vụ
- Chia sẻ tri thức giữa các chuỗi thời gian
- Chuyên biệt hóa mô hình theo nhóm sản phẩm
- Kết hợp thích nghi các mô hình dự báo
- Những điểm mới trong thiết kế phương pháp

## Kiến trúc tổng thể

- Sơ đồ kiến trúc SARB
- Luồng thông tin qua các thành phần
- Mối liên hệ giữa các nhánh dự báo
- Công thức toán học tổng thể của phương pháp

## Kiến trúc chi tiết

### Seasonal Baseline Module

- Ý tưởng và nguyên lý hoạt động
- Xác định mức doanh số cơ sở
- Công thức tính toán Seasonal Baseline

### Multi-resolution Feature Module

- Cơ chế khai thác thông tin đa độ phân giải
- Kết hợp thông tin ngắn hạn và dài hạn
- Tích hợp ngữ cảnh vào các nhánh dự báo

### Global Direct LightGBM

- Kiến trúc mô hình
- Cơ chế học trực tiếp doanh số
- Hàm mục tiêu và công thức dự báo

### Global Residual LightGBM

- Kiến trúc mô hình
- Cơ chế học phần dư
- Hàm mục tiêu trên không gian phần dư
- Cơ chế khôi phục giá trị dự báo

### Family Expert Module

- Cơ chế chuyên biệt hóa theo nhóm sản phẩm
- Kiến trúc các mô hình Expert
- Điều kiện kích hoạt Expert
- Cơ chế dự báo chuyên biệt

### Adaptive Ensemble Module

- Cơ chế kết hợp Global Direct và Global Residual
- Cơ chế kết hợp Global Model và Family Experts
- Hàm tối ưu trọng số thích nghi
- Công thức tổng hợp dự báo

### Expert Validation Gate

- Nguyên lý hoạt động
- Điều kiện chấp nhận Expert
- Cơ chế loại bỏ Expert không phù hợp
- Chiến lược dự phòng (Fallback Mechanism)

### Output Module

- Cơ chế tổng hợp đầu ra
- Biến đổi ngược từ không gian Logarithm
- Ràng buộc đầu ra không âm

## Cơ chế học và tối ưu hóa

- Hàm mục tiêu của từng nhánh
- Cơ chế cập nhật cây quyết định
- Chiến lược gán trọng số mẫu
- Regularization và kiểm soát Overfitting
- Thuật toán tối ưu Adaptive Ensemble

## Thuật toán tổng thể

- Thuật toán huấn luyện các mô hình thành phần
- Thuật toán kết hợp thích nghi
- Thuật toán suy luận
- Pseudocode tổng thể của SARB

# 3. Giải pháp Deep learning

## Cơ sở lý thuyết

- Artificial Neural Network
- Embedding
- Positional Encoding
- Attention Mechanism
- Scaled Dot-Product Attention
- Multi-Head Attention
- Self-Attention
- Cross-Attention
- Transformer Encoder–Decoder
- Patch-based Learning
- Residual Connection
- Layer Normalization

## Ý tưởng phương pháp đề xuất

- Động cơ xây dựng Promotion-aware Patch Transformer
- Học biểu diễn tự động từ chuỗi thời gian
- Học thông tin lịch sử bằng Patch-based Learning
- Kết hợp ngữ cảnh gần và ngữ cảnh mùa vụ
- Mô hình hóa phụ thuộc dài hạn bằng Attention
- Tích hợp thông tin khuyến mãi vào quá trình dự báo
- Dự báo đồng thời nhiều bước thời gian
- Kết hợp nhiều mô hình Deep Learning
- Những điểm mới trong thiết kế phương pháp

## Kiến trúc tổng thể

- Sơ đồ kiến trúc Promotion-aware Patch Transformer
- Luồng thông tin qua các thành phần
- Mối liên hệ giữa Encoder và Decoder
- Sự thay đổi kích thước Tensor qua từng khối
- Công thức toán học tổng thể của phương pháp

## Kiến trúc chi tiết

### Promotion Repair Module

- Ý tưởng và nguyên lý hoạt động
- Cơ chế nhận diện khuyến mãi bất thường
- Cơ chế hiệu chỉnh thông tin khuyến mãi
- Tích hợp thông tin sau hiệu chỉnh vào mô hình

### Recent Patch Module

- Cơ chế phân chia chuỗi lịch sử gần
- Xây dựng Recent Tokens
- Biểu diễn thông tin ngắn hạn
- Công thức ánh xạ Patch thành Token

### Seasonal Patch Module

- Cơ chế lựa chọn các vùng lịch sử mùa vụ
- Xây dựng Seasonal Tokens
- Biểu diễn thông tin dài hạn
- Kết hợp Recent Tokens và Seasonal Tokens

### Token Projection và Embedding

- Linear Projection
- Static Embedding
- Temporal Embedding
- Cơ chế tích hợp các biểu diễn
- Ánh xạ vào không gian đặc trưng chung

### Transformer Encoder

- Cấu trúc Encoder Block
- Multi-Head Self-Attention
- Feed Forward Network
- Residual Connection
- Layer Normalization
- Cơ chế tương tác giữa Recent và Seasonal Tokens
- Xây dựng Encoder Memory

### Transformer Decoder

- Cấu trúc Decoder Block
- Future Context Representation
- Self-Attention giữa các bước dự báo
- Cross-Attention với Encoder Memory
- Feed Forward Network
- Residual Connection và Layer Normalization
- Biểu diễn đặc trưng theo từng Horizon

### Forecast Head

- Cấu trúc lớp dự báo
- Ánh xạ đặc trưng sang giá trị doanh số
- Cơ chế dự báo đồng thời 16 bước thời gian

### Promotion-aware Adjustment

- Cơ chế điều chỉnh dự báo theo khuyến mãi
- Tích hợp ngữ cảnh khuyến mãi vào kết quả dự báo
- Kiểm soát các giá trị dự báo bất thường

### Stacked Ensemble Module

- Cơ chế kết hợp các mô hình thành phần
- Chiến lược Multi-seed Ensemble
- Cơ chế Stacking
- Hàm tối ưu trọng số kết hợp
- Công thức tổng hợp dự báo

### Output Module

- Cơ chế tổng hợp đầu ra
- Biến đổi ngược từ không gian Logarithm
- Ràng buộc đầu ra không âm

## Cơ chế học và tối ưu hóa

- Hàm mất mát (Loss Function)
- Masked Loss
- Forward Propagation
- Backpropagation
- Thuật toán tối ưu (Optimizer)
- Chiến lược điều chỉnh Learning Rate
- Regularization và kiểm soát Overfitting
- Exponential Moving Average (EMA)
- Cơ chế lựa chọn Checkpoint
- Cơ chế huấn luyện Multi-seed
- Thuật toán tối ưu Stacked Ensemble

## Thuật toán tổng thể

- Thuật toán xây dựng các Patch và Token
- Thuật toán huấn luyện Encoder–Decoder
- Thuật toán hiệu chỉnh khuyến mãi
- Thuật toán kết hợp các mô hình thành phần
- Thuật toán suy luận
- Pseudocode tổng thể của phương pháp

# 4. Phân tích kết quả thực nghiệm và giải thích mô hình (XAI)

## Thiết lập thực nghiệm

- Môi trường thực nghiệm (CPU, GPU, RAM).
- Công nghệ và thư viện sử dụng.
- Các phương pháp tham gia so sánh.
- Cấu hình thực nghiệm của từng phương pháp.
- Điều kiện đảm bảo tính công bằng khi so sánh.
- Khả năng tái lập kết quả (Reproducibility).

## Kết quả thực nghiệm tổng thể

- Kết quả của các phương pháp Baseline.
- Kết quả của phương pháp Non-DL.
- Kết quả của phương pháp DL.
- So sánh kết quả trên từng Validation Fold.
- So sánh kết quả Out-of-Fold (OOF).
- So sánh kết quả trên Kaggle Leaderboard.
- Phân tích mức độ cải thiện giữa các phương pháp.
- Phân tích sự ổn định của các mô hình qua các cửa sổ kiểm định.

## Phân tích chi tiết khả năng dự báo

#### Phân tích theo thời gian

- So sánh doanh số thực tế và dự đoán (Actual vs. Predicted).
- Khả năng nắm bắt xu hướng.
- Khả năng nắm bắt tính mùa vụ.
- Khả năng dự báo tại các thời điểm doanh số biến động mạnh.
- Khả năng dự báo các điểm cực đại và cực tiểu.

#### Phân tích theo Horizon

- Sai số dự báo từ ngày thứ 1 đến ngày thứ 16.
- Sự thay đổi sai số theo khoảng cách dự báo.
- So sánh khả năng dự báo ngắn hạn và dài hạn.
- Mức độ ổn định của từng phương pháp theo Horizon.

#### Phân tích theo cửa hàng

- Sai số trên 54 cửa hàng.
- Sai số theo loại cửa hàng.
- Sai số theo Cluster.
- Sai số theo khu vực địa lý.
- Xác định các cửa hàng khó dự báo.

#### Phân tích theo nhóm sản phẩm

- Sai số trên 33 nhóm sản phẩm.
- So sánh các nhóm có doanh số cao và thấp.
- Phân tích các nhóm có nhu cầu gián đoạn.
- Xác định các nhóm sản phẩm khó dự báo.
- So sánh ưu thế của Non-DL và DL trên từng nhóm sản phẩm.

#### Phân tích theo điều kiện bán hàng

- Trường hợp có và không có khuyến mãi.
- Trường hợp khuyến mãi biến động bất thường.
- Ngày thường và ngày lễ.
- Ngày trong tuần và cuối tuần.
- Các giai đoạn nhu cầu tăng hoặc giảm đột biến.
- Các chuỗi có nhiều giá trị doanh số bằng 0.

## Phân tích sai số (Error Analysis)

- 4.4.1. Phân phối sai số dự báo.
- 4.4.2. Phân phối phần dư (Residual Distribution).
- 4.4.3. Sai số trên thang đo gốc và thang đo Logarithm.
- 4.4.4. Phân tích dự báo thừa (Overforecasting).
- 4.4.5. Phân tích dự báo thiếu (Underforecasting).
- 4.4.6. Phân tích sai số theo quy mô doanh số.
- 4.4.7. Phân tích các trường hợp dự báo tốt nhất.
- 4.4.8. Phân tích các trường hợp dự báo kém nhất.
- 4.4.9. Xác định nguyên nhân gây sai số.
- 4.4.10. Phân tích các hạn chế còn tồn tại.

## Thực nghiệm loại bỏ thành phần (Ablation Study)

#### Ablation Study đối với Non-DL

- Đánh giá vai trò của Seasonal Baseline.
- Đánh giá vai trò của Residual Learning.
- Đánh giá vai trò của các đặc trưng đa độ phân giải.
- Đánh giá vai trò của các đặc trưng phân cấp.
- Đánh giá vai trò của Family Experts.
- Đánh giá vai trò của Adaptive Blending.
- Đánh giá vai trò của cơ chế kiểm định lựa chọn Expert.

#### Ablation Study đối với DL

- Đánh giá vai trò của Recent Patches.
- Đánh giá vai trò của Seasonal Patches.
- Đánh giá vai trò của Static Embeddings.
- Đánh giá vai trò của Future-known Features.
- Đánh giá vai trò của cơ chế Attention.
- Đánh giá vai trò của Promotion Repair.
- Đánh giá vai trò của Multi-seed Ensemble.
- Đánh giá vai trò của Stacked Ensemble.

#### Tổng hợp kết quả Ablation Study

- Mức độ đóng góp của từng thành phần.
- Các thành phần có ảnh hưởng lớn nhất.
- Đánh đổi giữa độ phức tạp và độ chính xác.
- Kiểm chứng hiệu quả của các ý tưởng đề xuất.

## Phân tích hiệu năng tính toán

- Số lượng tham số và độ phức tạp mô hình.
- Thời gian tiền xử lý.
- Thời gian huấn luyện.
- Thời gian suy luận.
- Mức tiêu thụ RAM và VRAM.
- Kích thước mô hình sau huấn luyện.
- Đánh đổi giữa hiệu năng tính toán và độ chính xác.
- Khả năng mở rộng và triển khai thực tế.

## Giải thích mô hình bằng XAI

#### Tổng quan về Explainable AI

- Mục tiêu giải thích mô hình.
- Sự cần thiết của XAI trong dự báo doanh số.
- Giải thích toàn cục (Global Explanation).
- Giải thích cục bộ (Local Explanation).
- Lý do lựa chọn SHAP.

#### Cơ sở lý thuyết của SHAP

- Giá trị Shapley.
- Nguyên lý phân bổ mức độ đóng góp của đặc trưng.
- Công thức tính SHAP.
- Tính chất cộng tính (Additivity).
- TreeSHAP đối với mô hình dựa trên cây quyết định.
- Cách diễn giải giá trị SHAP dương và âm.

#### Giải thích toàn cục mô hình Non-DL

- Feature Importance của LightGBM.
- SHAP Global Importance.
- SHAP Summary Plot (Beeswarm).
- Xếp hạng mức độ quan trọng của các đặc trưng.
- Mức độ đóng góp của từng nhóm đặc trưng.
- So sánh Feature Importance truyền thống với SHAP.

#### Phân tích ảnh hưởng của từng đặc trưng

- Ảnh hưởng của doanh số trong quá khứ.
- Ảnh hưởng của Lag Features.
- Ảnh hưởng của Rolling Statistics.
- Ảnh hưởng của các đặc trưng mùa vụ.
- Ảnh hưởng của khuyến mãi.
- Ảnh hưởng của ngày lễ.
- Ảnh hưởng của đặc trưng cửa hàng và nhóm sản phẩm.
- SHAP Dependence Plot.
- Tương tác giữa các đặc trưng (SHAP Interaction).

#### Giải thích cục bộ mô hình Non-DL

- SHAP Waterfall Plot.
- SHAP Force Plot.
- Giải thích một trường hợp dự báo doanh số cao.
- Giải thích một trường hợp dự báo doanh số thấp.
- Giải thích một trường hợp có khuyến mãi.
- Giải thích một trường hợp dự báo sai lệch lớn.
- Phân tích nguyên nhân mô hình đưa ra từng kết quả.

#### Giải thích các thành phần của SARB

- Đóng góp của Seasonal Baseline.
- Đóng góp của Global Direct LightGBM.
- Đóng góp của Global Residual LightGBM.
- Đóng góp của Family Experts.
- Phân tích trọng số Adaptive Blending.
- Giải thích kết quả dự báo cuối cùng của Ensemble.

#### Giải thích mô hình Deep Learning

- Trực quan hóa Attention Weights.
- Trực quan hóa Attention Heatmap.
- Phân tích mức độ chú ý đến Recent Tokens.
- Phân tích mức độ chú ý đến Seasonal Tokens.
- Phân tích Attention theo từng Horizon.
- Feature Ablation hoặc Integrated Gradients để bổ sung giải thích.
- Hạn chế của việc sử dụng Attention như một phương pháp giải thích.

#### Đánh giá và thảo luận kết quả XAI

- Mức độ phù hợp giữa kết quả XAI và phát hiện từ EDA.
- Mức độ nhất quán của giải thích trên các mẫu dữ liệu.
- Mức độ phù hợp với đặc điểm của bài toán bán lẻ.
- Khả năng phát hiện mô hình phụ thuộc vào đặc trưng không phù hợp.
- Hạn chế của các phương pháp giải thích.
- Phân biệt mối tương quan, đóng góp dự báo và quan hệ nhân quả.

## So sánh và thảo luận hai phương pháp

- So sánh khả năng học đặc trưng.
- So sánh khả năng học tính mùa vụ.
- So sánh khả năng xử lý biến động doanh số.
- So sánh khả năng khái quát hóa.
- So sánh độ chính xác.
- So sánh hiệu năng tính toán.
- So sánh khả năng giải thích.
- Ưu điểm và nhược điểm của từng phương pháp.
- Điều kiện phù hợp để sử dụng từng phương pháp.
