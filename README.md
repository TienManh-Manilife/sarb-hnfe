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

- Phân bố doanh số giữa 54 cửa hàng.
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

- 1.5.1. Chuẩn hóa định dạng và kiểu dữ liệu.
- 1.5.2. Kiểm tra và xử lý bản ghi trùng lặp.
- 1.5.3. Kiểm tra và xử lý giá trị không hợp lệ.
- 1.5.4. Xử lý dữ liệu doanh số bị thiếu.
- 1.5.5. Xử lý dữ liệu khuyến mãi bị thiếu.
- 1.5.6. Xử lý dữ liệu giao dịch bị thiếu.
- 1.5.7. Xử lý dữ liệu giá dầu bị thiếu bằng Causal Forward Fill.
- 1.5.8. Xử lý các ngày lễ chuyển lịch và ngày làm bù.
- 1.5.9. Chiến lược xử lý giá trị ngoại lai.
- 1.5.10. Phân biệt giá trị bằng 0 và giá trị không quan sát được bằng Observation Mask.
- 1.5.11. Biến đổi doanh số bằng Log1p.
- 1.5.12. Mã hóa các thuộc tính phân loại.
- 1.5.13. Đồng bộ dữ liệu theo trục thời gian.
- 1.5.14. Xây dựng cấu trúc dữ liệu đa chuỗi (Time-series Panel).
- 1.5.15. Kiểm tra chất lượng dữ liệu sau tiền xử lý.

## Xây dựng đặc trưng (Feature Engineering)

- 1.6.1. Đặc trưng thời gian (Calendar Features).
- 1.6.2. Đặc trưng độ trễ (Lag Features).
- 1.6.3. Đặc trưng thống kê trượt (Rolling Statistics).
- 1.6.4. Đặc trưng xu hướng và tốc độ tăng trưởng.
- 1.6.5. Đặc trưng mùa vụ (Seasonal Features).
- 1.6.6. Đặc trưng tuần hoàn Fourier.
- 1.6.7. Đặc trưng khuyến mãi.
- 1.6.8. Đặc trưng ngày lễ và sự kiện.
- 1.6.9. Đặc trưng cửa hàng và nhóm sản phẩm.
- 1.6.10. Đặc trưng tổng hợp phân cấp (Hierarchical Features).
- 1.6.11. Đặc trưng biểu diễn mức độ thiếu dữ liệu.
- 1.6.12. Phân nhóm đặc trưng theo khả năng quan sát.

## Biểu diễn dữ liệu đầu vào mô hình

- 1.7.1. Xây dựng cửa sổ lịch sử (Historical Window).
- 1.7.2. Xây dựng cửa sổ dự báo 16 ngày.
- 1.7.3. Biểu diễn dữ liệu dạng bảng cho Non-DL.
- 1.7.4. Biểu diễn dữ liệu dạng tensor cho DL.
- 1.7.5. Xây dựng nhãn huấn luyện.
- 1.7.6. Chuẩn hóa đặc trưng theo tập huấn luyện.
- 1.7.7. Cấu trúc dữ liệu đầu vào và đầu ra sau cùng.
  1.8. Thiết kế quy trình kiểm thử
- 1.8.1. Hạn chế của Random Train–Test Split đối với chuỗi thời gian.
- 1.8.2. Chiến lược phân chia dữ liệu theo thời gian.
- 1.8.3. Rolling-origin Cross-validation.
- 1.8.4. Thiết kế các cửa sổ Backtesting.
- 1.8.5. Quy trình lựa chọn siêu tham số trên Validation.
- 1.8.6. Quy trình lựa chọn trọng số Ensemble.
- 1.8.7. Kiểm định trên các cửa sổ ngoài quá trình tối ưu.
- 1.8.8. Kiểm soát Data Leakage.
- 1.8.9. Quy trình huấn luyện cuối cùng.
- 1.8.10. Quy trình dự báo và nộp kết quả lên Kaggle.
  1.9. Các độ đo đánh giá
- 1.9.1. Root Mean Squared Logarithmic Error (RMSLE) — độ đo chính thức.
- 1.9.2. Mean Absolute Error (MAE).
- 1.9.3. Root Mean Squared Error (RMSE).
- 1.9.4. Weighted Absolute Percentage Error (WAPE).
- 1.9.5. Forecast Bias.
- 1.9.6. Lý do lựa chọn RMSLE làm mục tiêu tối ưu chính.
- 1.9.7. Hạn chế và ý nghĩa của từng độ đo.
  1.10. Tổng kết quy trình xử lý dữ liệu
- 1.10.1. Sơ đồ Pipeline tiền xử lý tổng thể.
- 1.10.2. Bảng so sánh dữ liệu trước và sau tiền xử lý.
- 1.10.3. Những phát hiện quan trọng từ EDA.
- 1.10.4. Cơ sở lựa chọn và thiết kế mô hình Non-DL, DL.

# 2. Giải pháp Non - Deep learning

# 3. Giải pháp Deep learning

# 4. Phân tích kết quả thực nghiệm và giải thích mô hình (XAI)

## Thiết lập thực nghiệm

- 4.1.1. Môi trường thực nghiệm (CPU, GPU, RAM).
- 4.1.2. Công nghệ và thư viện sử dụng.
- 4.1.3. Các phương pháp tham gia so sánh.
- 4.1.4. Cấu hình thực nghiệm của từng phương pháp.
- 4.1.5. Điều kiện đảm bảo tính công bằng khi so sánh.
- 4.1.6. Khả năng tái lập kết quả (Reproducibility).

## Kết quả thực nghiệm tổng thể

- 4.2.1. Kết quả của các phương pháp Baseline.
- 4.2.2. Kết quả của phương pháp Non-DL.
- 4.2.3. Kết quả của phương pháp DL.
- 4.2.4. So sánh kết quả trên từng Validation Fold.
- 4.2.5. So sánh kết quả Out-of-Fold (OOF).
- 4.2.6. So sánh kết quả trên Kaggle Leaderboard.
- 4.2.7. Phân tích mức độ cải thiện giữa các phương pháp.
- 4.2.8. Phân tích sự ổn định của các mô hình qua các cửa sổ kiểm định.

## Phân tích chi tiết khả năng dự báo

4.3.1. Phân tích theo thời gian

- So sánh doanh số thực tế và dự đoán (Actual vs. Predicted).
- Khả năng nắm bắt xu hướng.
- Khả năng nắm bắt tính mùa vụ.
- Khả năng dự báo tại các thời điểm doanh số biến động mạnh.
- Khả năng dự báo các điểm cực đại và cực tiểu.
  4.3.2. Phân tích theo Horizon
- Sai số dự báo từ ngày thứ 1 đến ngày thứ 16.
- Sự thay đổi sai số theo khoảng cách dự báo.
- So sánh khả năng dự báo ngắn hạn và dài hạn.
- Mức độ ổn định của từng phương pháp theo Horizon.
  4.3.3. Phân tích theo cửa hàng
- Sai số trên 54 cửa hàng.
- Sai số theo loại cửa hàng.
- Sai số theo Cluster.
- Sai số theo khu vực địa lý.
- Xác định các cửa hàng khó dự báo.
  4.3.4. Phân tích theo nhóm sản phẩm
- Sai số trên 33 nhóm sản phẩm.
- So sánh các nhóm có doanh số cao và thấp.
- Phân tích các nhóm có nhu cầu gián đoạn.
- Xác định các nhóm sản phẩm khó dự báo.
- So sánh ưu thế của Non-DL và DL trên từng nhóm sản phẩm.
  4.3.5. Phân tích theo điều kiện bán hàng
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

4.5.1. Ablation Study đối với Non-DL

- Đánh giá vai trò của Seasonal Baseline.
- Đánh giá vai trò của Residual Learning.
- Đánh giá vai trò của các đặc trưng đa độ phân giải.
- Đánh giá vai trò của các đặc trưng phân cấp.
- Đánh giá vai trò của Family Experts.
- Đánh giá vai trò của Adaptive Blending.
- Đánh giá vai trò của cơ chế kiểm định lựa chọn Expert.
  4.5.2. Ablation Study đối với DL
- Đánh giá vai trò của Recent Patches.
- Đánh giá vai trò của Seasonal Patches.
- Đánh giá vai trò của Static Embeddings.
- Đánh giá vai trò của Future-known Features.
- Đánh giá vai trò của cơ chế Attention.
- Đánh giá vai trò của Promotion Repair.
- Đánh giá vai trò của Multi-seed Ensemble.
- Đánh giá vai trò của Stacked Ensemble.
  4.5.3. Tổng hợp kết quả Ablation Study
- Mức độ đóng góp của từng thành phần.
- Các thành phần có ảnh hưởng lớn nhất.
- Đánh đổi giữa độ phức tạp và độ chính xác.
- Kiểm chứng hiệu quả của các ý tưởng đề xuất.

## Phân tích hiệu năng tính toán

- 4.6.1. Số lượng tham số và độ phức tạp mô hình.
- 4.6.2. Thời gian tiền xử lý.
- 4.6.3. Thời gian huấn luyện.
- 4.6.4. Thời gian suy luận.
- 4.6.5. Mức tiêu thụ RAM và VRAM.
- 4.6.6. Kích thước mô hình sau huấn luyện.
- 4.6.7. Đánh đổi giữa hiệu năng tính toán và độ chính xác.
- 4.6.8. Khả năng mở rộng và triển khai thực tế.

## Giải thích mô hình bằng XAI

4.7.1. Tổng quan về Explainable AI

- Mục tiêu giải thích mô hình.
- Sự cần thiết của XAI trong dự báo doanh số.
- Giải thích toàn cục (Global Explanation).
- Giải thích cục bộ (Local Explanation).
- Lý do lựa chọn SHAP.
  4.7.2. Cơ sở lý thuyết của SHAP
- Giá trị Shapley.
- Nguyên lý phân bổ mức độ đóng góp của đặc trưng.
- Công thức tính SHAP.
- Tính chất cộng tính (Additivity).
- TreeSHAP đối với mô hình dựa trên cây quyết định.
- Cách diễn giải giá trị SHAP dương và âm.
  4.7.3. Giải thích toàn cục mô hình Non-DL
- Feature Importance của LightGBM.
- SHAP Global Importance.
- SHAP Summary Plot (Beeswarm).
- Xếp hạng mức độ quan trọng của các đặc trưng.
- Mức độ đóng góp của từng nhóm đặc trưng.
- So sánh Feature Importance truyền thống với SHAP.
  4.7.4. Phân tích ảnh hưởng của từng đặc trưng
- Ảnh hưởng của doanh số trong quá khứ.
- Ảnh hưởng của Lag Features.
- Ảnh hưởng của Rolling Statistics.
- Ảnh hưởng của các đặc trưng mùa vụ.
- Ảnh hưởng của khuyến mãi.
- Ảnh hưởng của ngày lễ.
- Ảnh hưởng của đặc trưng cửa hàng và nhóm sản phẩm.
- SHAP Dependence Plot.
- Tương tác giữa các đặc trưng (SHAP Interaction).
  4.7.5. Giải thích cục bộ mô hình Non-DL
- SHAP Waterfall Plot.
- SHAP Force Plot.
- Giải thích một trường hợp dự báo doanh số cao.
- Giải thích một trường hợp dự báo doanh số thấp.
- Giải thích một trường hợp có khuyến mãi.
- Giải thích một trường hợp dự báo sai lệch lớn.
- Phân tích nguyên nhân mô hình đưa ra từng kết quả.
  4.7.6. Giải thích các thành phần của SARB
- Đóng góp của Seasonal Baseline.
- Đóng góp của Global Direct LightGBM.
- Đóng góp của Global Residual LightGBM.
- Đóng góp của Family Experts.
- Phân tích trọng số Adaptive Blending.
- Giải thích kết quả dự báo cuối cùng của Ensemble.
  4.7.7. Giải thích mô hình Deep Learning
- Trực quan hóa Attention Weights.
- Trực quan hóa Attention Heatmap.
- Phân tích mức độ chú ý đến Recent Tokens.
- Phân tích mức độ chú ý đến Seasonal Tokens.
- Phân tích Attention theo từng Horizon.
- Feature Ablation hoặc Integrated Gradients để bổ sung giải thích.
- Hạn chế của việc sử dụng Attention như một phương pháp giải thích.
  4.7.8. Đánh giá và thảo luận kết quả XAI
- Mức độ phù hợp giữa kết quả XAI và phát hiện từ EDA.
- Mức độ nhất quán của giải thích trên các mẫu dữ liệu.
- Mức độ phù hợp với đặc điểm của bài toán bán lẻ.
- Khả năng phát hiện mô hình phụ thuộc vào đặc trưng không phù hợp.
- Hạn chế của các phương pháp giải thích.
- Phân biệt mối tương quan, đóng góp dự báo và quan hệ nhân quả.

## So sánh và thảo luận hai phương pháp

- 4.8.1. So sánh khả năng học đặc trưng.
- 4.8.2. So sánh khả năng học tính mùa vụ.
- 4.8.3. So sánh khả năng xử lý biến động doanh số.
- 4.8.4. So sánh khả năng khái quát hóa.
- 4.8.5. So sánh độ chính xác.
- 4.8.6. So sánh hiệu năng tính toán.
- 4.8.7. So sánh khả năng giải thích.
- 4.8.8. Ưu điểm và nhược điểm của từng phương pháp.
- 4.8.9. Điều kiện phù hợp để sử dụng từng phương pháp.
