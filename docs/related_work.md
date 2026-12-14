# Tổng quan tài liệu (đợt 2)  · BeliefMem_AD

> **Ghi chú đánh số (13/12/2026):** tài liệu này viết trước khi gộp phiên bản. Phần gọi là "v002" bên dưới đã được làm thành **giai đoạn 2 của v001** (LiDAR + làn đường; kết quả ở `v001.md` §7). Các mục "v003"/"v004" nay là **v003**/**v004** theo lộ trình mới ở `v001.md` §11, trong đó v002 mới gồm: thông tin âm có cổng theo tốc độ, thêm LiDAR, liên kết Hungarian và AMOTA/HOTA.

Cập nhật 12/12/2026, trong lúc v001 đang chạy.

Ký hiệu nguồn:
- **●**: đã đọc trang paper.
- **◐**: chỉ có đoạn trích từ kết quả tìm kiếm.

## 1. Công trình mới phải đưa vào phần định vị

| Công trình | Làm gì | Khác BGM ở đâu | Dùng được gì |
|---|---|---|---|
| **CANMOT** (TU Dortmund, 2606.03590, ●) | Q_c và R_c chéo, riêng theo lớp, xoay theo khung vật thể. Lấy từ hiệp phương sai mẫu, rồi tinh chỉnh bằng Bayesian optimization trên AMOTA. nuScenes val: AMOTA 73,8; ANEES 20,4 với mức kỳ vọng 9 | Hằng số theo lớp, không học theo ngữ cảnh. Tồn tại dùng heuristic (score giảm theo hàm mũ, max-miss). **Tinh chỉnh và đánh giá trên cùng tập val** | Bổ sung chỉ số **ANEES/NEES** và tỉ lệ vi phạm p_v (khoảng chi-square 95%) vào v002. Thêm baseline **"CANMOT-style"**: Q/R hằng theo lớp, khung vật thể, fit bằng hiệp phương sai mẫu |
| **OccReason-KITTI** (2612.05038, ●) | Benchmark VQA về che khuất: lớp che theo tia đầu tiên (Beer-Lambert), một head BCE cho "mối nguy bị che", AUROC 73% | Không có tracker, không có P_D, không cập nhật tồn tại | Ý tách **hình học che khuất (quan sát được)** khỏi **khả năng có vật bị che (học được)**. Nguyên tắc: tia trống phía sau xe tải là thiếu đo đạc, không phải bằng chứng không có gì → v002 cần phân biệt "che bởi vật cản" với "không gian trống thật" |
| Uncertainty Calibration for detection & tracking (2302.02622, ◐) | Đưa confidence đã hiệu chỉnh vào xác suất tồn tại, và đánh giá hiệu chỉnh của tracker | Không học P_D theo tầm nhìn | Tham khảo protocol đánh giá hiệu chỉnh |
| FGO-PMB (Sensors 2026, ◐) | PMB filter, coi tồn tại và liên kết là biến tối ưu trong factor graph | Cổ điển, không học | Baseline RFS mạnh cho v003 |
| DSC-Track (2508.11323, ◐), Offline Tracking with Object Permanence (2310.01288, ◐) | Memory bank và xử lý che lâu trong tracking 3D | Không có bất định có hiệu chỉnh | Baseline cho v003 |
| Active inference với người đi bộ bị che (2602.23109, HRI'26, ◐); "Don't double it" (2601.21504, ◐); risk map (2605.22189, ◐) | Lập kế hoạch có xét tác nhân bị che: giữ niềm tin, tiêm giả thuyết, tránh đếm trùng tác nhân ẩn | Thuộc phía planning | **Động lực ứng dụng:** đầu ra (r, Σ) của BGM đi thẳng vào planner. Cũng là nguồn thước đo "an toàn" cho v004 |
| Repo av2-centerpoint-tracking (môn học U. Michigan, ●) | CenterPoint huấn luyện trên nuScenes chạy zero-shot trên AV2: AMOTA 1%; tăng max_age 3→10 giảm IDS sau che khuất 31% | Không có detection để tải | Bằng chứng "quên theo max_age" là vấn đề thật. **Chưa có detection AV2 công khai** → v003 nên dùng nuScenes |
| Lane-graph + che khuất (MultIAMP mở rộng, CSIC 2025, ◐) | Mô hình xe ẩn đi ra từ vùng bị che, trên lưới làn | Dự đoán, không phải tracking | Ý cho v002: sinh tồn tại theo làn |

## 2. Bài học từ v001 (seed 0, ●) cho thiết kế v002

1. **Tồn tại:**
   - BGM ≈ GRU/Transformer có cùng đặc trưng mức che; BGM hơn hẳn họ "giảm theo thời gian".
   - Hai thành phần lý thuyết là kỳ vọng P_D trên sigma point và cập nhật không gian bằng thông tin âm **không đóng góp** (BGM-meanPD và BGM-noNeg trùng nhau).
   - **Giả thuyết giải thích:** đặc trưng tầm nhìn hiện chỉ dùng vật cản là các vật đã gán nhãn, xấp xỉ bằng đĩa. Đặc trưng này quá thô nên đánh giá P_D ở 5 điểm hay 1 điểm cho gần như cùng kết quả.
   - **Hệ quả:** v002 phải có tầm nhìn thật từ LiDAR thì A4 mới có cơ hội thể hiện.
2. **Vị trí:**
   - Lợi thế lớn nhất của BGM là lọc nhiễu (0,23 m so với 0,61 m ở frame có detection) và độ phủ 91% khi che lâu.
   - Baseline lai (vị trí Kalman, tồn tại GRU) có tồn tại tốt bằng nhưng vị trí kém hơn.
   - Vậy đóng góp riêng của BGM là **nhiễu quá trình và gia tốc học được theo ngữ cảnh**. v002 cần ablation tách hai phần này: chỉ Q học được, chỉ gia tốc học được.
3. **Mô hình deep không học được việc lọc** dù có 51k tham số. Đây là một kết quả đáng viết, nhưng cần kiểm thêm với deep được cấp detection đã lọc làm neo (đã có baseline lai), và với deep train lâu hơn.

## 3. Kế hoạch v002 (CPU)

| Hạng mục | Nội dung | Kiểm |
|---|---|---|
| Bản đồ làn | Gia tốc và Q có điều kiện theo đặc trưng làn của AV2: độ lệch ngang, độ cong phía trước, trong giao lộ hay không (`src/bgm/maps.py` đã chạy; 850/850 bản đồ đã tải). Biến thể: dự đoán dạng **hỗn hợp K giả thuyết theo làn** khi vào giao lộ | ADE_long và NLL_long riêng cho xe đang rẽ hoặc ở giao lộ |
| Tầm nhìn thật | Tải LiDAR cho một tập con log (khoảng 30 log val, khoảng 1,5 GB/log, ○). Tính tầm nhìn bằng tia trong BEV: ô trống / bị chiếm / chưa quan sát. P_D học từ (trống, bị che, chưa quan sát, khoảng cách) | Lặp lại ablation A4 (thông tin âm) và kỳ vọng P_D |
| Detection sai và liên kết | Thêm detection sai theo Poisson, liên kết Hungarian theo Mahalanobis bằng Σ của BGM; cập nhật Bernoulli đầy đủ có mật độ clutter λ_c | AMOTA/HOTA trên AV2 (bộ đánh giá av2-api) |
| Hiệu chỉnh | ANEES, p_v (theo CANMOT), \|cov90 − 0,9\| thay vì cov90 | |
| Baseline mới | CANMOT-style; deep train 20 epoch; deep có neo là KF đã lọc | |
| Ngoại suy độ dài | Train chỉ trên các khoảng che ≤ 2 s, test trên khoảng che > 2 s (kiểm A2/A3: cấu trúc Bayes có tổng quát hóa ra ngoài phân phối thời gian không) | |
| Hiệu quả dữ liệu | Train trên 5%, 20%, 100% số log | BGM được kỳ vọng giữ phong độ khi ít dữ liệu |

## 4. v003 (CPU, cần người dùng đăng ký nuScenes)
- Detection thật: CenterPoint trên nuScenes val. Đây là các detection công khai mà CANMOT và Poly-MOT dùng. Chỉ cần metadata v1.0-trainval, không cần ảnh hay LiDAR.
- Nhãn nhớ vật bị che: nuScenes-Permanence (repo TRAILab/BeyondSight) nếu được công bố. Nếu không, tự tạo từ nhãn 0 điểm.
- So sánh: Poly-MOT, CANMOT, FGO-PMB, BeyondSight (mAP_unobs, FDR_unobs).

## 5. v004 (GPU, Kaggle)
- Thay hàng đợi bộ nhớ query của StreamPETR hoặc Sparse4D bằng ô BGM: mỗi query mang (r, μ, Σ). Chạy so trực tiếp với KOS, ExQuery và BeyondSight.
