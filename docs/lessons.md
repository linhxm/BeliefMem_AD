# Đúc kết kinh nghiệm: BeliefMem_AD (v001–v008)

Tài liệu này tổng kết quá trình nghiên cứu theo một câu hỏi: **mỗi vấn đề lộ ra lúc nào, lẽ ra phát hiện được lúc nào, và cổng kiểm nào chặn được nó sớm.** "GĐ" và "W" chỉ các giai đoạn và tín hiệu cảnh báo của quy trình nghiên cứu theo giai đoạn có cổng:

| GĐ | Nội dung |
|---|---|
| 0 | Điều lệ dự án: mục tiêu, tiêu chuẩn đóng góp, bài toán, phạm vi, ràng buộc |
| 1 | Benchmark và hiện trạng |
| 2 | Đo hiện tượng trên dữ liệu thật và đo trần bằng oracle |
| 3 | Khả thi và kiểm công cụ đo |
| 4 | Đăng ký trước |
| 5 | Xây trên dev, có ngân sách biến thể |
| 6 | Đánh giá xác nhận |
| 7 | Viết bài |

Hai tín hiệu được nhắc trong bảng ở mục 2:
- **W1:** các kiến trúc khác nhau cho kết quả ngang nhau.
- **W2:** thêm dữ liệu không giúp.

## 1. Mục tiêu, bài toán, phạm vi ban đầu, và chúng đã trôi thế nào

| | Lúc đầu (v001) | Thực tế về sau |
|---|---|---|
| Mục tiêu | Một bộ nhớ "nhớ" vật bị che cho xe tự hành, viết được paper | Giảng viên đòi **Q1 / hạng A**, kiến trúc **có chiều sâu lý thuyết**, **thắng GRU rõ**, **benchmark được**. Các tiêu chí này chỉ được nói rõ ở v006 |
| Bài toán | Dự đoán vị trí và sự tồn tại của vật bị che, từ detection | Nhãn "tồn tại" gộp hai câu hỏi: vật còn đó, và vật còn trong ROI 50 m (phát hiện ở v007 bước 10) |
| Dữ liệu | Argoverse 2, detector mô phỏng | Chuyển sang nuScenes với CenterPoint thật (v003). Tỉ lệ frame bị che tụt từ 10–20% (mô phỏng) xuống 3–4% (thật) |
| Đánh giá | ADE / NLL / AUROC tự định nghĩa, liên kết oracle | AMOTA của nuScenes **về cấu trúc không thể thưởng** cho trí nhớ (v003) |
| Phạm vi | Xe tự hành | Có lúc trôi sang DanceTrack / SportsMOT (người nhảy, đồng phục), lệch khỏi chủ đề xe |

**Bài học gốc:** mục tiêu, tiêu chuẩn đóng góp và benchmark phải được chốt bằng chữ, có người hướng dẫn đồng ý, **trước** khi viết dòng code đầu tiên. Ở dự án này, ba thứ đó lộ ra lần lượt ở v003, v006, v007. Mỗi lần lộ ra lại phải làm lại một phần lớn.

## 2. Dòng thời gian các vấn đề

| Version | Vấn đề | Lộ ra khi | Lẽ ra phát hiện từ | Cổng chặn được (xem quy trình) |
|---|---|---|---|---|
| v001–v002 | Hiệu ứng trên detector mô phỏng lớn hơn nhiều so với dữ liệu thật | v003 | Ngay từ đầu: đếm tỉ lệ hiện tượng trên dữ liệu thật | GĐ2, kiểm hiện tượng trên dữ liệu thật |
| v003 | AMOTA bỏ GT không có điểm LiDAR và nội suy khoảng trống, nên trí nhớ không làm tăng số | Sau khi cắm vào Poly-MOT | Đọc README của devkit, 30 phút | GĐ1, kiểm độ nhạy của chỉ số |
| v004–v005 | Bài toán phụ thuộc vào liên kết oracle; reviewer sẽ phản bác | v007 | GĐ1, khi đặt bài toán | GĐ1, điểm yếu reviewer chắc chắn nêu |
| v006 | "Gom nhặt, nhỏ, chậm hơn GRU, không benchmark được" | Giảng viên nhận xét sau khi đã xong thực nghiệm | Lúc chọn đề tài | GĐ0, điều lệ và tiêu chuẩn đóng góp |
| v006 | Mọi mô hình học sâu ngang nhau (1,62 m); dữ liệu 10% bằng 100% | **Đã có trong bảng v006**, nhưng không ai đọc nó như một tín hiệu | v006 | Tín hiệu cảnh báo W1, W2 |
| v007 | 8 biến thể vá liên tiếp trên cùng một fold dev, mỗi lần lợi rất ít | Người dùng phê bình "làm đi làm lại một điều" | Biến thể thứ 2 | GĐ5, ngân sách biến thể |
| v007 | Trần thông tin (bản đồ, làn, dòng xe, LiDAR trống đều nhỏ) | Bước 18–20 | v006 (W1, W2) | GĐ2, đo trần bằng oracle |
| v007 | Nhãn và code nuScenes-Permanence chưa công bố | Bước 6 | Lúc chọn benchmark | GĐ1, benchmark có tồn tại thật không |
| v008 | Số "+10,5 HOTA" của MeMoSORT nhiều khả năng đo trên hộp GT | Sau khi tự đo oracle | Lúc đọc bảng (DetA 92 là bất thường) | GĐ1, kiểm giao thức của con số trích dẫn |
| v008 | Trôi sang bài toán danh tính / đồng phục, không liên quan xe | Người dùng hỏi "sao liên quan đồng phục" | Ngay khi chọn DanceTrack | GĐ0, ánh xạ mọi hướng mới về phạm vi |
| v008 | Lỗi công cụ đo: lệch số frame của DiffMOT, giả định mặt đất phẳng, luật chấp nhận LLR > 0 bỏ qua tiên nghiệm | Kết quả bất thường | Trước khi tin số | GĐ3, kiểm công cụ đo |
| Nhiều lần | Ước lượng thời gian sai 1,5–2 lần (quên I/O, giải nén ảnh) | Khi chờ | Đo thông lượng thật trên mẫu nhỏ | Quy tắc ước lượng chi phí |

## 3. Những điều đã làm tốt, nên giữ

1. **Nhãn bằng chứng** (●, ◐, ○ và [Evidence], [Claim]…): tách được số tự đo khỏi số đọc từ paper. Nhờ vậy phát hiện được vụ MeMoSORT.
2. **Giao thức chống lộ test** (v005 Phần IV): chốt cấu hình trước, val chỉ chấm một lần, dev chỉ để sửa lỗi. Kết quả v006 nhờ vậy đáng tin.
3. **3 seed và CI bootstrap theo cảnh**: phân biệt được khác biệt thật với nhiễu, ví dụ ADE của SCRX so với GRU trên dev là không có ý nghĩa.
4. **Ghi kết quả âm** kèm lý do: mọi hướng trượt đều có số, nên không phải làm lại.
5. **Sàng lọc có tiêu chí đặt trước** (v007 bước 18 – v008): mỗi hướng trượt chỉ tốn vài giờ đến nửa ngày, so với hàng tuần huấn luyện trước đó.
6. **Phép đo oracle tách từng yếu tố**: chuyển động oracle, danh tính oracle, tồn tại oracle. Biết chính xác khoảng cải thiện nằm ở đâu.
7. **Kiểm công cụ đo trước khi tin số**:
   - tỉ lệ tâm GT rơi nhầm vào vùng "trống";
   - pipeline phải cho lại được số đã công bố (Kalman 50,4 nằm giữa ByteTrack và OC-SORT);
   - test so bản quét với bản tuần tự.

## 4. Những điều làm sai, cần tránh

1. **Bắt đầu từ phương pháp, không bắt đầu từ bài toán.** Ý tưởng BGM có trước khi kiểm bài toán có khoảng cải thiện không và có benchmark không.
2. **Không đọc tín hiệu "mọi mô hình ngang nhau".** Khi các kiến trúc rất khác nhau cho cùng kết quả, và thêm dữ liệu không giúp, thì nút thắt nằm ở thông tin. Tín hiệu này có từ v006, nhưng phải đến v007 bước 18 mới được đọc ra.
3. **Vòng lặp vá.** Mỗi thất bại được đáp lại bằng một biến thể mới trên cùng fold dev: quá khớp dev, tốn thời gian, không sinh hiểu biết.
4. **Đổi tiêu chí trong đầu sau khi thấy kết quả.** Ở đây đã tránh được (ví dụ B3, B5 ghi "trượt" dù gần đạt), nhưng chỉ nhờ đã ghi tiêu chí ra giấy.
5. **Tin số trích dẫn mà không kiểm giao thức đo.**
6. **Trôi phạm vi.** Mỗi lần đổi hướng phải tự hỏi: hướng này còn trả lời mục tiêu ban đầu không?
7. **Chọn benchmark trước khi kiểm nó có tồn tại và dùng được** (nhãn, code, giấy phép, dung lượng).
8. **Ước lượng thời gian bằng tốc độ của riêng mô hình**, quên I/O và tiền xử lý.

## 5. Kết luận khoa học của dự án (để định vị lần sau)

- Trên detection của nuScenes, bộ lọc niềm tin có cấu trúc **thắng** GRU / Transformer / Mamba về vị trí (−0,3 m) và nhất là về hiệu chỉnh (NLL −1 nat), với ít tham số hơn 5–6 lần.
- Sai số còn lại của xe đang chạy bị che, và việc quyết định vật còn hay đã đi sau khi bị che lâu, **bị chặn bởi thông tin**. Cảm biến của chính xe không chứa thông tin đó; bản đồ, làn, dòng xe, LiDAR thô đều không đủ.
- Hướng có khoảng cải thiện thật cần **thông tin mới**: cảm biến của bên khác, ý định của người lái, ngữ nghĩa bản đồ như đèn giao thông. Kiến trúc mới trên cùng đầu vào thì không đủ.
