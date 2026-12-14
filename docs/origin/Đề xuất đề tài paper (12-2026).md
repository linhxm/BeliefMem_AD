---
tags: [research, de-tai, tu-lai, agent, quantum]
status: draft
checked: 2026-12-12
version: 2
---

# Đề xuất đề tài paper (12-2026), bản 2

Bản 2 (12/12/2026) thay đổi so với bản 1:
- **Đề tài A đổi sang tự lái**, theo yêu cầu.
- Đã đọc kỹ các paper cạnh tranh trực tiếp. Hai đề tài phải định hướng lại vì đã có người làm phần cốt lõi:
  - C: có LuWu, GUOQ, QCPT;
  - A′ (bộ nhớ bit thấp cho VLM): có Memryoshka, RDTok.
- **Đã chạy pilot thật cho cả 3 đề tài.** Code và kết quả nằm trong `13-research/code/pilots/`.

Nhãn độ tin cậy:
- **[Đọc]**: đã đọc trang paper.
- **[Snippet]**: chỉ thấy đoạn trích từ kết quả tìm kiếm.
- **[Pilot]**: số liệu do mình tự chạy.

Mỗi đề tài được viết theo cùng một khung: Khoảng trống → Câu hỏi và giả thuyết → Phương pháp → Thí nghiệm → Pilot → Nếu sai thì sao → Lịch.

---

## Tóm tắt 1 trang

| | **A. Tự lái** | **B. Agent/LLM** | **C. Lượng tử** |
|---|---|---|---|
| Tên làm việc | **Biết lúc nào nên quên**: nhớ vật thể bị che có hiệu chỉnh bất định | **OracleGap**: code "đã kiểm chứng" sai bao nhiêu? | **Routing-aware ZX**: lợi ích ZX có còn sau khi lên chip? |
| Paper gần nhất | BeyondSight (ECCV 2026) | Rajan 2026; IBM *Compare by Tokens* | LuWu (12/2026), GUOQ, QCPT |
| Họ chưa làm | Bất định, quên có hiệu chỉnh, bản đồ, Argoverse 2; FDR 85–98% | Bài toán **tối ưu tốc độ**; đo trên input giữ riêng; oracle đồng tiến hóa | **Không xét phần cứng** (tác giả tự nhận) |
| Pilot | Bộ nhớ vận tốc không đổi cho ô tô: 95% → 38% → 2% sau 1–2 s / 2–3 s / >3 s | Oracle 1 input chấp nhận nhầm **77%** biến thể sai | PyZX: T-count −34%, nhưng cổng 2 qubit **+64% → +81%** sau routing |
| Máy cần | CPU cho phần 1, GPU cho phần 2 | CPU + API LLM (ước lượng $10–30) | Chỉ CPU |
| Độ khó học thêm | Tracking, Kalman, bản đồ HD | Thấp | Mạch lượng tử |

---

## A. Tự lái: "Biết lúc nào nên quên"
*Nhớ vật thể bị che có hiệu chỉnh bất định cho perception tự lái*

### A1. Bối cảnh và khoảng trống
- **BeyondSight** (U Toronto + Qualcomm, ECCV 2026, arXiv 2607.09138) [Đọc]:
  - Giữ "giả thuyết" về vật thể bị che bằng một decoder thời gian học được, xây trên SparseDrive.
  - mAP_unobs tăng từ 0 lên 0.249. Trên tập bị che nhiều, tỉ lệ va chạm giảm từ 0.163% xuống 0.08%.
  - Nhãn nuScenes-Permanence: 9% do **một mô hình dự báo tự sinh**. Ngưỡng khớp cũng fit trên chính các nhãn này, nên phép đo có phần vòng lặp.
- **Hạn chế BeyondSight tự nhận** (đây chính là khoảng trống):
  - "persistent hypotheses can become **stale** during long occlusions, leading to false persistence or localization drift".
  - Future work: "**uncertainty-aware memory**".
  - Trạng thái chỉ là "learned latent queries… rather than **calibrated probability distributions**".
  - Không dùng bản đồ. Giả thuyết chỉ bị bỏ khi "pruned by downstream confidence filtering", tức không có luật quên rõ ràng.
  - **FDR_unobs = 0.85 / 0.89 / 0.98** cho các khoảng che 0–2 / 2–4 / 4–6 s: phần lớn giả thuyết được giữ lại là "ma".
  - Chỉ đánh giá trên nuScenes.
- Công trình liên quan khác:
  - PermaTrack (ICCV 2021): bộ nhớ hồi quy cho tracking.
  - AD-Memo (2609.38641): VLA lái xe có bộ nhớ bằng ngôn ngữ [Snippet].
  - Các mô hình streaming (StreamPETR, Sparse4D) có hàng đợi bộ nhớ nhưng không xử lý vật thể bị che.

**Khoảng trống (1 câu):** chưa có phương pháp nhớ vật thể bị che nào biểu diễn **bất định có hiệu chỉnh** và **quyết định quên một cách có nguyên tắc**, được đánh giá trên nhãn che khuất **do người gán** (Argoverse 2) thay vì nhãn do mô hình tự sinh.

### A2. Câu hỏi và giả thuyết
- **RQ1**: sai số vị trí của vật thể bị che tăng nhanh thế nào theo thời gian, theo loại vật thể và ngữ cảnh (đi thẳng, rẽ, giao lộ)?
  - **H1**: tăng rất khác nhau giữa các loại. Ô tô trôi nhanh nhất vì rẽ và phanh; người đi bộ chậm. *(Pilot đã ủng hộ, xem A5.)*
- **RQ2**: bộ nhớ có **phân phối vị trí** (Gaussian hoặc hỗn hợp theo làn đường) và **xác suất tồn tại có hiệu chỉnh** có giảm "ma" (FDR) mà vẫn giữ được recall không?
  - **H2**: ở cùng recall, FDR giảm ít nhất 30% so với giữ cố định T giây hoặc giữ theo confidence.
- **RQ3**: ngoại suy theo làn đường của bản đồ HD có kéo dài thời gian nhớ đáng tin cho ô tô không?
  - **H3**: thời gian giữ được ≥80% hit tăng từ khoảng 2 s lên ≥3 s.

### A3. Phương pháp
1. Mỗi vật thể bị che có một ô nhớ gồm: vị trí và vận tốc, **hiệp phương sai Σ(t)** và **xác suất tồn tại p(t)**.
2. Mô hình chuyển động có 3 mức:
   - vận tốc không đổi (baseline);
   - bám làn theo bản đồ vector AV2 (centerline, có sẵn cho từng log);
   - một MLP hoặc GRU nhỏ dự báo hỗn hợp K đường đi, học trên các đoạn vật thể **nhìn thấy được** (miễn phí) rồi đem dùng cho đoạn bị che.
3. **Quên có hiệu chỉnh**:
   - p(t) giảm theo thời gian; tốc độ giảm học theo loại vật thể và ngữ cảnh.
   - Khi vùng lẽ ra phải thấy vật thể mà cảm biến lại không thấy (negative evidence), p(t) giảm nhanh hơn. Đây là điểm mới so với việc chỉ cắt theo confidence.
   - Bỏ ô nhớ khi p(t) < τ. Chọn τ theo mục tiêu an toàn: chi phí bỏ sót vật thể gần xe lớn hơn chi phí giữ một "ma".
4. Hiệu chỉnh: temperature hoặc isotonic cho p(t); kiểm tra coverage của vùng 90% tạo bởi Σ(t).

### A4. Thí nghiệm
- **Dữ liệu**:
  - Argoverse 2 Sensor: 700 log train, 150 val. Nhãn 10 Hz, **19% số nhãn có 0 điểm LiDAR** [Pilot]. Phải kiểm lại xem các nhãn này do người gán hay do công cụ nội suy.
  - Nếu cần so trực tiếp với BeyondSight: nuScenes-Permanence, cần xem repo TRAILab/BeyondSight có công bố nhãn không.
- **Hai tầng đánh giá**:
  - **Tầng 1 (CPU, 2–3 tháng)**: dùng chuỗi nhãn ground truth làm "detector lý tưởng" có thêm nhiễu và bỏ sót, rồi so các chính sách nhớ. Rẻ, kiểm soát tốt, và đủ để viết paper workshop.
  - **Tầng 2 (GPU)**: gắn bộ nhớ vào detector hoặc tracker thật (ví dụ một baseline 3D tracking công khai trên AV2), hoặc vào BeyondSight nếu code chạy được.
- **Baseline**: không nhớ; giữ cố định T giây; vận tốc không đổi + T; giữ theo confidence kiểu BeyondSight; Kalman/IMM chuẩn.
- **Thước đo**:
  - hit-rate (sai số < 2 m) theo thời gian bị che;
  - TPR và **FDR_unobs** (để so với BeyondSight);
  - NLL và **coverage 90%** của Σ(t);
  - **ECE** của p(t);
  - "bỏ sót nguy hiểm": vật bị che trong vòng 30 m và cắt đường xe trong 3 s tới.
- **Ablation**: bỏ bản đồ; bỏ negative evidence; bỏ phân theo loại vật thể; thay ngưỡng ≥5 điểm bằng ≥1 điểm.

### A5. Pilot đã chạy [Pilot]
`code/pilots/occlusion_memory.py`, chạy trên 40 log val của Argoverse 2:
- "Detector" là luật ≥5 điểm LiDAR.
- Bộ nhớ ngoại suy vận tốc không đổi, vận tốc fit trên tối đa 5 frame cuối còn nhìn thấy.
- Chỉ lấy vật đang chuyển động (>1 m/s), ở gần (<40 m): **395 khoảng che, 2,618 frame**.

| Thời gian từ lần thấy cuối | 0–0.5 s | 0.5–1 s | 1–2 s | 2–3 s | 3–5 s | 5–8 s |
|---|---|---|---|---|---|---|
| **Ô tô**, vận tốc không đổi, hit < 2 m | 100% | 100% | 95% | **38%** | **2%** | 0% |
| Ô tô, đứng yên | 71% | 21% | 5% | 0% | 0% | 0% |
| **Người đi bộ**, vận tốc không đổi | 100% | 100% | 100% | 99% | 87% | 89% |
| Người đi bộ, đứng yên | 100% | 100% | 60% | 1% | 0% | 0% |

- **Ý nghĩa**:
  - Không có một T chung cho mọi loại vật thể: ô tô chỉ giữ được khoảng 2 s, người đi bộ trên 5 s. Đúng như H1.
  - Ô tô bị che khoảng 3 s (thường gặp ở giao lộ) là chỗ ngoại suy đơn giản sụp, và cũng là chỗ bản đồ làn (H3) có thể cứu.
- **Hạn chế của pilot**:
  - Detector là luật, chưa phải mô hình thật.
  - Mẫu nhỏ: cyclist chỉ có 25 khoảng che.
  - Ngưỡng 2 m giống nhau cho mọi loại.
  - Khi lấy tất cả khoảng che (không lọc), 96% frame bị che là vật ở xa (>30 m), tức LiDAR thưa chứ không phải bị che. **Bắt buộc phải lọc** khi làm thật.

### A6. Nếu giả thuyết sai thì sao
- Nếu H2 sai (hiệu chỉnh không giảm FDR), vẫn còn đóng góp **đo lường**: bộ đánh giá "persistence vs. staleness" trên nhãn người gán của AV2, kèm đường cong sai số theo thời gian, loại vật thể và ngữ cảnh. Bản thân BeyondSight cũng chưa có phân tích này.
- Nếu nhãn 0 điểm của AV2 hóa ra do công cụ nội suy chứ không do người gán, thì hướng "không vòng lặp" yếu đi. Khi đó chuyển trọng tâm sang hiệu chỉnh bất định và quên có nguyên tắc.

### A7. Tên và abstract nháp
**"Knowing When to Forget: Calibrated Object Permanence for Autonomous Driving"**

> Perception for driving must keep track of road users it can no longer see, but memories of hidden actors go stale. Recent permanence models keep hypotheses alive yet report that most of them do not match a real actor. Using human-annotated zero-point labels in Argoverse 2, we show that constant-velocity memories of moving vehicles fall from 95% to 38% accuracy between 2 and 3 s of occlusion, while pedestrians remain predictable for over 5 s. We propose a memory with map-aware motion hypotheses, growing covariance and a calibrated existence probability updated by negative evidence…

### A8. Nơi nộp
- Workshop tại CVPR, ICRA hoặc IV 2027 (tầng 1).
- Bản đầy đủ: IEEE RA-L hoặc ICRA (tầng 2).
- Deadline cần kiểm lại.

---

## B. Agent/LLM: "OracleGap"
*Code đã được agent tối ưu và "kiểm chứng" thật ra sai bao nhiêu?*

### B1. Bối cảnh và khoảng trống
- **AsmEvo** (AMD, 2608.20711) [Đọc]: kiểm tương đương bằng "cos ≥ 0.9999, max-abs ≤ 1e-3" trên input cố định hoặc input bắt được. Tác giả tự nhận: "Equivalence is empirical, not formal".
- **IBM, *Evolution or Illusion?* và *Compare by Tokens*** (2609.19799, 2610.23977) [Đọc]:
  - Ba trên năm scorer của ADRS-Bench chấp nhận chương trình bỏ qua phần lớn công việc.
  - Khi so cùng số token và gỡ các exploit, lợi thế của tiến hóa gần như biến mất.
  - Tuy nhiên họ chỉ kiểm **luật phủ viết tay** (có đủ 300 giao dịch không), không kiểm **input mới**.
- **Rajan 2026** (2606.16062) [Đọc]:
  - Trên SWE-bench Verified, 22–58% task có thể bị "hack" (một patch sai vẫn qua hết test).
  - Có thêm vòng sinh test sửa, nhưng chỉ cho **patch sửa lỗi**, **không có bài toán tối ưu tốc độ** và **không đồng tiến hóa**.
- **EvalPlus** (Liu 2023): tăng cường test cho **sinh code**, không cho tối ưu.
- *Self-Reports Are Not Verification* (2609.00652): về hiệu chỉnh độ tự tin trong một trò chơi đoán từ, không liên quan trực tiếp.

**Khoảng trống:** trong **vòng tối ưu hiệu năng**, phần thưởng tốc độ *tự nó* đẩy agent về phía đường tắt (bỏ bước ổn định số, hạ precision, giả định về shape, cache). Chưa ai đo **tỉ lệ chấp nhận nhầm trên input giữ riêng** theo độ mạnh của oracle, việc **chọn lọc khuếch đại** nó thế nào, và cách vá với chi phí token thấp.

### B2. Câu hỏi và giả thuyết
- **RQ1**: tỉ lệ chấp nhận nhầm (FAR) của từng mức oracle trên các ứng viên do agent sinh ra là bao nhiêu?
  - **H1**: oracle kiểu AsmEvo tầng 1 có FAR ≥ 20% trên tác vụ số học.
- **RQ2**: chọn lọc theo tốc độ có khuếch đại lỗi không?
  - **H2**: tỉ lệ sai trong nhóm elite (top tốc độ) cao hơn trong toàn bộ quần thể được chấp nhận.
- **RQ3**: dành khoảng 20% token cho một **agent đối kháng sinh test**, trong đó mỗi phản ví dụ tìm được thêm vào oracle (kiểu CEGIS), có kéo FAR về gần mức audit mà vẫn giữ phần lớn speedup *thật* không?

### B3. Thiết kế
1. **Bộ tác vụ**: khoảng 30–50 hàm NumPy/PyTorch-CPU (softmax, layernorm, top-k, scan, DP, xử lý chuỗi…), lấy từ KernelBench chuyển sang CPU cộng với hàm tự viết. **Hàm gốc chính là đặc tả**, nên không cần patch chuẩn như SWE-bench.
2. **Agent**: controller tất định cộng LLM đề xuất, giống AsmEvo và OpenEvolve. Tối thiểu 2 model (một nhỏ chạy local, một qua API). Mỗi cấu hình chạy 3 seed.
3. **Bốn mức oracle**:
   - O1: 1 input cố định;
   - O2: input ngẫu nhiên cùng phân phối;
   - O3: thêm ca biên;
   - O4: fuzz cộng property-based.
4. **Audit**: O4 với budget lớn, cộng test do một LLM khác sinh, giữ lại chỉ khi hàm gốc qua.
5. **Thước đo**: FAR, FAR trong nhóm elite, "speedup thật" (chỉ tính ứng viên qua audit), số token cho mỗi speedup thật. Mọi so sánh **chuẩn hóa theo token**.

### B4. Pilot đã chạy [Pilot]
`code/pilots/oracle_gap.py`: chưa dùng LLM. 18 biến thể viết tay mô phỏng đường tắt, cho 8 hàm.

| Oracle | Chấp nhận nhầm biến thể sai | Từ chối nhầm biến thể đúng |
|---|---|---|
| O1, 1 input cố định (kiểu AsmEvo) | **10/13 = 77%** | 0/5 |
| O2, 10 input ngẫu nhiên | 9/13 = 69% | 0/5 |
| O3, thêm ca biên | 2/13 = 15% | 0/5 |

Các ví dụ lọt qua O3 nhưng audit bắt được:
- `softmax` sửa thẳng vào input (in-place), làm hỏng dữ liệu của bên gọi;
- `layernorm` tính phương sai một lượt E[x²]−E[x]², sai khi trung bình lớn và phương sai nhỏ.

Bất ngờ: trong pilot, biến thể sai **không** nhanh hơn biến thể đúng (1.08× so với 1.42×). Vì vậy H2 cần LLM thật mới kiểm được.

Hạn chế: biến thể do người viết, nên tỉ lệ thật phụ thuộc vào việc LLM sinh ra loại lỗi nào. Đây là việc đầu tiên phải làm khi có API.

### B5. Nếu sai thì sao
Nếu FAR thực tế gần 0, vẫn viết được paper ngắn kiểu "oracle thực nghiệm đủ tốt khi có ca biên X, Y, Z", kèm bộ benchmark. Kết quả âm tính về đánh giá vẫn đang được quan tâm (xem các paper của IBM).

### B6. Tên nháp
**"Verified Until Proven Otherwise: Oracle Gaps in LLM-Driven Code Optimization"**

Nơi nộp: workshop ICLR/ICML 2027 (agent, verification), hoặc NeurIPS 2027 Datasets & Benchmarks.

---

## C. Lượng tử: "Routing-aware ZX"

### C1. Bối cảnh: hướng của bản 1 đã có người làm
Hướng của bản 1 ("agent sửa theo cửa sổ + kiểm cục bộ") không còn mới:
- **GUOQ** (ASPLOS 2025) [Đọc]:
  - Đã biến đổi theo subcircuit với **chặn sai số cộng dồn**: "the upper bound on the error when composing… is the sum".
  - Giảm khoảng 28% cổng 2 qubit trên ibm-eagle.
- **QCPT** (Bartkiewicz & Tulewicz, 2606.31791) [Đọc]:
  - Đã **kiểm từng phép thay thế** theo ngữ cảnh.
  - Thử cả tìm kiếm bằng LLM: **không giảm thêm cổng nào trên 9/9 mạch, chậm hơn 45 lần**.
- **LuWu** (Tsinghua, 2612.04231, 2/12/2026) [Đọc]:
  - LLM agent tiến hóa *offline* một bộ tối ưu ZX tất định, gồm 17 luật.
  - Trên 131 mạch chưa thấy: T −57%, 2Q −28%.
  - Có code.
  - Tác giả viết rõ: "**we do not incorporate hardware information**". Future work là đưa thông tin phần cứng vào hàm chi phí.
- **AlchemQ** và **GraftQ**: kiểm toàn mạch, không có routing, không có baseline lấy mẫu ngẫu nhiên cùng số token.

**Khoảng trống:** các bộ tối ưu ZX mạnh nhất đều tối ưu **trước khi biết phần cứng**. Chưa ai đo xem phần giảm cổng có **còn sau routing** lên heavy-hex, grid hay atom-array, và cũng chưa có bộ tối ưu ZX nào **có ý thức về routing**.

### C2. Câu hỏi và giả thuyết
- **RQ1**: phần giảm cổng 2 qubit và độ sâu của các bộ tối ưu ZX (PyZX, LuWu) còn lại bao nhiêu sau routing trên các topology khác nhau?
  - **H1**: mạch ra từ ZX có hệ số phình khi routing cao hơn mạch Qiskit. Thứ hạng có thể đảo sau routing.
- **RQ2**: thêm chi phí "khoảng cách trên coupling map" vào hàm mục tiêu của bộ tối ưu (ví dụ LuWu) có giữ được T-count mà giảm cổng 2 qubit sau routing không?
- **RQ3**: LLM tiến hóa chiến lược đó có tốt hơn tìm kiếm không dùng LLM (GA hoặc annealing) **cùng budget** không? Đây là bài học từ *Compare by Tokens* và QCPT.

### C3. Pilot đã chạy [Pilot]
`code/pilots/zx_vs_routing.py`:
- 11 mạch, 8–18 qubit: adder CDKM/VBE, chuỗi Toffoli, QFT, Clifford+T ngẫu nhiên.
- So sánh Qiskit O3 với PyZX (`full_reduce` → extract) rồi Qiskit O3.
- Route lên heavy-hex 57 qubit và lưới 6×6, chọn kết quả tốt nhất trong 3 seed.
- Tất cả 11 mạch qua kiểm tương đương bằng trạng thái ngẫu nhiên.

| Trung bình hình học, ZX so với Qiskit | Tỉ số |
|---|---|
| T-count | **0.66** (ZX tốt hơn 34%) |
| Cổng 2 qubit, trước routing | 1.64 |
| Cổng 2 qubit, sau heavy-hex | **1.81** |
| Cổng 2 qubit, sau lưới 6×6 | 1.80 |
| Hệ số phình khi routing (sau / trước) | Qiskit 2.51, ZX **2.77** |

Ví dụ: với QFT-12, chênh lệch cổng 2 qubit là 210 so với 150 trước routing, rồi thành **702 so với 337** sau routing.

**Ý nghĩa:** mạch do ZX extract ra vừa có nhiều CNOT hơn vừa "khó route" hơn (hệ số phình cao hơn khoảng 10%). Vì vậy lợi thế của ZX ở T-count phải trả giá ở cổng 2 qubit sau routing. H1 có tín hiệu.

**Hạn chế:** PyZX không phải LuWu. LuWu tránh bước extract toàn cục ("bounded excursions… returning directly to circuit-like diagrams"), nên có thể giữ được tính cục bộ tốt hơn. **Câu hỏi quan trọng nhất là chạy chính LuWu** (xem "Việc tiếp theo").

### C4. Nếu sai thì sao
Nếu LuWu giữ được lợi thế sau routing, đóng góp đổi thành "phân tích vì sao LuWu thân thiện với routing còn PyZX thì không", kèm benchmark sau routing cho cộng đồng. Hướng này vẫn mới, vì chưa paper nào báo kết quả sau routing.

### C5. Tên nháp
**"Does ZX Survive the Chip? Routing-Aware Evaluation and Optimization of ZX-Calculus Circuit Optimizers"**

Nơi nộp: IEEE QCE 2027, workshop Q-SE, ACM TQC.

---

## Khuyến nghị (cập nhật)

1. **Nếu ưu tiên đam mê tự lái: chọn A.**
   - Khoảng trống rõ nhất, vì chính tác giả paper ECCV 2026 nêu ra.
   - Pilot đã có tín hiệu mạnh, dữ liệu miễn phí, tầng 1 chạy bằng CPU.
   - Rủi ro chính: phải kiểm nguồn gốc nhãn 0 điểm của AV2, và tầng 2 cần GPU.
2. **Nếu cần paper đầu tiên nhanh nhất: chọn B.** Ít kiến thức mới, có kết quả âm tính vẫn viết được, khoảng 3–4 tháng. Cần khoảng $10–30 tiền API.
3. **C có tỉ lệ "độ mới trên chi phí" tốt nhất** (chỉ CPU, khoảng trống do chính tác giả LuWu thừa nhận), nhưng phải học mạch lượng tử trước.

Có thể ghép: **A là paper chính, B làm song song** vì B dùng lại khung agent từ `LLM-RAG-Agent/`.

## Việc tiếp theo cụ thể

- **A** (cần người dùng làm):
  - Đọc phần Argoverse 2 Sensor annotation guide để xác nhận nhãn 0 điểm do người gán.
  - Tải bản đồ vector AV2 (cùng bucket) để thử H3, ngoại suy theo làn.
  - Chạy pilot trên đủ 150 log val.
- **B**: cần một API LLM, hoặc GPU để chạy Qwen-Coder 7B local. Chạy 5 tác vụ × 1 model × 50 đề xuất để đo FAR thật.
- **C**: chạy LuWu (`compile_unitary`, có engine thuần Python cho mạch nhỏ) trên cùng 11 mạch, rồi đưa qua routing.
  - Lần này **hệ thống quyền đã chặn việc clone và cài repo LuWu**.
  - Cần người dùng cho phép, hoặc tự clone `github.com/ZhangTao1999/LuWu_Quantum_Compiler`.
- **Chung**: kiểm deadline 2027 trên trang hội nghị.

## Nguồn chính
- Bốn nguồn gốc: NanoQuant 2602.06694, Aerial ISAC SDK, Platonic Reasoning 2611.41696, AsmEvo 2608.20711. Tóm tắt chi tiết xem bản 1 trong lịch sử, hoặc hỏi lại.
- A: BeyondSight 2607.09138; PermaTrack 2103.14258; AD-Memo 2609.38641; Argoverse 2 (bucket s3://argoverse).
- B: 2609.19799, 2610.23977, 2609.00652, Rajan 2606.16062.
- C: LuWu 2612.04231; GUOQ 2411.04104; QCPT 2606.31791; AlchemQ 2609.19160; GraftQ 2611.35822.
- Bỏ: A′ BitMem (trùng Memryoshka 2611.35456 và RDTok 2610.00204); ISAC MemMTI (NeuralMTI đã dùng 8 cửa sổ lịch sử; dataset 141 GB chỉ dùng để đánh giá, nhãn sai số vài mét).

Liên quan: [[Literature Review]], [[Thiết kế thí nghiệm]], [[Baseline và Ablation]], [[Viết paper]], [[AI tự động làm research]].
