Apply `_core.md`. Nếu có domain addendum (`read-paper.<domain>.md`), áp dụng thêm addendum đó.

Hãy note paper theo một format cố định, ngắn gọn về cách diễn đạt nhưng không lược bỏ nội dung quan trọng.

# Mục tiêu
- Hiểu nhanh paper làm gì.
- Nắm được mechanism chính.
- Biết evidence, assumption, limitation và mức độ support của từng claim.
- Biết kết quả có thể bị giải thích bởi shortcut, leakage hay đặc thù benchmark không.
- Dễ so sánh nhiều paper; dễ tìm lại; dễ cài lại (reproduce).
- Biết paper dùng được gì cho dự án của mình.
- Không biến note thành một bản tóm tắt dài dòng.

# Nguyên tắc
- Ngắn = diễn đạt cô đọng, không phải bỏ bớt nội dung quan trọng.
- Ưu tiên keyword, phrase ngắn, pipeline, equation và bullet súc tích.
- Chỉ giải thích dài khi cần để hiểu đúng problem, mechanism hoặc một result quan trọng.
- Mỗi ý quan trọng phải ghi vị trí: section + page; thêm figure/table nếu liên quan.
- Dùng evidence labels và mức ✔ ◐ ○ trong `_core.md`. Thêm cho paper:
  - `[Observed failure]` limitation/failure được quan sát trong experiment;
  - `[Not reported]` paper không cung cấp thông tin quan trọng;
  - `[Not evaluated]` paper không đánh giá khía cạnh đó.
- Không suy rộng claim vượt phạm vi evidence.

# Quy tắc cho mọi con số
Mỗi con số phải kèm setting:
`value (dataset | split | condition | metric + level | threshold | seeds | location)`

- `condition`: điều kiện ảnh hưởng kết quả (preprocessing, nén, nhiễu, domain…), ghi `—` nếu không có.
- `level`: đơn vị tính metric (sample, instance, sequence, segment…).

Ví dụ:
`<value> Acc (<dataset> | val | center-crop 224 | top-1, image-level | — | 3 seeds | Tab.2 p.6)`

- Không đặt hai số khác setting cạnh nhau như thể so sánh được. Nếu buộc phải đặt, ghi rõ khác ở đâu.
- Phân biệt số authors tự đo với số do paper khác đo lại.
- Có CI hoặc std theo seed thì ghi; không có thì ghi `[Not reported variance]`.

# Format note

## 0. Identity
`Title | Year | Venue | Paper type | Task | Modality`

Thêm domain-specific fields theo addendum nếu có.
Thêm Code / Checkpoint / Dataset / License nếu có và đáng lưu.

## 1. Problem & Core Idea
Ghi ngắn gọn nhưng đủ:
- problem;
- input;
- output (dạng và độ phân giải của output: một giá trị, theo phần tử, theo segment, nhiều đầu ra?);
- mục tiêu;
- core idea;
- điểm khác biệt chính so với prior approach nếu paper nêu rõ;
- method thực sự trả lời câu hỏi nào, và có gộp nhiều câu hỏi vào một output không.

## 2. Mechanism
Đây là phần trọng tâm.

Đầu tiên viết pipeline:
`input → representation → processing → output`

Sau đó mô tả đầy đủ các thành phần quan trọng của method, nhưng diễn đạt cô đọng.

Tùy paper, cần bao phủ khi có:
- input preprocessing (sampling, resolution, crop, normalization, tokenization…);
- intermediate representation;
- feature extraction (encoder nào, đóng băng hay fine-tune, lớp nào);
- architecture/module;
- information flow giữa các module (đầu ra nào đọc luồng nào);
- fusion / synthesis;
- training objective/loss (viết equation và trọng số);
- temporal / spatial / structural modeling;
- head (classification, regression, localization, generation…);
- aggregation từ đơn vị nhỏ lên đơn vị lớn (pooling);
- decision rule và ngưỡng;
- output generation;
- số tham số học được, compute.

Với mỗi module quan trọng, ghi:
`Input → Operation → Output → Role`

Không chỉ liệt kê tên module.

## 3. Key Assumptions
Liệt kê đầy đủ các assumption quan trọng, mỗi assumption một phrase hoặc một câu ngắn.

Phân biệt `[Explicit]` và `[Implicit]`.

Chú ý các loại assumption ngầm hay gặp:
- tín hiệu method dựa vào luôn tương quan với target;
- phân phối dữ liệu train/test giống nhau (ngôn ngữ, nguồn, thiết bị, thời gian);
- nhiễu/perturbation giả lập tương đương nhiễu thật;
- label đúng và nhất quán;
- proxy (metric, resolution, độ dài…) đại diện cho đại lượng thật cần đo.

## 4. Data / Split / Evaluation Setup
Ghi ngắn gọn:
- data source/dataset;
- size;
- train/val/test;
- split strategy (theo entity, theo nguồn, hay theo sample);
- số entity (người, nguồn, domain…);
- language / domain;
- cách tạo label hoặc tạo dữ liệu (generator, annotation);
- post-processing (và có áp đồng đều cho mọi class không);
- seen/unseen condition;
- cross-dataset / cross-domain nếu có;
- ngưỡng và hyperparameter được chọn trên tập nào.

Không bỏ các chi tiết có thể gây leakage, shortcut hoặc ảnh hưởng interpretation.

## 4b. Shortcut / Leakage Risk
- Tín hiệu không liên quan tới target nào có thể giải thích kết quả (chất lượng, độ dài, nguồn, metadata, artifact của pipeline tạo dữ liệu…)?
- Các class có cùng quy trình thu thập và hậu xử lý không?
- Paper có kiểm không, kiểm thế nào? Không kiểm → `[Not reported]`.
- Có trùng entity, nguồn hay sample giữa train và test không?
- Có dùng test trong quá trình thiết kế hoặc chọn ngưỡng không?

## 4c. Benchmark Gaps
- Loại hard negative nào không có?
- Loại hard positive nào không có (biến thể nhỏ, một phần, chưa gặp)?
- Điều kiện thực tế nào không có (nhiễu thật, domain khác, ngôn ngữ khác)?
- Dự đoán method sẽ hỏng thế nào khi gặp loại đó: `[Hypothesis]` + cách kiểm.

## 5. Baselines / Comparisons
Ghi:
- baseline chính;
- mỗi comparison nhằm kiểm tra điều gì;
- comparison có đổi đúng một yếu tố không; nếu đổi nhiều yếu tố, ghi rõ;
- có fair không: cùng data, cùng feature, cùng preprocessing, cùng augmentation, cùng lượng tuning, cùng compute?
- baseline do authors cài lại hay dùng số từ paper gốc; nếu cài lại, có đối chiếu với code gốc không;
- có baseline đơn giản mà mạnh không (ví dụ late fusion, linear probe, heuristic).

## 6. Metrics
Liệt kê metric quan trọng, ghi ngắn:
`metric → thực sự đo cái gì`

Ghi rõ:
- metric threshold-free (AUC, AP) hay operating point (accuracy, F1, EER, TPR@FPR…);
- ngưỡng chọn ở đâu: trên val, cố định, hay chọn trên test;
- level của metric và cách aggregate;
- metric có phụ thuộc tỉ lệ class trong test không;
- metric có phù hợp với cách tạo dữ liệu và với outcome authors diễn giải không.

Chỉ giải thích thêm khi metric không trực tiếp phản ánh outcome mà authors diễn giải.

## 7. Main Evidence / Results
Không bỏ các result quan trọng. Mọi số theo quy tắc tag setting.

Mỗi finding cô đọng theo dạng:
`Experiment → Observation → Supports`

Nếu cần:
`Does not establish → ...`

Ưu tiên những result ảnh hưởng đến:
- effectiveness;
- mechanism;
- ablation;
- generalization;
- robustness;
- operating point;
- validity của claim.

Ghi phân rã kết quả nếu có (theo loại sample, subgroup, seen/unseen…). Ghi rõ lợi ích nằm ở đâu và chỗ nào kém đi.

## 8. Ablation
Ghi tất cả ablation có ý nghĩa đối với core method:
`Factor changed → effect (kèm setting, số seed)`

Phân biệt:
- retrain không có thành phần;
- tắt thành phần lúc test (knockout): chỉ cho biết mô hình dựa vào đâu, không cho biết retrain đạt bao nhiêu;
- ablation phá prior (xáo trộn, thay ngẫu nhiên) cho các prior "hợp lý".

Nêu confounder hoặc interpretation issue nếu có: đổi nhiều yếu tố cùng lúc, 1 seed, khác chi phí train.

## 9. Generalization
Ghi rõ paper đã test loại nào:
- unseen sample;
- cross-entity (người, nguồn…);
- cross-language;
- cross-dataset (có retrain/hiệu chỉnh ngưỡng không);
- cross-generator / cross-source;
- cross-domain.

Ghi mức giảm so với in-domain. Ghi pretrained component có thể đã thấy dữ liệu test không.

Không dùng từ "generalize tốt" nếu experiment chỉ chứng minh một phạm vi hẹp hơn.

## 10. Robustness
Ghi các robustness test nếu có (nhiễu, nén, resize, occlusion, distribution shift, adversarial, các perturbation khác).

Với mỗi test, ghi:
- nhiễu thật hay giả lập;
- train có thấy loại nhiễu đó không;
- có tách riêng từng yếu tố không;
- ngưỡng có giữ nguyên khi nhiễu không; error rate thay đổi thế nào.

Nếu không test: `[Not evaluated]`.

## 11. Limitations / Failure Cases
Không bỏ failure mode quan trọng.

Phân biệt:
- `[Observed failure]`
- `[Author-stated limitation]`
- `[Our suspected limitation]`

Ưu tiên limitation ảnh hưởng đến:
- applicability;
- validity;
- generalization;
- robustness;
- mechanism;
- hậu quả khi dùng thực tế (false positive/negative có hại gì).

## 12. Claim Strength
Với các claim chính:
`Claim → Evidence → Assessment`

Dùng:
- `[Supported]`
- `[Partially supported]`
- `[Weakly supported]`
- `[Not tested]`
- `[Unclear]`

Ghi ngắn lý do. Hạ mức khi:
- chỉ 1 seed hoặc không có CI;
- test từng dùng trong thiết kế;
- comparison đổi nhiều yếu tố;
- kết quả có thể giải thích bằng shortcut chưa kiểm;
- số dựa trên ngưỡng chọn ở test.

## 13. Reusable Ideas
Không lược bớt các idea thực sự có giá trị tái sử dụng.

Có thể gồm:
- representation;
- decomposition (tách câu hỏi, tách luồng);
- architecture idea;
- temporal/spatial modeling;
- loss/objective;
- training trick;
- experimental control (mẫu đối chứng, mô hình đối chứng đổi một yếu tố);
- evaluation design;
- failure-analysis method;
- research question.

Mỗi idea 1-2 câu ngắn giải thích vì sao đáng giữ.

## 14. Figures / Tables to Save
Đề xuất tất cả figure/table có giá trị tra cứu cao, không lưu hình chỉ vì đẹp.

Format:
`Fig./Table X — p.Y — MUST/useful — nội dung cần nhớ`

Ưu tiên:
- full pipeline;
- architecture;
- representation;
- important ablation;
- key comparison;
- failure cases;
- visualization giúp hiểu mechanism;
- bảng số dùng để đối chiếu khi cài lại.

## 15. Reproducibility
- Code / checkpoint công khai? Link, phiên bản, license.
- Chi tiết cần để cài lại: preprocessing, siêu tham số, số epoch, batch, optimizer, phần cứng, thời gian train.
- Chi tiết thiếu: `[Not reported]`.
- Số cần dùng để đối chiếu bản cài lại (bảng, trang).
- Rủi ro khi cài: phiên bản thư viện, custom op, phụ thuộc đặc biệt.

## 16. Liên Hệ Với Dự Án Của Mình
- Vai trò: baseline / thành phần / ý tưởng / không dùng. Lý do.
- Dự đoán hành vi trên dữ liệu của mình: `[Hypothesis]` + cách kiểm.
- Điều cần sửa nếu dùng (domain, ngôn ngữ, chất lượng dữ liệu, loại hard negative…).
- Câu hỏi mở cần thí nghiệm.

# Cách viết
- Giữ đầy đủ information quan trọng.
- Nén bằng wording, không nén bằng cách bỏ nội dung.
- Tránh prose dài khi một pipeline, equation, keyword hoặc bullet truyền tải được cùng lượng thông tin.
- Một phần có nhiều nội dung quan trọng thì cứ ghi đủ, không ép số bullet.
- Hai phần thường cần giải thích nhiều nhất là `Problem & Core Idea` và `Mechanism`. Các phần khác cũng phải đầy đủ nếu evidence của paper yêu cầu.
- Trước khi kết thúc, tự kiểm:
  1. mọi số đã có tag setting chưa;
  2. đã phân biệt claim và evidence chưa;
  3. đã ghi `[Not reported]` cho chỗ thiếu chưa;
  4. có câu nào nói vượt evidence không.
