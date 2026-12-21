# BeliefMem_AD · Bộ nhớ niềm tin cho vật bị che trong xe tự hành

**Tác giả và người đóng góp duy nhất: [linhxm](https://github.com/linhxm).**

Dự án nghiên cứu cách xe tự hành "nhớ" người và xe đang bị che khuất. Dữ liệu là nuScenes với detection thật của CenterPoint. Dự án gồm:

- một bộ lọc niềm tin có cấu trúc (BeliefMem);
- phiên bản quét song song của bộ lọc đó;
- một chuỗi phép đo "khoảng cải thiện còn lại", cho biết giới hạn của bài toán nằm ở thông tin chứ không ở kiến trúc.

Bản thảo paper (chuẩn IEEE) nằm ở [`paper/`](paper/).

## Đóng góp

1. **BeliefMem (v005–v006).**
   - **Mô hình:** bộ lọc Bernoulli kết hợp IMM 3 chế độ (đứng yên, chạy đều, cơ động). Mọi tham số (chuyển chế độ, P_S, P_D, nhiễu) do một mạng nhỏ dự đoán theo ngữ cảnh.
   - **Kết quả trên nuScenes val** (150 cảnh, 3 seed, các frame bị che ≥ 1 s), so với GRU, Transformer, Mamba:
     - sai số vị trí 1,33 m, so với 1,62 m;
     - NLL 1,98, so với 3,04–3,27;
     - ít tham số hơn 5–6 lần.
   - **Kiểm chứng thêm:** ablation, huấn luyện một thành phố rồi thử ở thành phố kia, huấn luyện với 10–100% dữ liệu, detection bị làm xấu.
2. **Bộ lọc quét song song (v007).**
   - **Nguyên lý:** mọi tham số chỉ phụ thuộc đầu vào và Δt. Khi đó Kalman theo từng chế độ và HMM tồn tại × chế độ trở thành phép quét kết hợp (associative scan), cho kết quả chính xác như bản tuần tự.
   - **Chi phí:**
     - huấn luyện song song độ sâu O(log T);
     - chạy trực tuyến O(1) mỗi bước, 6–9 µs mỗi track mỗi frame;
     - khoảng 9 nghìn phép nhân-cộng mỗi bước, so với khoảng 50 nghìn của GRU.
   - **Đầu ra tồn tại:** tách thành P(tồn tại) × P(trong vùng quan tâm), cộng một đầu phần dư.
   - **Baseline mạnh:** GRU-D, RKN, GRU-MDN.
3. **Phân tích khoảng cải thiện (v007–v008).** Phép đo oracle cho từng nguồn thông tin:
   - bản đồ vùng lái được, làn đường, dòng xe xung quanh;
   - vùng trống dò tia từ LiDAR thô;
   - nuScenes-Permanence với tracker thật;
   - LiDAR thô tại vị trí track đang được giữ;
   - độ trễ V2X;
   - đối chứng mô hình chuyển động trên DanceTrack và SportsMOT.

   Kết luận: sai số còn lại bị chặn bởi thông tin mà cảm biến của chính xe không có, không phải bởi kiến trúc.
4. **Quy trình và bộ công cụ sàng lọc** ([`screening/`](screening/)): đo trần trước khi xây mô hình, tiêu chí đặt trước, kết quả âm được ghi đầy đủ.

## Kết quả chính (nuScenes val, frame bị che ≥ 1 s, trung bình 3 seed)

| Mô hình | Tham số | ADE [m] ↓ | NLL ↓ | cov90 | AUROC tồn tại ↑ |
|---|---|---|---|---|---|
| KF-Decay | 24 | 2,084 | 4,099 | 0,911 | 0,774 |
| IMM-Bern | 9.190 | 1,468 | 2,276 | 0,885 | 0,774 |
| GRU | 51.270 | 1,623 | 3,042 | 0,864 | 0,939 |
| Transformer | 68.294 | 1,622 | 3,227 | 0,854 | 0,938 |
| Mamba | 66.184 | 1,629 | 3,270 | 0,886 | 0,936 |
| GRU-D | 26.832 | 1,623 | 2,985 | 0,870 | 0,937 |
| RKN | 14.462 | 1,624 | 3,222 | 0,885 | 0,932 |
| GRU-MDN | 52.115 | 1,633 | 2,477 | 0,897 | **0,941** |
| **BeliefMem** | 10.969 | **1,328** | **1,983** | 0,941 | 0,933 |
| **Scan-BeliefMem** (SCRX) | 9.690 | 1,333 | 2,044 | 0,947 | 0,939 |

So với GRU-MDN (baseline hiệu chỉnh mạnh nhất), bản quét song song:
- giảm ADE 0,30 m và NLL 0,43, đều có ý nghĩa (CI 95% bootstrap theo cảnh);
- có AUROC tồn tại ngang các mô hình học sâu.

Bảng đầy đủ kèm CI: [`paper/tables.md`](paper/tables.md), `docs/v006.md`, `docs/v007.md` (bước 22).

## Các version và nhánh

| Nhánh | Nội dung | Tài liệu |
|---|---|---|
| `v001` | BGM: bộ nhớ Bernoulli–Gauss trên Argoverse 2 với detector mô phỏng | `docs/v001.md` |
| `v002-v005` | Tracking không oracle, chuyển sang nuScenes với CenterPoint, cắm vào Poly-MOT, phân tích thất bại, thiết kế BeliefMem | `docs/v002.md` … `docs/v005.md` |
| `v006` | Thực nghiệm paper của BeliefMem: 3 seed, ablation, một thành phố, hiệu quả dữ liệu, độ bền | `docs/v006.md` |
| `v007` | Bộ lọc quét song song, đầu ra tồn tại theo ROI, baseline GRU-D / RKN / GRU-MDN, sàng lọc trên nuScenes | `docs/v007.md` |
| `v008` | Sàng lọc trên DanceTrack / SportsMOT, kết hợp danh tính theo likelihood, khả thi của trí nhớ ở tầng cảm biến | `docs/v008.md` |
| `main` | Bản cuối: mọi version, kết quả val của v007, paper, đúc kết kinh nghiệm | `docs/lessons.md` |
| `history` | Lịch sử chi tiết v001–v004 (giữ nguyên) | |

## Cấu trúc

```
src/bgm/        mô hình: beliefmem.py (BeliefMem và các biến thể quét được), scan.py (quét Kalman / HMM),
                scanmem.py (forward bằng quét), fast.py (suy luận numba), models.py (baseline), train.py, evaluate.py, nusc.py
scripts/        run.py (huấn luyện + chấm), launch_paper.sh (bộ thực nghiệm v006), analyze.py, robustness.py,
                paper_tables.py (bảng của paper), nusc_prepare.py (chuẩn bị dữ liệu nuScenes)
screening/      các phép đo khoảng cải thiện (nuscenes/, permanence/, mot/)
tests/          test_core.py, test_scan.py (quét khớp bản tuần tự, cả gradient)
docs/           nhật ký và kết quả từng version (v001 … v008); lessons.md: đúc kết kinh nghiệm cả dự án
paper/          bản thảo IEEE (main.tex, refs.bib)
runs/           cấu hình, log huấn luyện, báo cáo (record và checkpoint không đưa lên git)
```

## Chạy lại

```sh
python -m venv .venv && .venv/Scripts/pip install torch numpy scipy scikit-learn numba pandas pillow
python scripts/nusc_prepare.py                        # cần nuScenes v1.0-trainval (metadata) và detection CenterPoint
python scripts/run.py --tag main --models GRU BeliefMem --seeds 0 1 2
python scripts/run.py --tag v007_val --models BeliefMem-SCRX GRU-MDN --seeds 0 1 2
python scripts/paper_tables.py --ref BeliefMem-SCRX > paper/tables.md
python -m pytest -q tests
```

## Dữ liệu và giấy phép

Repo **không** chứa dữ liệu, kể cả dữ liệu dẫn xuất (record, cache, danh sách cảnh, GT, output của tracker):

- nuScenes: CC BY-NC-SA 4.0, không phát lại;
- Argoverse 2: CC BY-NC-SA 4.0;
- DanceTrack: CC BY 4.0, chỉ dùng cho nghiên cứu phi thương mại;
- SportsMOT: CC BY-NC 4.0.

Phải tải trực tiếp từ nguồn gốc.
