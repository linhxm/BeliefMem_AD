# BeliefMem_AD

Đề tài: bộ nhớ niềm tin Bernoulli-Gaussian (BGM) để nhớ vật thể bị che trong xe tự lái. File này chứa quy tắc ổn định; trạng thái hiện tại nằm ở `HANDOFF.md`.

## Đọc trước khi làm
1. `HANDOFF.md`: đang ở đâu, việc tiếp theo.
2. File version đang mở (`docs/v002.md`), rồi `docs/v001.md` khi cần số liệu hoặc lý thuyết gốc.

## Làm việc với người dùng
- Trả lời bằng tiếng Việt, kể cả bản tổng kết.
- Người dùng đóng vai giáo sư giao bài: muốn nghiên cứu thật (lý thuyết, kiến trúc, code, thí nghiệm), không dừng ở việc chỉ ra khoảng trống. Mốc tham chiếu là `D:\COMP\RESEARCH\Deepfake_VN`; đề tài này phải vượt xa mốc đó.
- Mỗi version là một file `docs/vXXX.md`. Phần nào nhỏ thì gộp thành giai đoạn của cùng version, không tách version mới.
- Ghi giả thuyết và tiêu chí quyết định vào file version **trước** khi chạy. Báo kết quả kèm CI 95% (bootstrap theo log), báo đủ kết quả âm, không nói quá: một kết luận từng phải rút lại khi có CI.
- Nhãn độ tin cậy số liệu: ● đo/đọc trực tiếp, ○ ước lượng, ◐ lấy từ tóm tắt paper khác. Bộ quy tắc prompt của người dùng nằm ở `.prompt/` (`_core.md`).

## Máy và giới hạn
- 7,8 GB RAM, không GPU. Tối đa 2 tiến trình train song song; chỉ 1 khi VS Code mở (VS Code chiếm khoảng 2,3 GB). Dùng `--threads 6` khi chạy 2 tiến trình, `--threads 12` khi chạy 1.
- `slim()` trong `data.py` (64 vật cản gần nhất trong 60 m, X float16) là bắt buộc để vừa RAM. Không bỏ.
- CPU i7-11800H (8 nhân / 16 luồng).
- `.venv` là Python 3.14 (`include-system-site-packages = true`, torch 2.12.1+cpu lấy từ Python hệ thống). av2-api trên 3.14 chỉ có bản 0.2.1, không có bộ chấm tracking.
- Anaconda ở `D:\anaconda3` (conda 25.11.1, không có trong PATH; gọi `D:/anaconda3/Scripts/conda.exe`). Được phép dùng khi cần Python khác. Các env `vn-av-df`, `vn-avhubert-lm` thuộc dự án khác: không đụng vào.

## Bẫy đã gặp
- `build_split` nạp cache theo tên file. Đổi tập log (thêm LiDAR, đổi số log) thì phải đổi tên cache, nếu không sẽ lặng lẽ dùng dữ liệu cũ.
- In ký tự Unicode ("−") trên Windows: đặt `PYTHONIOENCODING=utf-8`.
- Heredoc trong Git Bash làm hỏng đường dẫn Windows có `\`: viết script ra file rồi chạy.
- Tiến trình `tail -F` mồ côi giữ file và làm `mv` báo "Permission denied": kill trước khi đổi tên thư mục.
- Baseline cổ điển phải train đủ epoch (4 epoch ở 150 log); 1 epoch bị fit thiếu.
- Báo cáo: cov90 / ANEES in đậm theo độ gần mục tiêu (0,9 / 1), không theo giá trị lớn nhất.
- Tải LiDAR: nút thắt là mạng, khoảng 1,3 giờ / 200 log với 8 worker; dữ liệu thô bị xóa sau khi tóm tắt.

## Cách chạy
```
.venv/Scripts/python tests/test_core.py
PYTHONPATH=src .venv/Scripts/python -m bgm.lidar data/av2 val 150     # tóm tắt LiDAR cho N log đầu danh sách, bỏ qua log đã có
.venv/Scripts/python scripts/run.py --tag <tag> --version v2 --models BGM-LM --seeds 0 1 2 --no_agg
PYTHONIOENCODING=utf-8 .venv/Scripts/python scripts/report.py --tag <tag>
.venv/Scripts/python scripts/paired_mveh.py --tag <tag> --ref BGM-LM --models BGM-LM-noNeg
```
`run.py` bỏ qua cặp (mô hình, seed) đã có `records_*.npz`, nên chạy lại an toàn. Lệnh đầy đủ của từng đợt nằm trong `scripts/launch_*.sh`.

## Bản đồ file
| Đường dẫn | Nội dung |
|---|---|
| `docs/vXXX.md` | Một file mỗi version: giả thuyết, thiết kế, kết quả, nhật ký |
| `docs/related_work.md` | Khảo sát tài liệu |
| `docs/origin/` | Đề cương gốc (12/12) và pilot |
| `src/bgm/geometry.py` | Tầm nhìn theo đĩa che (8 tia) |
| `src/bgm/data.py` | Đọc log AV2, detector mô phỏng, đặc trưng CV, `build_split`, `slim` |
| `src/bgm/lidar.py`, `maps.py`, `features_v2.py` | Depth map LiDAR 720 góc, làn từ bản đồ vector, đặc trưng LiDAR / làn |
| `src/bgm/models.py` | `BeliefFilter` (BGM và mọi biến thể, bật tắt bằng cờ), GRU / Transformer / Mamba, `build(name)` |
| `src/bgm/train.py`, `evaluate.py` | Train, record theo frame, metric (`core`, `strata`, `bootstrap`) |
| `scripts/` | `run.py` (train + record), `report.py` (bảng, hình), `paired_mveh.py` (bootstrap theo cặp cho xe đang chạy), `launch_*.sh` |
| `runs/<tag>/` | Record, checkpoint, `report.md`, log của từng đợt |
| `data/av2/` | Nhãn, pose, bản đồ (850 log), `lidar_depth.npz`; giấy phép CC BY-NC-SA 4.0 |
| `data/cache/` | Cache split đã xử lý |
