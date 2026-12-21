# Sàng lọc khoảng cải thiện (v007 bước 18–21, v008)

Các script đo **trần bằng oracle** của từng nguồn thông tin, và đo phần mà thông tin sẵn có thực sự lấy được, **trước khi** xây mô hình. Kết quả và tiêu chí đặt trước nằm ở `docs/v007.md` (bước 15–21) và `docs/v008.md`.

Mọi script chạy từ thư mục gốc của repo, ví dụ `python screening/nuscenes/t1_map.py`. Dữ liệu không đi kèm repo (giấy phép nuScenes, DanceTrack, SportsMOT không cho phát lại).

## nuScenes (`screening/nuscenes/`)

| Script | Nội dung | Cần |
|---|---|---|
| `b2_stats.py` | Thống kê nhóm vật bị che trên val | `data/nuscenes/prepared` |
| `b4_speed.py` | Tốc độ trực tuyến (numba) của bộ lọc scan so với GRU | checkpoint trong `runs/` |
| `bl_compare.py`, `b5_ci.py` | So baseline và CI bootstrap theo cảnh | record trong `runs/` |
| `b5_memless.py`, `b5_diag.py`, `t4_diag.py`, `t4_split.py` | Bộ phân loại không trí nhớ; chẩn đoán nhóm che > 4 s | record, cache |
| `t1_map.py` | T1: bản đồ vùng lái được làm tiên nghiệm vị trí | `data/nuscenes/maps` |
| `t4_flow.py` | T4: vận tốc dòng xe nhìn thấy xung quanh | cache |
| `t2_index.py`, `t2_free.py` | T2: không gian trống dò tia từ LiDAR thô | blob LiDAR (`data/nuscenes/lidar_p1`) |

## nuScenes-Permanence bản rút gọn (`screening/permanence/`)

| Script | Nội dung |
|---|---|
| `perm_lite.py` | Cài lại giao thức của BeyondSight trên tập hộp 0 điểm; tracker kiểu CenterPoint; các cách chấm khi giữ track và các oracle |
| `perm_gbdt.py` | GBDT không trí nhớ chấm track đang giữ (train 0–599, dev 600–699) |
| `lidar_perm.py` | Thêm đặc trưng LiDAR thô tại vị trí track đang giữ (cảnh của blob part 1) |

## Tracking 2D: DanceTrack, SportsMOT (`screening/mot/`)

| Script | Nội dung |
|---|---|
| `s1_motion.py` | S1: cùng pipeline ByteTrack; dự đoán bằng Kalman, giữ hộp cuối, hoặc oracle |
| `s1_eval.py` | Chấm bằng TrackEval (HOTA, CLEAR, Identity) |
| `s2_errors.py` | S2: phân loại lỗi đổi ID theo độ dài mất dấu và số phận track cũ |
| `r1_assoc_oracle.py` | R1: trần của phần danh tính (gán lại ID theo GT, giữ nguyên hộp) |
| `r2_appearance.py` | R2: thông tin ngoại hình (DINOv2) khi chồng lấn và khi quay lại khung |
| `p2_embed.py`, `p2_fusion.py`, `p2_diag.py` | P2: kết hợp chuyển động và ngoại hình bằng likelihood đã hiệu chỉnh, so với cộng trọng số |

**Dữ liệu:**
- DanceTrack val: `val.zip` trên Hugging Face `noahcao/dancetrack`, giải nén `gt/gt.txt` và `seqinfo.ini` vào `data/dancetrack/val`.
- SportsMOT val: `dataset/val.tar` trên `MCG-NJU/SportsMOT`, vào `data/sportsmot/val`.
- Detection: `Detections.zip` của bản phát hành v1.1 của DiffMOT (YOLOX-X).

**TrackEval:** clone vào `screening/mot/TrackEval` (đã bỏ qua trong git), rồi thay các alias numpy đã bị gỡ:

```sh
git clone --depth 1 https://github.com/JonathonLuiten/TrackEval.git screening/mot/TrackEval
grep -rl "np\.float\b\|np\.int\b\|np\.bool\b" screening/mot/TrackEval/trackeval | xargs sed -i -E 's/np\.float\b/float/g; s/np\.int\b/int/g; s/np\.bool\b/bool/g'
```
