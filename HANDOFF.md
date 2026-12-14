# Bàn giao · BeliefMem_AD

Cập nhật 14/12/2026. Quy tắc ổn định (máy, bẫy, cách chạy, bản đồ file) nằm ở `CLAUDE.md`; file này chỉ ghi trạng thái.

## Trạng thái

| Version | Trạng thái | Tài liệu |
|---|---|---|
| v001 | Đóng 13/12 | `docs/v001.md` |
| **v002** | **Đang chạy GĐ0 (tải LiDAR) và lô D35**; code cho GĐ0 và GĐ1a đã xong, có test | `docs/v002.md` (nhật ký ở cuối) |

## v001 trong năm dòng

BGM: mỗi vật có xác suất tồn tại r (bộ lọc Bernoulli) và Gaussian vị trí – vận tốc (Kalman). P_S, P_D và nhiễu do một mạng nhỏ (khoảng 10 nghìn tham số) học theo ngữ cảnh. Dữ liệu là Argoverse 2 với detector mô phỏng và liên kết oracle.
- **Tồn tại:** cập nhật Bernoulli thắng quên theo thời gian. Ablation đổi luật quên làm AUROC rơi về mức Kalman và ghost@R90 tăng 15–17 điểm.
- **Vị trí:** NLL khi che lâu thấp hơn GRU / Transformer / Mamba từ 1,1 đến 1,8.
- **Hiệu chỉnh:** BGM-LM có ANEES 1,03 ± 0,02, cov90 0,901.
- **Kết quả âm:** P_D theo tầm nhìn, kỳ vọng P_D trên sigma point, LiDAR cho tồn tại đều không có tác dụng.
- **Còn mở:** xe đang chạy bị che ≥ 1 s: BGM-LM kém KF CV (3,46 so với 3,04 m). Thông tin âm bị nghi gây ra, nhưng chưa có ý nghĩa thống kê.

**Mới (14/12, ●):** trên 150 log val của v001 GĐ1 (chưa có LiDAR), thông tin âm không làm lệch xe đang chạy: dADE −0,03 m [−0,31; +0,18]. Nếu độ lệch có thật thì nó gắn với LiDAR. Chi tiết ở `docs/v002.md` §1.

## Việc tiếp theo (theo `docs/v002.md`)

1. **GĐ0** (đang chạy):
   - Khi `runs/v002/lidar_fetch.log` có dòng `val: 150/150`, chạy:
     `.venv/Scripts/python scripts/reeval.py --src v001_stage2 --tag v002_reeval --src_val_cache data/cache/val_50_v2.pt`
   - Sau đó chạy `paired_mveh.py --tag v002_reeval --ref BGM-LM --models BGM-LM-noNeg KF-Decay --subset new` và áp quy tắc D0 (§3.1) cho H10.
   - Phần train (300 log) tải tiếp ngay sau val.
2. **D35** (đang chạy, `runs/v002_eff35/`): khoảng 2 giờ.
3. **Lô A seed 0** trên máy, sau khi LiDAR train xong (cache `train_300_v2.pt` sẽ tự dựng).
4. **Kaggle:** cài CLI (token đã có ở `~/.kaggle/access_token`), tải cache lên dataset private, chạy thử, rồi chạy lô A seed 1–2, B, C, D140.
5. **GĐ2:** env conda Python 3.11 + av2-api cho bộ chấm; viết tracker.

## Đã quyết định (14/12)

- Kaggle cho lô lớn; Anaconda (`D:\anaconda3`) khi cần Python khác.
- v003 cần tài khoản nuScenes (chưa có).

## Đánh giá công bố (14/12, chủ quan)

- **Hiện tại:** mức workshop.
- **Ba điểm chặn:** detector mô phỏng với liên kết oracle; chưa so với SOTA tracking bằng AMOTA / HOTA; rủi ro tính mới so với dòng RFS / PMBM. Phần mới cần nhấn: học P_S / P_D theo ngữ cảnh, lý thuyết A1 / A2, phân tích vì sao bộ nhớ deep thất bại.
- **Đích sau v002–v003:** IEEE RA-L (trình bày ở ICRA / IROS), T-ITS hoặc T-IV.

## Lộ trình sau v002

- **v003:** detection thật CenterPoint trên nuScenes val; so với Poly-MOT, CANMOT, FGO-PMB, BeyondSight trên nuScenes-Permanence.
- **v004:** thay hàng đợi bộ nhớ của StreamPETR / Sparse4D bằng ô BGM, train trên Kaggle GPU.
