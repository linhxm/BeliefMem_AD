# Pilot cho 3 đề tài paper (12-2026)

Mục đích: kiểm nhanh xem giả thuyết của mỗi đề tài có tín hiệu thật hay không, trước khi đầu tư nhiều tháng.
Đề cương đầy đủ nằm ở [[Đề xuất đề tài paper (12-2026)]].

| File | Đề tài | Chạy mất | Kết quả lưu ở |
|---|---|---|---|
| `occlusion_memory.py` | A, tự lái: nhớ vật thể bị che | khoảng 1 phút | `ketqua_pilotA_*.txt` |
| `oracle_gap.py` | B, agent: oracle chấp nhận nhầm code sai | khoảng 10 giây | `ketqua_pilotB.txt` |
| `zx_vs_routing.py` | C, lượng tử: lợi ích của ZX có còn sau routing không | khoảng 1 phút | `ketqua_pilotC.txt` |

## Cài đặt (venv riêng, không đụng Python chính)

```bash
py -m venv venv
venv/Scripts/python -m pip install qiskit pyzx pyarrow pandas numpy
```

Phiên bản đã dùng: qiskit 2.6.3, pyzx 0.10.9, Python 3.14.

## Dữ liệu cho pilot A
Pilot A dùng nhãn của Argoverse 2 Sensor, tập val. Bucket S3 công khai, không cần đăng ký; giấy phép CC BY-NC-SA 4.0. Chỉ tải nhãn và pose của xe, khoảng 33 MB cho 40 log:

```bash
mkdir av2data && cd av2data
curl -s "https://s3.amazonaws.com/argoverse?list-type=2&prefix=datasets/av2/sensor/val/&delimiter=/&max-keys=1000" \
  | grep -o 'val/[0-9a-f-]*/' | sed 's#val/##; s#/##' > logs.txt
head -40 logs.txt | while read L; do mkdir -p $L
  for f in annotations.feather city_SE3_egovehicle.feather; do
    curl -s -o $L/$f https://s3.amazonaws.com/argoverse/datasets/av2/sensor/val/$L/$f; done; done
```

Chạy:
- `python occlusion_memory.py av2data`: lấy mọi khoảng bị che.
- Đặt biến môi trường `SUBSET=1` rồi chạy lại: chỉ lấy vật đang chuyển động (>1 m/s) và ở gần (<40 m). Đây là kết quả chính.

## Hạn chế chung
Đây là pilot, chưa phải thí nghiệm của paper:
- **A**: "detector" ở đây là luật `≥5 điểm LiDAR`, chưa phải mô hình thật. Mới dùng 40/150 log.
- **B**: các biến thể sai do người viết tay để mô phỏng đường tắt, chưa phải do LLM sinh ra.
- **C**: PyZX chỉ đại diện cho trường phái ZX, chưa phải LuWu. Kiểm tương đương bằng 3 trạng thái ngẫu nhiên, mang tính thực nghiệm.
