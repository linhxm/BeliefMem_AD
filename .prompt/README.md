# Prompt kit

## Ghép prompt
`_core.md` + 1 mode [+ 1 task] [+ domain addendum]

Ví dụ: note paper rồi phản biện nó
→ `_core.md` + `modes/professor.md` + `tasks/read-paper.md`

## Chọn mode
| Tình huống | Mode |
|---|---|
| Học concept mới, chưa hiểu, cần mental model | `modes/friend.md` |
| Đang nghĩ idea, chọn hướng, thiết kế experiment, ra quyết định | `modes/collaborator.md` |
| Đã có idea/kết quả/draft, cần kiểm tra có đứng vững không | `modes/professor.md` |

## Task
| Task | File |
|---|---|
| Note paper theo format cố định | `tasks/read-paper.md` |

## Domain addendum
Chưa có. Khi cần, tạo `<task>.<domain>.md` (xem Quy ước).

## Quy ước
- Quy tắc chung (evidence labels, không fabricate, tài liệu/code/web, thiếu thông tin) chỉ nằm ở `_core.md`. Mode/task chỉ bổ sung hoặc siết chặt.
- Evidence labels: tiếng Anh, định nghĩa trong `_core.md`.
- Addendum đặt tên `<task>.<domain>.md`, chỉ chứa phần bổ sung, nhóm theo số mục của task gốc.
- Task giữ số mục cố định (kể cả 4b, 4c) để note cũ vẫn khớp.
