# Đồ án phân loại ảnh

**Mở [FinalProject_CIFAR10.ipynb](FinalProject_CIFAR10.ipynb) trong VS Code, chọn kernel .venv và bấm Run All.** Chỉ đọc ba bước đầu. Máy đọc bốn ảnh trong `data`, cho qua mạng rồi hiện đáp án bên cạnh dự đoán. Mạng mới khởi tạo có thể đoán sai.

**Muốn xem sơ đồ?** Mở [Mo_so_do.html](diagrams/Mo_so_do.html) bằng Chrome hoặc Edge. Bấm **Sao chép liên kết** để dán sang trình duyệt khác. Link giữ một bản tại thời điểm tạo. Để chỉnh và lưu thay đổi, dùng [bản Draw.io](diagrams/CNN_Architecture.drawio). [Bản in](diagrams/CNN_Architecture.pdf) có ba trang A3 ngang.

## Chỉ khi cần

- **Vấn đáp** — Sửa class, chạy lại cell đó và thử `test_model(Model1())`. [32 tình huống](HUONG_DAN_VAN_DAP.md) vẫn dùng được. Ví dụ trong tài liệu ghi tên đối số, còn notebook viết gọn theo thứ tự kênh vào, kênh ra, kernel, stride, padding. Trên hình, U là ghép kênh và + là cộng. Các tên x1, x2 trong tài liệu lần lượt chỉ đầu ra Conv1, Conv2. Đọc theo mũi tên.
- **Huấn luyện** — Trong notebook tìm `HUAN_LUYEN = 0`. Chọn 1, 2 hoặc 3 và chạy lại từ đầu. Dùng `CHI_CHAM_LAI = True` để chỉ nạp và chấm mạng đã học đủ 10 epoch. Không dùng điểm dự đoán của bốn ảnh ở bước 3 làm accuracy. Kết quả chấm chính thức sẽ ở cuối notebook. Khi sử dụng Colab, chỉ tải lên notebook. Chọn GPU nếu có và giữ lại hai thư mục `checkpoints` và `results` trước khi đóng phiên.
- **Dữ liệu và thư viện** — `data` có ảnh CIFAR-10, `.venv` có các thư viện. Không cần mở hai thư mục này. Nếu máy mới chưa cài thì dùng `python -m pip install -r requirements.txt`. Notebook tự tải bộ ảnh nếu thiếu. Để chạy không có dữ liệu, chạy ô import trong bước 2, ô class và ô công cụ vấn đáp rồi dùng `test_model(Model1())`.
- **Kiểm tra** — Chạy `python tests/check_models.py` với môi trường đã cài. Script đọc lớp từ notebook. Muốn đo lại tốc độ, thêm `--benchmark 14 --real-batches 24`. Các tệp phụ được nhóm dưới notebook hoặc bản vẽ trong Explorer của VS Code. Vị trí thật của tệp không đổi.

## Đối chiếu đề

| Mạng | Conv 3×3 | Conv 5×5 | Pool | Ghép | Cộng | FC | Tham số |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 0 | 2 | 2 | 2 | 3 | 6.867.242 |
| 2 | 0 | 10 | 2 | 3 | 3 | 1 | 11.364.074 |
| 3 | 10 | 10 | 3 | 4 | 4 | 2 | 16.397.930 |

[Đề bài](https://docs.google.com/document/d/1FuTK1d_x4uyUhSl3H33ka3XMaNQG7Fcs/edit) ghi cận trên Model 2 là “15”, ở đây hiểu là 15 triệu. Mỗi mạng cần 10–50 epoch và tỷ lệ đúng chung cùng từng lớp. Chuẩn bị bản vẽ giấy và mã sau vấn đáp. Chưa thể đối chiếu thiết kế với các nhóm khác.

Giữ batch 4, SGD, learning rate 0,001, momentum 0,9, CrossEntropyLoss, chuẩn hóa 0,5 như tutorial PyTorch. Mặc định 2 worker, nếu Windows lỗi khi tải thì đặt WORKERS bằng 0. Mỗi epoch lưu lại trạng thái để tiếp tục. Ước tính CPU khoảng 7 giờ cho cả ba mạng, mỗi mạng 10 epoch, dựa trên lần thử ngắn 24 batch đo mỗi mạng sau 3 batch làm nóng. Chưa huấn luyện đủ và chưa đo điểm chính thức.
