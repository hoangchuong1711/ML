# Phân loại ảnh CIFAR-10

| Việc cần làm | Mở tệp nào | Cách chạy |
|---|---|---|
| Đọc code gốc hoặc huấn luyện | [FinalProject_CIFAR10.ipynb](FinalProject_CIFAR10.ipynb) | Chọn kernel `.venv`. Để `HUAN_LUYEN = 0` và **Run All** để nạp định nghĩa. Xem ba model ở mục 3–5. |
| Tập sửa khi vấn đáp | [On_tap_CNN_CIFAR10.ipynb](On_tap_CNN_CIFAR10.ipynb) | Chạy A, lớp muốn sửa ở B và ô C. Ô C mặc định gọi Model 3. Dùng D khi cần kiểm tra từng lớp. |
| Đối chiếu với sơ đồ | [Bản in ba trang A3](diagrams/CNN_Architecture.pdf) · [Draw.io](diagrams/CNN_Architecture.drawio) | Mở bản sao để sửa tiếp sức. Giữ nguyên sơ đồ gốc và notebook chính để nộp. |
| Ôn cách tính | [Hướng dẫn và 32 bài sửa](HUONG_DAN_VAN_DAP.md) | Bắt đầu với bài đổi toàn bộ Conv 5×5 của Model 3, sau đó thử ba lượt sửa liên tiếp. |

## Huấn luyện và đánh giá

1. Nếu máy mới chưa có thư viện, chạy `python -m pip install -r requirements.txt` trong môi trường Python đã chọn. Notebook chính chạy độc lập, kể cả trên Colab. Có GPU CUDA thì dùng GPU, nếu không thì dùng CPU.
2. Trong mục 1, chọn `HUAN_LUYEN = 1`, `2` hoặc `3`, giữ `CHI_CHAM_LAI = False` rồi **Run All**. Mỗi lần chỉ chạy một mạng. Dữ liệu tự tải vào `data/` nếu thiếu. Mỗi epoch có 12.500 batch. Sau mỗi epoch, notebook lưu trọng số và trạng thái SGD trong `checkpoints/modelN.pt`. Chạy lại sẽ tiếp tục từ epoch đã lưu gần nhất.
3. Mục 7 định nghĩa cách chấm. Mục 8 chạy train và test. Mục 9 vẽ đồ thị và tổng hợp kết quả trong `results/comparison.csv`. Để chỉ chấm lại, giữ số model và đặt `CHI_CHAM_LAI = True`. Cần checkpoint đã học đủ 10 epoch. Nếu dùng Colab, lưu lại cả `checkpoints/` và `results/` trước khi kết thúc phiên.
4. Muốn thử ảnh cá nhân, giữ `HUAN_LUYEN = 0`, chạy **Run All** rồi bỏ dấu `#` trước `thu_anh('anh.jpg', 1)` ở mục 10. Thay tên ảnh và số model, chạy riêng ô cuối.

## Trước buổi báo cáo

- Theo kinh nghiệm nhóm đã báo cáo, chuẩn bị laptop và ba bản thiết kế. Khi nộp qua UTEx, đối chiếu yêu cầu của lớp về định dạng. Giữ sẵn notebook chính, bản thiết kế gốc Draw.io và bản PDF. Ôn tập trên bản sao riêng.
- Muốn xem sơ đồ trong trình duyệt, mở [Mo_so_do.html](diagrams/Mo_so_do.html). Liên kết sao chép từ trang này phản ánh bản vẽ tại thời điểm tạo.
- Lệnh `python tests/check_models.py` dùng kiến trúc trong notebook chính và công cụ kiểm tra trong notebook ôn tập. Thêm `--real-batches 2` để thử ngắn trên CIFAR-10. Lệnh này không lưu trọng số hay tính accuracy chính thức.

## Đối chiếu đề

| Mạng | Conv 3×3 | Conv 5×5 | Pool | Ghép | Cộng | FC | Tham số |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 0 | 2 | 2 | 2 | 3 | 6.867.242 |
| 2 | 0 | 10 | 2 | 3 | 3 | 1 | 11.364.074 |
| 3 | 10 | 10 | 3 | 4 | 4 | 2 | 16.397.930 |

[Đề bài](https://docs.google.com/document/d/1FuTK1d_x4uyUhSl3H33ka3XMaNQG7Fcs/edit) ghi cận trên Model 2 là “15”, ở đây hiểu là 15 triệu. Mỗi mạng cần 10–50 epoch và tỷ lệ đúng chung cùng từng lớp. Chuẩn bị bản vẽ giấy và mã sau vấn đáp. Chưa thể đối chiếu thiết kế với các nhóm khác.

Cấu hình theo tutorial gồm batch 4, SGD với learning rate 0,001 và momentum 0,9, CrossEntropyLoss, chuẩn hóa mỗi kênh với trung bình và độ lệch chuẩn 0,5. DataLoader dùng `num_workers=0` để chạy trong cùng tiến trình trên Windows.
