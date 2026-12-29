# Tự sửa CNN khi vấn đáp · CIFAR-10

## Thực hành đầu buổi · Model 3

Mở [notebook ôn tập](On_tap_CNN_CIFAR10.ipynb) và [sơ đồ Model 3](diagrams/Model3.png). Chạy A rồi chạy class Model 3 ở B. Giữ bản thiết kế gốc và code nộp riêng. Trên bản luyện, mỗi người nhận lại đúng phiên bản mà người trước vừa sửa.

**Trước khi xin chạy**, từng người tự tính C × H × W của hai nhánh. Ghi các số lên sơ đồ, kiểm tra cả đầu vào của Conv kế tiếp và FC. Nếu phải sửa ngoài yêu cầu, trình bày vị trí, thông số và lý do để xin phép trước. Đây là cách luyện dựa trên kinh nghiệm một nhóm đã báo cáo, yêu cầu thực tế có thể khác.

### Bài 1 · Đổi mọi Conv 5×5 thành k = 3, s = 1, p = 0

Trong class Model 3 gốc, đánh dấu Conv **4, 5, 7, 10, 12, 13, 15, 17, 19, 20**. Giữ số kênh. Ví dụ, Conv4 từ `nn.Conv2d(32, 40, 5, 1, 2)` thành `nn.Conv2d(32, 40, 3, 1, 0)`. Mỗi Conv vừa đổi làm giảm mỗi cạnh 2 ô. Trước khi chạy, tìm chỗ lệch đầu tiên.

| Vị trí | Cách tính một cạnh | C × H × W |
|---|---|---|
| Đầu ra add1 | Cả hai nhánh giữ nguyên 32 | 32 × 32 × 32 |
| Conv3 gốc | (32 + 2 − 3) / 1 + 1 = 32 | 24 × 32 × 32 |
| Conv4 vừa đổi | (32 − 3) / 1 + 1 = 30 | 40 × 30 × 30 |
| cat1 | H, W khác nhau | Chưa ghép được |

**In riêng H, W khi được yêu cầu.** Chèn hai dòng dưới ngay trước `cat1` trong `forward`, cùng mức thụt lề với `cat1`. Chạy lại class và ô C. Dùng lệnh này để xem hai nhánh trước khi ghép. Xóa hai dòng tạm và chạy lại class trước khi chạy toàn mạng.

```python
print("x3 H,W", tuple(x3.shape[-2:]), "x4 H,W", tuple(x4.shape[-2:]))
return x3, x4
```

**Cách trình bày khi xin sửa thêm** — “Thưa thầy, nhánh Conv3 đang ra 32 × 32, nhánh Conv4 ra 30 × 30. Em xin đổi padding của Conv3 từ 1 xuống 0 để hai nhánh cùng ra 30 × 30, giữ nguyên 24 và 40 kênh. Sau ghép sẽ có 64 kênh.”

Nếu được đồng ý, tính tiếp. Pool1 đưa 30 về 15. Conv5 đã đổi đưa 15 về 13. Conv6 giữ 13. **add2** đang cộng `p1` có 64 × 15 × 15 với `x6` có 64 × 13 × 13. Dừng tại đó và đề xuất bước tiếp. Ở cuối mạng, hai Conv19 và Conv20 mới đều giảm 2 ô mỗi cạnh, nên đầu vào Conv19 cần ít nhất 5 × 5. Không thể mặc định giữ `fc1 = Linear(4096, 1792)` nếu chưa tính đến cuối.

**Nếu hai nhánh là 7 × 7 và 5 × 5**, có thể xin thêm một Conv trên nhánh 7 × 7, đặt k = 3, s = 1, p = 0. Cạnh ra là 7 − 3 + 1 = 5. Khi ghép, có thể giữ số kênh để không làm thay đổi tổng kênh. Khi cộng, chọn số kênh ra bằng nhánh kia. Tính lại số tham số nếu yêu cầu vẫn áp dụng.

### Bài 2 · Ba người nối tiếp trên một bản Model 3

Bắt đầu từ bản gốc cho bài này. Trong cùng bài, giữ nguyên chỉnh sửa từ lượt trước. Mỗi lượt coi thay đổi trong bảng là yêu cầu đã được chấp thuận, bao gồm việc cập nhật FC để khớp đầu vào.

| Lượt | Yêu cầu | Mốc cần tự kiểm tra |
|---|---|---|
| 1 | Đổi stride Conv13 từ 1 thành 2 | Sau Pool3 còn 4 × 4. Conv13 cho 2 × 2. Sau Conv20 còn 256 × 2 × 2, nên FC1 nhận 1.024. |
| 2 | Bỏ Pool3, giữ stride Conv13 vừa sửa | Cho Conv13 nhận `add3` trực tiếp. Cạnh vào 8, ra 4. FC1 nhận 4.096. Giữ `self.pool` vì hai Pool trước còn dùng. |
| 3 | Thêm MaxPool 2 × 2, stride 2 sau Conv20 | Dùng `flat = torch.flatten(self.pool(x20), 1)`. Cạnh cuối còn 2, FC1 nhận 1.024. |

Sau mỗi lượt, chạy lại class và ô C. Cần ra `[1, 10]`. Kiểm tra thêm kích thước từng lớp ở D. Cả ba lượt đã chạy ra đúng kích thước, có gradient và cập nhật được trọng số trên bản thử. Công cụ D vẫn báo hai loại cảnh báo nếu so với đề gốc.

- Lượt 1 và 3 có 10.892.906 tham số, thấp hơn mốc 15 triệu của Model 3 do đầu vào FC1 giảm. Lượt 2 có 16.397.930 tham số nhưng chỉ còn 2 lần Pool.
- Cần hỏi thầy có giữ ràng buộc số tham số và số lần Pool của đề gốc sau khi sửa hay không. Chưa tự tăng số nơron hoặc thêm lớp để bù.

**Luyện tiếp với Model 1.** Mở [sơ đồ Model 1](diagrams/Model1.png). Tìm `cat1`, cộng 24 với 40. Đổi 24 thành 32. Đoán lỗi đầu tiên rồi làm câu 02, sau đó sang câu 06 và 11.

- **A** giúp đọc hình, hiểu từng phép tính và phân biệt học với kiểm tra.
- **B** nối từng dòng `forward` với sơ đồ và phép tính tay.
- **C** tra theo tên lớp khi đổi số kênh hoặc nơron.
- **D** có 32 bài đã chạy. Tìm bằng Ctrl+F theo “Câu 01”, “Câu 02”… Mỗi bài bắt đầu lại từ kiến trúc gốc.

## A · Từ một ảnh đến mười điểm

### A1 · Mạng đang học việc gì?

Giả sử mình cho máy xem một ảnh con mèo, kèm số 3. **Nhãn** là đáp án mà người làm bộ dữ liệu đã gán. Khác với bài K-means tự gom nhóm theo khoảng cách, lần này máy có đáp án để học. **Model** là một hàm có các số điều chỉnh được, nhận ảnh và trả về điểm cho từng lựa chọn. **Kiến trúc** là cách ta xếp lớp và nối nhánh. **Trọng số** là những con số mạng điều chỉnh khi học. Ta viết quy trình trong `forward`, còn PyTorch tính đạo hàm để cập nhật các số đó.

CIFAR-10 quy định mười lựa chọn từ đầu. Đọc theo đúng thứ tự của `classes` trong notebook.

| Chỉ số | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Nhãn | máy bay | ô tô | chim | mèo | hươu | chó | ếch | ngựa | tàu thủy | xe tải |

Nếu điểm tại chỉ số 3 là 4,2 và chín điểm khác đều nhỏ hơn 4,2, `logits.argmax(1)` chọn mèo. Điểm thô (logit) có thể âm. Số 10 đến từ bộ nhãn, còn số 32 đến từ kích thước ảnh.

**50.000 ảnh train** giống bài tập có đáp án. So dự đoán với nhãn rồi sửa trọng số. **10.000 ảnh test** là những ảnh khác, cũng có nhãn để chấm. Mỗi lớp có 1.000 ảnh test. Khi kiểm thử, dùng `model.eval()` và `torch.no_grad()`, chỉ đếm đúng sai. Ví dụ minh họa, nếu đúng 720 trong 1.000 ảnh mèo thì tỷ lệ đúng của lớp mèo là 72%. Con số đó không phải kết quả thực nghiệm. Trong ma trận nhầm lẫn, hàng là nhãn thật, cột là dự đoán. Ô mèo hàng 3, chó cột 5 đếm số mèo bị gọi là chó.

### A2 · Những khối chữ nhật trên hình là gì?

Mỗi ảnh RGB gồm ba bảng số cho đỏ, xanh lá và xanh dương. Một pixel có thể là (255, 0, 0). Đưa về khoảng [0,1] rồi tính (giá trị − 0,5)/0,5 cho từng kênh cho ra (1, −1, −1). **Tensor** là mảng số có nhiều chiều. Bốn ảnh thành `[4,3,32,32]` theo thứ tự B (số ảnh), C (số kênh), H (cao), W (rộng). Mỗi khối trên hình mô tả dữ liệu sau một bước, mỗi mũi tên cho biết bước tiếp theo lấy dữ liệu ở đâu. Hình chỉ ghi kích thước của **một** ảnh, ngầm giữ B.

**CNN** là mạng dùng các bộ lọc trượt trên ảnh. Sau Conv1 của Model 1, một ảnh có 32 bảng 32×32. Mỗi bảng là mức phản ứng của một bộ lọc tại các vị trí. Nếu dùng 16 bộ lọc thì có 16 bảng đặc trưng. Chúng không còn mang nghĩa 16 màu. Những bộ lọc đã học có thể phản ứng với cạnh hoặc họa tiết. Khi chưa học, các bảng này chủ yếu phản ánh trọng số khởi tạo.

### A3 · Conv tính gì tại một ô?

Lấy vùng một kênh có hai hàng `[1, 4]`, `[2, 6]`. Dùng bộ lọc hai hàng `[−1, 1]`, `[−1, 1]`. Nhân từng cặp rồi cộng cho ra −1 + 4 − 2 + 6 = 7. Nếu hai cột bằng nhau thì ra 0. Bộ lọc này đo độ chênh phải so với trái. Với nhiều kênh vào, mỗi bộ lọc lấy cả chiều sâu, cộng các kết quả và thêm một số bias. Dùng cùng bộ lọc ở mọi vị trí cho ra một bảng. Ta cho mạng học các hệ số thay vì tự gán bộ đo cạnh.

| Đại lượng | Ý nghĩa khi trượt | Ai quyết định? |
|---|---|---|
| H, W, C vào | Hai cạnh và số bảng hiện có | Dữ liệu hoặc kết quả bước trước |
| K, kernel size | Độ dài cạnh cửa sổ vuông | Người thiết kế |
| S, stride | Khoảng dịch giữa hai vị trí liên tiếp | Người thiết kế |
| P, padding | Số ô thêm ở **mỗi** mép, Conv ở đây đệm 0 | Người thiết kế |
| C ra | Số bộ lọc Conv | Người thiết kế |
| Giá trị trong bộ lọc | Mức đóng góp của các ô | Quá trình học |

Với dilation 1 và cách làm tròn xuống trong bài này, tính **riêng từng cạnh** bằng `L_ra = (L_vào + 2*P - K) // S + 1`. Sau khi đặt cửa sổ đầu tiên còn L + 2P − K ô để trượt. Chia lấy phần nguyên cho S rồi cộng vị trí đầu. Ví dụ cạnh 8, K=3, P=0, S=2 thì các vị trí bắt đầu là 0, 2, 4. Vị trí 6 chạm ra ngoài. Có 3 kết quả. Đổi P=1 thì cạnh đệm dài 10, có 4 kết quả. Với ảnh chữ nhật 8×10, cùng K=3, P=1, S=2 cho ra 4×5. Không đưa C vào công thức cạnh.

`nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)` có 32 bộ lọc. Mỗi bộ có 3×3×3 hệ số cùng 1 bias. Tổng 896 tham số. Cạnh ra (32+2−3)//1+1=32. ReLU sau đó giữ số dương và đưa số âm về 0, ví dụ [−2, 0, 5] thành [0, 0, 5]. Đây là phép phi tuyến, không đổi kích thước. Trong code, `x1 = F.relu(self.conv1(x))` thực hiện cả hai bước.

### A4 · Vì sao lấy số lớn nhất lại làm ảnh nhỏ?

Xét **một** bảng 4×4. Mỗi cặp hàng và mỗi cặp cột tạo thành một cửa sổ 2×2 riêng khi bước nhảy bằng 2.

| Cột 1 | Cột 2 | Cột 3 | Cột 4 |
|---:|---:|---:|---:|
| 1 | 3 | 7 | 0 |
| 5 | 2 | 4 | 6 |
| 9 | 0 | 2 | 3 |
| 8 | 1 | 0 | 4 |

Bốn vùng lần lượt cho 5, 7, 9, 4. Bảng kết quả là hai hàng `[5, 7]` và `[9, 4]`. **Lấy max** quyết định mỗi số đầu ra. **Có bao nhiêu vị trí đặt cửa sổ** quyết định kích thước. `nn.MaxPool2d(2, 2)` dùng K=2, S=2, P=0. Công thức cạnh như trên cho (4−2)//2+1=2, cạnh 7 cho 3. Cùng K=2 nhưng S=1 thì 4 thành 3. Pool hoạt động riêng trên từng kênh, giữ C, không học bộ lọc. Đổi lại kích thước nhỏ hơn, ta mất một phần thông tin vị trí. Một `self.pool` có thể gọi hai lần, phải đếm hai lần.

### A5 · Rẽ nhánh, Split, Cat và Add

- **Rẽ nhánh** giống đưa nguyên bản ảnh cho hai người xem. Model 1 có `conv2(x1)` và `conv3(x1)` cùng đọc đủ 32 kênh. Trên hình, hai mũi tên rời cùng một khối.
- **Split** là cắt kênh. Với 6 kênh, `x[:, :3]` và `x[:, 3:]` lấy hai nửa. Đây là kiểu của mẫu thứ hai. Ba mạng chính không cắt kênh. Câu 22–23 luyện thao tác này.
- **Cat** giữ riêng các bảng. Tại cùng một pixel, hai nhánh [2, 5] và [7, 1] ghép thành [2, 5, 7, 1]. `torch.cat((a,b), dim=1)` yêu cầu cùng B,H,W. Kênh ra là tổng. Trong mẫu 1, ghép 16 và 32 cho 48. Trong Model 1 ở đây, ghép 24 và 40 cho 64.
- **Add** cộng từng ô. Cùng ví dụ trên cho [9, 6]. Số ô giữ nguyên nhưng giá trị đã đổi. Một đường tắt truyền đặc trưng có sẵn, nhánh còn lại đóng góp phần bổ sung. Đạo hàm cũng có đường đi trực tiếp về nhánh trước. Bài này yêu cầu hai vế bằng cả B,C,H,W. PyTorch đôi khi tự lặp một chiều bằng 1 (broadcasting), nên hàm kiểm tra chặn cả trường hợp ấy.

### A6 · Từ bảng sang quyết định

**Flatten** xếp số trong một ảnh thành một hàng. Ví dụ hai kênh, mỗi kênh 2×2 cho 8 số. `torch.flatten(x, 1)` giữ B. Với Model 1, [4,128,8,8] thành [4,8192]. Không có tham số để học. **Fully Connected (FC, Linear)** cho mỗi nơron đọc tất cả số của hàng đó. Với hai đầu vào 2,3, trọng số 4,5 và bias 1, đầu ra là 2×4+3×5+1=24. Có 3 tham số cho nơron này. Với m đầu vào và n đầu ra, có n×(m+1) tham số. FC cuối trả về 10 điểm, không đặt ReLU hay Softmax trước `CrossEntropyLoss`.

**Parameters** đếm số vô hướng được lưu để học, khác số ô kích hoạt tạo ra khi chạy. Conv trong bài dùng groups=1, bias=True nên có C_ra × (C_vào × K × K + 1). Tăng batch không tăng số trọng số. Cat, Add, Pool, ReLU và Flatten ở đây có 0 tham số. Khi cộng tổng chỉ cộng Conv và FC.

### A7 · Một bước học

1. **Batch** gồm 4 ảnh và 4 nhãn. `logits = model(x)` tạo 4 hàng, mỗi hàng 10 điểm.
2. **Loss** đo độ sai. Với nhãn đúng có xác suất tương ứng 0,8 thì −ln(0,8) ≈ 0,223. Nếu chỉ 0,1 thì mất khoảng 2,303. `CrossEntropyLoss` nhận logits và nhãn số nguyên, đã xử lý việc chuẩn hóa điểm trong phép tính.
3. **Backpropagation** tính độ nhạy của loss với từng trọng số. `opt.zero_grad(set_to_none=True)` xóa gradient cũ trước lượt mới. `loss.backward()` tính gradient. Đến đây trọng số chưa được cập nhật.
4. **Optimizer** thay đổi trọng số. Ví dụ bước SGD đầu với trọng số 2, gradient 3, learning rate 0,001 cho 1,997. Các bước sau còn có momentum 0,9 giữ một phần hướng cập nhật trước. `opt.step()` thực hiện bước này.
5. **Epoch** là một lượt qua tập train. 50.000 / 4 = 12.500 bước mỗi epoch. 10 epoch có 125.000 bước cho từng model. Accuracy là số dự đoán đúng chia tổng. Hai mạng có thể đúng cùng số ảnh nhưng loss khác nhau do mức tự tin khác nhau.

## B · Đối chiếu từng dòng với hình

Đọc từng hàng sơ đồ từ trái sang phải rồi xuống hàng tiếp. Khối đầu hàng có tên đã xuất hiện là cùng tensor được vẽ lại để khỏi kéo dây dài. Tìm biến bên trái dấu bằng trong bảng. Mũi tên Conv đi kèm ReLU. K/S/P theo thứ tự kernel, stride, padding. Cột kích thước bỏ B. `__init__` tạo lớp một lần, `forward` quyết định thứ tự gọi. Mỗi `return` trả tensor ở dòng cuối.

### Model 1 · [Xem đúng trang sơ đồ](diagrams/Model1.png)

Hai bộ lọc Conv2 và Conv3 học độc lập trên cùng dữ liệu. 24 + 40 cho 64 kênh. Ghép trước Pool để giữ cả hai nhóm phản ứng rồi thu cạnh 32 còn 16. Giữ Conv4 và Conv5 ở 64 để có thể cộng lại p1. Pool thứ hai cho cạnh 8. Conv6 lên 96, hai nhánh sau tạo 48 + 48 rồi Conv9 đưa kết quả về đúng 96 để cộng x6. Chọn 128 ở cuối để có 8.192 đầu vào, hạ dần 768, 192 rồi 10. Lợi thế là dễ truy vết. Riêng FC1 có 6.292.224 tham số, rất nhạy khi đổi kích thước ảnh và dễ học thuộc nếu dữ liệu không đủ.

| Bước | Dòng trong forward | K/S/P | Cách tính cạnh hoặc độ dài | Kết quả | Tham số |
|---|---|---|---|---|---:|
| Conv1 | `x1 = F.relu(self.conv1(x))` | 3/1/1 | (32+2−3)//1+1=32 | 32×32×32 | 32×(3×3²+1)=896 |
| Conv2 | `x2 = F.relu(self.conv2(x1))` | 3/1/1 | (32+2−3)//1+1=32 | 24×32×32 | 24×(32×3²+1)=6.936 |
| Conv3 | `x3 = F.relu(self.conv3(x1))` | 3/1/1 | (32+2−3)//1+1=32 | 40×32×32 | 40×(32×3²+1)=11.560 |
| CAT | `cat1 = torch.cat((x2, x3), dim=1)` | – | 24+40=64 kênh | 64×32×32 | 0 |
| MaxPool1 | `p1 = self.pool(cat1)` | 2/2/0 | (32+0−2)//2+1=16 | 64×16×16 | 0 |
| Conv4 | `x4 = F.relu(self.conv4(p1))` | 3/1/1 | (16+2−3)//1+1=16 | 64×16×16 | 64×(64×3²+1)=36.928 |
| Conv5 | `x5 = F.relu(self.conv5(x4))` | 3/1/1 | (16+2−3)//1+1=16 | 64×16×16 | 64×(64×3²+1)=36.928 |
| + | `add1 = p1 + x5` | – | cùng 64×16×16 | 64×16×16 | 0 |
| MaxPool2 | `p2 = self.pool(add1)` | 2/2/0 | (16+0−2)//2+1=8 | 64×8×8 | 0 |
| Conv6 | `x6 = F.relu(self.conv6(p2))` | 3/1/1 | (8+2−3)//1+1=8 | 96×8×8 | 96×(64×3²+1)=55.392 |
| Conv7 | `x7 = F.relu(self.conv7(x6))` | 3/1/1 | (8+2−3)//1+1=8 | 48×8×8 | 48×(96×3²+1)=41.520 |
| Conv8 | `x8 = F.relu(self.conv8(x6))` | 3/1/1 | (8+2−3)//1+1=8 | 48×8×8 | 48×(96×3²+1)=41.520 |
| CAT | `cat2 = torch.cat((x7, x8), dim=1)` | – | 48+48=96 kênh | 96×8×8 | 0 |
| Conv9 | `x9 = F.relu(self.conv9(cat2))` | 3/1/1 | (8+2−3)//1+1=8 | 96×8×8 | 96×(96×3²+1)=83.040 |
| + | `add2 = x6 + x9` | – | cùng 96×8×8 | 96×8×8 | 0 |
| Conv10 | `x10 = F.relu(self.conv10(add2))` | 3/1/1 | (8+2−3)//1+1=8 | 128×8×8 | 128×(96×3²+1)=110.720 |
| Flatten | `flat = torch.flatten(x10, 1)` | – | 128×8×8=8192 | 8192 | 0 |
| FC1 | `f1 = F.relu(self.fc1(flat))` | – | 8192 vào, 768 ra | 768 | 768×(8192+1)=6.292.224 |
| FC2 | `f2 = F.relu(self.fc2(f1))` | – | 768 vào, 192 ra | 192 | 192×(768+1)=147.648 |
| FC3 | `f3 = self.fc3(f2)` | – | 192 vào, 10 ra | 10 | 10×(192+1)=1.930 |

**Tổng Model 1** bằng 425.440 từ các Conv + 6.441.802 từ FC = **6.867.242**. Tất cả đều có thể học.

### Model 2 · [Xem đúng trang sơ đồ](diagrams/Model2.png)

Dùng 5×5 nên thu cạnh sớm sau Conv1. Hai nhánh 48 có cùng shape để cộng, sau đó ghép lại với p1 thành 96. Cách ghép này giữ được đặc trưng trước khi cộng. Pool lần hai đưa cạnh về 8. Conv4 tạo 128 kênh, vừa nuôi hai nhánh mở rộng vừa đi thẳng đến Conv8. Conv7 và Conv8 cùng stride 2 để tạo hai tensor 256×4×4. Không có MaxPool thứ ba. Ghép 256 + 352 để Conv10 đọc cả đặc trưng cũ và mới, trả 352 kênh để cộng x9. Chỉ một FC đọc 5.632 số. Ưu điểm là phần phân loại gọn. Đổi lại Conv10 có chi phí lớn và phải đồng bộ stride ở hai nhánh.

| Bước | Dòng trong forward | K/S/P | Cách tính cạnh hoặc độ dài | Kết quả | Tham số |
|---|---|---|---|---|---:|
| Conv1 | `x1 = F.relu(self.conv1(x))` | 5/1/2 | (32+4−5)//1+1=32 | 48×32×32 | 48×(3×5²+1)=3.648 |
| MaxPool1 | `p1 = self.pool(x1)` | 2/2/0 | (32+0−2)//2+1=16 | 48×16×16 | 0 |
| Conv2 | `x2 = F.relu(self.conv2(p1))` | 5/1/2 | (16+4−5)//1+1=16 | 48×16×16 | 48×(48×5²+1)=57.648 |
| Conv3 | `x3 = F.relu(self.conv3(p1))` | 5/1/2 | (16+4−5)//1+1=16 | 48×16×16 | 48×(48×5²+1)=57.648 |
| + | `add1 = x2 + x3` | – | cùng 48×16×16 | 48×16×16 | 0 |
| CAT | `cat1 = torch.cat((p1, add1), dim=1)` | – | 48+48=96 kênh | 96×16×16 | 0 |
| MaxPool2 | `p2 = self.pool(cat1)` | 2/2/0 | (16+0−2)//2+1=8 | 96×8×8 | 0 |
| Conv4 | `x4 = F.relu(self.conv4(p2))` | 5/1/2 | (8+4−5)//1+1=8 | 128×8×8 | 128×(96×5²+1)=307.328 |
| Conv5 | `x5 = F.relu(self.conv5(x4))` | 5/1/2 | (8+4−5)//1+1=8 | 128×8×8 | 128×(128×5²+1)=409.728 |
| Conv6 | `x6 = F.relu(self.conv6(x4))` | 5/1/2 | (8+4−5)//1+1=8 | 128×8×8 | 128×(128×5²+1)=409.728 |
| CAT | `cat2 = torch.cat((x5, x6), dim=1)` | – | 128+128=256 kênh | 256×8×8 | 0 |
| Conv7 | `x7 = F.relu(self.conv7(cat2))` | 5/2/2 | (8+4−5)//2+1=4 | 256×4×4 | 256×(256×5²+1)=1.638.656 |
| Conv8 | `x8 = F.relu(self.conv8(x4))` | 5/2/2 | (8+4−5)//2+1=4 | 256×4×4 | 256×(128×5²+1)=819.456 |
| + | `add2 = x7 + x8` | – | cùng 256×4×4 | 256×4×4 | 0 |
| Conv9 | `x9 = F.relu(self.conv9(add2))` | 5/1/2 | (4+4−5)//1+1=4 | 352×4×4 | 352×(256×5²+1)=2.253.152 |
| CAT | `cat3 = torch.cat((add2, x9), dim=1)` | – | 256+352=608 kênh | 608×4×4 | 0 |
| Conv10 | `x10 = F.relu(self.conv10(cat3))` | 5/1/2 | (4+4−5)//1+1=4 | 352×4×4 | 352×(608×5²+1)=5.350.752 |
| + | `add3 = x9 + x10` | – | cùng 352×4×4 | 352×4×4 | 0 |
| Flatten | `flat = torch.flatten(add3, 1)` | – | 352×4×4=5632 | 5632 | 0 |
| FC1 | `f1 = self.fc1(flat)` | – | 5632 vào, 10 ra | 10 | 10×(5632+1)=56.330 |

**Tổng Model 2** bằng 11.307.744 từ các Conv + 56.330 từ FC = **11.364.074**. Tất cả đều có thể học.

### Model 3 · [Xem đúng trang sơ đồ](diagrams/Model3.png)

Bốn cụm theo cạnh 32, 16, 8, 4. Hai nhánh với kernel khác nhau ở mỗi cụm xem các vùng lân cận rộng hẹp khác nhau. Padding 1 cho 3×3 và 2 cho 5×5 giúp ghép được. Hai cụm đầu cộng trước, ghép sau, lần lượt tạo 24+40 và 48+80 kênh. Cụm thứ ba ghép 96+96 rồi Conv12 trả 128 để cộng x9. Ba Pool đặt giữa bốn cụm, dành phần lớn kênh cho các lưới nhỏ. Cụm cuối ghép 128+128, xử lý qua Conv16 và cộng đường tắt qua Conv17–18. Conv19–20 giữ 256 rồi FC1 rút 4.096 số xuống 1.792. Mạng có nhiều đường đi và nhiều kích thước vùng nhìn, đổi lại chi phí cao và dễ nhầm nhánh. Không thể kết luận mạng sâu hơn sẽ chính xác hơn trước khi đo.

| Bước | Dòng trong forward | K/S/P | Cách tính cạnh hoặc độ dài | Kết quả | Tham số |
|---|---|---|---|---|---:|
| Conv1 | `x1 = F.relu(self.conv1(x))` | 3/1/1 | (32+2−3)//1+1=32 | 32×32×32 | 32×(3×3²+1)=896 |
| Conv2 | `x2 = F.relu(self.conv2(x1))` | 3/1/1 | (32+2−3)//1+1=32 | 32×32×32 | 32×(32×3²+1)=9.248 |
| + | `add1 = x1 + x2` | – | cùng 32×32×32 | 32×32×32 | 0 |
| Conv3 | `x3 = F.relu(self.conv3(add1))` | 3/1/1 | (32+2−3)//1+1=32 | 24×32×32 | 24×(32×3²+1)=6.936 |
| Conv4 | `x4 = F.relu(self.conv4(add1))` | 5/1/2 | (32+4−5)//1+1=32 | 40×32×32 | 40×(32×5²+1)=32.040 |
| CAT | `cat1 = torch.cat((x3, x4), dim=1)` | – | 24+40=64 kênh | 64×32×32 | 0 |
| MaxPool1 | `p1 = self.pool(cat1)` | 2/2/0 | (32+0−2)//2+1=16 | 64×16×16 | 0 |
| Conv5 | `x5 = F.relu(self.conv5(p1))` | 5/1/2 | (16+4−5)//1+1=16 | 64×16×16 | 64×(64×5²+1)=102.464 |
| Conv6 | `x6 = F.relu(self.conv6(x5))` | 3/1/1 | (16+2−3)//1+1=16 | 64×16×16 | 64×(64×3²+1)=36.928 |
| + | `add2 = p1 + x6` | – | cùng 64×16×16 | 64×16×16 | 0 |
| Conv7 | `x7 = F.relu(self.conv7(add2))` | 5/1/2 | (16+4−5)//1+1=16 | 48×16×16 | 48×(64×5²+1)=76.848 |
| Conv8 | `x8 = F.relu(self.conv8(add2))` | 3/1/1 | (16+2−3)//1+1=16 | 80×16×16 | 80×(64×3²+1)=46.160 |
| CAT | `cat2 = torch.cat((x7, x8), dim=1)` | – | 48+80=128 kênh | 128×16×16 | 0 |
| MaxPool2 | `p2 = self.pool(cat2)` | 2/2/0 | (16+0−2)//2+1=8 | 128×8×8 | 0 |
| Conv9 | `x9 = F.relu(self.conv9(p2))` | 3/1/1 | (8+2−3)//1+1=8 | 128×8×8 | 128×(128×3²+1)=147.584 |
| Conv10 | `x10 = F.relu(self.conv10(x9))` | 5/1/2 | (8+4−5)//1+1=8 | 96×8×8 | 96×(128×5²+1)=307.296 |
| Conv11 | `x11 = F.relu(self.conv11(x9))` | 3/1/1 | (8+2−3)//1+1=8 | 96×8×8 | 96×(128×3²+1)=110.688 |
| CAT | `cat3 = torch.cat((x10, x11), dim=1)` | – | 96+96=192 kênh | 192×8×8 | 0 |
| Conv12 | `x12 = F.relu(self.conv12(cat3))` | 5/1/2 | (8+4−5)//1+1=8 | 128×8×8 | 128×(192×5²+1)=614.528 |
| + | `add3 = x9 + x12` | – | cùng 128×8×8 | 128×8×8 | 0 |
| MaxPool3 | `p3 = self.pool(add3)` | 2/2/0 | (8+0−2)//2+1=4 | 128×4×4 | 0 |
| Conv13 | `x13 = F.relu(self.conv13(p3))` | 5/1/2 | (4+4−5)//1+1=4 | 192×4×4 | 192×(128×5²+1)=614.592 |
| Conv14 | `x14 = F.relu(self.conv14(x13))` | 3/1/1 | (4+2−3)//1+1=4 | 128×4×4 | 128×(192×3²+1)=221.312 |
| Conv15 | `x15 = F.relu(self.conv15(x13))` | 5/1/2 | (4+4−5)//1+1=4 | 128×4×4 | 128×(192×5²+1)=614.528 |
| CAT | `cat4 = torch.cat((x14, x15), dim=1)` | – | 128+128=256 kênh | 256×4×4 | 0 |
| Conv16 | `x16 = F.relu(self.conv16(cat4))` | 3/1/1 | (4+2−3)//1+1=4 | 256×4×4 | 256×(256×3²+1)=590.080 |
| Conv17 | `x17 = F.relu(self.conv17(x16))` | 5/1/2 | (4+4−5)//1+1=4 | 256×4×4 | 256×(256×5²+1)=1.638.656 |
| Conv18 | `x18 = F.relu(self.conv18(x17))` | 3/1/1 | (4+2−3)//1+1=4 | 256×4×4 | 256×(256×3²+1)=590.080 |
| + | `add4 = x16 + x18` | – | cùng 256×4×4 | 256×4×4 | 0 |
| Conv19 | `x19 = F.relu(self.conv19(add4))` | 5/1/2 | (4+4−5)//1+1=4 | 256×4×4 | 256×(256×5²+1)=1.638.656 |
| Conv20 | `x20 = F.relu(self.conv20(x19))` | 5/1/2 | (4+4−5)//1+1=4 | 256×4×4 | 256×(256×5²+1)=1.638.656 |
| Flatten | `flat = torch.flatten(x20, 1)` | – | 256×4×4=4096 | 4096 | 0 |
| FC1 | `f1 = F.relu(self.fc1(flat))` | – | 4096 vào, 1792 ra | 1792 | 1792×(4096+1)=7.341.824 |
| FC2 | `f2 = self.fc2(f1)` | – | 1792 vào, 10 ra | 10 | 10×(1792+1)=17.930 |

**Tổng Model 3** bằng 9.038.176 từ các Conv + 7.359.754 từ FC = **16.397.930**. Tất cả đều có thể học.

## C · Đổi một số thì sửa những dòng nào?

Nếu chỉ thay đầu ra của một Conv, tìm **tất cả** nơi dùng tensor của nó. Đến một Conv mới, cập nhật đầu vào. Nếu đầu ra của Conv mới giữ nguyên thì thường có thể dừng trên đường đó. Pool giữ C nên đi tiếp. Gặp Cat thì cộng lại C. Gặp Add thì sửa nhánh đối diện để bằng nhau. Khi thay K/S/P phải tính lại cả hai cạnh đến tận điểm nối hoặc Flatten.

Trong các bảng sau, `a` là số đầu ra **mới của dòng đang xét**. “Nhận” chỉ tham số đầu tiên của Conv2d hoặc Linear. “Ra” chỉ tham số thứ hai. Giữ các số khác như cũ nếu không nói thêm. Mỗi dòng đưa ra một cách sửa nhất quán.

### Model 1 · Các lớp phụ thuộc

| Lớp | Kết quả gốc | Nơi dùng trực tiếp | Nếu đổi đầu ra thành a |
|---|---|---|---|
| Conv1 | x1 · 32×32×32 | x2, x3 | Conv2 và Conv3 đều nhận a. cat1 vẫn 64. |
| Conv2 | x2 · 24×32×32 | cat1 | cat1 và p1 có a+40. Conv4 nhận a+40, Conv5 ra a+40 để cộng p1. Conv6 nhận a+40. |
| Conv3 | x3 · 40×32×32 | cat1 | cat1 và p1 có 24+a. Conv4 nhận 24+a, Conv5 ra 24+a để cộng p1. Conv6 nhận 24+a. |
| Conv4 | x4 · 64×16×16 | x5 | Conv5 nhận a, vẫn ra 64 cho add1. |
| Conv5 | x5 · 64×16×16 | add1 | Để p1 có a, cho Conv3 ra a−24 nếu a>24. Conv4 và Conv6 nhận a. Giữ Conv4 ra 64. |
| Conv6 | x6 · 96×8×8 | x7, x8, add2 | Conv7 và Conv8 nhận a. Conv9 ra a để cộng x6. Conv10 nhận a. |
| Conv7 | x7 · 48×8×8 | cat2 | cat2 có a+48. Conv9 nhận a+48, ra 96 để cộng x6. |
| Conv8 | x8 · 48×8×8 | cat2 | cat2 có 48+a. Conv9 nhận 48+a, ra 96. |
| Conv9 | x9 · 96×8×8 | add2 | Conv6 cũng phải ra a. Conv7, Conv8 và Conv10 nhận a. |
| Conv10 | x10 · 128×8×8 | flat | flat có 64a số. FC1 nhận 64a. Kiểm tra lại ngưỡng tham số. |
| FC1 | f1 · 768 | f2 | FC2 nhận a. Mỗi nơron thêm làm tăng 8.193 + 192 tham số. |
| FC2 | f2 · 192 | f3 | FC3 nhận a. FC1 không đổi. |
| FC3 | f3 · 10 | return | CIFAR-10 cần a=10. Đổi số lớp phải đổi nhãn, cách đánh giá và ma trận. |

### Model 2 · Các lớp phụ thuộc

| Lớp | Kết quả gốc | Nơi dùng trực tiếp | Nếu đổi đầu ra thành a |
|---|---|---|---|
| Conv1 | x1 · 48×32×32 | p1 | p1 có a kênh, Conv2 và Conv3 đều nhận a. cat1 và p2 có a+48, Conv4 nhận a+48. |
| Conv2 | x2 · 48×16×16 | add1 | Conv3 ra a cho add1. cat1 và p2 có 48+a. Conv4 nhận 48+a. |
| Conv3 | x3 · 48×16×16 | add1 | Conv2 ra a cho add1. Conv4 nhận 48+a. |
| Conv4 | x4 · 128×8×8 | x5, x6, x8 | Conv5, Conv6 và cả đường tắt Conv8 nhận a. cat2 giữ 256. |
| Conv5 | x5 · 128×8×8 | cat2 | cat2 có a+128. Conv7 nhận a+128. |
| Conv6 | x6 · 128×8×8 | cat2 | cat2 có 128+a. Conv7 nhận 128+a. |
| Conv7 | x7 · 256×4×4 | add2 | Conv8 ra a. Conv9 nhận a. cat3 có a+352, Conv10 nhận a+352. |
| Conv8 | x8 · 256×4×4 | add2 | Conv7 ra a để cộng. Conv9 nhận a, Conv10 nhận a+352. |
| Conv9 | x9 · 352×4×4 | cat3, add3 | Conv10 nhận 256+a và ra a cho add3. FC1 nhận 16a. |
| Conv10 | x10 · 352×4×4 | add3 | Conv9 cũng ra a cho add3. Conv10 nhận 256+a. FC1 nhận 16a. |
| FC1 | f1 · 10 | return | Đây là lớp cuối. Giữ a=10 khi dùng CIFAR-10. |

### Model 3 · Các lớp phụ thuộc

| Lớp | Kết quả gốc | Nơi dùng trực tiếp | Nếu đổi đầu ra thành a |
|---|---|---|---|
| Conv1 | x1 · 32×32×32 | x2, add1 | Conv2 nhận và ra a để cộng x1. Conv3 và Conv4 nhận a. |
| Conv2 | x2 · 32×32×32 | add1 | Conv1 ra a. Conv2 nhận a. Conv3 và Conv4 nhận a sau add1. |
| Conv3 | x3 · 24×32×32 | cat1 | cat1 và p1 có a+40. Conv5 nhận a+40. Conv6 ra a+40 để cộng p1. Conv7 và Conv8 nhận a+40. |
| Conv4 | x4 · 40×32×32 | cat1 | cat1 và p1 có 24+a. Conv5 nhận 24+a. Conv6 ra 24+a cho add2. Conv7 và Conv8 nhận 24+a. |
| Conv5 | x5 · 64×16×16 | x6 | Conv6 nhận a và giữ đầu ra 64 cho add2. |
| Conv6 | x6 · 64×16×16 | add2 | Đổi Conv4 ra a−24 nếu a>24 để p1 có a. Conv5, Conv7 và Conv8 nhận a. |
| Conv7 | x7 · 48×16×16 | cat2 | cat2 và p2 có a+80. Conv9 nhận a+80. |
| Conv8 | x8 · 80×16×16 | cat2 | cat2 và p2 có 48+a. Conv9 nhận 48+a. |
| Conv9 | x9 · 128×8×8 | x10, x11, add3 | Conv10 và Conv11 nhận a. Conv12 ra a cho add3. Conv13 nhận a sau p3. |
| Conv10 | x10 · 96×8×8 | cat3 | cat3 có a+96. Conv12 nhận a+96 và vẫn ra 128. |
| Conv11 | x11 · 96×8×8 | cat3 | cat3 có 96+a. Conv12 nhận 96+a. |
| Conv12 | x12 · 128×8×8 | add3 | Conv9 ra a cho add3. Conv10, Conv11 và Conv13 nhận a. |
| Conv13 | x13 · 192×4×4 | x14, x15 | Conv14 và Conv15 nhận a, mỗi lớp vẫn ra 128. |
| Conv14 | x14 · 128×4×4 | cat4 | cat4 có a+128. Conv16 nhận a+128. |
| Conv15 | x15 · 128×4×4 | cat4 | cat4 có 128+a. Conv16 nhận 128+a. |
| Conv16 | x16 · 256×4×4 | x17, add4 | Conv17 nhận a, Conv18 ra a để cộng x16. Conv19 nhận a. |
| Conv17 | x17 · 256×4×4 | x18 | Conv18 nhận a và vẫn ra 256 cho add4. |
| Conv18 | x18 · 256×4×4 | add4 | Conv16 ra a. Conv17 và Conv19 nhận a. |
| Conv19 | x19 · 256×4×4 | x20 | Conv20 nhận a. Giữ Conv20 ra 256 để giữ FC1. |
| Conv20 | x20 · 256×4×4 | flat | flat có 16a số. FC1 nhận 16a. |
| FC1 | f1 · 1792 | f2 | FC2 nhận a. |
| FC2 | f2 · 10 | return | Lớp cuối phải giữ a=10 cho dữ liệu hiện tại. |

## D · 32 bài sửa tại chỗ

**Cách tập.** Trong notebook ôn tập, chạy A, class cần dùng ở B và ô công cụ ở D một lần. Trong một cell tạm, sao chép nguyên class cần sửa, giữ nguyên tên. Đọc yêu cầu, tính nhẩm, sửa cell tạm, chạy lại định nghĩa class rồi chạy lệnh kiểm tra ở cuối câu. Sau mỗi bài chạy lại cell class gốc. Không cần chạm vào dữ liệu hay checkpoint. Mỗi lần thay class phải tạo đối tượng mới.

Hai khung trong mỗi câu chỉ trích **các dòng thay đổi**. Dòng `self... = nn...` ở `__init__`, phép tính ở `forward`, lệnh `test_model` ở ngoài class. Xóa dòng cũ không có trong bản mới. Giữ các dòng khác tại chỗ và cập nhật chú thích shape. Khi thêm lớp, khai báo nó trước `def forward` và gọi trước dòng sử dụng kết quả. Một số bài giữ tên cũ như `cat2` khi đổi toán tử để dễ thấy phần cần sửa. Khi dùng lâu dài, đổi tên đồng bộ ở mọi nơi và vẽ lại. Nhật ký đánh số Cat/Add theo **thứ tự thực thi**.

**Kết quả kiểm chứng.** Cả 32 bản sửa đều đã chạy forward, loss, backward và một bước SGD trên CPU với đầu vào ngẫu nhiên. Dòng “Đề gốc” chỉ kiểm tra kiến trúc và giao diện vào/ra. Đạt mục này chưa chứng minh độ chính xác. Câu 29 chỉ đổi batch kiểm tra. Câu 30 dùng cạnh 40 nên chạy lệnh riêng ở cuối câu, không gọi `show_summary` mặc định cho cạnh 32.

**Nên luyện theo ba lượt.** Lượt đầu thử 01, 02, 03, 13, 29. Lượt hai tập 06, 08, 10, 11, 12, 15, 19. Lượt cuối bốc ngẫu nhiên câu còn lại, tự vừa nói vừa sửa và đặt giới hạn ba phút.

### Thực hành Model 1

#### Câu 01 · Đổi Conv1 từ 32 lên 48 kênh.

**Kiến thức cần kiểm tra** — Nhận diện hai nơi đọc cùng tensor. **Dự đoán trước khi gõ** — conv1 48×32×32. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
self.conv2 = nn.Conv2d(32, 24, kernel_size=3, stride=1, padding=1)
self.conv3 = nn.Conv2d(32, 40, kernel_size=3, stride=1, padding=1)
```

**Sau**

```python
self.conv1 = nn.Conv2d(3, 48, kernel_size=3, stride=1, padding=1)
self.conv2 = nn.Conv2d(48, 24, kernel_size=3, stride=1, padding=1)
self.conv3 = nn.Conv2d(48, 40, kernel_size=3, stride=1, padding=1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Hai nhánh x2 và x3 cùng nhận toàn bộ x1. Em giữ tổng số kênh ra của chúng là 64.

**Chỗ dễ nhầm** — Chỉ sửa Conv2 sẽ khiến Conv3 chờ 32 kênh.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 6.876.906 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 02 · Đổi Conv2 từ 24 lên 32, giữ tổng số kênh của cat1.

**Kiến thức cần kiểm tra** — Giữ tổng kênh tại Cat. **Dự đoán trước khi gõ** — conv2 32×32×32, conv3 32×32×32. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv2 = nn.Conv2d(32, 24, kernel_size=3, stride=1, padding=1)
self.conv3 = nn.Conv2d(32, 40, kernel_size=3, stride=1, padding=1)
```

**Sau**

```python
self.conv2 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
self.conv3 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em bớt 8 kênh ở nhánh Conv3 để hai nhánh vẫn ghép thành 64.

**Chỗ dễ nhầm** — Đổi một nhánh đơn lẻ làm p1 lệch cả Conv4 lẫn add1.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 6.867.242 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 03 · Thử Conv4 dùng kernel 5.

**Kiến thức cần kiểm tra** — Liên hệ K và P. **Dự đoán trước khi gõ** — x4 và x5 đều 64×16×16. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
```

**Sau**

```python
self.conv4 = nn.Conv2d(64, 64, kernel_size=5, stride=1, padding=2)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em tăng p từ 1 lên 2 để giữ cạnh 16.

**Chỗ dễ nhầm** — Giữ p=1 làm nhánh x5 nhỏ hơn p1.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 6.932.778 tham số. **Đề gốc** — FAIL do thiếu Conv 3×3.

#### Câu 04 · Đổi stride Conv10 thành 2.

**Kiến thức cần kiểm tra** — Từ stride suy ra Flatten. **Dự đoán trước khi gõ** — conv10 128×4×4, flat 2048. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv10 = nn.Conv2d(96, 128, kernel_size=3, stride=1, padding=1)
self.fc1 = nn.Linear(8192, 768)
```

**Sau**

```python
self.conv10 = nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1)
self.fc1 = nn.Linear(2048, 768)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Cạnh cuối giảm từ 8 xuống 4. Em đổi FC1 để nhận 128×4×4.

**Chỗ dễ nhầm** — Nhập nhầm 128×8×8 gây lỗi nhân ma trận.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 2.148.650 tham số. **Đề gốc** — FAIL do khoảng tham số.

#### Câu 05 · Cho Conv10 chạy với padding bằng 0.

**Kiến thức cần kiểm tra** — Tính cạnh khi mất đệm. **Dự đoán trước khi gõ** — conv10 128×6×6, flat 4608. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv10 = nn.Conv2d(96, 128, kernel_size=3, stride=1, padding=1)
self.fc1 = nn.Linear(8192, 768)
```

**Sau**

```python
self.conv10 = nn.Conv2d(96, 128, kernel_size=3, stride=1, padding=0)
self.fc1 = nn.Linear(4608, 768)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Cửa sổ 3×3 trên cạnh 8 còn 6 vị trí. FC1 nhận 4.608 số.

**Chỗ dễ nhầm** — Bỏ đệm không đổi số kênh.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 4.114.730 tham số. **Đề gốc** — FAIL do khoảng tham số.

#### Câu 06 · Xóa Conv5.

**Kiến thức cần kiểm tra** — Nối tắt một lớp. **Dự đoán trước khi gõ** — add1 vẫn 64×16×16, bỏ x5. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv5 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
x5 = F.relu(self.conv5(x4))
add1 = p1 + x5
```

**Sau**

```python
add1 = p1 + x4
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Conv4 đã ra đúng 64 kênh cùng cạnh với p1. Em nối x4 vào add1.

**Chỗ dễ nhầm** — Còn gọi x5 sau khi xóa sẽ gây lỗi tên biến.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 6.830.314 tham số. **Đề gốc** — FAIL do thiếu Conv 3×3.

#### Câu 07 · Thêm một Conv 3×3 trước Flatten.

**Kiến thức cần kiểm tra** — Khai báo và sử dụng một lớp mới. **Dự đoán trước khi gõ** — conv11 128×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
flat = torch.flatten(x10, 1)
```

**Sau**

```python
self.conv11 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
x11 = F.relu(self.conv11(x10))
flat = torch.flatten(x11, 1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em thêm bộ lọc 128 ra 128, giữ cạnh 8 và đưa x11 tới flat.

**Chỗ dễ nhầm** — Nếu flat vẫn lấy x10 thì Conv11 không nhận gradient.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 7.014.826 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 08 · Bỏ MaxPool thứ hai.

**Kiến thức cần kiểm tra** — Liên hệ diện tích với FC. **Dự đoán trước khi gõ** — conv6 96×16×16, conv7 48×16×16, conv8 48×16×16, cat2 96×16×16, conv9 96×16×16, add2 96×16×16, conv10 128×16×16, flat 32768, fc1 192. Đầu ra `[4, 10]`.

**Trước**

```python
self.fc1 = nn.Linear(8192, 768)
self.fc2 = nn.Linear(768, 192)
p2 = self.pool(add1)
x6 = F.relu(self.conv6(p2))
```

**Sau**

```python
self.fc1 = nn.Linear(32768, 192)
self.fc2 = nn.Linear(192, 192)
x6 = F.relu(self.conv6(add1))
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em truyền trực tiếp add1 vào Conv6. Cạnh 16 làm chiều vào FC1 tăng gấp 4. Giảm neuron ẩn để giới hạn bộ nhớ.

**Chỗ dễ nhầm** — Giữ FC1 rộng 768 sẽ làm số tham số tăng mạnh.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 6.756.074 tham số. **Đề gốc** — FAIL do số lần Pool.

#### Câu 09 · Thêm một MaxPool sau Conv10.

**Kiến thức cần kiểm tra** — Đếm lần gọi Pool. **Dự đoán trước khi gõ** — pool3 128×4×4, flat 2048. Đầu ra `[4, 10]`.

**Trước**

```python
self.fc1 = nn.Linear(8192, 768)
flat = torch.flatten(x10, 1)
```

**Sau**

```python
self.fc1 = nn.Linear(2048, 768)
p3 = self.pool(x10)
flat = torch.flatten(p3, 1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em gọi lại self.pool, chuyển 8 thành 4 rồi trải 2.048 số.

**Chỗ dễ nhầm** — Một đối tượng pool có thể được gọi nhiều lần.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 2.148.650 tham số. **Đề gốc** — FAIL do số lần Pool, khoảng tham số.

#### Câu 10 · Xóa nhánh Conv8.

**Kiến thức cần kiểm tra** — Xóa mọi tham chiếu của nhánh. **Dự đoán trước khi gõ** — x7 vào Conv9 là 48×8×8, x9 ra 96×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv8 = nn.Conv2d(96, 48, kernel_size=3, stride=1, padding=1)
self.conv9 = nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1)
x8 = F.relu(self.conv8(x6))
cat2 = torch.cat((x7, x8), dim=1)
x9 = F.relu(self.conv9(cat2))
```

**Sau**

```python
self.conv9 = nn.Conv2d(48, 96, kernel_size=3, stride=1, padding=1)
x9 = F.relu(self.conv9(x7))
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em bỏ cat2, nối x7 có 48 kênh vào Conv9, vẫn xuất 96 kênh để cộng x6.

**Chỗ dễ nhầm** — Cần kiểm tra cả hai đầu Conv9.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 6.784.250 tham số. **Đề gốc** — FAIL do thiếu Conv 3×3, số lần Cat.

#### Câu 11 · Đổi cat2 thành phép cộng.

**Kiến thức cần kiểm tra** — Phân biệt tổng với ghép. **Dự đoán trước khi gõ** — x7+x8 cho 48×8×8, x9 ra 96×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv9 = nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1)
cat2 = torch.cat((x7, x8), dim=1)
```

**Sau**

```python
self.conv9 = nn.Conv2d(48, 96, kernel_size=3, stride=1, padding=1)
cat2 = x7 + x8
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Hai nhánh 48 kênh khớp. Em dùng tổng 48 kênh thay cho ghép 96 kênh.

**Chỗ dễ nhầm** — Phép cộng không làm gấp đôi C.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 6.825.770 tham số. **Đề gốc** — FAIL do số lần Cat, số lần cộng.

#### Câu 12 · Đổi add2 thành cat.

**Kiến thức cần kiểm tra** — Tính số kênh ghép. **Dự đoán trước khi gõ** — ghép x6 với x9 cho 192×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv10 = nn.Conv2d(96, 128, kernel_size=3, stride=1, padding=1)
add2 = x6 + x9
```

**Sau**

```python
self.conv10 = nn.Conv2d(192, 128, kernel_size=3, stride=1, padding=1)
add2 = torch.cat((x6, x9), dim=1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em ghép hai nhánh 96 kênh, Conv10 phải nhận 192.

**Chỗ dễ nhầm** — Không ghép theo dim=0 vì đó là batch.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 6.977.834 tham số. **Đề gốc** — FAIL do số lần Cat, số lần cộng.

#### Câu 13 · Giảm FC1 từ 768 còn 600 nơron.

**Kiến thức cần kiểm tra** — Giảm tham số ở đầu phân loại. **Dự đoán trước khi gõ** — fc1 600. Đầu ra `[4, 10]`.

**Trước**

```python
self.fc1 = nn.Linear(8192, 768)
self.fc2 = nn.Linear(768, 192)
```

**Sau**

```python
self.fc1 = nn.Linear(8192, 600)
self.fc2 = nn.Linear(600, 192)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em sửa cả số đầu vào FC2 thành 600. Giảm mỗi neuron FC1 loại 8.193 tham số tại FC1 và 192 tại FC2.

**Chỗ dễ nhầm** — Không đổi FC3 vì đầu ra FC2 giữ nguyên.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 5.458.562 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 14 · Xóa FC2.

**Kiến thức cần kiểm tra** — Xóa lớp ẩn. **Dự đoán trước khi gõ** — f1 có 768 số, f3 có 10. Đầu ra `[4, 10]`.

**Trước**

```python
self.fc2 = nn.Linear(768, 192)
self.fc3 = nn.Linear(192, 10)
f2 = F.relu(self.fc2(f1))
f3 = self.fc3(f2)
```

**Sau**

```python
self.fc3 = nn.Linear(768, 10)
f3 = self.fc3(f1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em nối 768 đầu ra FC1 thẳng vào FC3.

**Chỗ dễ nhầm** — Không đưa 768 điểm ẩn ra làm kết quả phân loại.

**Chạy lại** `test_model(Model1(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 6.725.354 tham số. **Đề gốc** — FAIL do số FC.

### Thực hành Model 2

#### Câu 15 · Đổi hai nhánh cộng đầu từ 48 lên 64.

**Kiến thức cần kiểm tra** — Đồng bộ hai vế và nhánh ghép. **Dự đoán trước khi gõ** — conv2 64×16×16, conv3 64×16×16, add1 64×16×16, cat1 112×16×16, pool2 112×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv2 = nn.Conv2d(48, 48, kernel_size=5, stride=1, padding=2)
self.conv3 = nn.Conv2d(48, 48, kernel_size=5, stride=1, padding=2)
self.conv4 = nn.Conv2d(96, 128, kernel_size=5, stride=1, padding=2)
```

**Sau**

```python
self.conv2 = nn.Conv2d(48, 64, kernel_size=5, stride=1, padding=2)
self.conv3 = nn.Conv2d(48, 64, kernel_size=5, stride=1, padding=2)
self.conv4 = nn.Conv2d(112, 128, kernel_size=5, stride=1, padding=2)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em đổi đồng thời Conv2 và Conv3. Cat1 nhận 48 và 64 nên Conv4 phải nhận 112.

**Chỗ dễ nhầm** — Một vế 64 và một vế 48 không cộng được.

**Chạy lại** `test_model(Model2(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 11.453.706 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 16 · Bỏ phép cộng add1 nhưng giữ cả hai nhánh.

**Kiến thức cần kiểm tra** — Ghép ba tensor. **Dự đoán trước khi gõ** — cat1 144×16×16, p2 144×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv4 = nn.Conv2d(96, 128, kernel_size=5, stride=1, padding=2)
add1 = x2 + x3
cat1 = torch.cat((p1, add1), dim=1)
```

**Sau**

```python
self.conv4 = nn.Conv2d(144, 128, kernel_size=5, stride=1, padding=2)
cat1 = torch.cat((p1, x2, x3), dim=1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em ghép ba tensor theo kênh. P2 mang 144 kênh, nên điều chỉnh Conv4.

**Chỗ dễ nhầm** — Chỉ ghép theo chiều kênh khi ba tensor có cùng B, H, W.

**Chạy lại** `test_model(Model2(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 11.517.674 tham số. **Đề gốc** — FAIL do số lần cộng.

#### Câu 17 · Đổi Conv5 thành 96 kênh.

**Kiến thức cần kiểm tra** — Thay độc lập một nhánh. **Dự đoán trước khi gõ** — conv5 96×8×8, cat2 224×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv5 = nn.Conv2d(128, 128, kernel_size=5, stride=1, padding=2)
self.conv7 = nn.Conv2d(256, 256, kernel_size=5, stride=2, padding=2)
```

**Sau**

```python
self.conv5 = nn.Conv2d(128, 96, kernel_size=5, stride=1, padding=2)
self.conv7 = nn.Conv2d(224, 256, kernel_size=5, stride=2, padding=2)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Conv6 giữ 128, do đó cat2 có 224 kênh. Conv7 vẫn ra 256 để cộng x8.

**Chỗ dễ nhầm** — Chỉ cần đồng bộ đầu ra hai nhánh tại phép cộng.

**Chạy lại** `test_model(Model2(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 11.056.842 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 18 · Bỏ cat2 nhưng giữ hai nhánh.

**Kiến thức cần kiểm tra** — Điều kiện thay Cat bằng Add. **Dự đoán trước khi gõ** — x5+x6 có 128×8×8, x7 vẫn 256×4×4. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv7 = nn.Conv2d(256, 256, kernel_size=5, stride=2, padding=2)
cat2 = torch.cat((x5, x6), dim=1)
```

**Sau**

```python
self.conv7 = nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2)
cat2 = x5 + x6
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em thay ghép bằng cộng rồi giảm kênh đầu vào Conv7 về 128.

**Chỗ dễ nhầm** — Phải giữ s=2 ở Conv7 để khớp Conv8.

**Chạy lại** `test_model(Model2(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 10.544.874 tham số. **Đề gốc** — FAIL do số lần Cat, số lần cộng.

#### Câu 19 · Đổi stride Conv7 về 1.

**Kiến thức cần kiểm tra** — Đồng bộ hai stride. **Dự đoán trước khi gõ** — conv7 256×8×8, conv8 256×8×8, add2 256×8×8, conv9 352×8×8, cat3 608×8×8, conv10 352×8×8, add3 352×8×8, flat 22528. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv7 = nn.Conv2d(256, 256, kernel_size=5, stride=2, padding=2)
self.conv8 = nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2)
self.fc1 = nn.Linear(5632, 10)
```

**Sau**

```python
self.conv7 = nn.Conv2d(256, 256, kernel_size=5, stride=1, padding=2)
self.conv8 = nn.Conv2d(128, 256, kernel_size=5, stride=1, padding=2)
self.fc1 = nn.Linear(22528, 10)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Conv8 cũng phải về 1. Hai nhánh ra 8×8 và FC nhận 352×8×8.

**Chỗ dễ nhầm** — Chỉ sửa một nhánh sẽ lỗi add2.

**Chạy lại** `test_model(Model2(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 11.533.034 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 20 · Tăng số tham số bằng cách tăng Conv9 và Conv10.

**Kiến thức cần kiểm tra** — Tăng tham số trong giới hạn. **Dự đoán trước khi gõ** — conv9 384×4×4, cat3 640×4×4, conv10 384×4×4, add3 384×4×4, flat 6144. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv9 = nn.Conv2d(256, 352, kernel_size=5, stride=1, padding=2)
self.conv10 = nn.Conv2d(608, 352, kernel_size=5, stride=1, padding=2)
self.fc1 = nn.Linear(5632, 10)
```

**Sau**

```python
self.conv9 = nn.Conv2d(256, 384, kernel_size=5, stride=1, padding=2)
self.conv10 = nn.Conv2d(640, 384, kernel_size=5, stride=1, padding=2)
self.fc1 = nn.Linear(6144, 10)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em chọn 384 cho hai vế cộng cuối. Cat3 nhận 256+384 và FC nhận 384×4×4.

**Chỗ dễ nhầm** — Dễ quên cat3 lấy cả add2 lẫn x9.

**Chạy lại** `test_model(Model2(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 12.367.658 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 21 · Bỏ nhánh Conv8 và phép cộng add2.

**Kiến thức cần kiểm tra** — Tìm mọi đường dùng tensor vừa bỏ. **Dự đoán trước khi gõ** — x7 256×4×4, cat3 608×4×4. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv8 = nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2)
x8 = F.relu(self.conv8(x4))
add2 = x7 + x8
x9 = F.relu(self.conv9(add2))
cat3 = torch.cat((add2, x9), dim=1)
```

**Sau**

```python
x9 = F.relu(self.conv9(x7))
cat3 = torch.cat((x7, x9), dim=1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em dùng x7 thay cho add2 ở cả Conv9 và cat3.

**Chỗ dễ nhầm** — Cần tìm mọi chỗ sử dụng add2.

**Chạy lại** `test_model(Model2(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 10.544.618 tham số. **Đề gốc** — FAIL do thiếu Conv 5×5, số lần cộng.

#### Câu 22 · Chia x4 theo tỉ lệ 1:3 thay vì đưa cả 128 kênh vào Conv5 và Conv6.

**Kiến thức cần kiểm tra** — Cắt kênh và giữ đường tắt. **Dự đoán trước khi gõ** — hai lát 32×8×8 và 96×8×8, cat2 256×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv5 = nn.Conv2d(128, 128, kernel_size=5, stride=1, padding=2)
self.conv6 = nn.Conv2d(128, 128, kernel_size=5, stride=1, padding=2)
x5 = F.relu(self.conv5(x4))
x6 = F.relu(self.conv6(x4))
```

**Sau**

```python
self.conv5 = nn.Conv2d(32, 128, kernel_size=5, stride=1, padding=2)
self.conv6 = nn.Conv2d(96, 128, kernel_size=5, stride=1, padding=2)
x5 = F.relu(self.conv5(x4[:, :32]))
x6 = F.relu(self.conv6(x4[:, 32:]))
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em cấp 32 kênh đầu và 96 kênh còn lại cho hai bộ lọc. Conv8 vẫn nhận toàn bộ x4.

**Chỗ dễ nhầm** — Chỉ cắt trục kênh. Dùng [:, :32] và [:, 32:] để giữ batch.

**Chạy lại** `test_model(Model2(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 10.954.474 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 23 · Đổi tỉ lệ chia thử từ 1:3 sang 1:1.

**Kiến thức cần kiểm tra** — Tính lại hai lát cắt. **Dự đoán trước khi gõ** — hai lát 64×8×8, cat2 256×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv5 = nn.Conv2d(128, 128, kernel_size=5, stride=1, padding=2)
self.conv6 = nn.Conv2d(128, 128, kernel_size=5, stride=1, padding=2)
x5 = F.relu(self.conv5(x4))
x6 = F.relu(self.conv6(x4))
```

**Sau**

```python
self.conv5 = nn.Conv2d(64, 128, kernel_size=5, stride=1, padding=2)
self.conv6 = nn.Conv2d(64, 128, kernel_size=5, stride=1, padding=2)
x5 = F.relu(self.conv5(x4[:, :64]))
x6 = F.relu(self.conv6(x4[:, 64:]))
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Trên bản gốc em tách 128 kênh thành hai phần 64. Nếu tiếp tục câu trước, thay mốc 32 bằng 64.

**Chỗ dễ nhầm** — Cả hai khai báo phải nhận 64 kênh.

**Chạy lại** `test_model(Model2(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 10.954.474 tham số. **Đề gốc** — PASS về kiến trúc.

### Thực hành Model 3

#### Câu 24 · Đổi kernel Conv4 từ 5 sang 3.

**Kiến thức cần kiểm tra** — Kiểm tra định mức kernel. **Dự đoán trước khi gõ** — x4 40×32×32, cat1 64×32×32. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv4 = nn.Conv2d(32, 40, kernel_size=5, stride=1, padding=2)
```

**Sau**

```python
self.conv4 = nn.Conv2d(32, 40, kernel_size=3, stride=1, padding=1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em dùng p=1 để giữ cạnh 32 như Conv3. Kiểm kê số Conv5 sẽ giảm một.

**Chỗ dễ nhầm** — Giữ p=2 sẽ làm cạnh thành 34.

**Chạy lại** `test_model(Model3(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 16.377.450 tham số. **Đề gốc** — FAIL do thiếu Conv 5×5.

#### Câu 25 · Đổi số kênh Conv10 từ 96 thành 128.

**Kiến thức cần kiểm tra** — Theo dõi kênh qua Cat. **Dự đoán trước khi gõ** — conv10 128×8×8, cat3 224×8×8. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv10 = nn.Conv2d(128, 96, kernel_size=5, stride=1, padding=2)
self.conv12 = nn.Conv2d(192, 128, kernel_size=5, stride=1, padding=2)
```

**Sau**

```python
self.conv10 = nn.Conv2d(128, 128, kernel_size=5, stride=1, padding=2)
self.conv12 = nn.Conv2d(224, 128, kernel_size=5, stride=1, padding=2)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Cat3 thành 224. Em đổi Conv12 để nhận 224 và vẫn ra 128.

**Chỗ dễ nhầm** — Giữ nguyên add3 vì đầu ra Conv12 chưa đổi.

**Chạy lại** `test_model(Model3(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 16.602.762 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 26 · Giảm Conv17 xuống 192 kênh.

**Kiến thức cần kiểm tra** — Bảo toàn đường tắt. **Dự đoán trước khi gõ** — conv17 192×4×4. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv17 = nn.Conv2d(256, 256, kernel_size=5, stride=1, padding=2)
self.conv18 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
```

**Sau**

```python
self.conv17 = nn.Conv2d(256, 192, kernel_size=5, stride=1, padding=2)
self.conv18 = nn.Conv2d(192, 256, kernel_size=3, stride=1, padding=1)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Conv18 nhận 192 nhưng cần trả lại 256 để cộng được x16.

**Chỗ dễ nhầm** — Không đổi cả đầu ra Conv18 nếu x16 vẫn có 256.

**Chạy lại** `test_model(Model3(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 15.840.810 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 27 · Bỏ cộng add4, chỉ giữ x18.

**Kiến thức cần kiểm tra** — Bỏ đường tắt. **Dự đoán trước khi gõ** — x18 vào Conv19 là 256×4×4. Đầu ra `[4, 10]`.

**Trước**

```python
add4 = x16 + x18
x19 = F.relu(self.conv19(add4))
```

**Sau**

```python
x19 = F.relu(self.conv19(x18))
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em bỏ dòng cộng và cho Conv19 dùng x18 trực tiếp. x16 vẫn cấp dữ liệu cho Conv17.

**Chỗ dễ nhầm** — Xóa luôn Conv16 sẽ làm đứt nhánh chính.

**Chạy lại** `test_model(Model3(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 16.397.930 tham số. **Đề gốc** — FAIL do số lần cộng.

#### Câu 28 · Thêm FC ẩn 256 nơron.

**Kiến thức cần kiểm tra** — Chèn một lớp ẩn. **Dự đoán trước khi gõ** — fc3 256. Đầu ra `[4, 10]`.

**Trước**

```python
self.fc2 = nn.Linear(1792, 10)
f2 = self.fc2(f1)
```

**Sau**

```python
self.fc2 = nn.Linear(256, 10)
self.fc3 = nn.Linear(1792, 256)
f3 = F.relu(self.fc3(f1))
f2 = self.fc2(f3)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em đặt FC mới giữa FC1 và FC2. Sau FC ẩn có ReLU, đầu cuối vẫn 10 logits.

**Chỗ dễ nhầm** — Đây là biến thể vấn đáp vì Model 3 yêu cầu đúng hai FC.

**Chạy lại** `test_model(Model3(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 16.841.578 tham số. **Đề gốc** — FAIL do số FC.

#### Câu 29 · Đổi batch size từ 4 sang 7.

**Kiến thức cần kiểm tra** — Phân biệt B và C. **Dự đoán trước khi gõ** — mọi tensor có B=7, flat là [7,4096]. Đầu ra `[7, 10]`.

**Trước**

```python
test_model(Model3(), batch=4, side=32)
```

**Sau**

```python
test_model(Model3(), batch=7, side=32)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em chỉ thay batch của dữ liệu thử. Flatten giữ lại B nên trọng số không đổi.

**Chỗ dễ nhầm** — Không dùng view(4, -1).

**Chạy lại** `test_model(Model3(), batch=7, side=32)`. Đã chạy **PASS** về kỹ thuật, 16.397.930 tham số. **Đề gốc** — PASS về kiến trúc.

#### Câu 30 · Thử ảnh đầu vào 40×40.

**Kiến thức cần kiểm tra** — Tính lại diện tích cuối. **Dự đoán trước khi gõ** — p1 64×20×20, p2 128×10×10, p3 128×5×5, flat 6400. Đầu ra `[4, 10]`.

**Trước**

```python
self.fc1 = nn.Linear(4096, 1792)
test_model(Model3(), batch=4, side=32)
```

**Sau**

```python
self.fc1 = nn.Linear(6400, 1792)
test_model(Model3(), batch=4, side=40)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Ba Pool lần lượt cho cạnh 20, 10 và 5. FC1 nhận 6.400 phần tử.

**Chỗ dễ nhầm** — Đây là đầu vào giả lập. CIFAR-10 gốc vẫn dùng cạnh 32.

**Chạy lại** `test_model(Model3(), batch=4, side=40)`. Đã chạy **PASS** về kỹ thuật, 20.526.698 tham số. **Đề gốc** — FAIL do khoảng tham số, kích thước ảnh.

#### Câu 31 · Chuyển đầu ra sang 5 lớp.

**Kiến thức cần kiểm tra** — Liên hệ số nhãn với đầu ra. **Dự đoán trước khi gõ** — fc2 5. Đầu ra `[4, 5]`.

**Trước**

```python
self.fc2 = nn.Linear(1792, 10)
```

**Sau**

```python
self.fc2 = nn.Linear(1792, 5)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Em giữ FC1, giảm FC2 còn 5 điểm. Khi học thật cần chọn và ánh xạ nhãn về 0–4, cập nhật báo cáo.

**Chỗ dễ nhầm** — Không dùng nhãn 5–9 với năm logits.

**Chạy lại** `test_model(Model3(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 16.388.965 tham số. **Đề gốc** — FAIL do số lớp đầu ra.

#### Câu 32 · Đổi Conv13 từ 192 lên 224.

**Kiến thức cần kiểm tra** — Đọc hai nhánh cùng nguồn. **Dự đoán trước khi gõ** — conv13 224×4×4. Đầu ra `[4, 10]`.

**Trước**

```python
self.conv13 = nn.Conv2d(128, 192, kernel_size=5, stride=1, padding=2)
self.conv14 = nn.Conv2d(192, 128, kernel_size=3, stride=1, padding=1)
self.conv15 = nn.Conv2d(192, 128, kernel_size=5, stride=1, padding=2)
```

**Sau**

```python
self.conv13 = nn.Conv2d(128, 224, kernel_size=5, stride=1, padding=2)
self.conv14 = nn.Conv2d(224, 128, kernel_size=3, stride=1, padding=1)
self.conv15 = nn.Conv2d(224, 128, kernel_size=5, stride=1, padding=2)
```

**Cách giải thích khi thầy hỏi vì sao phải sửa các dòng trên**

> Conv14 và Conv15 cùng đọc x13, nên sửa cả hai đầu vào. Cat4 vẫn 256.

**Chỗ dễ nhầm** — Chiều ra hai nhánh không nhất thiết bằng số kênh x13.

**Chạy lại** `test_model(Model3(), batch=4, side=32)`. Đã chạy **PASS** về kỹ thuật, 16.639.626 tham số. **Đề gốc** — PASS về kiến trúc.

## Khi màn hình báo lỗi

### Đọc lỗi đầu tiên giống lúc thầy yêu cầu đổi số

Thử đổi riêng Conv2 của Model 1 từ 24 lên 32 rồi chạy lại. Đây là kết quả đã kiểm tra trên bản sao.

> Lỗi tại conv4, đầu vào [(4, 72, 16, 16)] … expected … to have 64 channels, but got 72 channels instead

Đọc ngược từ Conv4. Đầu vào là p1. Pool giữ C nên cat1 đã có 72. Hai nhánh vừa tạo 32 + 40 = 72. Thầy yêu cầu giữ cat1 thì trả lời “Em giảm nhánh Conv3 xuống 32 như câu 02”. Nếu thầy yêu cầu giữ Conv3, đổi Conv4 nhận 72, rồi dừng để dự đoán lỗi tiếp theo. Phép cộng p1 + x5 sẽ gặp 72 và 64. Cho Conv5 ra 72 rồi sửa Conv6 nhận 72. Sau Conv6 vẫn ra 96, các lớp sau giữ nguyên.

Ba lỗi khác đã thử riêng trên bản sao là nhánh x3 có cạnh 16 trong khi x2 có cạnh 32, cộng p1 với một kênh của x5, và FC1 khai báo nhận 8.193 thay vì 8.192. Hàm kiểm tra báo đúng vị trí Cat, Add và FC1. Đã so từng trọng số gốc trước và sau một lượt chạy thử Model 1, tất cả đều giữ nguyên.

| Dấu hiệu | Cần kiểm tra ngay |
|---|---|
| expected … channels, but got … | Đọc số kênh thực tế trước Conv. Tìm Cat, Split hoặc lớp đổi kênh ngay trước nó. |
| Sizes of tensors must match | In cả hai shape trước Cat. So B, H, W, rồi kiểm tra dim=1. |
| Hai vế cộng lệch | So C trước, sau đó so H,W. Tìm stride, padding hoặc Pool chỉ nằm ở một nhánh. |
| mat1 and mat2 shapes cannot be multiplied | Lấy C×H×W cuối, so với số đầu tiên của FC1. |
| Thiếu gradient | Lớp có được gọi không? Đầu ra của nó có đi tới loss không? |
| Chạy xong vẫn ra shape cũ | Chạy lại định nghĩa class và tạo model mới. Kiểm tra đúng class đang dùng. |
| Checkpoint không tương thích | Quay lại lớp gốc để đánh giá. Dùng model mới để thử thay đổi. |

**Bài tự kiểm cuối.** Đóng phần đáp án. Giải thích tại sao đổi Conv2 của Model 1 từ 24 lên 32 có hai cách sửa. Một cách giữ tổng 64. Cách kia giữ Conv3 ra 40, chấp nhận 72, rồi lần theo bảng C. Nói tên các lớp bị ảnh hưởng trước khi mở code.
