# Báo cáo Day 18

Mã số: 2A202603127
Level: L2
Link fork GitHub: https://github.com/23010769-sketch/K5-L2-DAY18-LuongQuocViet-2A202603127-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU CUDA (device 0 trong các tệp kết quả; không lưu tên GPU cụ thể).

## 1. Dữ liệu và rà nhãn

Dữ liệu gồm 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh synthetic để train và 24 ảnh synthetic để đo domain gap. Hai lớp là `person` và `car`. Bộ nhãn đã rà nằm ở `results/test_labels.xml` và `results/train_labels.xml`; nhãn YOLO tương ứng nằm trong `datasets/test_real/` và `datasets/real_train/`. Cả sáu lượt chạy đều dùng seed 0 và cùng mã bộ nhãn `cff0793bb9b1`.

| Tập ảnh | Số ảnh | Giữ nguyên | Chỉnh | Thêm | Xóa | Car sau lọc | Person sau lọc |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_real | 24 | 123 | 8 | 3 | 12 | 107 | 27 |
| real_train | 30 | 133 | 10 | 19 | 34 | 145 | 17 |

Các số trên được tính bằng hàm `edits` của lab, so với nhãn sơ bộ sau khi bỏ box có diện tích dưới 144 pixel. Hàm ghép box theo tọa độ và IoU, nên số chỉnh/thêm/xóa là thống kê của công cụ, không phải số thao tác chuột.

Các lỗi cần xử lý gồm box chưa bao hết phần nhìn thấy, box thừa và người bị bỏ sót. Đối chiếu XML cho thấy ở `r027.jpg`, box car bên trái đổi từ `(3, 163, 51, 183)` thành `(3, 163, 52, 192)`; ở `r050.jpg`, box car đổi từ `(333, 133, 369, 153)` thành `(333, 133, 386, 153)`. Tại `r058.jpg`, box person từ `(342, 144, 353, 164)` được mở lên `(341, 127, 353, 164)` và có thêm box người quanh nhóm đang qua đường.

`r058.jpg` là trường hợp khó vì nhiều người đứng gần nhau và một phần cơ thể bị che. Cần phân biệt từng người, tránh gộp hoặc đếm trùng khi các box chồng nhau; đây cũng là một nguồn sai số nhãn cần lưu ý khi diễn giải kết quả. Quy tắc rà là giữ người đi bộ/đứng, bỏ người đang đi xe và vẽ theo phần nhìn thấy. Các hình tổng hợp để đối chiếu là `results/test_labels.jpg` và `results/train_labels.jpg`.

Bản báo cáo giữ nguyên bộ nhãn đã dùng cho cả sáu lượt train, mã `cff0793bb9b1`. Bộ nhãn này còn một hạn chế đã xác định: một box car trong `r045.jpg` và hai box car trong `r050.jpg` phủ lên nắp ca-pô của xe gắn camera. Các kết quả dưới đây vẫn phản ánh đúng bộ nhãn được giữ lại, nhưng lỗi nhãn train này có thể ảnh hưởng việc học; lệnh kiểm tra kỹ thuật không xác nhận mọi nhãn đều đúng về mặt thị giác.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 51.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 55.0 | 62.9 | 47.2 | 82.5 |
| synth_only | 48.6 | 51.2 | 46.0 | 100.0 |

Baseline `real_only` dùng 30 ảnh thật, còn `synth_only` dùng toàn bộ 448 ảnh synthetic. Cả hai không bật augmentation. Chênh lệch của `synth_only` là `100.0 - 48.6 = 51.4` điểm AP50. Khi chuyển từ ảnh mô phỏng sang ảnh thật, AP50 giảm mạnh dù model nhận diện tốt trên 24 ảnh synthetic. So với `real_only`, `synth_only` thấp hơn 6.4 điểm AP50 thật, cho thấy chỉ dùng synthetic chưa đủ để thích nghi với tập ảnh thật này.

Trong `results/synth_only_misses.jpg`, ảnh `r028.jpg` có nhiều box đỏ ở hàng xe xa và người bên đường. Chẳng hạn người tại `(230, 134, 249, 180)` không có dự đoán cùng lớp đạt đồng thời confidence 0.25 và IoU 0.5. Người này nhỏ và ở vùng tối, trong khi ảnh synthetic trong `results/synth_only_batch.jpg` thường có người nổi bật, ít vật thể chen chúc hơn. Khác biệt về kích thước, che khuất, nền và ánh sáng là những nguyên nhân có thể góp phần tạo gap; phép đo hiện tại không tách riêng được tác động của từng nguyên nhân.

Recall thật của `synth_only` chỉ đạt 37.3%, thấp hơn 56.7% của `real_only`, trong khi precision đạt 90.9%. Vì vậy precision cao chưa đủ để kết luận model tốt: nhiều vật thể thật vẫn bị bỏ sót ở ngưỡng confidence 0.25. AP50 được tính từ đường precision–recall, không chỉ từ một ngưỡng confidence này.

## 3. Quá trình thử nghiệm

Các thử nghiệm giữ `real=1`, `iterations=400`, `imgsz=480`, `freeze=10` và seed 0. Không dùng danh sách loại ảnh hoặc bộ lọc ngày/đêm, mưa, sương, số vật thể. Hàm `pick_synth` chọn ảnh bằng thứ tự hash theo seed; với cùng seed, 100 ảnh của `thu2` là tập con của 200 ảnh của `thu1`. Không có ảnh thật ngoài dữ liệu đề bài; tập `test_real` chỉ dùng để đánh giá và chọn cấu hình.

| Lượt | So với | Thay đổi | AP50 thật | Chênh so với lượt đối chiếu |
|---|---|---|---:|---:|
| thu1 | real_only | Thêm 200 ảnh synthetic | 68.0 | +13.0 |
| thu2 | thu1 | Giảm synthetic từ 200 xuống 100 | 58.6 | -9.4 |
| thu3 | thu2 | Thêm fliplr=0.5 | 62.8 | +4.2 |
| thu4 | thu3 | Thêm mosaic=0.5, giữ fliplr=0.5 | 66.8 | +4.0 |

`thu1`: giả thuyết là thêm 200 ảnh synthetic sẽ bổ sung tình huống huấn luyện và tăng AP50 ảnh thật. Kết quả đạt 68.0, tăng 13.0 điểm so với `real_only`; AP50 car tăng từ 62.9 lên 69.9, person tăng từ 47.2 lên 66.1. Kết quả ủng hộ việc trộn dữ liệu trong lần chạy này. Giữ cấu hình này làm ứng viên và dùng `thu2` để đối chiếu ảnh hưởng của số lượng synthetic.

`thu2`: giả thuyết là giảm xuống 100 ảnh synthetic sẽ giảm sự lấn át ảnh thật. Kết quả chỉ đạt 58.6, giảm 9.4 điểm so với `thu1`, nên dữ liệu hiện tại không ủng hộ giả thuyết đó. Tuy vẫn cao hơn baseline thật 3.6 điểm, cấu hình này không được chọn làm kết quả cuối. `thu3` tiếp tục dùng cùng nhóm 100 ảnh để đo riêng tác động của lật ngang.

`thu3`: bật augmentation đơn giản `fliplr=0.5`, giả thuyết là lật ngang giúp nhận diện vật ở hai phía đường. AP50 thật tăng 4.2 điểm so với `thu2`. AP50 person tăng từ 50.6 lên 60.6 và recall person tăng từ 48.1% lên 70.4%, nhưng AP50 car giảm từ 66.6 xuống 65.1. Lật ngang có lợi cho chỉ số chung trong cặp đối chiếu này, song vẫn chưa vượt `thu1`; `thu4` giữ lật ngang và bổ sung mosaic để đánh giá thêm augmentation nâng cao.

`thu4`: thêm `mosaic=0.5` với giả thuyết ghép ảnh sẽ tăng đa dạng vị trí và kích thước. AP50 thật đạt 66.8, tăng 4.0 điểm so với `thu3`; AP50 person đạt 67.1, cao nhất trong sáu lượt. Tuy nhiên AP50 chung vẫn thấp hơn `thu1` 1.2 điểm và AP50 car thấp hơn 3.5 điểm. Vì tiêu chí chọn là AP50 chung trên ảnh thật, cấu hình cuối vẫn là `thu1`.

Đối chiếu ảnh thực sự đưa vào model: `results/thu1_batch.jpg` giữ bố cục từng cảnh; `results/thu3_batch.jpg` cho thấy người và xe vẫn nhận ra được sau lật ngang, các box đi cùng vật thể. `results/thu4_batch.jpg` có các cảnh ghép, ví dụ ô `r046.jpg` chứa hai phần cảnh với nhiều xe nhỏ; box vẫn nằm trên phần vật thể nhìn thấy, nhưng một số vật ở mép ảnh bị cắt và đường nối giữa các cảnh thiếu tự nhiên. Đây là lý do cần soát batch thay vì chỉ dựa vào điểm số. Các lượt đều dùng `offline={}`, nên không tạo thêm ảnh offline hay tệp `*_augmented.jpg`. Không sửa `scripts/augment.py`.

## 4. Kết quả và kết luận

Bảng dưới lấy từ `python scripts/lab.py compare`. AP50 nằm trên thang 0–100; recall và precision dùng ngưỡng confidence 0.25.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 55.0 | 62.9 | 47.2 | 56.7 | 73.1 | 82.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 48.6 | 51.2 | 46.0 | 37.3 | 90.9 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 68.0 | 69.9 | 66.1 | 61.9 | 81.4 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 66.8 | 66.4 | 67.1 | 61.9 | 76.9 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 62.8 | 65.1 | 60.6 | 64.9 | 74.4 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.6 | 66.6 | 50.6 | 59.7 | 72.1 | 98.1 |

Cấu hình được chọn là **thu1**, trong `experiments/thu1.json`: 30 ảnh thật trộn 200 ảnh synthetic, không augmentation, seed 0, iterations 400, imgsz 480 và freeze 10. AP50 thật tăng từ 55.0 lên 68.0, tức **13.0 điểm AP50** so với `real_only`. Cả hai lớp đều cải thiện; mức tăng lần lượt là 7.0 điểm cho car và 18.9 điểm cho person. `thu4` là lựa chọn đáng cân nhắc nếu ưu tiên riêng lớp person, nhưng chưa vượt `thu1` theo tiêu chí AP50 chung.

Kết quả cho thấy trộn synthetic có thể cải thiện model trên ảnh thật, còn giảm số ảnh hoặc thêm augmentation không đảm bảo luôn tốt hơn. Kết luận này giới hạn ở dữ liệu và các cấu hình đã chạy: chỉ có 24 ảnh thật dùng lặp lại để so nhiều cấu hình, nên việc chọn cấu hình có thể thiên về tập này. Mỗi cấu hình mới chạy một seed; chưa có độ biến thiên qua nhiều seed hay bằng chứng trên tập chấm độc lập. Ngoài ra, iterations 400 là ngân sách danh nghĩa vì code làm tròn lên số epoch; việc đổi số ảnh cũng làm đổi tần suất gặp ảnh thật. Do đó chưa thể quy toàn bộ chênh lệch cho một cơ chế hay khẳng định mức tăng 13.0 điểm sẽ giữ nguyên trên ảnh mới.
