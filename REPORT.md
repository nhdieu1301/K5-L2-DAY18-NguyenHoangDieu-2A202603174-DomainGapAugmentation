# Báo cáo Day 18

Mã số: 2A202603174
Link fork GitHub: https://github.com/nhdieu1301/K5-L2-DAY18-NguyenHoangDieu-2A202603174-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab — GPU NVIDIA Tesla T4 (15 GB VRAM)

## 1. Dữ liệu và rà nhãn

Sau khi rà thủ công toàn bộ 24 ảnh thật của tập so cấu hình (`test_real`) và 30 ảnh thật của tập huấn luyện (`real_train`) bằng công cụ trong `offline/`, lệnh `python scripts/lab.py labels` cho kết quả:
- `test_real` (24 ảnh): gồm 98 `car` và 31 `person`; so với nhãn gán sẵn của YOLO26x: **giữ nguyên 129, chỉnh 0, thêm 0, xóa 14**.
- `real_train` (30 ảnh): gồm 138 `car` và 14 `person`; so với nhãn gán sẵn của YOLO26x: **giữ nguyên 145, chỉnh 0, thêm 7, xóa 32**.

Các lỗi phổ biến của nhãn gán sẵn là YOLO26x thường gán thừa các ô tô ở quá xa có kích thước nhỏ hơn ngưỡng 12×12 pixel hoặc gán nhầm đối tượng không thuộc quy tắc (ví dụ đã xóa nhiều box `car` quá nhỏ trong `r029.jpg`, `r062.jpg`, `r067.jpg` và xóa 1 box `person` không hợp lệ trong `r026.jpg`), đồng thời bỏ sót người đi bộ đứng trong vùng tối hoặc ở xa như trong `r058.jpg` (đã thêm 4 box `person`) và một số xe bị che khuất một phần trong `r060.jpg`, `r065.jpg`.

Trường hợp khó quyết định nhất là các hàng xe đỗ san sát ở xa hoặc bị che khuất phần lớn chỉ lộ một phần đầu/thân xe gần ngưỡng kích thước 12×12 pixel trong `r028.jpg` và `r029.jpg`; tôi thống nhất chỉ giữ các xe còn nhận diện rõ hình khối và đạt kích thước tối thiểu theo đúng quy tắc nhãn, xóa các box quá nhỏ hoặc mơ hồ để tránh gây nhiễu cho cả đánh giá lẫn huấn luyện.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 59.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 58.7 | 67.9 | 49.4 | 91.8 |
| synth_only | 36.4 | 42.3 | 30.5 | 95.5 |

Mô hình `synth_only` đạt tới 95.5 AP50 trên tập ảnh mô phỏng `test_synth` nhưng khi kiểm tra trên 24 ảnh thật `test_real` thì tụt mạnh xuống 36.4 AP50 (domain gap lên tới **59.1 điểm AP50**), với Recall chỉ còn 27.1%. Khi xem `results/synth_only_misses.jpg`, có thể thấy mô hình bỏ sót rất nhiều vật thể ở `r028.jpg` (bỏ sót gần như toàn bộ hàng xe đỗ, người đi bộ băng qua đường và cả chiếc xe bán tải trắng lớn ở góc phải gần camera), `r019.jpg` (bỏ sót xe trắng, xe bán tải phía trước và người đi bộ bên lề trái) và `r021.jpg` (bỏ sót loạt xe chạy trong vùng bóng râm dưới tán cây).

Nguyên nhân chính đến từ sự khác biệt rõ rệt giữa hai domain: ảnh mô phỏng CARLA có ánh sáng và bề mặt khá đồng nhất, ít nhiễu, bối cảnh gọn và người đi bộ thường đứng tách biệt rõ trước xe buýt trắng; trong khi ảnh đường thật có bóng râm tương phản gắt dưới tán cây, ánh sáng lóa trên kính chắn gió, nhiều xe đỗ chồng lấn nhau và người đi bộ dễ lẫn vào nền tối.

## 3. Quá trình thử nghiệm

Quá trình thử nghiệm đi từ trộn dữ liệu mô phỏng, lọc dữ liệu, sau đó thử lần lượt augmentation đơn giản, augmentation nâng cao và tối ưu độ phân giải; mỗi lượt thay đổi một yếu tố chính so với lượt nền:

1. **`thu1` (30 thật + 200 synth, không aug):**
   - *Giả thuyết:* Thêm 200 ảnh mô phỏng vào 30 ảnh thật sẽ cung cấp thêm đa dạng mẫu `person` và `car`, giúp tăng AP50 thật so với `real_only` (58.7).
   - *Kết quả:* AP50 thật tăng lên **64.3** (+5.6 điểm), trong đó `person` tăng mạnh từ 49.4 lên 58.2 và Precision tăng lên 82.4.
   - *Quyết định:* Dữ liệu synthetic có ích rõ rệt, nhưng 200 ảnh mô phỏng có thể đang lấn át 30 ảnh thật; thử giảm xuống 100 ảnh ở lượt tiếp theo.

2. **`thu2` (30 thật + 100 synth, không aug):**
   - *Giả thuyết:* Giảm số lượng ảnh mô phỏng từ 200 xuống 100 sẽ giúp tỉ lệ ảnh thật cao hơn, giảm ảnh hưởng của domain gap.
   - *Kết quả:* AP50 thật tiếp tục tăng lên **65.8** (+1.5 điểm so với `thu1`), `person` đạt 62.0 và Recall tăng từ 54.3 lên 58.1.
   - *Quyết định:* Giữ mốc 100 ảnh mô phỏng; thử lọc 100 ảnh này theo điều kiện thời tiết/ánh sáng cho gần ảnh thật.

3. **`thu3` (30 thật + 100 synth lọc `night=0, rain=0, fog=0`, không aug):**
   - *Giả thuyết:* Trong 448 ảnh mô phỏng có một nửa là ảnh ban đêm và nhiều ảnh mưa/sương; chỉ giữ 100 ảnh ban ngày trời quang (trong tổng 112 ảnh thỏa điều kiện ở `data/synth.csv`) sẽ thu hẹp domain gap hơn nữa.
   - *Kết quả:* `car` tăng lên 71.5 và Recall đạt 60.5, nhưng `person` giảm từ 62.0 xuống 55.6 khiến AP50 thật chung giảm xuống **63.5** (-2.3 điểm so với `thu2`).
   - *Quyết định:* Lọc quá hẹp làm mất sự đa dạng ánh sáng/bối cảnh (hiệu ứng *domain randomization*) nên làm yếu lớp `person`; quay lại giữ nền **`thu2`** (100 ảnh synth đa dạng điều kiện) cho các bước augmentation.

4. **`thu4` (nền `thu2` + chỉ augmentation đơn giản: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.3`, `translate=0.1`, `scale=0.3`):**
   - *Giả thuyết:* Biến đổi hình học và màu sắc nhẹ lúc train sẽ tăng độ đa dạng cho 30 ảnh thật và giúp mô hình bớt phụ thuộc vào tông màu/ánh sáng cố định của từng domain.
   - *Kết quả:* AP50 thật bật mạnh lên **70.2** (+4.4 điểm so với `thu2`), cả hai lớp đều tăng rõ (`car` 72.3, `person` 68.0, Recall 63.6, Precision 81.2). Soát `results/thu4_batch.jpg` (các ảnh `r059.jpg`, `r046.jpg`, `train-s-03-0009.jpg`, `train-s-01-0056.jpg`) cho thấy vật thể sau khi lật ngang, đổi màu và thu phóng vẫn rõ ràng, khung box ôm sát và không bị lệch.
   - *Quyết định:* Giữ toàn bộ cấu hình augmentation đơn giản của `thu4` và thử bổ sung augmentation nâng cao.

5. **`thu5` (từ `thu4` + augmentation nâng cao `mosaic=0.8`):**
   - *Giả thuyết:* Bật `mosaic=0.8` để ghép 4 ảnh sẽ giúp mô hình học thêm bối cảnh phức tạp và vật thể kích thước nhỏ.
   - *Kết quả:* AP50 thật giảm từ 70.2 xuống **66.5** (-3.7 điểm), Precision giảm từ 81.2 xuống 75.5. Soát `results/thu5_batch.jpg` thấy ở độ phân giải 480, việc ghép 4 ảnh làm vật thể nhỏ càng bị thu nhỏ thêm hoặc cắt cụt ở đường ghép, trong khi 400 bước huấn luyện chưa đủ để mô hình hội tụ tốt với nhiễu ghép mạnh.
   - *Quyết định:* Bỏ `mosaic`, quay lại nền `thu4` để thử augmentation nâng cao offline bằng dán vật thể.

6. **`thu6` (từ `thu4` + augmentation nâng cao offline `copies=1`, `apply_to="real"`, `paste_car=2`, `paste_person=2`):**
   - *Giả thuyết:* Dán thêm ô tô và người đi bộ cỡ nhỏ–vừa lên bản sao của 30 ảnh thật sẽ vừa tăng gấp đôi số mẫu mang nền đường thật (từ 30 lên 60 ảnh trong tổng 160 ảnh train), vừa tăng mật độ vật thể nhỏ mà không làm cắt vụn khung hình như `mosaic`.
   - *Kết quả:* AP50 thật tăng lên **71.3** (+1.1 điểm so với `thu4`), `car` tăng lên 75.7 và Recall tăng mạnh từ 63.6 lên 69.0. Soát `results/thu6_augmented.jpg` (so sánh trái–phải giữa ảnh gốc và ảnh đã dán) cho thấy các đối tượng `car` và `person` được dán theo đường chân trời có tỉ lệ phối cảnh tự nhiên, không che lấp nặng vật thể gốc và khung nhãn khớp sát.
   - *Quyết định:* Giữ cấu hình dữ liệu và augmentation của `thu6`, thử tăng kích thước ảnh đầu vào để giữ chi tiết vật thể nhỏ tốt hơn.

7. **`thu7` (từ `thu6` + tăng `imgsz` từ `480` lên `640`):**
   - *Giả thuyết:* Các ca bỏ sót còn lại chủ yếu là `person` và `car` ở xa kích thước nhỏ; tăng `imgsz` lên `640` giúp mạng giữ thêm độ phân giải không gian cho đối tượng nhỏ.
   - *Kết quả:* AP50 thật bứt phá lên **82.7** (+11.4 điểm so với `thu6` và **+24.0 điểm** so với `real_only`), với `car` đạt 84.7, `person` đạt 80.6, Recall 76.0 và Precision 84.5. Soát `results/thu7_batch.jpg` và `results/thu7_misses.jpg` cho thấy box huấn luyện vẫn chính xác và phần lớn các xe, người đi bộ từng bị bỏ sót ở `r028.jpg`, `r019.jpg`, `r020.jpg` đã chuyển sang phát hiện đúng (khung xanh), chỉ còn sót một số vật thể rất nhỏ ở xa hoặc bị cắt sát mép khung hình.
   - *Quyết định:* Chốt `thu7` làm cấu hình cuối cùng vì đạt kết quả cao nhất và vẫn giữ `freeze=10` để bảo toàn đặc trưng pretrained, tránh overfit quá mức vào 30 ảnh train.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 58.7 | 67.9 | 49.4 | 55.8 | 75.0 | 91.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 36.4 | 42.3 | 30.5 | 27.1 | 83.3 | 95.5 |
| thu7 | 30+100+30 | 400 | 640 | 10 | 82.7 | 84.7 | 80.6 | 76.0 | 84.5 | 100.0 |
| thu6 | 30+100+30 | 400 | 480 | 10 | 71.3 | 75.7 | 67.0 | 69.0 | 75.4 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 70.2 | 72.3 | 68.0 | 63.6 | 81.2 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 66.5 | 68.8 | 64.3 | 62.0 | 75.5 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 65.8 | 69.5 | 62.0 | 58.1 | 78.9 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 64.3 | 70.4 | 58.2 | 54.3 | 82.4 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 63.5 | 71.5 | 55.6 | 60.5 | 80.4 | 98.0 |

**Cấu hình đã chọn:** **`thu7`** (`experiments/thu7.json`: 30 ảnh thật + 100 ảnh mô phỏng đa dạng điều kiện + 30 ảnh thật dán thêm vật thể offline `paste_car=2, paste_person=2`, kết hợp augmentation đơn giản `fliplr`, `hsv`, `translate`, `scale` và `imgsz=640`, `freeze=10`, `iterations=400`). So với baseline `real_only` (58.7 AP50), `thu7` đạt **82.7 AP50 thật**, cải thiện **+24.0 điểm AP50** (trong đó `car` tăng +16.8 điểm từ 67.9 lên 84.7 và `person` tăng +31.2 điểm từ 49.4 lên 80.6).

**Giới hạn của bằng chứng:** Toàn bộ quá trình so sánh và chọn cấu hình đều dựa trên cùng một tập `test_real` rất nhỏ gồm chỉ **24 ảnh thật** (129 vật thể). Vì số lượng mẫu ít, chênh lệch vài điểm AP50 có thể chịu ảnh hưởng từ độ ngẫu nhiên của huấn luyện (chỉ chạy với `seed=0`) và việc chọn cấu hình tốt nhất sau nhiều lượt thử trên cùng 24 ảnh luôn tồn tại rủi ro thiên lệch lựa chọn (*selection bias* / overfit ngầm vào tập `test_real`). Do đó, hiệu năng thực tế trên tập chấm riêng của Coach có thể chênh lệch so với mức 82.7 AP50 đo được ở đây.
