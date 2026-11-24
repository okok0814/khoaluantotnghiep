# Báo cáo tuần về ablation backbone thị giác trong UniFashion

**Hạng mục:** Ablation backbone thị giác ResNet, CLIP và FashionCLIP trong mô hình truy xuất tốt nhất hiện có.  
**Ngày tổng hợp:** 23/11/2026.  
**Trạng thái:** Đã hoàn tất bốn lượt thích nghi và đánh giá trên toàn bộ validation. Tuy nhiên, bước hậu kiểm phát hiện khác biệt trong cơ chế chia sẻ trọng số của nhánh ngôn ngữ; cần khắc phục và kiểm tra lại trước khi dùng kết quả để kết luận riêng về tác động của backbone.

**Cập nhật bản sửa 23/11/2026:** Loader v2 đã tách decoder khỏi embedding trước khi nạp và kiểm tra chính xác các tensor được chuyển; 12 test CPU đã vượt qua. Chưa chạy lại thí nghiệm GPU v2, nên toàn bộ bảng số liệu bên dưới vẫn là kết quả của mã cũ. Hướng dẫn chạy lại được bổ sung trong [runbook](../../docs/UniFashion_Backbone_Ablation.md); không tiếp tục các checkpoint thay backbone cũ như kết quả đã sửa.

## 1. Mục tiêu và công việc thực hiện

Thí nghiệm khảo sát việc thay encoder thị giác EVA-G của UniFashion bằng ResNet-50, CLIP ViT-B/32 hoặc FashionCLIP ViT-B/32. Mục tiêu là đo chất lượng truy xuất và chi phí tính toán khi thích nghi mô hình với một encoder khác. Một lượt **EVA-G tiếp tục huấn luyện** được bổ sung để đối chứng cùng số cập nhật. Thí nghiệm sử dụng nhánh UniFashion gốc, không tích hợp attention-fusion của thành viên còn lại.

Bốn nhánh đã chạy đủ **9.000 bước cập nhật bổ sung/nhánh**, tương ứng **18.000 lượt mẫu/nhánh**, từ checkpoint UniFashion hoàn tất 10 epoch và 90.000 bước. Tổng ngân sách thực hiện là 36.000 bước cập nhật bổ sung. Mỗi nhánh đã được đánh giá bằng cả hai cách tính điểm trên 6.016 truy vấn validation, tạo thành tám bộ kết quả. Lịch sử loss, thông tin checkpoint, dự đoán từng truy vấn và mã nguồn của các lượt chạy được lưu trong bằng chứng thực nghiệm.

Đây là **thích nghi với cùng ngân sách cập nhật**, không phải huấn luyện từ đầu từng backbone. EVA-G đã phù hợp với biểu diễn của checkpoint khởi tạo, còn ba encoder thay thế cần học phép chiếu mới vào Q-former.

## 2. Thiết lập thực nghiệm

### 2.1. Cấu hình và dữ liệu

| Thành phần | Thiết lập |
|---|---|
| Checkpoint khởi tạo | UniFashion gốc tại step 90.000 |
| Dữ liệu thích nghi | Toàn bộ 18.000 truy vấn train; cùng thứ tự batch giữa bốn nhánh |
| Ngân sách bổ sung | 9.000 update/nhánh; batch size 2; seed 42 |
| Optimizer | AdamW khởi tạo mới; learning rate cố định 1e-5; weight decay 0,05 |
| Tham số AdamW | Betas (0,9; 0,98), epsilon 1e-7 |
| Độ chính xác và clipping | FP32; gradient clipping ở ngưỡng 1,0 |
| Ảnh đầu vào | Cùng bundle ảnh đã kiểm tra; TargetPad 1,25 và kích thước 224 × 224 |
| Tham số cập nhật | Projection mới nếu có, normalization, Q-former và các head truy xuất; đóng băng encoder thị giác |
| Hàm mất mát | Tổng ITC, ITM và TTC theo nhánh UniFashion gốc |
| Chọn checkpoint đánh giá | Checkpoint ở đúng bước bổ sung 9.000; không chọn bước theo điểm validation |
| Lưu tiến độ | Checkpoint mỗi 500 bước; hỗ trợ tiếp tục optimizer và trạng thái ngẫu nhiên |
| Phần mềm ghi trong ZIP | PyTorch 2.11.0+cu128; torchvision 0.26.0+cu128; transformers 4.36.2 |

Thiết kế dự kiến giữ nguyên nhánh ngôn ngữ và truy xuất khi thay encoder thị giác. **Hậu kiểm cho thấy việc triển khai chưa giữ nguyên hoàn toàn cách chia sẻ tham số của nhánh này**, như phân tích ở mục 5. Vì vậy, bảng dưới đây mô tả các cấu hình đã thực sự chạy, không khẳng định mọi yếu tố ngoài backbone đã được kiểm soát.

| Nhánh | Đặc trưng thị giác | Giao diện vào Q-former |
|---|---|---|
| EVA-G continuation | 257 token, mỗi token 1.408 chiều | Normalization gốc, không thêm projection |
| ResNet-50 ImageNet1K V2 | 49 token, mỗi token 2.048 chiều | Linear 2.048 → 1.408 và normalization |
| CLIP ViT-B/32 | 50 token, mỗi token 768 chiều | Linear 768 → 1.408 và normalization |
| FashionCLIP ViT-B/32 | 50 token, mỗi token 768 chiều | Linear 768 → 1.408 và normalization |

ResNet sử dụng feature map trước average pooling; CLIP và FashionCLIP sử dụng chuỗi token thị giác thay vì lặp lại một vector pooled. Cấu hình hình học đầu vào được giữ chung, còn ResNet dùng normalization ImageNet và hai CLIP dùng normalization CLIP. Revision đầy đủ của hai checkpoint CLIP được ghi trong [backbone_revisions.json](evidence_completed_20261123/backbone_revisions.json).

### 2.2. Giao thức đánh giá

| Nhóm sản phẩm | Truy vấn validation | Ảnh trong gallery |
|---|---:|---:|
| dress | 2.017 | 3.817 |
| shirt | 2.038 | 6.346 |
| toptee | 1.961 | 5.373 |
| Tổng | 6.016 | 15.536 lượt ảnh theo nhóm |

Số ảnh gallery được tính trước khi loại ảnh tham chiếu của từng truy vấn. Recall@K là tỷ lệ truy vấn có ảnh đích được gán nhãn nằm trong top K; macro Recall là trung bình đều của ba nhóm sản phẩm. Các nhánh dùng cùng truy vấn, gallery, quy tắc loại reference và thứ tự xử lý trường hợp hòa điểm. **Đây là đánh giá trên tập validation, không phải test leaderboard.**

Hai cách scoring được báo cáo tách biệt:

- **Không cộng score caption gallery (`image_score`):** truy vấn vẫn gồm ảnh tham chiếu và mô tả thay đổi; tên gọi này không có nghĩa là truy vấn chỉ dùng ảnh.
- **Cộng score caption gallery (`image_caption_score`):** bổ sung điểm tương đồng với caption sản phẩm trong gallery, hệ số cộng bằng 1. Caption gallery giống nhau giữa các nhánh; không sử dụng nhãn ảnh đích làm đầu vào truy vấn.

## 3. Kết quả thực nghiệm đã ghi nhận

### 3.1. Macro Recall

**Các số liệu sau đã được tính lại từ dự đoán từng truy vấn. Chúng phản ánh cấu hình đã chạy và được giữ làm kết quả chẩn đoán; vấn đề nạp trọng số ở mục 5 ngăn việc diễn giải đây là phép ablation chỉ thay backbone.**

| Cấu hình đã chạy | R@10 không caption (%) | R@50 không caption (%) | R@10 có caption (%) | R@50 có caption (%) |
|---|---:|---:|---:|---:|
| EVA-G continuation | 38,68 | 62,09 | 60,82 | 78,85 |
| ResNet-50 + projection | 2,98 | 9,62 | 5,99 | 15,82 |
| CLIP + projection | 3,60 | 11,52 | 4,83 | 13,53 |
| FashionCLIP + projection | 4,95 | 14,21 | 7,24 | 18,78 |

EVA-G continuation đạt Recall cao nhất trong bốn lượt chạy. Trong ba cấu hình thay thế, FashionCLIP đạt macro Recall cao nhất ở cả hai cách scoring. Tuy nhiên, chênh lệch lớn với EVA-G chưa thể quy riêng cho chất lượng encoder, vì vừa có khác biệt về khả năng thích nghi từ checkpoint EVA-G, vừa có vấn đề chia sẻ trọng số khi nạp checkpoint.

### 3.2. Kết quả theo nhóm sản phẩm

Mỗi ô là Recall@10 / Recall@50 (%).

**Không cộng score caption gallery:**

| Cấu hình | dress | shirt | toptee |
|---|---:|---:|---:|
| EVA-G continuation | 34,06 / 58,01 | 39,79 / 61,78 | 42,17 / 66,50 |
| ResNet-50 + projection | 2,68 / 9,07 | 2,60 / 9,08 | 3,67 / 10,71 |
| CLIP + projection | 3,52 / 13,14 | 3,24 / 9,96 | 4,03 / 11,47 |
| FashionCLIP + projection | 4,26 / 13,09 | 4,76 / 14,87 | 5,81 / 14,69 |

**Cộng score caption gallery:**

| Cấu hình | dress | shirt | toptee |
|---|---:|---:|---:|
| EVA-G continuation | 61,53 / 78,63 | 56,53 / 75,52 | 64,41 / 82,41 |
| ResNet-50 + projection | 5,60 / 15,37 | 5,79 / 15,06 | 6,58 / 17,03 |
| CLIP + projection | 4,76 / 12,89 | 5,45 / 14,18 | 4,28 / 13,51 |
| FashionCLIP + projection | 7,49 / 20,28 | 7,75 / 18,16 | 6,48 / 17,90 |

Caption gallery làm tăng macro Recall ở cả bốn cấu hình, nhưng không cải thiện mọi metric của mọi nhóm: với CLIP, Recall@50 của dress giảm từ 13,14% xuống 12,89%. Do đó, không nên khẳng định việc cộng caption luôn cải thiện từng trường hợp.

### 3.3. Đối chiếu với checkpoint UniFashion gốc

| Scoring | Step90k gốc R@10 / R@50 (%) | EVA-G chạy thêm 9.000 bước (%) | Chênh lệch R@10 / R@50 (điểm phần trăm) |
|---|---:|---:|---:|
| Không score caption gallery | 45,14 / 68,53 | 38,68 / 62,09 | −6,47 / −6,44 |
| Có score caption gallery | 64,79 / 80,64 | 60,82 / 78,85 | −3,97 / −1,79 |

Lượt EVA-G chạy thêm không cải thiện kết quả validation đã ghi nhận trước đó. **Giữ checkpoint step90k gốc làm mô hình chính đã xác minh của dự án; chưa thay bằng checkpoint continuation.** Đây là đối chiếu lịch sử trên cùng giao thức, không phải đánh giá lại hai checkpoint trong cùng môi trường: kết quả cũ dùng PyTorch 2.6.0+cu124, lượt mới dùng 2.11.0+cu128. Chưa đủ căn cứ tách ảnh hưởng của tiếp tục huấn luyện, learning rate và môi trường phần mềm, hoặc kết luận chắc chắn mô hình bị overfitting.

## 4. Đường cong huấn luyện và chi phí tính toán

| Cấu hình | Loss TB 500 bước đầu | Loss TB 500 bước cuối | Giây/update TB | Tổng giờ update đã ghi | VRAM cấp phát tối đa (GiB) |
|---|---:|---:|---:|---:|---:|
| EVA-G continuation | 0,174 | 0,160 | 1,403 | 3,51 | 7,36 |
| ResNet-50 + projection | 3,512 | 1,351 | 0,477 | 1,19 | 3,66 |
| CLIP + projection | 2,507 | 1,300 | 0,481 | 1,20 | 3,86 |
| FashionCLIP + projection | 2,457 | 1,328 | 0,476 | 1,19 | 3,86 |

Thời gian trên được cộng từ `update_seconds` trong lịch sử đã lưu, gồm xử lý batch và cập nhật, **không bao gồm tải mô hình, kiểm tra dữ liệu, ghi checkpoint, validation hoặc các bước bị mất rồi chạy lại sau gián đoạn**. Vì vậy, không đồng nhất với tổng thời gian sử dụng Colab. VRAM là bộ nhớ cấp phát do PyTorch ghi nhận, không phải toàn bộ bộ nhớ thiết bị. Tổng thời gian update được ghi cho cả bốn nhánh khoảng 7,09 giờ.

![Đường loss trung bình trượt 100 cập nhật của các cấu hình đã chạy](report/training_curves.png)

Ba nhánh thay thế có loss trung bình cuối lượt thấp hơn đầu lượt, nhưng điều này không đồng nghĩa với Recall tốt trên gallery đầy đủ. Với batch 2, loss in-batch chỉ phản ánh phân biệt trên batch rất nhỏ. Chuẩn gradient trước clipping vượt ngưỡng 1 ở 6.516/9.000 bước của ResNet-50, 5.993/9.000 bước của CLIP, 5.772/9.000 bước của FashionCLIP và 778/9.000 bước của EVA-G. Đây là số lần clipping được kích hoạt, không phải số lần gradient không hữu hạn. Toàn bộ giá trị loss và grad_norm đã lưu đều hữu hạn.

## 5. Vấn đề phát hiện khi hậu kiểm

Sau khi trừ phần projection, ba nhánh thay thế vẫn có số tham số học được thấp hơn EVA-G đúng **23.441.664 tham số**, bằng kích thước một ma trận embedding từ vựng **30.523 × 768**.

| Nhánh | Tham số học được tổng | Tham số projection mới | Tham số học được ngoài projection |
|---|---:|---:|---:|
| EVA-G | 210.434.366 | 0 | 210.434.366 |
| ResNet-50 | 189.877.694 | 2.884.992 | 186.992.702 |
| CLIP | 188.075.454 | 1.082.752 | 186.992.702 |
| FashionCLIP | 188.075.454 | 1.082.752 | 186.992.702 |

Mã khởi tạo Q-former chia sẻ trọng số giữa embedding đầu vào và decoder của đầu dự đoán ngôn ngữ. Runtime EVA-G gốc nạp một phần trọng số bằng `assign=True`, có thể tách hai tham số này vì checkpoint domain-pretraining không chứa đầu ngôn ngữ. Nhánh thay thế khởi tạo Q-former mới và nạp parent bằng cách sao chép vào các tham số vẫn đang dùng chung. Khi hai tensor trong parent khác nhau, decoder được nạp sau có thể ghi đè embedding đã học.

Một kiểm thử tổng hợp nhỏ dùng đúng lớp Q-former và hàm `load_parent` đã tái hiện trường hợp này: embedding nguồn có giá trị 2, decoder nguồn có giá trị 7, nhưng embedding sau nạp nhận giá trị 7. **Đây là xác nhận hành vi của mã nạp trên fixture, không phải đo trực tiếp tensor của checkpoint người dùng.** ZIP không chứa trọng số, nên chưa kiểm tra được mức chênh lệch thực tế giữa hai tensor trong parent hoặc xác định bao nhiêu phần Recall thấp do vấn đề này.

Phát hiện trên cho thấy kiểm tra đủ tên tensor và đúng shape chưa đủ bảo đảm chuyển nguyên trạng checkpoint. Các test trước đây đã kiểm tra gradient, resume và đủ key, nhưng chưa kiểm tra việc giữ nguyên từng tensor không thuộc nhánh thị giác sau warm start. Vì vậy, các số liệu hiện tại phù hợp để báo cáo tiến độ chạy và phân tích lỗi triển khai; **chưa dùng chúng làm bằng chứng kết luận ResNet, CLIP hay FashionCLIP kém hơn EVA-G khi chỉ thay backbone**.

Ngoài vấn đề này, thiết kế còn có các giới hạn: chỉ một seed, một lượt bổ sung trên train, số token và tham số projection khác nhau, các encoder có lịch sử pretraining khác nhau, và ưu thế tương thích sẵn của EVA-G. Khoảng tin cậy bootstrap ghép cặp trong [paired_vs_eva.csv](report/paired_vs_eva.csv) chỉ phản ánh lấy mẫu query tại các checkpoint đã chạy; không khắc phục được yếu tố gây nhiễu trong mô hình và không thay thế việc lặp nhiều seed.

## 6. Kết luận và kế hoạch tiếp theo

Đã hoàn tất phần chạy thực nghiệm theo ngân sách và xác minh tính nhất quán của các kết quả lưu lại. Hạng mục **chưa nên đánh dấu hoàn tất về mặt kết luận ablation có kiểm soát**, do phát hiện vấn đề nạp trọng số ở nhánh ngoài thị giác. Kết quả không cho thấy cấu hình mới nào thay thế được checkpoint UniFashion step90k gốc.

Các bước tiếp theo được ưu tiên như sau:

1. Kiểm tra trực tiếp embedding và decoder trong checkpoint parent trên Colab; thống nhất cách chia sẻ hoặc tách tham số giữa bốn nhánh khi khởi tạo.
2. Bổ sung kiểm tra mọi tensor ngoài visual encoder/projection ngay sau warm start: giá trị phải đúng parent, cấu trúc chia sẻ tham số phải nhất quán. Thêm regression test với parent có embedding và decoder khác nhau.
3. Sau khi sửa và kiểm tra sanity, tạo thí nghiệm mới; các nhánh thay thế phải khởi tạo lại từ parent gốc, không tiếp tục checkpoint hiện tại như thể lỗi warm start chưa xảy ra. Giữ nguyên bằng chứng cũ để đối chiếu.
4. Đánh giá lại parent trong cùng môi trường và xác nhận tính tương thích của đối chứng EVA-G trước khi lập bảng so sánh mới. Chỉ cân nhắc thêm ngân sách, warm-up adapter hoặc nhiều seed sau khi đã loại trừ lỗi nạp.

## 7. Bằng chứng và mã kiểm chứng

- [Báo cáo kiểm chứng bổ sung](report/evidence_audit.json): xác minh 59 file theo manifest và 8 file mã nguồn theo run specification; ghi rõ phạm vi kiểm tra và vấn đề chia sẻ trọng số.
- [Kết quả tính lại Recall](report/recall.csv), [trạng thái bốn nhánh](report/progress.csv) và [kiểm chứng dự đoán](report/verification.json).
- [Thống kê huấn luyện](report/training_diagnostics.csv), [kiểm tra số tham số](report/parameter_audit.csv), [đối chiếu parent](report/eva_vs_parent.csv) và [fixture nạp trọng số](report/weight_tying_probe.json).
- [Bằng chứng Colab giữ nguyên](evidence_completed_20261123/evidence_manifest.json), bao gồm dự đoán từng query, lịch sử và mã nguồn tại thời điểm chạy. Kiểm tra offline không thay thế việc chạy lại GPU hay kiểm tra file trọng số thực tế.
- [Notebook thí nghiệm](../../notebooks/47_09_UniFashion_Backbone_Ablation.ipynb), [module backbone](../../src/unifashion_backbone_ablation.py), [script chạy](../../scripts/run_unifashion_backbone_ablation.py), [script tính lại báo cáo](../../scripts/report_unifashion_backbone_ablation.py) và [script hậu kiểm](../../scripts/audit_backbone_ablation_results.py).

## 8. Đoạn tóm tắt để đưa vào biểu mẫu báo cáo tuần

Trong hạng mục này, đã triển khai và chạy thí nghiệm thay backbone thị giác trong UniFashion bằng ResNet-50, CLIP và FashionCLIP, đồng thời bổ sung EVA-G tiếp tục huấn luyện làm đối chứng. Bốn cấu hình đều hoàn tất 9.000 bước cập nhật bổ sung từ checkpoint gốc step90k và được đánh giá trên toàn bộ 6.016 truy vấn validation của FashionIQ. EVA-G đạt macro Recall@10/Recall@50 là 38,68%/62,09% khi không cộng score caption gallery và 60,82%/78,85% khi cộng caption. Ba cấu hình thay thế đạt kết quả thấp hơn; FashionCLIP cao nhất trong nhóm này với 4,95%/14,21% và 7,24%/18,78%. Hậu kiểm đã xác minh hash và tính lại Recall, đồng thời phát hiện khác biệt chia sẻ trọng số giữa embedding và đầu ngôn ngữ khi nạp checkpoint, có thể làm thay đổi nhánh ngoài thị giác. Vì vậy, kết quả được giữ làm bằng chứng thực nghiệm và phân tích lỗi, chưa dùng để kết luận riêng về hiệu quả backbone. Checkpoint step90k gốc vẫn được giữ làm mô hình chính; công việc tiếp theo là kiểm tra tensor parent, sửa cách nạp và chạy lại các nhánh bị ảnh hưởng.
