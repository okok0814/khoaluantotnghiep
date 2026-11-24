# Báo cáo — Ablation backbone thị giác trong UniFashion

**Trạng thái:** Đã hoàn tất bốn lượt thích nghi và đánh giá full validation.

## Mục tiêu và thiết kế

Đánh giá ResNet-50, CLIP ViT-B/32 và FashionCLIP ViT-B/32 trong nhánh truy xuất UniFashion gốc; thêm EVA-G continuation làm đối chứng cùng ngân sách. Không sử dụng attention gate. Cả bốn nhánh khởi tạo từ cùng checkpoint UniFashion gốc step 90.000. Encoder thị giác đóng băng; ba encoder thay thế có projection học được vào chiều 1.408 của Q-former. Q-former, các head truy xuất và normalization tiếp tục được cập nhật. EVA-G giữ giao diện gốc, không thêm projection.

Cấu hình: 9,000 cập nhật bổ sung/nhánh, batch 2, 18,000 lượt mẫu/nhánh, AdamW mới, LR cố định 1e-05, FP32, seed 42. Cùng thứ tự batch, ảnh nguồn, TargetPad/224px, văn bản, caption và các loss ITC/ITM/TTC. Checkpoint đánh giá được chọn theo ngân sách cố định, không chọn theo điểm val.

## Tiến độ từ bằng chứng lưu trên đĩa

| Backbone | Cập nhật đã lưu | Mục tiêu | Trạng thái |
|---|---:|---:|---|
| eva_g | 9,000 | 9,000 | evaluated |
| resnet50 | 9,000 | 9,000 | evaluated |
| clip | 9,000 | 9,000 | evaluated |
| fashionclip | 9,000 | 9,000 | evaluated |

## Kết quả Recall

Đánh giá trên toàn bộ 6.016 query validation; gallery chính thức theo dress/shirt/toptee, loại ảnh tham chiếu. Bảng chính dùng image score; bảng phụ cộng score caption gallery cùng trọng số 1. Macro là trung bình không trọng số của ba category. Đây không phải test leaderboard.

| Backbone | Scoring | Macro R@10 (%) | Macro R@50 (%) |
|---|---|---:|---:|
| eva_g | image_score | 38.68 | 62.09 |
| eva_g | image_caption_score | 60.82 | 78.85 |
| resnet50 | image_score | 2.98 | 9.62 |
| resnet50 | image_caption_score | 5.99 | 15.82 |
| clip | image_score | 3.60 | 11.52 |
| clip | image_caption_score | 4.83 | 13.53 |
| fashionclip | image_score | 4.95 | 14.21 |
| fashionclip | image_caption_score | 7.24 | 18.78 |

Chi tiết từng category: `recall.csv`. Chênh lệch ghép cặp với EVA-G cùng ngân sách: `paired_vs_eva.csv`; CI bootstrap theo query, không phải độ biến thiên giữa các seed.

## Giới hạn diễn giải

- Đây là thích nghi cùng số cập nhật từ một checkpoint đã học với EVA-G; không phải huấn luyện lại từ đầu và không bảo đảm hội tụ.
- EVA-G có lợi thế tương thích với biểu diễn đã học; các nhánh khác phải học projection mới. Số token, số tham số adapter và thời gian tính toán khác nhau.
- CLIP OpenAI và FashionCLIP 2.0 không chỉ khác dữ liệu thời trang: FashionCLIP 2.0 dựa trên LAION CLIP. Không quy toàn bộ chênh lệch cho fine-tuning miền thời trang.
- Geometry đầu vào chung khác recipe đánh giá gốc của từng encoder. ResNet dùng normalization ImageNet; CLIP/FashionCLIP dùng normalization CLIP.
- Một seed chỉ hỗ trợ kết luận thăm dò. Cần thêm seed/ngân sách nếu muốn kết luận ổn định trong bài báo.

Nguồn backbone: [TorchVision ResNet-50](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html), [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32), [FashionCLIP](https://github.com/patrickjohncyh/fashion-clip).

## Công việc tiếp theo

Phân tích chênh lệch theo category, kiểm tra đường loss và cân nhắc lặp seed 43/44 với thư mục riêng.
