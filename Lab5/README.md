Lab 5: ANN với PyTorch — MNIST & Cat-Dog
🧠 Tổng quan

Bài lab sử dụng Artificial Neural Network (ANN) trong PyTorch để giải 2 bài toán phân loại ảnh:

MNIST: Nhận diện chữ số (0–9)
Cat vs Dog: Phân loại ảnh chó và mèo
⚙️ Công nghệ
PyTorch: xây dựng & train model
torchvision: dataset & transform
NumPy, Matplotlib: xử lý & trực quan hóa
PIL: xử lý ảnh
📊 So sánh 2 bài toán
Đặc điểm	MNIST	Cat-Dog
Input	28×28 (grayscale)	64×64×3 (RGB)
Classes	10	2
Độ khó	Thấp	Cao
Accuracy	95–98%	65–75%
🏗️ Kiến trúc model
1. MNIST
784 → 128 → 10
(ReLU + Softmax)

👉 Model đơn giản, hội tụ nhanh

2. Cat-Dog
12288 → 512 → 256 → 128 → 2
(ReLU + Dropout)

👉 Model lớn hơn (~6.4M params) → cần Dropout để tránh overfitting

🔄 Training
Loss: CrossEntropyLoss
Optimizer: Adam (lr=0.001)
Epochs: ~10

Flow:

Forward → Loss → Backward → Update
📈 Kết quả
MNIST:
Train: ~98–99%
Test: ~95–98%
Cat-Dog:
Train: ~75–85%
Test: ~65–75%
⚠️ Hạn chế của ANN cho ảnh
Flatten ảnh → mất thông tin không gian
Nhiều parameters → dễ overfitting
Không tận dụng cấu trúc 2D

👉 Vì vậy ANN không tối ưu cho image, CNN sẽ tốt hơn

🚀 Cải tiến
Dùng CNN → accuracy >90%
Data Augmentation → giảm overfitting
Transfer Learning (ResNet, VGG) → >95%
Tăng kích thước ảnh
🧠 Kết luận
ANN phù hợp bài toán đơn giản như MNIST
Với ảnh phức tạp (Cat-Dog), ANN chưa đủ mạnh
Hiểu rõ pipeline:
Forward → Loss → Backward → Update

👉 Đây là nền tảng để học CNN và các mô hình deep learning nâng cao hơn