# Lab 7: CNN với PyTorch - CIFAR-10, Cats vs Dogs & PlantVillage

Mục tiêu

Áp dụng CNN (train from scratch) cho 3 bài toán ảnh thực tế, đạt >90% accuracy và hạn chế overfitting:

CIFAR-10 (10 lớp, 32×32)
Cats vs Dogs (2 lớp, 160×160)
PlantVillage (38 lớp, 128×128)
So với Lab 6 (MNIST)
Ảnh RGB, kích thước lớn hơn
Nhiều lớp hơn (2–38)
Model sâu hơn (4–5 conv blocks)
Có augmentation + regularization
Dùng AdamW + LR scheduler
Công nghệ
PyTorch, torchvision
NumPy
Matplotlib / Seaborn
scikit-learn
Xử lý dữ liệu
Phân tích phân phối lớp, kích thước ảnh
Chuẩn hóa theo mean/std từng kênh
Xử lý imbalance bằng:
WeightedRandomSampler
Data Augmentation
CIFAR-10: Crop, Flip, ColorJitter, Cutout
CatDog: Resize, Flip, Rotation, ColorJitter, RandomErasing
PlantVillage: Rotation mạnh hơn + Flip + Erasing

Giúp:

Tăng dữ liệu
Giảm overfitting
Kiến trúc Model
CIFAR-10
4 Conv blocks + BatchNorm + Dropout
Global Average Pooling (GAP)
FC → 10 lớp
Cats vs Dogs
5 Conv blocks
GAP thay Flatten (giảm overfit)
FC → 2 lớp
PlantVillage
5 Residual Blocks (skip connection)
Giúp train sâu hơn, tránh vanishing gradient
Kỹ thuật chống Overfitting
BatchNorm
Dropout
GAP
Weight Decay
Label Smoothing
Cutout / RandomErasing
MixUp (CatDog)
Training
Optimizer: AdamW
Có LR Scheduler:
CIFAR: Warmup + Cosine
CatDog: OneCycleLR
PlantVillage: Cosine Restart
loss.backward()
nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
Test-Time Augmentation (TTA)
Dự đoán nhiều phiên bản ảnh → lấy trung bình
Tăng thêm ~1–2% accuracy
Kết quả
Dataset	Accuracy
CIFAR-10	>90%
CatDog	>90%
PlantVillage	>90%
Visualization
Loss & Accuracy curve
Confusion Matrix
Accuracy từng lớp
Hiển thị ảnh dự đoán
Troubleshooting
Acc thấp → tăng epoch / kiểm tra GPU
Overfitting → tăng dropout, augmentation
Loss không giảm → chỉnh learning rate
OOM → giảm batch size
Mở rộng
Thêm SE Block, Depthwise Conv
Dùng SWA, Progressive Resizing
So sánh với Transfer Learning (ResNet)