Mục tiêu

Xây dựng CNN bằng PyTorch để phân loại chữ số viết tay (0–9) trong MNIST.

Công nghệ
PyTorch
torchvision
NumPy
Matplotlib
1. CNN là gì?

CNN là mạng nơ-ron dùng cho xử lý ảnh, có khả năng:

Giữ thông tin không gian (2D)
Học đặc trưng từ đơn giản → phức tạp
Ít tham số hơn ANN
Nhận diện tốt dù vật thể đổi vị trí
2. ANN vs CNN
	ANN	CNN
Input	Flatten	Ảnh 2D
Không gian	Mất	Giữ
Params	Nhiều	Ít
Accuracy	95–98%	98–99%
3. Kiến trúc CNN
Input (1×28×28)
→ Conv1 → ReLU → Pool
→ Conv2 → ReLU → Pool
→ Flatten
→ FC1 → ReLU
→ FC2 → Output
class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3)
        self.conv2 = nn.Conv2d(16, 32, 3)
        self.pool = nn.MaxPool2d(2,2)
        self.fc1 = nn.Linear(32*5*5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 32*5*5)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)
4. Thành phần chính
Convolution
Dùng filter để trích xuất đặc trưng
Output size:
(Input - Kernel + 2P)/Stride + 1
pooling
nn.MaxPool2d(2,2)
Giảm kích thước
Giảm overfitting
Fully Connected
Flatten → phân loại
🏋️ 5. Training
model = MNIST_CNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
for images, labels in train_loader:
    outputs = model(images)
    loss = criterion(outputs, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

Kết quả:

Accuracy: ~98–99%
CPU: ~3–5 phút
6. Visualization
Vẽ loss & accuracy
Hiển thị ảnh dự đoán
Feature map:
Conv1 → cạnh, nét
Conv2 → đặc trưng phức tạp
7. Bài tập
Tăng Epoch
Tốt hơn nhưng có thể overfitting
Thêm Conv Layer
Học đặc trưng sâu hơn
Phải sửa lại kích thước FC
 Đổi Learning Rate
0.001 → chậm, ổn định
0.01 → tốt
0.1 → dễ dao động
Feature Map
Conv1: rõ nét
Conv2: trừu tượng hơn
8. Optimizer

SGD + Momentum

Ổn định
Hội tụ tốt cho CNN

So với Adam:

Adam nhanh hơn
SGD thường cho kết quả cuối tốt hơn
9. Đánh giá
_, predicted = torch.max(outputs, 1)
accuracy = correct / total

Accuracy: ~98–99%

🛠️ 10. Troubleshooting
Sai kích thước → kiểm tra x.shape
Loss không giảm → tăng lr
Loss dao động → giảm lr
Overfitting → Dropout, augment
OOM → giảm batch size
11. Mở rộng
BatchNorm, Dropout
Data Augmentation
Transfer Learning (ResNet)
Dataset khác: CIFAR-10, Cat-Dog