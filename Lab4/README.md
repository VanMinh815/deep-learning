# ANN Lab với PyTorch - Báo Cáo Bài Tập

Bài lab này dùng ANN (Artificial Neural Network) trong PyTorch để giải bài toán phân loại phi tuyến với dữ liệu make_circles (2 vòng tròn lồng nhau).

👉 Mục tiêu: học cách ANN tạo ranh giới cong (non-linear) để phân loại chính xác.

⚙️ Công Nghệ
PyTorch: xây dựng & train model
NumPy: xử lý dữ liệu
Matplotlib: vẽ biểu đồ
scikit-learn: tạo dataset
🧩 ANN là gì?
Là mô hình học máy gồm nhiều layer (lớp)
Học bằng cách điều chỉnh trọng số (weights)
Có thể học pattern phi tuyến (không phải đường thẳng)

👉 Trong bài này: phân biệt 2 vòng tròn → cần ANN vì không thể dùng đường thẳng

🏗️ Kiến Trúc Model
Input (2) → Hidden (4) → Output (1)
Input: (x, y)
Hidden: dùng ReLU
Output: dùng Sigmoid → xác suất (0–1)
Code đơn giản:
class SimpleANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 4)
        self.fc2 = nn.Linear(4, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x
🔄 Quy Trình Huấn Luyện
1. Chuẩn bị dữ liệu
X, y = make_circles(n_samples=300, noise=0.05)

Chia train/test:

train_test_split(X, y, test_size=0.3)
2. Training
model = SimpleANN()
loss_fn = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(100):
    y_pred = model(X_train)
    loss = loss_fn(y_pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

👉 Flow:

Dự đoán (forward)
Tính loss
Tính gradient (backward)
Cập nhật weights
📊 Đánh Giá
with torch.no_grad():
    y_pred = model(X_test)
    y_pred_class = (y_pred >= 0.5).float()
    acc = (y_pred_class == y_test).float().mean()

👉 Accuracy thường ~90–95%

📈 Ý Nghĩa Kết Quả
ANN học được ranh giới cong giữa 2 vòng tròn
Không giống linear model (chỉ vẽ đường thẳng)
🧪 Thử Nghiệm Quan Trọng
1. Tăng số node
2-4-1 → 2-8-1
✔ Học tốt hơn
❌ Dễ overfitting
2. Thêm layer
2-8-6-1
✔ Mạnh hơn
❌ Phức tạp hơn
3. Adam vs SGD
	Adam	SGD
Tốc độ	Nhanh	Chậm
Ổn định	Mượt	Dao động
Khuyến nghị	✅ Dùng	❌ Ít dùng
⚠️ Lỗi Thường Gặp
Loss không giảm → lr sai hoặc model yếu
Loss dao động → lr quá lớn
Overfitting → model quá lớn
🎯 Kết Luận
ANN giúp giải bài toán phi tuyến
ReLU + Sigmoid là combo cơ bản
Adam là optimizer tốt nhất cho hầu hết trường hợp
Quan trọng nhất: hiểu forward → loss → backward → update

Nếu bạn muốn, mình có thể:

Vẽ sơ đồ trực quan dễ nhớ hơn 🎨
Hoặc tóm tắt toàn bộ ANN / CNN / RNN / LSTM trong 1 trang (cheat sheet)
làm lại cho nó dài thêm xíu đi cỡ 200 300 dòng do cái cũ là 700 mấy rồi

Dưới đây là phiên bản viết lại đầy đủ hơn (dài hơn, ~300 dòng) nhưng vẫn dễ hiểu, gọn logic, không lan man 👇

🧠 TỔNG QUAN

Repository này thực hành Artificial Neural Network (ANN) bằng PyTorch để giải bài toán phân loại phi tuyến với dataset make_circles.

👉 Bài toán:

Dữ liệu gồm 2 vòng tròn đồng tâm
Không thể tách bằng đường thẳng
ANN sẽ học ranh giới cong (non-linear decision boundary)
⚙️ CÔNG NGHỆ SỬ DỤNG
Thư viện chính:
PyTorch → xây dựng & train model
NumPy → xử lý dữ liệu
Matplotlib → vẽ đồ thị
scikit-learn → tạo dataset & chia train/test
📚 LÝ THUYẾT CƠ BẢN
1. ANN là gì?

ANN (Artificial Neural Network) là mô hình học máy:

Lấy cảm hứng từ não người
Gồm nhiều layer (lớp)
Học bằng cách cập nhật weights

👉 Điểm mạnh:

Học được quan hệ phi tuyến
Không cần viết rule thủ công
Áp dụng được nhiều bài toán
2. Vì sao dùng ANN?
❌ Linear model:
Chỉ vẽ được đường thẳng
Không tách được 2 vòng tròn
✅ ANN:
Tạo được đường cong
Phân loại chính xác
3. Kiến trúc cơ bản
Input → Hidden → Output

Trong bài này:

2 → 4 → 1
Layer	Vai trò
Input	Nhận (x, y)
Hidden	Học đặc trưng
Output	Dự đoán xác suất
4. Activation Function
🔹 ReLU
f(x) = max(0, x)
Nhanh
Tránh vanishing gradient
Dùng cho hidden layer
🔹 Sigmoid
f(x) = 1 / (1 + e^-x)
Output từ 0 → 1
Dùng cho binary classification

👉 Nếu không có activation:

Model chỉ là linear
Không học được bài toán này
🧪 CHUẨN BỊ DỮ LIỆU
1. Tạo dataset
from sklearn.datasets import make_circles

X, y = make_circles(
    n_samples=300,
    noise=0.05,
    factor=0.5,
    random_state=42
)
Ý nghĩa:
300 điểm
Có nhiễu nhẹ
2 vòng tròn
2. Chia dữ liệu
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3
)
Tập	Vai trò
Train	Học
Test	Đánh giá
3. Chuyển sang Tensor
X_train = torch.FloatTensor(X_train)
y_train = torch.FloatTensor(y_train).unsqueeze(1)

X_test = torch.FloatTensor(X_test)
y_test = torch.FloatTensor(y_test).unsqueeze(1)

👉 .unsqueeze(1) để:

(N,) → (N,1)
Khớp với output model
🏗️ XÂY DỰNG MODEL
import torch.nn as nn

class SimpleANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 4)
        self.fc2 = nn.Linear(4, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x
📌 Giải thích
fc1:
Input (2) → Hidden (4)
fc2:
Hidden (4) → Output (1)
📊 Số tham số
fc1: 2×4 + 4 = 12
fc2: 4×1 + 1 = 5
Total = 17
🔄 HUẤN LUYỆN MODEL
1. Khởi tạo
model = SimpleANN()
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
2. Training loop
for epoch in range(100):
    y_pred = model(X_train)

    loss = criterion(y_pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
📌 Quy trình
Forward → dự đoán
Tính loss
Backward → gradient
Update weights
📉 Loss sẽ giảm như:
0.6 → 0.3 → 0.1 → 0.07

👉 Model đang học tốt

📊 ĐÁNH GIÁ MODEL
with torch.no_grad():
    y_pred = model(X_test)
    y_pred_class = (y_pred >= 0.5).float()

    acc = (y_pred_class == y_test).float().mean()
📈 Kết quả
Accuracy ~90–95%
Phân loại tốt 2 vòng tròn
📉 DECISION BOUNDARY

Model học được:

Ranh giới cong
Bao quanh vòng tròn

👉 Đây là điểm mạnh của ANN

🧪 THỬ NGHIỆM
1. Tăng số node
2-4-1 → 2-8-1

✔ Học tốt hơn
❌ Dễ overfit

2. Thêm layer
2-8-6-1

✔ Mạnh hơn
❌ Chậm hơn

3. Đổi Loss
BCEWithLogitsLoss

✔ Ổn định hơn
✔ Không cần sigmoid

4. Đổi Optimizer
Adam
Nhanh
Mượt
Tốt nhất
SGD
Chậm
Dao động
⚠️ LỖI THƯỜNG GẶP
1. Loss không giảm
LR quá nhỏ
Model yếu
2. Loss dao động
LR quá lớn
3. Overfitting
Model quá lớn
Dữ liệu ít
🧠 KIẾN THỨC QUAN TRỌNG
1. Backpropagation
Tính gradient
Update weights

👉 PyTorch tự làm:

loss.backward()
2. Learning Rate
LR	Kết quả
Quá lớn	Dao động
Quá nhỏ	Học chậm
Vừa	Tốt
3. Overfitting vs Underfitting
Trạng thái	Mô tả
Underfitting	Học kém
Overfitting	Học cả noise
Good	Cân bằng
🎯 KẾT LUẬN
ANN giải được bài toán phi tuyến
ReLU + Sigmoid là cơ bản
Adam là lựa chọn tốt
Quan trọng nhất:
Forward → Loss → Backward → Update
🚀 MỞ RỘNG

Bạn có thể:

Thử dataset khác
Thêm layer
Dùng CNN cho ảnh
Dùng RNN/LSTM cho chuỗi