🚀 Deep Learning Web — ANN · CNN · RNN

Bộ 3 website Flask tích hợp mô hình Deep Learning cho phép người dùng:

Upload ảnh để phân loại
Điều chỉnh tham số để dự đoán chuỗi thời gian
Xem kết quả trực tiếp trên giao diện web
⚙️ Cài đặt
pip install -r requirements.txt
▶️ Chạy ứng dụng

Mở 3 terminal riêng:

# ANN Web
cd ann-web && python app.py

# CNN Web
cd cnn-web && python app.py

# RNN Web
cd rnn-web && python app.py
🌐 Truy cập
ANN: http://localhost:5001
CNN: http://localhost:5002
RNN: http://localhost:5003
🧠 1. ANN Web

👉 Phân loại ảnh bằng Artificial Neural Network (ANN)

Dataset hỗ trợ
MNIST (0–9, 28×28 grayscale)
Cats vs Dogs (64×64 RGB)
Tính năng
Upload ảnh (drag & drop)
Dự đoán + confidence
Biểu đồ xác suất
Giao diện dark mode
🧠 2. CNN Web

👉 Phân loại ảnh bằng Convolutional Neural Network (CNN)

Dataset hỗ trợ
MNIST
Cats vs Dogs
CIFAR-10
PlantVillage (38 classes)
Tính năng
Top-5 prediction
Thanh xác suất trực quan
Giao diện cyberpunk
Upload nhanh
🔁 3. RNN Web

👉 Dự đoán chuỗi thời gian bằng Recurrent Neural Network (RNN)

Mode
Sin Wave
Multivariate (sin + cos + trend)
Tính năng
Điều chỉnh bằng slider (data, noise, steps)
Biểu đồ tương tác (Chart.js)
So sánh dự đoán vs thực tế
🎯 Điểm nổi bật
3 mô hình DL: ANN · CNN · RNN
Giao diện web trực quan, dễ dùng
Hỗ trợ nhiều dataset
Hiển thị kết quả rõ ràng (chart + probability)
🚀 Ứng dụng
Demo Deep Learning trực quan
Học và thử nghiệm mô hình AI
Nền tảng mở rộng cho project lớn