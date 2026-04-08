# Lab 8: RNN với PyTorch - Dự Đoán Chuỗi Thời Gian

Mục tiêu

Xây dựng RNN để dự đoán giá trị tiếp theo của chuỗi thời gian (hàm sin).
Công nghệ
PyTorch
NumPy
Matplotlib
1. RNN là gì?

RNN (Recurrent Neural Network) là mạng dùng cho dữ liệu tuần tự:

Có bộ nhớ (hidden state)
Hiểu được thứ tự thời gian
Dùng chung trọng số qua các bước

Phù hợp:

Time series
NLP
Speech
So sánh
	ANN	CNN	RNN
Dữ liệu	Vector	Ảnh	Chuỗi
Thứ tự	❌	❌	✅
Bộ nhớ	❌	❌	✅
Kiến trúc Model
Input (batch, seq, 1)
→ RNN
→ Lấy bước cuối
→ FC
→ Output
class SimpleRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(1, 32, batch_first=True)
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])
Thành phần chính
RNN Layer
h_t = tanh(Wx + Wh + b)
Kết hợp input hiện tại + trạng thái trước
Output Layer
Lấy bước cuối → dự đoán tương lai
Sliding Window
X = [x1,x2,x3] → y = x4
Training
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
loss.backward()
optimizer.step()

Kết quả:

MSE ~0.002–0.003
MAE ~0.04–0.05
BPTT & Vấn đề
Backpropagation Through Time
Lan truyền ngược qua toàn bộ chuỗi
Vấn đề:
Vanishing gradient → khó học dài hạn
Exploding gradient → loss bị NaN

Giải pháp:

Gradient clipping
Dùng LSTM / GRU
Visualization
Loss (train vs val)
Dự đoán vs thực tế
Multi-step prediction
Multi-step Prediction
Dự đoán nhiều bước liên tiếp
Sai số tăng dần do tích lũy
Bài tập
Thay seq_length (10,20,30)
Thay hidden_size (16,32,64)
Thay learning rate
Thêm layer + dropout
Dự đoán multi-step
Optimizer

Adam

Hội tụ nhanh
Adaptive learning rate
Phù hợp RNN
Đánh giá
MSE, MAE

Kỳ vọng:

MSE ~0.002–0.003
MAE ~0.04–0.05
🛠️ Troubleshooting
Sai shape → thêm .unsqueeze(-1)
Loss không giảm → tăng lr / epoch
Loss dao động → giảm lr
Overfitting → dropout, giảm model
Multi-step kém → do lỗi tích lũy
Mở rộng
Dùng LSTM / GRU
Dữ liệu thực: stock, weather
Scheduler + Early Stopping
Attention, Transformer
Tổng kết
RNN xử lý tốt dữ liệu chuỗi
Có khả năng ghi nhớ ngữ cảnh
Phù hợp bài toán dự đoán thời gian