# Lab 10: LSTM với PyTorch - Dự Đoán Chuỗi Thời Gian & Dự Đoán Từ Tiếp Theo

Tổng Quan

Repository này triển khai mô hình LSTM (Long Short-Term Memory) bằng PyTorch cho 2 bài toán:

Time Series Forecasting: Dự đoán giá trị tiếp theo của chuỗi (sin có nhiễu)
Next Word Prediction: Dự đoán từ tiếp theo trong câu
Công Nghệ
PyTorch: Xây dựng & huấn luyện model
NumPy: Xử lý dữ liệu
Matplotlib: Vẽ biểu đồ
scikit-learn: Chuẩn hóa & đánh giá
LSTM là gì?

LSTM là phiên bản cải tiến của RNN, giúp:

Ghi nhớ dài hạn tốt hơn
Giảm vanishing gradient
Chọn lọc thông tin thông qua các “cổng” (gates)

Phù hợp cho: chuỗi thời gian, NLP, âm thanh

So sánh nhanh
	RNN	LSTM
Ghi nhớ dài hạn	Kém	Tốt
Vanishing gradient	Dễ gặp	Ít hơn
Độ phức tạp	Thấp	Cao hơn
Ứng dụng	Chuỗi ngắn	Chuỗi dài, NLP
Kiến Trúc Model
1. Dự đoán chuỗi thời gian
Input → LSTM → lấy bước cuối → FC → Output
class LSTMForecast(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])
2. Dự đoán từ tiếp theo
Input → Embedding → LSTM → FC → Output (vocab)
class NextWordLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=16, hidden_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])
Ý tưởng chính của LSTM

LSTM có 3 “cổng” chính:

Forget Gate: bỏ thông tin không cần
Input Gate: thêm thông tin mới
Output Gate: xuất thông tin

Nhờ đó model giữ được thông tin quan trọng qua nhiều bước thời gian

Training
Time Series
model = LSTMForecast()
loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
Next Word
model = NextWordLSTM(vocab_size)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
Kết quả kỳ vọng
Time Series:
MSE ~ 0.001 – 0.003
MAE ~ 0.025 – 0.045
Next Word:
Loss < 0.5 (dataset nhỏ)
Lưu ý quan trọng
Input LSTM phải có dạng: (batch, seq, input_size)
Chuỗi quá ngắn → thiếu thông tin
Chuỗi quá dài → khó học
Troubleshooting
Loss không giảm → chỉnh learning rate, tăng epoch
Loss dao động → giảm lr, dùng gradient clipping
Overfitting → thêm dropout, giảm model
Sai kích thước tensor → thiếu unsqueeze(-1)
Hướng phát triển
Dùng GRU (nhẹ hơn LSTM)
Thử Bidirectional LSTM
Thêm Attention
Chuyển sang Transformer (hiện đại hơn)