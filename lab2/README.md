Công Nghệ Sử Dụng

NumPy: Xử lý mảng và tính toán số học hiệu quả

Nội Dung Bài Tập
########BTVN 01: Trò Chơi Tic-Tac-Toe 3×3

Yêu cầu: Xây dựng trò chơi cờ ca-rô 3×3 bằng NumPy với các quy tắc:

Bàn cờ 3×3, ô trống có giá trị 99

Người chơi X = 1, O = 0

Nhập tọa độ luân phiên, kiểm tra hợp lệ

Nâng cao: Tự động kiểm tra điều kiện thắng

Ý tưởng thực hiện:

Khởi tạo ma trận NumPy 3×3

Xây dựng hàm kiểm tra thắng theo hàng, cột và đường chéo

Vòng lặp xử lý lượt chơi, kiểm tra ô trống và kết thúc game khi có người thắng

Kiến thức áp dụng:

Truy cập phần tử mảng 2D

So sánh logic và boolean

Kiểm soát luồng chương trình

########BTVN 02: Indexing & Slicing Ma Trận

Đề bài: Với ma trận 3×3, thực hiện các yêu cầu truy cập phần tử cụ thể.

Nội dung chính:

Truy xuất hàng, cột

Slicing nhiều chiều

Fancy indexing

Reverse slicing

Kết quả: Áp dụng linh hoạt các phương pháp indexing trong NumPy.

########BTVN 03: Lọc Số Chẵn

Đề bài: Từ mảng số nguyên, lọc ra các số chẵn bằng:

Vòng lặp for + if

List comprehension

Kết luận: List comprehension giúp code ngắn gọn và dễ đọc hơn so với vòng lặp truyền thống.

########BTVN 04: Chia Dữ Liệu cho Machine Learning

Yêu cầu:

Tạo dữ liệu sinh viên dạng mảng 150×5

Tách feature (X) và label (y)

Chia tập train/test theo tỷ lệ 70/30

Thực hiện K-Fold Cross Validation với 10 folds

Quy trình:

Sinh dữ liệu ngẫu nhiên và scale về giá trị thực tế

Tách dữ liệu đầu vào và nhãn

Chia tập huấn luyện và kiểm tra

Chia tập train thành 10 fold, fold cuối chứa phần dư

Kết quả:

Train: 105 mẫu

Test: 45 mẫu

10 folds không chồng chéo, đảm bảo đúng nguyên tắc K-Fold