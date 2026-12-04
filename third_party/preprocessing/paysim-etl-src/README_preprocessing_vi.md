# Mô tả ngắn gọn về dữ liệu và tiền xử lý

## Câu 1. Nguồn dữ liệu được thu thập từ đâu? Dữ liệu có đặc điểm như thế nào? Mô tả từng thuộc tính dữ liệu

Nhóm sử dụng bộ dữ liệu PaySim được công bố trên Kaggle tại: https://www.kaggle.com/datasets/ealaxi/paysim1. Đây là bộ dữ liệu giao dịch tài chính thường được dùng trong các bài toán học thuật về xử lý giao dịch và phát hiện gian lận. Trong đề tài này, nhóm dùng file gốc `PS_20174392719_1491204439457_log.csv` làm đầu vào cho pipeline tiền xử lý.

Về độ tin cậy, dữ liệu có cấu trúc ổn định, được dùng khá phổ biến trong nghiên cứu nên phù hợp để xây dựng và kiểm thử pipeline xử lý dữ liệu. Về tính cập nhật, đây là dữ liệu snapshot tĩnh, không phải dữ liệu thời gian thực, nhưng vẫn đáp ứng tốt mục tiêu nghiên cứu tiền xử lý. Về mức độ dễ hiểu, các cột được đặt tên khá trực quan và phản ánh đúng nội dung nghiệp vụ giao dịch. Về tính đa dạng, dữ liệu bao gồm nhiều loại giao dịch, thông tin tài khoản nguồn, tài khoản đích, số dư trước và sau giao dịch, cùng cờ gian lận. Về tính đầy đủ, dữ liệu chứa đủ các trường quan trọng để chuẩn hóa sang mô hình quan hệ, dù một số thông tin quản trị như thời điểm tạo tài khoản phải được suy luận thêm trong quá trình xử lý.

File đầu vào gồm 11 thuộc tính chính:

| Thuộc tính | Mô tả |
| --- | --- |
| `step` | Mốc thời gian giao dịch theo đơn vị giờ kể từ thời điểm gốc |
| `type` | Loại giao dịch như `TRANSFER`, `CASH_OUT`, `CASH_IN`, `PAYMENT`, `DEBIT` |
| `amount` | Số tiền giao dịch |
| `nameOrig` | Tài khoản nguồn |
| `oldbalanceOrg` | Số dư tài khoản nguồn trước giao dịch |
| `newbalanceOrig` | Số dư tài khoản nguồn sau giao dịch |
| `nameDest` | Tài khoản đích |
| `oldbalanceDest` | Số dư tài khoản đích trước giao dịch |
| `newbalanceDest` | Số dư tài khoản đích sau giao dịch |
| `isFraud` | Cờ xác nhận giao dịch gian lận |
| `isFlaggedFraud` | Cờ hệ thống đánh dấu giao dịch nghi ngờ |

## Câu 2. Các đặc trưng chính của dữ liệu là gì và nhóm đã xử lý tiền dữ liệu ra sao?

Dữ liệu có ba đặc trưng chính. Thứ nhất, dữ liệu có quy mô lớn, hơn 6 triệu dòng, nên không phù hợp với cách đọc toàn bộ file vào bộ nhớ một lần. Thứ hai, dữ liệu mang tính giao dịch tuần tự, trong đó `step` chỉ biểu diễn thứ tự thời gian chứ chưa phải timestamp hoàn chỉnh. Thứ ba, dữ liệu vừa chứa thông tin nghiệp vụ vừa chứa tín hiệu phát hiện bất thường thông qua các trường số dư và cờ gian lận.

Để xử lý tiền dữ liệu, nhóm triển khai pipeline theo từng chunk với kích thước mặc định 200.000 dòng. Ở bước lọc nhiễu, nhóm kiểm tra đủ header bắt buộc, chuẩn hóa các cột chuỗi như `type`, `nameOrig`, `nameDest` bằng cách bỏ khoảng trắng thừa và thống nhất kiểu dữ liệu; riêng `type` được chuyển sang chữ hoa. Các cột số như `step`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud` được ép kiểu số bằng cơ chế an toàn, giá trị lỗi sẽ bị chuyển thành rỗng để loại bỏ. Một dòng chỉ được giữ lại khi có đủ `step`, `amount`, `type`, `nameOrig`, `nameDest` và `amount` là giá trị hợp lệ. Các dòng không đạt điều kiện được xem là nhiễu và bị loại khỏi quá trình sinh dữ liệu đầu ra.

Ở bước chuẩn hóa, nhóm chuyển `step` thành `transaction_time` theo công thức `base_timestamp + step(hours)` để tạo timestamp đầy đủ phục vụ truy vấn thời gian. Từ `nameOrig` và `nameDest`, nhóm rút trích thực thể tài khoản, suy luận loại tài khoản theo tiền tố mã tài khoản, sau đó khử trùng lặp để tạo bảng `accounts.csv`. Mỗi giao dịch hợp lệ tiếp tục được chuẩn hóa thành các file quan hệ như `transactions.csv`, `ledger.csv` và `balance_history.csv`. Ngoài ra, nhóm còn gắn cờ các giao dịch bất thường dựa trên `isFraud`, `isFlaggedFraud`, ngưỡng giao dịch lớn và kiểm tra chênh lệch số dư, rồi ghi các cờ này vào `anomaly_flags.csv`.

Tóm lại, nhóm xử lý tiền dữ liệu theo ba hướng chính: lọc bỏ dòng lỗi hoặc thiếu dữ liệu, chuẩn hóa kiểu dữ liệu và thời gian, đồng thời chuyển đổi dữ liệu giao dịch thô sang cấu trúc quan hệ sạch hơn để phục vụ các bước ETL và lưu trữ cơ sở dữ liệu ở giai đoạn sau.