# Kết quả benchmark — vision-dedup-lab

Sinh tự động bằng `benchmarks/bench.py` (seed cố định, chạy lại được). Ảnh tổng hợp xác định theo seed; số liệu mang tính so sánh tương đối giữa các phương pháp.

## 1. Độ bền của hash trước biến đổi thường gặp

60 ảnh gốc tổng hợp, mỗi ảnh tạo 6 bản biến đổi (tổng 360 cặp trùng thật). Cặp âm tính: mọi cặp ảnh gốc khác nhau.

### `ahash`

- Khoảng cách cặp trùng thật: trung bình 2.40, lớn nhất 17
- Khoảng cách cặp khác nhau: trung bình 31.96, nhỏ nhất 13

| Biến đổi | Khoảng cách trung bình | Lớn nhất |
|---|---|---|
| brightness+25 | 0.47 | 3 |
| contrast1.25 | 0.42 | 3 |
| noise_sigma8 | 1.08 | 3 |
| blur3x3 | 0.10 | 1 |
| crop_shift | 11.28 | 17 |
| bright+noise | 1.07 | 3 |

| Ngưỡng | Recall (mọi biến đổi) | Recall (trừ crop/shift) | False positive rate |
|---|---|---|---|
| ≤ 4 | 0.836 | 1.000 | 0.0000 |
| ≤ 6 | 0.839 | 1.000 | 0.0000 |
| ≤ 8 | 0.856 | 1.000 | 0.0000 |
| ≤ 10 | 0.894 | 1.000 | 0.0000 |
| ≤ 12 | 0.939 | 1.000 | 0.0000 |

### `dhash`

- Khoảng cách cặp trùng thật: trung bình 3.19, lớn nhất 22
- Khoảng cách cặp khác nhau: trung bình 32.14, nhỏ nhất 11

| Biến đổi | Khoảng cách trung bình | Lớn nhất |
|---|---|---|
| brightness+25 | 0.38 | 3 |
| contrast1.25 | 0.62 | 4 |
| noise_sigma8 | 2.12 | 6 |
| blur3x3 | 0.28 | 3 |
| crop_shift | 13.80 | 22 |
| bright+noise | 1.93 | 7 |

| Ngưỡng | Recall (mọi biến đổi) | Recall (trừ crop/shift) | False positive rate |
|---|---|---|---|
| ≤ 4 | 0.814 | 0.977 | 0.0000 |
| ≤ 6 | 0.831 | 0.997 | 0.0000 |
| ≤ 8 | 0.836 | 1.000 | 0.0000 |
| ≤ 10 | 0.861 | 1.000 | 0.0000 |
| ≤ 12 | 0.900 | 1.000 | 0.0006 |

### `phash`

- Khoảng cách cặp trùng thật: trung bình 3.67, lớn nhất 18
- Khoảng cách cặp khác nhau: trung bình 31.60, nhỏ nhất 16

| Biến đổi | Khoảng cách trung bình | Lớn nhất |
|---|---|---|
| brightness+25 | 2.13 | 6 |
| contrast1.25 | 3.10 | 6 |
| noise_sigma8 | 1.80 | 6 |
| blur3x3 | 0.10 | 2 |
| crop_shift | 12.27 | 18 |
| bright+noise | 2.60 | 6 |

| Ngưỡng | Recall (mọi biến đổi) | Recall (trừ crop/shift) | False positive rate |
|---|---|---|---|
| ≤ 4 | 0.797 | 0.950 | 0.0000 |
| ≤ 6 | 0.858 | 1.000 | 0.0000 |
| ≤ 8 | 0.872 | 1.000 | 0.0000 |
| ≤ 10 | 0.889 | 1.000 | 0.0000 |
| ≤ 12 | 0.919 | 1.000 | 0.0000 |

## 2. Tìm kiếm gần trùng: brute force vs BK-tree vs multi-index hashing

Hash ngẫu nhiên 64-bit, truy vấn bán kính 10, đếm số lần tính khoảng cách Hamming để kiểm chứng.

| n | Brute force | BK-tree | Multi-index | MI giảm so với brute | Thời gian MI | Thời gian brute |
|---|---|---|---|---|---|---|
| 1,100 | 1,100 | 897.6 | 10.2 | 108× | 39.2 ms | 189.0 ms |
| 5,500 | 5,500 | 4221.5 | 47.0 | 117× | 50.9 ms | 963.4 ms |
| 22,000 | 22,000 | 16158.5 | 184.1 | 119× | 88.5 ms | 3917.0 ms |

Cả BK-tree và multi-index đều được đối chiếu khớp 100% với brute force trong chính benchmark này (assert): đây là tìm kiếm chính xác, không xấp xỉ.

Nhận xét: khoảng cách Hamming giữa các hash 64-bit ngẫu nhiên tập trung quanh 32±4, nên cửa sổ cắt tỉa [d−r, d+r] của BK-tree ở r=10 chứa gần như mọi cạnh — BK-tree chỉ giảm ~1,3× số lần tính khoảng cách. Multi-index hashing khai thác nguyên lý ngăn kéo (pigeonhole) trên các khối 16-bit nên giảm hàng chục đến hàng trăm lần.
