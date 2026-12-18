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

## 2. Chống crop/reframe: pHash toàn cục vs segment hash

Segment hash = 35 cửa sổ (toàn ảnh + tâm 4 thang + 4 góc × 3 thang + 6 dải cạnh ngang/dọc × 3 thang 0,88/0,76/0,64), khoảng cách = min trên mọi cặp cửa sổ. Tỉ lệ crop trong benchmark cố ý nằm *giữa* các thang cửa sổ (0,88/0,76/0,64/0,52) để không cửa sổ nào khớp đúng biến đổi.

| Biến đổi crop | pHash toàn cục: TB / recall@10 | Segment: TB / recall@8 |
|---|---|---|
| center_crop78 | 22.8 / 0.000 | 2.0 / 1.000 |
| center_crop66 | 28.5 / 0.000 | 2.2 / 1.000 |
| center_crop59 | 31.2 / 0.000 | 3.1 / 1.000 |
| corner_crop78 | 33.8 / 0.000 | 4.9 / 1.000 |
| cornerBR_crop74 | 33.4 / 0.000 | 3.1 / 1.000 |
| offcenter_crop | 26.2 / 0.000 | 6.2 / 0.883 |
| wide_crop | 18.1 / 0.067 | 1.0 / 1.000 |
| wide_top70 | 27.4 / 0.000 | 3.4 / 1.000 |
| wide_bottom70 | 28.2 / 0.000 | 3.0 / 1.000 |
| wide_center59 | 28.6 / 0.000 | 4.0 / 1.000 |
| tall_center75 | 18.8 / 0.000 | 0.8 / 1.000 |
| tall_left70 | 28.0 / 0.000 | 3.1 / 1.000 |
| tall_right70 | 27.2 / 0.000 | 3.3 / 1.000 |
| crop_shift | 12.3 / 0.333 | 2.6 / 1.000 |

Cặp ảnh khác nhau (1,770 cặp): pHash toàn cục TB 31.6, nhỏ nhất 16, FPR@10 = 0.0000; segment TB 15.9, nhỏ nhất 6, FPR@8 = 0.0034, FPR@10 = 0.0192.

Chi phí hash mỗi ảnh (96×96, Python thuần): pHash 9.3 ms, segment 326.2 ms (~35×) tại thời điểm đo bảng này; từ v0.6 nhanh hơn ~8,7× với hash giống hệt (xem mục 5). Đổi lại, crop tâm/góc mà pHash toàn cục bỏ sót hoàn toàn (recall 0) được segment bắt gần như trọn ở ngưỡng 8; cái giá là FPR@8 tăng từ 0 lên ~0,003 và ngưỡng segment nên giữ ≤ 8. Từ v0.4, dải cạnh (edge strips) xử lý crop đổi tỉ lệ khung wide/tall và crop sát một cạnh — trước đây recall@8 chỉ 0,05–0,65, nay 1,000 ở các tỉ lệ giữa-thang trong bảng trên; crop lệch tâm mạnh vẫn là giới hạn thật còn lại.

## 3. Tìm kiếm gần trùng: brute force vs BK-tree vs multi-index hashing

Hash ngẫu nhiên 64-bit, truy vấn bán kính 10, đếm số lần tính khoảng cách Hamming để kiểm chứng.

| n | Brute force | BK-tree | Multi-index | MI giảm so với brute | Thời gian MI | Thời gian brute |
|---|---|---|---|---|---|---|
| 1,100 | 1,100 | 897.6 | 10.2 | 108× | 51.9 ms | 180.2 ms |
| 5,500 | 5,500 | 4221.5 | 47.0 | 117× | 64.3 ms | 867.4 ms |
| 22,000 | 22,000 | 16158.5 | 184.1 | 119× | 117.6 ms | 3573.9 ms |

Cả BK-tree và multi-index đều được đối chiếu khớp 100% với brute force trong chính benchmark này (assert): đây là tìm kiếm chính xác, không xấp xỉ.

Nhận xét: khoảng cách Hamming giữa các hash 64-bit ngẫu nhiên tập trung quanh 32±4, nên cửa sổ cắt tỉa [d−r, d+r] của BK-tree ở r=10 chứa gần như mọi cạnh — BK-tree chỉ giảm ~1,3× số lần tính khoảng cách. Multi-index hashing khai thác nguyên lý ngăn kéo (pigeonhole) trên các khối 16-bit nên giảm hàng chục đến hàng trăm lần.

## 4. Evidence trail: suy luận quan hệ biến đổi (v0.5)

Sinh bởi `benchmarks/bench_evidence.py 30` (30 ảnh gốc 80×80, ngưỡng 8, tỉ lệ crop nằm giữa thang cửa sổ). Quan hệ suy bằng phép hợp cửa sổ + phạt Occam (+2 bit cho giải thích crop, +4 cho vùng chung, so với cùng khung).

| Chuỗi biến đổi | recall@8 | dist TB | Quan hệ đúng (strict) | IoU khung crop TB |
|---|---|---|---|---|
| bright+noise | 1.000 | 0.2 | 1.000 | — |
| resize+quantise | 1.000 | 0.0 | 1.000 | — |
| center_crop78 | 1.000 | 2.4 | 1.000 | 0.945 |
| corner_crop78 | 1.000 | 3.5 | 0.900 | 0.949 |
| wide_top70 | 1.000 | 3.9 | 0.900 | 0.943 |
| tall_left70 | 1.000 | 3.9 | 0.900 | 0.941 |
| crop+bright+noise | 1.000 | 3.4 | 1.000 | 0.932 |
| crop_then_crop | 1.000 | 5.0 | 1.000 | 0.851 |

Cả hai reframe ngược góc (A góc trên-trái 80%, B góc dưới-phải 80%): recall@8 0,733, dist TB 7,5, quan hệ 22 `shared_subregion` + 8 `no_match`, không khẳng định crop sai lần nào. Ảnh không liên quan (30 cặp kề): dist TB 16,2, min 10, 30/30 `no_match`. Chuỗi tích lũy crop78 → +sáng → +nhiễu → +lượng tử hóa 16 mức → +resize 0,5: dist TB 2,4 → 3,1 → 3,7 → 3,5 → 3,8, recall@8 = 1,000 và quan hệ `b_is_crop_of_a` đúng 30/30 ở mọi bước.

## 5. Tốc độ hash: v0.6 vs trước v0.6

Sinh bởi `benchmarks/bench_hash_speed.py` (12 ảnh tổng hợp 96×96, cùng máy, cùng lượt chạy; benchmark assert hash giống hệt từng bit so với cài đặt reference trước-v0.6 — DCT 32×32 đầy đủ, sao chép crop từng cửa sổ, `bin(x).count("1")` — trước khi bấm giờ).

| Thao tác | v0.6 | Trước v0.6 | Nhanh hơn |
|---|---|---|---|
| pHash (1 cửa sổ) | 697 µs | 6.042 µs | 8,7× |
| Segment pHash (35 cửa sổ) | 24,0 ms | 208,3 ms | 8,7× |
| `segment_distance` (1.225 cặp) | 140 µs | 923 µs | 6,6× |

Nguyên nhân: pHash chỉ đọc góc tần số thấp 8×8 của DCT 32×32 (10.240 thay vì 65.536 phép nhân-cộng, giữ nguyên thứ tự cộng từng hệ số), cửa sổ segment được resize tại chỗ thay vì sao chép crop, và Hamming dùng `int.bit_count()`. Giá trị hash không đổi nên cache quét tăng dần cũ vẫn dùng được.
