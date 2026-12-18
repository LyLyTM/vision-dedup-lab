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

## 6. Dataset thật: quét rò rỉ CIFAR-10 (v0.7)

Sinh bởi `benchmarks/bench_cifar10.py <cifar-10-batches-bin>` (bản binary chính thức từ trang CIFAR, 50.000 train + 10.000 test, ảnh 32×32; tổng 249 giây trên máy đo). Mốc đối chiếu độc lập: Barz & Denzler (2020) kiểm chứng tay bằng đặc trưng CNN thấy 286 ảnh test (3,3%) có bản trùng trong train và 39 bản trùng nội bộ test. Hash: pHash 687 µs/ảnh (41,2 giây/60k), aHash 38 µs, dHash 41 µs. Trùng pixel tuyệt đối (SHA-1 byte RGB): **0 cặp** ở mọi split và cross-split.

Cặp cross-split test→train theo bán kính (multi-index chính xác; số lần tính khoảng cách/truy vấn ở bán kính lớn nhất của từng hash: aHash 8.100,8 @r≤10, dHash 681,4 @r≤10, pHash 2.915,4 @r≤12, brute force 50.000):

| Hash | r≤0 | r≤2 | r≤4 | r≤6 | r≤8 | r≤10 | r≤12 |
|---|---|---|---|---|---|---|---|
| pHash cặp / ảnh test / cùng nhãn | 4 / 4 / 1,000 | 43 / 39 / 1,000 | 121 / 102 / 1,000 | 246 / 185 / 0,984 | 505 / 358 (3,58%) / 0,895 | 1.568 / 951 / 0,686 | 6.917 / 3.191 / 0,468 |
| dHash cặp / ảnh test / cùng nhãn | 2 / 2 / 1,000 | 16 / 16 / 1,000 | 52 / 48 / 1,000 | 139 / 106 / 0,863 | 377 / 198 / 0,629 | 1.477 / 506 / 0,401 | — |
| aHash cặp / ảnh test / cùng nhãn | 983 / 116 / 0,574 | 14.322 / 561 / 0,438 | 76.122 / 1.426 / 0,374 | 269.906 / 2.937 / 0,333 | 740.908 / 4.956 / 0,295 | 1.722.116 / 7.045 / 0,260 | — |

Khoảng cách pHash gần nhất từ test vào train: histogram {0: 4, 2: 35, 4: 63, 6: 83, 8: 173, 10: 593, 12: 2.240}, 6.809 ảnh test không có láng giềng ≤12. Mọi khoảng cách đều chẵn vì mọi pHash có đúng 32 bit bật (31/63 hệ số AC trên trung vị + DC). Đồng thuận nhãn của láng giềng gần nhất theo khoảng cách: 0–4: 1,000; 5–6: 0,952; 7–8: 0,757; 9–10: 0,503; 11–12: 0,294.

Nội bộ split pHash r≤8: train 1.335 cặp / 1.765 ảnh / cùng nhãn 0,880 (665,4 eval/truy vấn); test 47 cặp / 87 ảnh / 0,915 (134,1 eval/truy vấn).

Kiểm chứng pixel (MAD = lệch tuyệt đối trung bình mỗi kênh, 0–255; cặp ngẫu nhiên trung vị 69,8, p10 50,8): cặp cross-split pHash distance 0–2 MAD trung vị 16,1 (p10/p90 11,1/25,2, MAD<15: 0,395); 3–4: 17,5 (0,346); 5–6: 20,8 (0,216); 7–8: 31,9 (0,127); 9–10: 48,3 (0,020); 11–12: 54,2 (0,004). Không cặp nào MAD<5 ở bất kỳ khoảng cách nào — trùng lặp CIFAR là bản crop/encode lại, kiểm chứng pixel thuần không thay được kiểm tra tay/đặc trưng.

Multi-index khớp brute force tuyệt đối trên 1.000 truy vấn test × 5.000 train ở r=10 (assert trong benchmark), 65,9 eval/truy vấn so với 5.000.

Biến đổi trên 300 ảnh test thật (mẫu cách đều): sáng+25 / tương phản 1,25 / nhiễu σ8 / mờ 3×3 / lượng tử hóa 16 mức / hạ 16 nâng 32 — pHash toàn cục khoảng cách trung bình 0,59/1,01/1,90/0,62/1,57/0,93, recall@8 1,000/1,000/0,997/1,000/1,000/1,000. Crop: tâm 75% toàn cục 22,77 recall@8 0,000, segment 6,24 recall@8 0,933; góc 66% toàn cục 30,45/0,000, segment 7,17/0,783; dải ngang 70% toàn cục 17,87/0,023, segment 0,00/1,000 (thang cửa sổ 0,64 và hợp 0,70×0,88 cùng lượng tử hóa về một biên nguyên ở 32px); crop75+sáng+nhiễu segment 6,47/0,937. False positive giữa ảnh thật khác nhau: segment 1/44.850 cặp ≤8 (khoảng cách segment tối thiểu mỗi ảnh trung bình 13,41), pHash toàn cục 0/299 ảnh có láng giềng ≤8 trong mẫu (tối thiểu trung bình 20,78, min 14).

Nhận xét: thang 3,58% ở r≤8 khớp thang 3,3% của Barz & Denzler nhưng thành phần khác nhau — r≤6 là vùng độ chính xác cao (1,85% ảnh test), phần 6<distance≤8 đã lẫn ~1/4 cặp khác nhãn theo đồng thuận láng giềng gần nhất. aHash không dùng được cho ảnh 32×32. Segment hash giữ được ưu thế chống crop trên ảnh thật nhưng recall thấp hơn hẳn ảnh tổng hợp (0,78–0,93 so với 1,000) vì cửa sổ lượng tử hóa thô ở độ phân giải nhỏ.

## 7. Tìm kiếm hai giai đoạn cross-split trên CIFAR-10 (v0.8)

Sinh bởi `benchmarks/bench_twostage_cifar10.py <cifar-10-batches-bin>` (toàn bộ 50.000 train + 10.000 test; tổng 612 giây trên máy đo). Giai đoạn 1: ứng viên pHash toàn cục test→train bán kính ≤12 qua multi-index chính xác. Giai đoạn 2: segment hash tính lười chỉ cho ảnh trong cặp ứng viên, giữ cặp khoảng cách segment ≤ ngưỡng. pHash toàn cục 700 µs/ảnh (42,0 giây/60k); segment 24,5 ms/ảnh.

Chi phí: 6.917 cặp ứng viên, 2.915,4 lần tính khoảng cách/truy vấn ở giai đoạn 1 (brute force 50.000). Chỉ 3.191 test + 5.215 train = 8.406/60.000 ảnh (14,0%) cần segment hash, tốn 206,0 giây; segment-hash toàn bộ ước tính ~1.471 giây. Lượt đối chiếu thủ công trong benchmark tái tạo đúng kết quả `two_stage_search` (assert).

Cặp ứng viên theo dải khoảng cách toàn cục, và phần kiểm chứng segment ≤8 giữ lại:

| Toàn cục | Cặp | Segment ≤8 giữ | Cùng nhãn (tất cả → giữ) | MAD trung vị (tất cả → giữ) |
|---|---|---|---|---|
| 0–6 | 246 | 246 (100,0%) | 0,984 → 0,984 | 18,6 → 18,6 |
| 7–8 | 259 | 259 (100,0%) | 0,811 → 0,811 | 31,9 → 31,9 |
| 9–10 | 1.063 | 527 (49,6%) | 0,587 → 0,742 | 48,3 → 39,1 |
| 11–12 | 5.349 | 849 (15,9%) | 0,404 → 0,708 | 54,4 → 42,6 |

Ngưỡng toàn cục đơn độc so với hai giai đoạn (MAD<15 = tỉ lệ cặp lệch pixel trung bình dưới 15/255):

| Cách quét | Cặp | Ảnh test chạm | Cùng nhãn | MAD trung vị | MAD<15 |
|---|---|---|---|---|---|
| Toàn cục ≤6 | 246 | 185 (1,85%) | 0,984 | 18,6 | 0,289 |
| Toàn cục ≤8 | 505 | 358 (3,58%) | 0,895 | 23,1 | 0,206 |
| Toàn cục ≤10 | 1.568 | 951 (9,51%) | 0,686 | 41,4 | 0,080 |
| Toàn cục ≤12 | 6.917 | 3.191 (31,91%) | 0,468 | 52,5 | 0,021 |
| Hai giai đoạn segment ≤4 | 621 | 345 (3,45%) | 0,979 | 21,9 | 0,201 |
| Hai giai đoạn segment ≤6 | 995 | 527 (5,27%) | 0,920 | 26,5 | 0,136 |
| Hai giai đoạn segment ≤8 | 1.881 | 940 (9,40%) | 0,768 | 37,2 | 0,074 |
| Được cứu (toàn cục 9–12, segment ≤8) | 1.376 | 726 (7,26%) | 0,721 | 41,4 | 0,026 |
| Biên bị loại (toàn cục 9–12, segment >8) | 5.036 | 2.791 (27,91%) | 0,356 | 56,1 | 0,001 |

Cặp được cứu chạm 582 ảnh test mà toàn cục ≤8 không bao giờ chạm. Vì thang cửa sổ chứa toàn khung, khoảng cách segment không bao giờ lớn hơn khoảng cách toàn cục: kiểm chứng không loại cặp nào đã trong ngưỡng toàn cục, giá trị của nó nằm ở vùng biên 9–12 và ở việc dùng ngưỡng segment chặt (4) thay cho ngưỡng toàn cục lỏng (8).

Giới hạn cấu trúc, đo bằng segment-first chính xác trên tập con 1.000 test × 5.000 train (index mọi hash cửa sổ; khớp brute force trên lát 100×500, assert trong benchmark): segment-first ở ngưỡng 8 cho 321 cặp chạm 177/1.000 ảnh test, cùng nhãn 0,445, MAD trung vị 54,0 — phần lớn là va chạm cửa sổ ở 32×32, không phải trùng lặp. Hai giai đoạn trên cùng tập con cho 7 cặp; 314/321 cặp segment-first nằm ngoài bán kính ứng viên 12 (khoảng cách toàn cục trung vị 28, 252/314 lớn hơn 20; cùng nhãn 0,436). Ngoại suy tuyến tính theo số cặp, segment-first ngưỡng 8 trên toàn bộ cross-split sẽ cho cỡ chục nghìn cặp, áp đảo bởi dương tính giả.

Cùng giới hạn đó trên biến đổi trồng vào 300 ảnh test thật: biến đổi quang học (sáng/tương phản/nhiễu/mờ/lượng tử hóa/hạ-nâng độ phân giải) segment ≤8 đạt 1,000 và giai đoạn 1 không bỏ lỡ cặp nào; crop thì ngược lại — crop tâm 75% segment ≤8 đạt 0,933 nhưng 272/280 cặp đó có khoảng cách toàn cục >12, crop góc 66% bỏ lỡ 235/235, dải ngang 70% bỏ lỡ 257/300, crop75+sáng+nhiễu bỏ lỡ 276/281.

Nhận xét: hai giai đoạn là kiến trúc đúng cho rò rỉ gần trùng cùng khung — ngưỡng segment 4 chạm 3,45% ảnh test (thang 3,3% của Barz & Denzler) với cùng nhãn 0,979, trong khi chỉ segment-hash 14,0% dataset. Rò rỉ do crop thật nằm ngoài tầm của mọi bán kính ứng viên khả dụng, và segment-first ở ngưỡng 8 ngập dương tính giả ở độ phân giải nhỏ; hướng tiếp theo là segment-first với ngưỡng chặt hơn hoặc kiểm chứng theo vùng, không phải nới bán kính ứng viên.

## 8. Segment-first cho rò rỉ do crop: ngưỡng chặt + kiểm chứng theo vùng (v0.9)

Sinh bởi `benchmarks/bench_segment_first_cifar10.py <cifar-10-batches-bin>` (tập con chính xác: mỗi 10 ảnh test lấy 1 × mỗi 5 ảnh train lấy 1 = 1.000 × 10.000; tổng 524 giây trên máy đo). Index toàn bộ 350.000 hash cửa sổ phía train vào multi-index, tìm chính xác mọi cặp khoảng cách segment ≤8 kèm cặp cửa sổ thắng (`segment_match_search`, khớp brute force kể cả tie-breaking trong test), rồi suy ra các ngưỡng chặt hơn từ cùng một lượt chạy. Segment-hash 11.000 ảnh tốn 265 giây (24,1 ms/ảnh); tìm kiếm 152 giây với 150,9 triệu lần tính khoảng cách chính xác — ít hơn brute force cặp cửa sổ (12,25 tỷ) 81 lần, nhưng vẫn đắt: ở bán kính 8 trên 350.000 cửa sổ, multi-index không còn rẻ như ở quy mô hash toàn cục.

Ngưỡng segment chặt hơn (cùng nhãn chỉ là proxy độ chính xác, không phải ground truth trùng lặp):

| Ngưỡng segment | Cặp | Ảnh test chạm | Cùng nhãn | Cặp/1M cặp ảnh | Ngoại suy 10k×50k |
|---|---|---|---|---|---|
| ≤0 | 3 | 3 (0,30%) | 1,000 | 0,3 | ~150 |
| ≤2 | 13 | 11 (1,10%) | 1,000 | 1,3 | ~650 |
| ≤4 | 29 | 20 (2,00%) | 0,862 | 2,9 | ~1.450 |
| ≤6 | 101 | 55 (5,50%) | 0,653 | 10,1 | ~5.050 |
| ≤8 | 701 | 284 (28,40%) | 0,455 | 70,1 | ~35.050 |

Kiểm chứng theo vùng: cặp cửa sổ thắng khẳng định hai vùng đóng khung cùng nội dung, nên so pixel thật của hai cửa sổ (crop theo thang, resize 16×16, MAD). MAD thô không bất biến độ sáng — bản sao sáng hơn 20 mức có MAD trung vị đúng 20,1 — nên kèm biến thể nMAD trừ trung bình từng cửa sổ trước khi so:

| Cách quét (tập con 1.000×10.000) | Cặp | Ảnh test chạm | Cùng nhãn |
|---|---|---|---|
| Segment ≤8 | 701 | 284 (28,40%) | 0,455 |
| Segment ≤8 + MAD ≤20 | 51 | 33 (3,30%) | 0,647 |
| Segment ≤8 + nMAD ≤15 | 79 | 35 (3,50%) | 0,696 |
| Segment ≤8 + nMAD ≤10 | 22 | 12 (1,20%) | 0,773 |
| Segment ≤6 + nMAD ≤15 | 32 | 21 (2,10%) | 0,750 |
| Segment ≤4 + MAD ≤30 | 17 | 13 (1,30%) | 0,941 |

670/701 cặp segment ≤8 có khoảng cách toàn cục >12 — vô hình với giai đoạn 1 của tìm kiếm hai giai đoạn; sau kiểm chứng nMAD ≤15 phần ngoài bán kính này còn cỡ vài chục cặp trên tập con, cùng nhãn ~0,6–0,7: segment-first + kiểm chứng là bộ sinh ứng viên cho kiểm tra tay/embedding, không phải phán quyết trùng lặp tự động ở 32×32.

Phía còn lại của đánh đổi, biến đổi trồng vào 300 ảnh test thật (recall so với ảnh gốc):

| Biến đổi | Segment ≤2 | ≤4 | ≤6 | ≤8 | ≤8+MAD≤20 | ≤8+nMAD≤15 |
|---|---|---|---|---|---|---|
| Crop tâm 75% | 0,050 | 0,257 | 0,637 | 0,933 | 0,920 | 0,790 |
| Crop góc 66% | 0,023 | 0,173 | 0,493 | 0,783 | 0,777 | 0,753 |
| Dải ngang 70% | 0,057 | 0,257 | 0,620 | 0,890 | 0,867 | 0,803 |
| Crop tâm 75% + sáng + nhiễu | 0,040 | 0,230 | 0,633 | 0,937 | **0,143** | 0,743 |
| Sáng + nhiễu (không crop) | 1,000 | 1,000 | 1,000 | 1,000 | 0,293 | 1,000 |

Nhận xét: ngưỡng segment chặt mua độ chính xác bằng recall crop — ≤2 cùng nhãn 1,000 nhưng recall crop chỉ 0,02–0,06, vô dụng cho đúng việc segment-first sinh ra để làm. Kiểm chứng theo vùng cắt lũ cặp 701 → 79 (nMAD ≤15) trong khi giữ 0,75–0,80 recall crop thuần và 0,743 crop+sáng+nhiễu; MAD thô giữ crop thuần tốt hơn một chút nhưng sụp trước thay đổi độ sáng (0,143), đúng loại khác biệt phổ biến nhất giữa các bản sao và là thứ chính pHash bỏ qua. Không điểm vận hành nào ở 32×32 cho cả recall crop cao lẫn độ chính xác cao: kiến trúc đúng là hai giai đoạn cho rò rỉ cùng khung, segment-first + nMAD làm bộ sinh ứng viên crop cho tầng kiểm chứng mạnh hơn (embedding/kiểm tra tay).

## 9. Tầng kiểm chứng mạnh hơn cho ứng viên crop (v0.10)

Sinh bởi `benchmarks/bench_verify_cifar10.py <cifar-10-batches-bin>` (cùng tập con chính xác 1.000 × 10.000 và cùng biến đổi trồng như mục 8; tổng 507 giây). v0.9 kiểm chứng ứng viên segment-first bằng một con số duy nhất — nMAD luma 16×16 của cặp cửa sổ thắng. v0.10 đo thêm các tín hiệu kiểm chứng (`vision_dedup.verify.pair_features`, 5,6 ms/cặp): độ hỗ trợ cửa sổ (số cặp cửa sổ / số cửa sổ phân biệt khớp ≤8, khoảng cách tốt thứ hai — miễn phí, chỉ dùng hash đã có), nMAD đa thang 8/16/32, MAD độ lớn gradient Sobel, nMAD màu theo kênh, và embedding DCT nhẹ (hệ số tần số thấp 8×8 hoặc 4×4 liên tục, bỏ DC, chuẩn hoá L2, khoảng cách cosine — đúng thông tin pHash lượng tử hoá thành bit, giữ lại độ lớn).

AUC tách cặp trồng thật (gộp 4 biến đổi crop, điều kiện segment ≤8: 1.063/1.200 cặp) khỏi 382 cặp ứng viên khác nhãn, và AUC proxy cùng nhãn trong tập con (319 cùng / 382 khác; cùng nhãn là proxy nhiễu — trùng thật thì cùng nhãn nhưng đa số cặp cùng nhãn không phải trùng):

| Tín hiệu | AUC trồng thật | AUC cùng nhãn | Trung vị trồng / khác nhãn |
|---|---|---|---|
| **Embedding DCT 8×8** | **0,997** | **0,695** | 0,028 / 0,362 |
| Embedding DCT 4×4 | 0,997 | 0,680 | 0,013 / 0,322 |
| nMAD màu theo kênh | 0,982 | 0,634 | 10,4 / 35,3 |
| nMAD32 | 0,974 | 0,633 | 10,3 / 34,5 |
| nMAD16 (v0.9) | 0,973 | 0,635 | 10,1 / 33,5 |
| nMAD8 | 0,965 | 0,632 | 10,4 / 33,3 |
| MAD gradient | 0,942 | 0,600 | 11,1 / 28,1 |
| Khoảng cách tốt thứ hai | 0,902 | 0,646 | 8 / 12 |
| Hỗ trợ cửa sổ (cặp ≤8) | 0,852 | 0,598 | 3 / 1 |

Điểm vận hành ở recall crop trồng gộp ~0,75 (ngưỡng chọn từ phân vị cặp trồng, tiền điều kiện segment ≤8; recall tính trên 1.063 cặp trồng đã qua segment ≤8):

| Kiểm chứng | Ngưỡng | Cặp còn lại | Ảnh test chạm | Cùng nhãn |
|---|---|---|---|---|
| **Embedding DCT 8×8** | ≤0,045 | **21** | 16 (1,60%) | **1,000** |
| Embedding DCT 4×4 | ≤0,024 | 23 | 15 (1,50%) | 1,000 |
| nMAD màu | ≤13,19 | 42 | 18 (1,80%) | 0,810 |
| nMAD32 | ≤13,04 | 49 | 20 (2,00%) | 0,796 |
| nMAD16 | ≤12,81 | 55 | 23 (2,30%) | 0,745 |
| MAD gradient | ≤14,14 | 77 | 34 (3,40%) | 0,597 |
| Hỗ trợ ≥2 cặp cửa sổ | ≥2 | 139 | 69 (6,90%) | 0,691 (recall 0,790) |

Kết hợp AND với luật v0.9 (segment ≤8 + nMAD16 ≤15: 79 cặp, cùng nhãn 0,696, recall trồng gộp 0,876): thêm embedding8 ≤0,072 giữ 95% cặp trồng của luật gốc mà cắt còn **19 cặp, cùng nhãn 1,000**; thêm nMAD màu ≤13,80 giữ 90% còn 45 cặp/0,822; thêm khoảng cách tốt thứ hai ≤10 giữ 98% còn 61 cặp/0,754. Hỗ trợ cửa sổ dạng ngưỡng ≥2 không kết hợp thêm được ở mức giữ ≥90% (đa số cặp trồng qua nMAD chỉ có đúng 1 cặp cửa sổ ≤8 — thang cửa sổ thưa ở 32×32).

Nhận xét: embedding DCT nhẹ là tầng kiểm chứng thắng áp đảo và gần như miễn phí — không model, không trọng số, chỉ giữ lại độ lớn hệ số mà pHash vứt đi khi lượng tử hoá thành bit. Ở cùng recall crop trồng 0,75, nó giữ 21 cặp cùng nhãn 1,000 so với 55 cặp/0,745 của nMAD16; AUC trồng thật 0,997 nghĩa là gần như mọi cặp crop thật đều gần nhau trong không gian hệ số hơn mọi va chạm khác nhãn. nMAD màu đứng thứ hai (màu là thông tin phép chiếu luma vứt đi), nMAD32 nhỉnh hơn nMAD16 một chút, gradient yếu nhất trong các so sánh pixel, hỗ trợ cửa sổ yếu khi đứng một mình nhưng miễn phí. Recall từng biến đổi ở ngưỡng embedding ≤0,045: crop tâm 0,690, góc 0,630, dải ngang 0,670, crop+sáng+nhiễu 0,667, sáng+nhiễu không crop 1,000 — thấp hơn nMAD16≤15 từng biến đổi (0,75–0,80) vì ngưỡng embedding chọn ở recall gộp 0,75 chặt hơn; đánh đổi nằm ở ngưỡng, không phải ở tín hiệu. Giới hạn còn lại: 21 cặp cùng nhãn 1,000 vẫn là proxy — cần kiểm tra tay/embedding học sâu để khẳng định trùng thật, và ngưỡng 0,045 hiệu chuẩn trên CIFAR-10 32×32, dataset khác phải hiệu chuẩn lại.

## 10. Bộ lọc kiểm chứng trong scan (v0.11)

Sinh bởi `benchmarks/bench_scan_verify.py` (dataset tổng hợp có ground truth: 40 ảnh train, 40 bản trùng trồng vào test — crop tâm 78%, crop góc 74%, crop+sáng+nhiễu, quang học, mỗi loại 10 — và 40 ảnh test không liên quan, 96×96; một lượt quét khởi động nạp cache hash trước khi bấm giờ nên thời gian là chi phí quét cache ấm + kiểm chứng). Ngưỡng lấy nguyên điểm vận hành CIFAR-10 của v0.9/v0.10: nMAD16 ≤15, embedding DCT ≤0,072.

| Cấu hình | Ứng viên | Giữ | Loại | Recall trồng | Dương tính giả | Cặp rò rỉ | Thời gian |
|---|---|---|---|---|---|---|---|
| Segment ≤8 | 89 | 89 | 0 | 1,000 | 49 | 57 | 0,95 s |
| + nMAD16 ≤15 | 89 | 39 | 50 | 0,975 | 0 | 39 | 1,27 s |
| + embedding ≤0,072 | 89 | 39 | 50 | 0,975 | 0 | 39 | 1,24 s |
| + cả hai | 89 | 38 | 51 | 0,950 | 0 | 38 | 1,22 s |

Nhận xét: segment ≤8 một mình báo 89 cặp trong đó 49 là va chạm cửa sổ giữa ảnh không liên quan — đúng lũ dương tính giả v0.8/v0.9 đo trên CIFAR-10, nay thấy ở quy mô dataset nhỏ. Một bộ lọc duy nhất (nMAD16 hoặc embedding) xóa sạch FP với giá 1/40 bản trồng và ~0,3 s cho 89 ứng viên (~3,4 ms/cặp gồm đọc lại pixel lười). Phân tách số đo: embedding cặp trồng tối đa 0,0955 (kế tiếp 0,0583) so FP tối thiểu 0,0903, chồng lấn đúng một cặp; nMAD16 trồng tối đa 17,4 so FP tối thiểu 21,1, không chồng lấn — ở 96×96 tổng hợp nMAD16 tách sạch hơn embedding, ngược thứ hạng CIFAR-10 32×32, nhắc rằng ngưỡng và cả lựa chọn tín hiệu phải hiệu chuẩn theo dataset. AND cả hai ngưỡng CIFAR-10 cho recall 0,950, chặt hơn cần thiết ở đây. Cặp bị loại vẫn ở trong báo cáo kèm embedding/nMAD của chúng để kiểm toán.

## 11. Embedding DCT màu từng kênh (v0.12)

Sinh bởi `benchmarks/bench_color_embedding_cifar10.py` (cùng tập con chính xác 1.000 test × 10.000 train, cùng biến đổi crop trồng như v0.9/v0.10, cộng biến đổi màu trồng trên 300 ảnh test thật: cân bằng trắng gain (1,25; 1,0; 0,75), bão hoà ×0,5/×1,5 quanh luma, bản sao mất màu, hoán kênh R/B, crop tâm 75% + cân bằng trắng; tổng ~609 giây, trong đó segment-hash 11.000 ảnh 264 giây, tìm kiếm segment-first 146 giây, đặc trưng 701 cặp ứng viên 19,4 ms/cặp). Embedding màu: DCT tần số thấp 8×8 từng mặt phẳng, bỏ DC, mỗi mặt phẳng chuẩn hoá L2 riêng rồi nối (189 chiều); opponent dùng mặt phẳng Y / R−G / B−(R+G)/2 thay RGB.

Phân tách tín hiệu (cùng nhãn 319 cặp so khác nhãn 382 trong tập con; crop trồng gộp 1.063 cặp qua segment ≤8 so khác nhãn):

| Tín hiệu | AUC trồng thật | AUC cùng nhãn | Trung vị trồng / khác nhãn |
|---|---|---|---|
| **Opponent Y/R−G/B−Y** | **1,000** | 0,634 | 0,033 / 0,762 |
| RGB từng kênh (đều) | 0,999 | 0,694 | 0,028 / 0,412 |
| RGB trọng số luma | 0,998 | 0,693 | 0,028 / 0,390 |
| Embedding luma 8×8 (v0.10) | 0,997 | 0,695 | 0,028 / 0,362 |
| nMAD màu theo kênh | 0,982 | 0,634 | 10,4 / 35,3 |
| nMAD16 (v0.9) | 0,973 | 0,635 | 10,1 / 33,5 |

Điểm vận hành ở recall crop trồng gộp ~0,75 (ngưỡng từ phân vị cặp trồng, tiền điều kiện segment ≤8):

| Kiểm chứng | Ngưỡng | Cặp còn lại | Ảnh test chạm | Cùng nhãn |
|---|---|---|---|---|
| **Opponent** | ≤0,052 | **10** | 10 (1,00%) | **1,000** |
| RGB từng kênh | ≤0,045 | 20 | 15 (1,50%) | 1,000 |
| RGB trọng số luma | ≤0,045 | 20 | 15 (1,50%) | 1,000 |
| Luma 8×8 | ≤0,045 | 21 | 16 (1,60%) | 1,000 |
| nMAD màu | ≤13,19 | 42 | 18 (1,80%) | 0,810 |
| nMAD16 | ≤12,81 | 55 | 23 (2,30%) | 0,745 |

AND với luật v0.9 (segment ≤8 + nMAD16 ≤15: 79 cặp, cùng nhãn 0,696, recall trồng gộp 0,876): thêm opponent ≤0,095 giữ 95% cặp trồng của luật gốc cắt còn **12 cặp, cùng nhãn 1,000** (giữ 90%: opponent ≤0,069 còn 9 cặp); thêm RGB/luma ≤0,070 giữ 95% còn 19 cặp — opponent gần như chia đôi hàng đợi duyệt tay so với embedding luma ở cùng recall.

Recall từng biến đổi trồng ở ngưỡng điểm vận hành trên (đã gồm tiền điều kiện segment ≤8; cột segment là trần của mọi kiểm chứng):

| Biến đổi | Segment ≤8 | Luma | RGB | RGB trọng số luma | Opponent | nMAD16 |
|---|---|---|---|---|---|---|
| Crop tâm 75% | 0,933 | 0,690 | 0,690 | 0,697 | **0,767** | 0,650 |
| Crop góc 66% | 0,783 | 0,630 | 0,633 | 0,640 | **0,713** | 0,660 |
| Dải ngang 70% | 0,890 | 0,670 | 0,677 | 0,670 | 0,697 | **0,737** |
| Crop+sáng+nhiễu | 0,937 | **0,667** | 0,657 | 0,650 | 0,480 | 0,610 |
| Sáng+nhiễu | 1,000 | 1,000 | 1,000 | 1,000 | 0,940 | 1,000 |
| Cân bằng trắng | 1,000 | 1,000 | 0,997 | 0,997 | 0,263 | 1,000 |
| Bão hoà ×0,5 | 1,000 | 1,000 | 0,940 | 0,987 | 1,000 | 1,000 |
| Bão hoà ×1,5 | 1,000 | 1,000 | 0,973 | 0,993 | 1,000 | 1,000 |
| Mất màu | 1,000 | 1,000 | 0,673 | 0,783 | 0,007 | 1,000 |
| Hoán kênh R/B | 1,000 | 0,953 | 0,467 | 0,567 | 0,007 | 0,980 |
| Crop+cân bằng trắng | 0,937 | **0,663** | 0,660 | 0,663 | 0,083 | 0,623 |

Nhận xét: ba embedding trả lời ba câu hỏi khác nhau. Luma mù màu hoàn toàn (hoán kênh vẫn recall 0,953, mất màu 1,000) — đúng nếu bản sửa màu vẫn tính là trùng/rò rỉ. RGB từng kênh giữ bất biến gain từng kênh đúng như thiết kế (cân bằng trắng 0,997, trung vị khoảng cách 0,001) đồng thời thấy sửa màu thật (mất màu 0,673, hoán kênh 0,467), AUC trồng 0,999 nhỉnh hơn luma. Opponent tách crop nguyên màu khỏi va chạm gần như hoàn hảo (AUC 1,000, 10 cặp cùng nhãn 1,000) vì mặt phẳng chroma chuẩn hoá riêng không bị cấu trúc chung pha loãng — nhưng chính chuẩn hoá riêng đó khuếch đại sửa màu và nhiễu: cân bằng trắng đổi mẫu R−G (không chỉ thang đo) nên recall sụp 0,263, mất màu/hoán kênh gần như bị loại hết (0,007), nhiễu hai kênh cộng dồn trong hiệu chroma kéo crop+sáng+nhiễu xuống 0,480; ngược lại bão hoà là thang đo thuần trên chroma nên opponent bất biến đúng (1,000). AUC cùng nhãn của opponent chỉ 0,634 (ngang nMAD) dù AUC trồng 1,000: cặp cùng nhãn không phải bản sao thì màu khác nhau thật, opponent phạt đúng điều đó — nhắc lại cùng nhãn là proxy, không phải ground truth. Khuyến nghị vận hành: mặc định RGB (`--verify-color-embedding`) khi sửa màu vẫn là trùng; opponent (`--verify-opponent-embedding`) khi cần hàng đợi duyệt tay ngắn nhất cho bản sao nguyên màu. Ngưỡng hiệu chuẩn CIFAR-10 32×32, dataset khác chạy lại benchmark này.

## 12. Khối DCT nhỏ hơn + opponent nhanh (v0.13)

`benchmarks/bench_coeffs_tradeoff.py` (~28 giây): ảnh màu tổng hợp 96×96, 40 cặp trồng (crop 78% / crop+sáng+nhiễu / cân bằng trắng, cửa sổ thắng từ segment hash thật) vs 40 cặp không liên quan + 40 âm tính cứng (cùng trường nền nên cấu trúc luma gần giống hệt, khác tint màu). AUC trồng-vs-không-liên-quan bão hoà 1,000 ở mọi coeffs ≥3 cho cả ba tín hiệu (luma coeffs 2: 0,999) nên bảng dưới tập trung AUC cứng và chi phí:

| coeffs | chiều | luma AUC cứng | RGB AUC cứng | opponent AUC cứng | RGB ms/cặp | opponent ms/cặp | opponent đường cũ ms/cặp |
|---|---|---|---|---|---|---|---|
| 2 | 3 | 0,759 | 0,980 | 0,992 | 2,28 | 2,91 | 7,34 |
| 3 | 8 | 0,889 | 1,000 | 1,000 | 2,63 | 3,26 | 7,58 |
| 4 | 15 | 0,922 | 1,000 | 1,000 | 2,90 | 3,61 | 7,94 |
| 6 | 35 | 0,943 | 1,000 | 1,000 | 3,67 | 4,26 | 8,72 |
| 8 | 63 | 0,942 | 1,000 | 1,000 | 4,43 | 5,02 | 9,57 |
| 12 | 143 | 0,940 | 1,000 | 1,000 | 6,43 | 7,00 | 11,47 |

Đọc kết quả:

- **Chất lượng bão hoà sớm trên tổng hợp**: coeffs 3 (8 chiều/mặt phẳng) đã AUC cứng 1,000 cho RGB/opponent; luma trần 0,943 ở coeffs 6 rồi đi ngang — âm tính cứng dùng chung cấu trúc nên thêm hệ số luma không cứu được, đúng lý do embedding màu tồn tại. Trung vị khoảng cách trồng tăng nhẹ theo coeffs (opponent 0,0083 ở 2 → 0,0121 ở 12), ngưỡng giữ 95% trồng quanh 0,056–0,066 cho opponent coeffs ≥3.
- **Chi phí không tỉ lệ với số chiều**: opponent coeffs 4 rẻ hơn 8 chỉ 3,61 vs 5,02 ms/cặp (1,39×) dù chiều ít hơn 4,2×, vì resize cửa sổ về 32×32 và DCT khối thấp chi phối. Muốn kiểm chứng rẻ hơn nữa phải tấn công resize (ví dụ resize thẳng về 16×16 cho coeffs nhỏ — chưa đo, đổi ngưỡng).
- **Opponent đường nhanh giống hệt, nhanh ~1,9×**: biến đổi opponent tuyến tính từng pixel hoán đổi với resize song tuyến tuyến tính, nên dựng mặt phẳng opponent sau resize 32×32 cho cùng embedding (test khớp 1e-9, benchmark khoảng cách trùng từng số in). Lợi thế tăng theo kích thước ảnh gốc vì đường cũ dựng opponent toàn ảnh.
- Giới hạn: tổng hợp 96×96 tách dễ hơn CIFAR-10 32×32 nhiều (mục 11 opponent AUC trồng 1,000 nhưng điểm vận hành vẫn phải đánh đổi recall); chưa hạ mặc định verify_coeffs=8 cho tới khi coeffs 3–4 được hiệu chuẩn trên dữ liệu thật.

## 13. Hiệu chuẩn coeffs nhỏ + resize 16×16 trên CIFAR-10 (v0.14)

`benchmarks/bench_coeffs_cifar10.py` (~601 giây): đúng tập con chính xác 1.000 test × 10.000 train và crop trồng 300 ảnh như v0.9–v0.12 — segment ≤8 cho 701 cặp ứng viên (319 cùng nhãn / 382 khác nhãn), crop trồng gộp 1.063/1.200 cặp qua tiền điều kiện segment, luật v0.9 (nMAD16 ≤15) giữ 79 cặp recall trồng 0,876. Mỗi biến thể (luma/RGB/opponent × coeffs 2/3/4/6/8 resize 32 + coeffs 3/4/8 resize 16) đo: AUC tách crop trồng khỏi cặp khác nhãn, điểm vận hành recall trồng 0,75, AND với luật v0.9 giữ 95% crop trồng của luật gốc, recall cân bằng trắng tại ngưỡng gộp, chi phí embedding đo trên cache miss (ms/ảnh-cửa sổ):

| Biến thể | AUC trồng | AUC cùng nhãn | Ngưỡng @0,75 | Cặp giữ | Cùng nhãn | AND ngưỡng | AND cặp | WB recall | ms/item |
|---|---|---|---|---|---|---|---|---|---|
| luma c2/s32 | 0,939 | 0,654 | 0,013 | 96 | 0,729 | 0,066 | 42 | 0,990 | 0,35 |
| luma c3/s32 | 0,992 | 0,672 | 0,018 | 36 | 0,944 | 0,040 | 21 | 0,993 | 0,41 |
| luma c4/s32 | 0,997 | 0,680 | 0,024 | 23 | 1,000 | 0,043 | 19 | 1,000 | 0,45 |
| luma c8/s32 | 0,997 | 0,695 | 0,045 | 21 | 1,000 | 0,072 | 19 | 1,000 | 0,70 |
| luma c4/s16 | 0,997 | 0,679 | 0,023 | 22 | 1,000 | 0,045 | 19 | 1,000 | 0,16 |
| rgb c2/s32 | 0,964 | 0,660 | 0,017 | 70 | 0,814 | 0,062 | 32 | 0,977 | 1,03 |
| rgb c3/s32 | 0,997 | 0,677 | 0,019 | 31 | 1,000 | 0,041 | 19 | 0,993 | 1,17 |
| rgb c4/s32 | 0,999 | 0,683 | 0,024 | 22 | 1,000 | 0,043 | 18 | 0,993 | 1,33 |
| rgb c6/s32 | 0,999 | 0,692 | 0,034 | 21 | 1,000 | 0,060 | 19 | 0,997 | 1,70 |
| rgb c8/s32 | 0,999 | 0,694 | 0,045 | 20 | 1,000 | 0,070 | 19 | 0,997 | 2,11 |
| rgb c3/s16 | 0,996 | 0,677 | 0,018 | 29 | 1,000 | 0,041 | 19 | 0,993 | 0,42 |
| rgb c4/s16 | 0,999 | 0,683 | 0,024 | 22 | 1,000 | 0,044 | 18 | 0,993 | 0,48 |
| rgb c8/s16 | 0,998 | 0,693 | 0,045 | 22 | 1,000 | 0,074 | 19 | 0,997 | 0,82 |
| opponent c2/s32 | 0,987 | 0,583 | 0,023 | 23 | 0,870 | 0,098 | 18 | 0,889 | 1,45 |
| opponent c3/s32 | 0,999 | 0,620 | 0,021 | 9 | 1,000 | 0,051 | 12 | 0,153 | 1,50 |
| opponent c4/s32 | 0,999 | 0,631 | 0,027 | 11 | 1,000 | 0,054 | 11 | 0,147 | 1,62 |
| opponent c6/s32 | 0,999 | 0,633 | 0,040 | 10 | 1,000 | 0,074 | 13 | 0,187 | 1,99 |
| opponent c8/s32 | 1,000 | 0,634 | 0,052 | 10 | 1,000 | 0,095 | 12 | 0,263 | 2,40 |
| opponent c3/s16 | 0,999 | 0,620 | 0,021 | 10 | 1,000 | 0,050 | 12 | 0,153 | 0,50 |
| opponent c4/s16 | 0,999 | 0,631 | 0,026 | 10 | 1,000 | 0,057 | 11 | 0,143 | 0,55 |
| opponent c8/s16 | 0,999 | 0,635 | 0,052 | 10 | 1,000 | 0,095 | 12 | 0,263 | 0,88 |

Đọc kết quả:

- **Coeffs 4 ngang coeffs 8 trên dữ liệu thật**: cả ba tín hiệu AUC trồng chênh ≤0,001, cặp giữ chênh 1–2 cặp đều cùng nhãn 1,000, AND với luật v0.9 chênh ≤1 cặp. Kết luận tổng hợp v0.13 đứng vững ở 32×32 thật. Coeffs 3 còn dùng được (opponent 9 cặp — ít nhất bảng — nhưng RGB 31/luma 36 cặp cùng nhãn 0,944), coeffs 2 sụp rõ (luma AUC 0,939, RGB 70 cặp 0,814): 3 chiều/mặt phẳng không đủ tách va chạm thật.
- **Resize 16×16 là thắng lợi chi phí sạch**: coeffs 4/size 16 trùng coeffs 4/size 32 ở AUC (0,999/0,999), cặp giữ (22/10 so 22/11), AND (18/11 cả hai) và ngưỡng gần như không đổi (RGB 0,024/0,024, opponent 0,026/0,027), nhưng embedding rẻ 2,8–2,9× (RGB 1,33→0,48 ms, opponent 1,62→0,55, luma 0,45→0,16). Coeffs 8/size 16 cũng ngang coeffs 8/size 32 rẻ 2,7×. Lý do ngưỡng không đổi: khối coeffs của DCT 16 chạm tần số tương đối gấp đôi, nhưng resize song tuyến xuống 16 đã lọc thông thấp tương đương — hai hiệu ứng bù nhau ở thang này. So mặc định cũ coeffs 8/size 32, cấu hình coeffs 4/size 16 rẻ ~4,4× mỗi embedding opponent (2,40→0,55 ms) cùng chất lượng vận hành.
- **Đánh đổi duy nhất**: opponent coeffs nhỏ phạt sửa màu nặng hơn (cân bằng trắng recall 0,143–0,153 ở coeffs 3–4 so 0,263 ở coeffs 8; crop+cân bằng trắng 0,047–0,080 so 0,083) và crop+sáng+nhiễu nhỉnh hơn một chút (0,493–0,527 so 0,480). RGB giữ cân bằng trắng 0,993 mọi coeffs ≥3. Định nghĩa "trùng" vẫn quyết định tín hiệu như v0.12.
- Khuyến nghị: giữ mặc định coeffs 8/size 32 (ngưỡng cũ không đổi nghĩa), quét lớn dùng `--verify-coeffs 4 --verify-size 16` với ngưỡng CIFAR-10 ở trên; dataset khác chạy lại benchmark này. Giới hạn: một dataset 32×32, cùng nhãn là proxy độ chính xác, ảnh lớn hơn (resize từ 96×96+ xuống 16 mất chi tiết hơn) chưa đo — coeffs/size tối ưu có thể dịch theo độ phân giải gốc.

## 14. Hàng đợi duyệt tay: thứ tự risk vs uncertainty (v0.15)

`benchmarks/bench_review_queue.py` (~11 giây): ground truth tổng hợp v0.11 (40 train + 40 trồng test + 40 không liên quan), quét segment ≤8 + embedding ≤0,072 — 89 ứng viên → 39 cặp giữ (39 rò rỉ, 0 dương tính giả), 50 bị loại (1 cặp trồng bị loại oan). Hàng đợi chấm bằng vị trí của cặp trồng: recall trồng trong 10/20/40 hạng đầu và hạng của dương tính giả đầu tiên, hai thứ tự × kèm/không kèm cặp bị loại:

| Thứ tự | Kèm cặp bị loại | Hàng đợi | Recall trồng @10 | @20 | @40 | FP đầu tiên |
|---|---|---|---|---|---|---|
| risk | không | 39 | 0,250 | 0,500 | 0,975 | — |
| risk | có | 89 | 0,250 | 0,500 | 1,000 | 41 |
| uncertainty | không | 39 | 0,250 | 0,500 | 0,975 | — |
| uncertainty | có | 89 | 0,025 | 0,025 | 0,025 | 1 |

Đọc kết quả:

- **Risk xếp đúng việc của nó**: nhóm giữ-cross-split trước, khoảng cách tăng dần trong nhóm — 40 hạng đầu chứa toàn bộ 40 cặp trồng kể cả cặp bị bộ lọc loại oan (hạng 40), dương tính giả đầu tiên hạng 41. Người duyệt ngân sách 40 cặp xác nhận được 100% rò rỉ trồng thay vì 39/89 cặp ngẫu nhiên.
- **Uncertainty đo độ sát ngưỡng, và cặp bị loại sát ngưỡng phần lớn là dương tính giả**: kèm cặp bị loại, 39/40 hạng đầu là cặp không trồng — recall@40 sụp 1,000 → 0,025. Đây không phải lỗi thứ tự mà là định nghĩa: uncertainty trả lời "verdict tự động nào dễ sai nhất" (kiểm toán/hiệu chuẩn cut-off), risk trả lời "rò rỉ nào chắc nhất" (xác nhận/xử lý). Dùng nhầm thứ tự tốn đúng ngân sách duyệt tay.
- Chỉ cặp đã giữ, hai thứ tự trùng recall vì bộ lọc đã loại hết dương tính giả trên tập này — khác biệt thứ tự chỉ lộ khi hàng đợi còn cặp biên.
- Chi phí xuất toàn bộ (89 cặp kèm bị loại): 178 crop BMP + HTML/CSV/JSON = 3.094 KiB, 2,08 giây (23 ms/cặp, gồm đọc lại pixel + crop + resize + ghi BMP). BMP không nén chiếm gần hết dung lượng (~17 KiB/crop 96×96); hộp crop mặc định 192 không phóng to ảnh nhỏ hơn.
- Giới hạn: một tập tổng hợp, cặp giữ không còn FP nên chưa đo được thứ tự trong vùng giữ-có-FP (CIFAR-10 segment ≤8 + embedding giữ 19 cặp cùng nhãn 1,000 ở v0.10 — cũng sạch; vùng bẩn thật là segment ≤8 chưa kiểm chứng, 701 cặp cùng nhãn 0,455, chưa xuất hàng đợi đo recall@k theo nhãn).

## 15. Hiệu chuẩn ngưỡng từ verdict duyệt tay (v0.16)

`benchmarks/bench_verdict_calibration.py` (~9 giây): ground truth tổng hợp v0.11 (89 ứng viên segment ≤8 + embedding ≤0,072, 39 giữ/50 loại, 40 trồng), người duyệt mô phỏng nhãn theo ground truth ở các ngân sách khác nhau, `calibrate_thresholds` tính confusion bộ lọc, AUC từng tín hiệu, cut-off Youden/F1/recall-target và chấm ngưỡng hiện tại ≤0,072 trên cùng nhãn:

| Ngân sách | Nhãn trùng/không | P/R bộ lọc | AUC embedding | Youden | Cảnh báo |
|---|---|---|---|---|---|
| Kiểm toán toàn bộ 89 | 40/49 | 1,000/0,975 | ~1,000 (chồng lấn 1 cặp) | ≤0,0955 P 0,976 R 1,000 | — |
| Risk top-40 | 40/0 | 1,000/0,975 | — | — | một lớp nhãn |
| Uncertainty top-40 | 1/39 | 1,000/1,000 | 1,000 | ≤0,0583 | lớp thiểu số <5 |
| Chỉ cặp giữ 39 | 39/0 | 1,000/1,000 | — | — | một lớp + chỉ phủ cặp giữ |
| Phân tầng 20+20 | 21/19 | 1,000/1,000 | 1,000 | ≤0,0583 P/R 1,000 | — |
| Toàn bộ, lật nhãn 5% | 40/49 | 0,949/0,925 | 0,936 | ≤0,0955 P 0,927 R 0,950 | — |
| Toàn bộ, lật nhãn 10% | 37/52 | 0,795/0,838 | 0,816 | ≤0,0955 P 0,780 R 0,865 | — |

Đọc kết quả:

- **Hàng đợi tốt cho việc này thì mù cho việc kia**: risk xếp 40 cặp trồng lên đầu (v0.15) nên nhãn top-40 một lớp — xác nhận rò rỉ xong nhưng không có nhãn âm nào để đặt cut-off; uncertainty top-40 là 39 nhãn âm + 1 nhãn dương (chính cặp trồng bị loại oan). Hiệu chuẩn cần mẫu cả hai lớp: phân tầng 20 đầu risk + 20 đầu uncertainty cho 21/19 với cùng ngân sách 40.
- **Mẫu phân tầng vẫn hụt đuôi**: Youden embedding 0,0583 so kiểm toán toàn bộ 0,0955 vì cặp trồng khó nhất không vào mẫu; áp 0,0583 cho lần quét sau sẽ lại loại oan đúng loại cặp đó. Cut-off từ mẫu thiên lệch là hướng chỉnh, không phải ngưỡng chốt — công cụ ghi cảnh báo tương ứng khi mẫu một lớp/thiểu số/chỉ-cặp-giữ.
- **Khoảng cách Hamming cũng hiệu chuẩn được**: AUC 0,998, Youden ≤4 (P 1,000 R 0,975 trên kiểm toán toàn bộ) — chặt hơn ngưỡng quét ≤8 vì ứng viên đã qua tiền điều kiện segment; đừng áp ngược cut-off này làm ngưỡng quét mà không tính recall ứng viên ngoài hàng đợi.
- **Nhãn nhiễu**: lật 5–10% nhãn kéo AUC và precision đo được xuống mạnh nhưng Youden không đổi (≤0,0955) — vị trí cut-off bền với lỗi duyệt ngẫu nhiên, điểm số tóm tắt thì không. Lỗi hệ thống (người duyệt coi bản sửa màu là không trùng) sẽ dịch cut-off thật; đó là định nghĩa "trùng" của dataset, không phải nhiễu.
- Giới hạn: người duyệt mô phỏng = ground truth tổng hợp; nhãn thật có vùng xám (unsure) và thiên lệch theo loại biến đổi chưa đo. Bước tiếp: hàng đợi vùng bẩn CIFAR-10 segment ≤8 chưa kiểm chứng (701 cặp, cùng nhãn 0,455) để đo hiệu chuẩn trên nhãn proxy thật.

## 16. Hàng đợi vùng bẩn CIFAR-10: recall@k + hiệu chuẩn (v0.20)

(v0.17–v0.19 ghi ở README.) `benchmarks/bench_dirty_queue_cifar10.py` (~439 giây): tập con chính xác 1.000×10.000 như v0.9, ứng viên segment ≤8 chưa kiểm chứng — tái lập 701 cặp, 319 cùng nhãn (0,455). Mỗi cặp chấm segment/second-best/global distance, window support, nMAD16, embedding luma + opponent coeffs=4/size=16 của cặp cửa sổ thắng; thứ tự chấm bằng P@k/R@k (k=10..320), AP, ngân sách chạm recall 50/90% trên nhãn proxy cùng lớp; hiệu chuẩn theo bin mốc cố định + decile; hiệu chuẩn Youden opponent từ mẫu nhãn 40/80 theo top-risk/uncertainty/phân tầng decile/ngẫu nhiên.

| Thứ tự | AP | P@40/R@40 | P@80/R@80 | P@160/R@160 | Ngân sách R50/R90 |
|---|---|---|---|---|---|
| embedding luma c4/s16 | 0,681 | 0,950/0,119 | 0,850/0,213 | 0,706/0,354 | 263/575 |
| embedding opponent c4/s16 | 0,640 | 0,850/0,107 | 0,825/0,207 | 0,675/0,339 | 262/618 |
| second-best window | 0,637 | 0,850/0,107 | 0,762/0,191 | 0,669/0,335 | 265/597 |
| segment → opponent (risk) | 0,628 | 0,875/0,110 | 0,688/0,172 | 0,669/0,335 | 263/617 |
| window support | 0,627 | 0,825/0,103 | 0,750/0,188 | 0,662/0,332 | 262/611 |
| segment distance | 0,605 | 0,825/0,103 | 0,713/0,179 | 0,650/0,326 | 295/619 |
| nMAD16 | 0,598 | 0,825/0,103 | 0,700/0,175 | 0,594/0,298 | 283/597 |
| global distance | 0,589 | 0,825/0,103 | 0,738/0,185 | 0,625/0,314 | 312/618 |
| uncertainty (segment giảm) | 0,538 | 0,800/0,100 | 0,600/0,150 | 0,575/0,288 | 336/660 |
| ngẫu nhiên (200 trộn) | 0,459 | 0,448/— | — | — | — |

Đọc kết quả:

- **Luma thắng opponent trên nhãn proxy, ngược bài toán crop trồng**: cặp cùng lớp giống nhau ở cấu trúc sáng hơn màu; thứ hạng tín hiệu không chuyển giữa định nghĩa nhãn.
- **Đuôi hàng đợi không xếp hạng được**: segment = 8 chứa 600/701 cặp cùng nhãn 0,422 (cầu thang 0/2: 1,000, 4: 0,750, 6: 0,569); opponent ≤0,075 sạch 22/22 cùng nhãn 1,000, decile đầu 0,859, decile sau phẳng 0,26–0,53 không đơn điệu; nMAD16 đơn điệu đều hơn (0,773 → 0,309) nhưng AP thấp hơn. Ngân sách R90 tốt nhất vẫn 575/701.
- **Hiệu chuẩn từ mẫu duyệt lệch cả hai phía**: Youden opponent toàn hàng đợi ≤0,550 (proxy, không phải ngưỡng trùng); ngân sách 40: top-opponent ≤0,088 (nhãn 34/6), top-segment ≤0,242, uncertainty ≤0,231, phân tầng decile ≤0,806, ngẫu nhiên trung vị ≤0,539 khoảng 0,163–1,107; ngân sách 80 cùng hình dạng (0,231/0,408/0,263/0,812, ngẫu nhiên trung vị 0,539 khoảng 0,210–0,833). Mẫu chọn theo điểm đang hiệu chuẩn không đại diện cho cut-off; mẫu ngẫu nhiên đúng trung vị, phương sai lớn.
- Giới hạn: nhãn proxy cùng lớp, một tập con một dataset; thứ tự theo nhãn trùng thật cần verdict người duyệt — CLI `review-rank` đo lại đúng các số này trên review.csv đã điền.

## 17. Gộp tín hiệu xếp hạng hàng đợi vùng bẩn (v0.21)

`benchmarks/bench_fusion_cifar10.py` (~553 giây): dựng lại đúng hàng đợi 701 cặp segment ≤8 của v0.20 (319 cùng nhãn proxy), gộp tín hiệu bằng trung bình có trọng số của rank-percentile (trọng số simplex, logistic loss + Adam, prior kéo về đều), chấm out-of-fold 5 fold phân tầng (trọng số + phân phối tham chiếu chỉ từ train fold) so Borda đều / reciprocal-rank fusion / tín hiệu đơn tốt nhất.

| Bộ tín hiệu | Học OOF AP/P@40/P@80, R50/R90 | Học in-sample AP | Borda AP | RRF AP/P@40, R50/R90 |
|---|---|---|---|---|
| luma+opponent (w 0,597/0,403) | 0,681/1,000/0,825, 256/590 | 0,682 | 0,678 | 0,695/1,000, 243/590 |
| luma+opponent+second-best (0,361/0,270/0,369) | 0,698/0,875/0,838, 247/575 | 0,701 | 0,699 | 0,716/0,975, 227/572 |
| review.csv: segment/luma/opponent/nMAD (0,253/0,285/0,230/0,231) | 0,681/0,875/0,812, 256/573 | 0,684 | 0,682 | 0,700/0,875, 234/554 |
| cả bảy (luma 0,181, opponent 0,154, nMAD 0,142, second-best 0,140, support 0,136, segment 0,132, global 0,115) | 0,695/0,875/0,800, 227/563 | 0,697 | 0,694 | 0,702/0,900, 216/559 |

Đọc kết quả:

- **Gộp thắng đơn, học không thắng không-học**: tín hiệu đơn tốt nhất AP 0,681 (luma, selection-biased); mọi cách gộp đều ≥0,678 và RRF thắng trọng số học OOF ở cả 4 bộ tín hiệu. Trọng số học gần đều và prior=0 (tản 0,024–0,278) OOF vẫn 0,694, prior 0,2/2,0 cũng 0,694 — bề mặt AP phẳng theo trọng số vì tín hiệu tương quan; RRF thắng nhờ nhấn hạng đầu phi tuyến đúng chỗ hàng đợi còn tín hiệu.
- **Đầu sạch, đuôi nguyên**: luma+opponent P@40 1,000; RRF ba tín hiệu AP 0,716/P@40 0,975/R50 227; nhưng R90 vẫn 554–590/701 — khối hoà segment=8 (600 cặp, v0.20) không có thông tin để gộp.
- **Đường cong học**: nhãn mẫu phân tầng 40/80/160/320, xếp phần còn lại (5 seed): học trung vị AP 0,693/0,692/0,689/0,694 so Borda 0,695/0,692/0,691/0,697 — không ngân sách nào học thắng đều trên proxy.
- **Bền**: fold-weight luma 0,169–0,193 (global hẹp nhất 0,112–0,118); OOF AP 10 seed chia fold trung vị 0,694 khoảng 0,692–0,695; lật nhãn 5%/10% học lại, AP trên nhãn thật 0,698/0,698; in-sample chỉ hơn OOF 0,001–0,003.
- Giới hạn: nhãn proxy cùng lớp — trọng số học trên verdict trùng thật có thể khác hẳn (opponent vượt trội ở bài toán crop trồng); CLI `review-rank --fuse` đo lại đúng các số này trên review.csv đã điền.

## 18. CIFAR-100: proxy cùng nhãn sàn 1% (v0.23)

`benchmarks/bench_cifar100.py` (~596 giây): toàn bộ 60.000 ảnh CIFAR-100 binary (reader mới `iter_cifar100_binary`, record 3.074 byte coarse-trước-fine-sau), aHash/dHash/pHash (41/42/708 µs/ảnh), trùng pixel SHA-1, sàn ngẫu nhiên đo 200.000 cặp (same-fine 0,0096, same-coarse 0,0499), cặp cross-split theo bán kính multi-index chính xác, histogram khoảng cách láng giềng gần nhất, MAD theo dải, và hàng đợi bẩn segment-first tập con 1.000×10.000 (stride 10/5 như v0.9) kèm opponent coeffs=4/size=16. Implied tỉ lệ trùng = (r−b)/(1−b) với b=0,01 fine / 0,05 coarse.

| pHash ≤r | cặp | test chạm | same-fine | same-coarse | implied fine/coarse |
|---|---|---|---|---|---|
| 0 | 22 | 21 (0,21%) | 0,636 | 0,909 | 0,63/0,90 |
| 2 | 57 | 54 (0,54%) | 0,860 | 0,965 | 0,86/0,96 |
| 4 | 113 | 105 (1,05%) | 0,929 | 0,982 | 0,93/0,98 |
| 6 | 240 | 198 (1,98%) | 0,950 | 0,979 | 0,95/0,98 |
| 8 | 484 | 345 (3,45%) | 0,901 | 0,928 | 0,90/0,92 |
| 10 | 1.253 | 786 (7,86%) | 0,682 | 0,721 | 0,68/0,71 |
| 12 | 4.745 | 2.596 (25,96%) | 0,334 | 0,391 | 0,33/0,36 |

Đọc kết quả:

- **Trùng pixel tuyệt đối tồn tại**: 10 cặp cross-split, 14 nội bộ train, 2 nội bộ test — CIFAR-10 không có cặp nào (v0.7). Nội bộ pHash ≤8: train 1.129 cặp same-fine 0,880, test 40 cặp/0,850.
- **pHash ≤8 là trùng thật**: same-fine 0,901 trên sàn 0,01 so same-label 0,895 trên sàn 0,10 của CIFAR-10; implied fine/coarse khớp 0,90/0,92; test chạm 3,45% sát 3,58% CIFAR-10. NN agreement fine theo khoảng cách tối thiểu: d=0: 0,619 (n=21), d=2: 1,000 (33), d=4: 1,000 (51), d=6: 0,968 (93), d=8: 0,803 (147), d=10: 0,381 (441), d=12: 0,103 (1.810), >12: 7.404 ảnh. Khoảng cách 0 kém tin hơn 2–4 (va chạm ảnh phẳng).
- **Hàng đợi bẩn chủ yếu va chạm**: segment ≤8 tập con 741 cặp same-fine 0,189/coarse 0,271, implied 0,18/0,23 (CIFAR-10: 701 cặp 0,455, implied 0,39); cầu thang d=2/4/6/8: 1,000 (6) / 0,526 (19) / 0,236 (110) / 0,162 (606). Opponent c4/s16 AUC same-fine 0,681, segment 0,580; opponent ≤0,026: 8 cặp 1,000, ≤0,035: 14 cặp 1,000, ≤0,05: 18/0,944, ≤0,075: 32/0,750, ≤0,10: 44/0,636.
- **aHash/dHash**: aHash ≤8 544.081 cặp chạm 51,37% test same-fine 0,073, implied fine 0,063 vs coarse 0,175 — va chạm thiên cùng siêu lớp, giả định đều theo lớp gãy; dHash ≤8 4.027 cặp chạm 4,96% same-fine 0,356. MAD trung vị ≤4: 13,4; 5–8: 21,6; 9–12: 54,5 (mẫu cap 4.000 cặp đầu theo thứ tự test); ngẫu nhiên 73,9.
- Giới hạn: implied trùng là suy luận proxy; tỉ lệ trùng gốc hai dataset khác nhau; nhãn thật cần verdict tay.

## 19. Tiny ImageNet-200: 64×64, 200 lớp (v0.24)

`benchmarks/bench_tiny_imagenet.py` (~1.240 giây, cần Pillow): toàn bộ 110.000 ảnh có nhãn (100.000 train + 10.000 val, reader mới `iter_tiny_imagenet`), giải mã JPEG 0,71 ms/ảnh, aHash/dHash/pHash 50/45/720 µs/ảnh, segment subset 11.000 ảnh 270,4 giây, trùng tuyệt đối SHA-1 file + grayscale, sàn ngẫu nhiên đo 200.000 cặp same-label 0,0049 (sàn 0,005), cặp cross-split theo bán kính, hàng đợi bẩn segment-first 1.000×10.000, biến đổi trồng 300 ảnh val.

| pHash ≤r | cặp | val chạm | cùng nhãn |
|---|---|---|---|
| 0 | 7 | 7 (0,07%) | 0,000 |
| 4 | 8 | 8 (0,08%) | 0,125 |
| 6 | 16 | 15 (0,15%) | 0,125 |
| 8 | 58 | 48 (0,48%) | 0,052 |
| 10 | 413 | 328 (3,28%) | 0,039 |
| 12 | 3.523 | 2.333 (23,33%) | 0,020 |

Đọc kết quả:

- **Trùng tuyệt đối toàn khác nhãn**: 7 cross-split + 20 nội bộ train, 0 cặp cùng lớp (banana/lemon/orange, beer bottle/pop bottle, brain coral/coral reef, slug/snail, black widow/spider web, flagpole/pole, fur coat/miniskirt, black stork/goose...). Giả định trùng-cùng-nhãn của implied-duplicate v0.23 gãy tại đây; 7 cặp pHash d=0 cùng nhãn 0,000 là đúng 7 trùng cross-split. Nội bộ pHash ≤8: train 229 cặp/403 ảnh cùng nhãn 0,061, val 4 cặp/0,000.
- **Ít trùng gần cross-split**: pHash ≤8 chạm 0,48% val cùng nhãn 0,052 (3/58) so CIFAR-100 3,45%/0,901; NN histogram d=0:7, 4:1, 6:7, 8:33, 10:280, 12:2.005, >12:7.667; đồng thuận d=6: 0,143, d=8: 0,030, d=10: 0,036, d=12: 0,015. aHash ≤8: 434.707 cặp chạm 37,67% cùng nhãn 0,017; dHash ≤8: 487 cặp chạm 0,97% cùng nhãn 0,029, ≤10: 2.108/0,026. MAD trung vị ≤4: 0,0, 5–8: 50,8, 9–12: 61,6, ngẫu nhiên 74,2.
- **Hàng đợi bẩn**: segment ≤8 271 cặp cùng nhãn 0,026 (7 cặp; CIFAR-10 701/0,455, CIFAR-100 741/0,189); ≤6: 22 cặp/0,045, cầu thang d=2: 0,000 (1), d=4: 0,000 (1), d=6: 0,050 (20), d=8: 0,024 (249). Opponent c4/s16 AUC 0,727 (7 dương tính), segment AUC 0,531; opponent ≤0,075 giữ 0 cặp, ≤0,10 giữ 2 cặp khác nhãn — cut-off CIFAR không chuyển qua.
- **Trồng trên 300 val thật**: quang học pHash ≤8 recall brightness/contrast/blur 1,000, noise/bright+noise 0,997, crop_shift 0,073 (trung vị 14); crop segment ≤8: center78/66/59, wide, tall75/left70 1,000, corner78/BR74 0,977, wide_top70/tall_right70 0,997, wide_bottom70 0,990, wide_center59 0,960, crop_shift 0,983, offcenter **0,270** (trung vị 10, tổng hợp 0,883).
- Giới hạn: proxy cùng nhãn đếm thiếu trùng (trùng tuyệt đối khác nhãn), dương tính 3–7 cặp nên tỉ lệ nhiễu, chưa có verdict tay.

## 20. Ngưỡng kiểm chứng chuyển qua cỡ ảnh (v0.25)

`benchmarks/bench_threshold_transfer.py` (~691 giây, cần Pillow): 400 CIFAR-10 test + 400 Tiny val, bốn biến thể cifar32/cifar64up/tiny64/tiny32down, biến đổi trồng áp ở độ phân giải biến thể; khung đầy đủ 6 biến đổi quang học (2.400 dương tính/biến thể, 4.000 âm tính ngẫu nhiên), crop 4 biến đổi tại cặp cửa sổ segment thắng (1.600 dương tính, 2.000 âm tính). Module `vision_dedup.thresholds` mới: AUC hoà, ngưỡng recall/FPR thống kê thứ tự, CI bootstrap 400 rep, transfer report.

| opponent c4/s16 | cifar32 | cifar64up | tiny64 | tiny32down |
|---|---|---|---|---|
| AUC full/crop | 0,998/0,999 | 0,998/1,000 | 0,999/0,999 | 0,999/1,000 |
| thr@R90 full | 0,0573 | 0,0577 | 0,0503 | 0,0515 |
| thr@R95 full (CI) | 0,1588 [0,1263–0,1956] | 0,1597 [0,1266–0,2030] | 0,1257 [0,1021–0,1521] | 0,1203 [0,1020–0,1524] |
| thr@R90 crop | 0,0669 | 0,0581 | 0,0769 | 0,0708 |
| thr@R95 crop (CI) | 0,1014 [0,0913–0,1137] | 0,0898 [0,0809–0,0966] | 0,1118 [0,1008–0,1242] | 0,1069 [0,0955–0,1215] |
| legacy ≤0,026 recall full/crop | 0,845/0,682 | 0,843/0,765 | 0,851/0,706 | 0,851/0,689 |
| legacy ≤0,075 recall full/crop | 0,917/0,917 | 0,917/0,934 | 0,925/0,894 | 0,925/0,906 |
| pos q50 full/crop | 0,0015/0,0138 | 0,0016/0,0058 | 0,0020/0,0106 | 0,0014/0,0127 |
| neg q10 full/crop | 0,6222/0,5826 | 0,6147/0,5939 | 0,6495/0,6100 | 0,6397/0,6135 |

Đọc kết quả:

- **Chuyển ngưỡng**: thr@R95 crop cifar32→tiny64 recall 0,939/FPR 0,0000, tiny64→cifar32 0,959/0,0000; full cifar32→tiny64 0,959/0,0003, ngược 0,940/0,0000. Mọi ô ma trận chuyển crop recall 0,923–0,970 FPR 0. Legacy ≤0,075 giữ 0,894 crop trồng tiny64 nên 0/271 hàng đợi bẩn v0.24 là va chạm, không phải lệch ngưỡng — sửa kết luận v0.24.
- **Nội dung > số pixel**: tiny32down bám tiny64, cifar64up bám cifar32 (full); chỉ crop cifar64up thấp bất thường 0,0898 (artefact phóng to làm mịn/căn cửa sổ).
- **Đuôi = cân bằng trắng**: tại thr@R95 full, recall từng biến đổi: sáng/tương phản/nhiễu/mờ/lượng tử hóa 0,97–1,000, cân bằng trắng 0,73–0,80 mọi biến thể. Ngưỡng gộp là ngưỡng của biến đổi khó nhất.
- **Tín hiệu khác**: opponent c8/s32 thr@R95 full 0,1467/0,1454/0,1093/0,1200; luma c4/s16 full 0,0013/0,0013/0,0051/0,0019 (dịch theo độ phân giải gốc, AUC 1,000), crop 0,0882/0,0740/0,1404/0,0999 với FPR@R95 0,006/0,003/0,010/0,006 so opponent 0,0000; RGB c4/s16 full 0,0019/0,0020/0,0063/0,0029.
- **Sinh ứng viên là nút thắt**: segment recall crop lệch tâm 0,255/0,347/0,282/0,280; center78 0,988–1,000, corner78 0,940–0,998, wide_top70 0,902–1,000. Cặp ngẫu nhiên segment ≤8: 0/2.000 ba biến thể, 1/2.000 tiny64 (opponent cặp đó 1,5019).
- Giới hạn: dương tính trồng hữu hạn họ biến đổi; âm tính ngẫu nhiên không điều kiện segment ≤8.

## 21. Hàng đợi bẩn thang mở rộng 76 cửa sổ (v0.27)

`benchmarks/bench_extended_dirty_queue.py` (~1.380 giây): tập con v0.9/v0.20 (1.000 test × 10.000 train CIFAR-10), băm thang mở rộng 76 cửa sổ một lần (570,6 giây, 51,9 ms/ảnh), segment-first chính xác ≤8 (760.000 cửa sổ index, 694.899.423 eval, ít hơn brute force 57,76 tỷ cặp cửa sổ 83×, 804,0 giây), kiểm chứng opponent c4/s16 + nMAD16 trên cặp cửa sổ thắng (4,9 giây/2.116 cặp) qua `windows=` mới. Hàng đợi chuẩn khôi phục từ tiền tố 35 hash (khoảng cách chuẩn tính lại từng cặp; mọi cặp chuẩn ≤8 nằm trong kết quả mở rộng ≤8).

| ngưỡng | chuẩn 35w cặp/test/cùng nhãn | mở rộng 76w cặp/test/cùng nhãn |
|---|---|---|
| ≤4 | 29 / 20 (2,00%) / 0,862 | 50 / 30 (3,00%) / 0,800 |
| ≤6 | 101 / 55 (5,50%) / 0,653 | 248 / 115 (11,50%) / 0,556 |
| ≤8 | 701 / 284 (28,40%) / 0,455 | 2.116 / 568 (56,80%) / 0,362 |

- Cặp mới ở ≤8 (khoảng cách chuẩn >8): 1.415 cặp, chạm 488 test (48,80%), cùng nhãn 0,315; cửa sổ thắng là cửa sổ lưới thêm vào ở 1.454/2.116 cặp mở rộng (1.415/1.415 cặp mới). Theo bậc khoảng cách mở rộng: =0: 4 cặp/1,000; =2: 14/1,000; =4: 32/0,688; =6: 198/0,495; =8: 1.868/0,336. Ngoại suy full 10k×50k ở ≤8: chuẩn ~35.050 cặp, mở rộng ~105.800 cặp.
- Kiểm chứng hàng đợi mở rộng ≤8: opponent AUC 0,607, nMAD16 AUC 0,617 (chuẩn: 0,631/0,636; cặp mới riêng: 0,591/0,602). Opponent ≤0,026: 11 cặp/1,000; ≤0,035: 14/1,000; ≤0,075: 29/0,966 (chuẩn ≤0,075: 22/1,000). Cặp mới riêng: ≤0,026: 0 cặp; ≤0,035: 1/1,000; ≤0,075: 7/0,857. nMAD16 ≤15: mở rộng 192/0,573, chuẩn 79/0,696, cặp mới 113/0,487.
- Đọc kết quả: thang mở rộng gấp 3 hàng đợi trần và chạm 56,80% test, nhưng tầng opponent cắt lũ mới gần như trọn vẹn — giá trị của thang là recall sinh ứng viên crop lệch tâm (v0.26: 0,255→0,988), không phải thêm cặp sạch vào hàng đợi duyệt tay. Vận hành đúng: segment mở rộng ≤8 → opponent ≤0,075 (hoặc ≤0,035 khi cần độ chính xác tuyệt đối theo proxy). Chi phí tìm kiếm 804 giây so 152 giây v0.9 cùng tập con.
- Giới hạn: proxy cùng nhãn; một dataset; chưa đo thang mở rộng trên Tiny ImageNet; `scan`/CLI/cache nối ở v0.28 (mục 22).

## 22. Thang mở rộng đầu-cuối qua scan/CLI/cache (v0.28)

`benchmarks/bench_extended_scan.py` (~34 giây): dataset tổng hợp ghi đĩa (40 train + 20 test crop lệch tâm 0,70 vị trí lưới + sáng/nhiễu + 20 test không liên quan, 100×100 PGM), quét segment ≤8 thật gồm băm, cache, kiểm chứng opponent c4/s16 ≤0,075, evidence, báo cáo rò rỉ.

| quét | cặp | rò rỉ | recall trồng | cặp giả | giây |
|---|---|---|---|---|---|
| chuẩn 35 trần | 44 | 23 | 0,700 | 30 | 2,7 |
| mở rộng 76 trần | 223 | 118 | 1,000 | 203 | 5,9 |
| chuẩn + opponent | 11 | 11 | 0,550 | 0 | 3,1 |
| mở rộng + opponent | 26 | 20 | 0,950 | 7 | 7,0 |

- Evidence 167/223 cặp mở rộng trần gọi tên cửa sổ lưới (`grid70@x,y`); cache mở rộng lạnh 0/80 hit/miss → ấm 80/0, đổi thang cùng file 0/80 (tính lại), cache v2 cũ vẫn phục vụ thang chuẩn.
- Đọc kết quả: nối thang vào công cụ không đổi kết luận vận hành v0.27 — mở rộng chỉ sau kiểm chứng opponent. Ảnh tổng hợp mịn va chạm mạnh hơn ảnh thật (cặp giả trần gấp 6,8 so hàng đợi CIFAR-10 gấp 3,0 ở mục 21) nên tỉ lệ tuyệt đối không chuyển thẳng; PGM xám làm opponent suy biến luma ở benchmark này.

## 23. Hàng đợi bẩn thang mở rộng trên Tiny ImageNet (v0.29)

`benchmarks/bench_extended_tiny_queue.py` (~1.368 giây): đúng tập con v0.24 (1.000 val × 10.000 train, stride 10/10), băm thang mở rộng 76 cửa sổ một lần (604,1 giây, 54,9 ms/ảnh), segment-first chính xác ≤8 (760.000 cửa sổ index, 659.253.486 eval, ít hơn brute force 57,76 tỷ cặp cửa sổ 88×, 748,7 giây), kiểm chứng opponent c4/s16 + nMAD16 trên cặp cửa sổ thắng (14,6 giây/1.429 cặp). Hàng đợi chuẩn khôi phục từ tiền tố 35 hash và tái lập nguyên vẹn v0.24: 271 cặp, 7 cùng nhãn. Mọi tỉ lệ kèm implied-duplicate + khoảng Wilson 95% (`implied_duplicate_fraction`, sàn 0,005) vì đếm cùng nhãn nhỏ.

| ngưỡng | chuẩn 35w cặp/val/cùng nhãn/implied [CI] | mở rộng 76w cặp/val/cùng nhãn/implied [CI] |
|---|---|---|
| ≤4 | 2 / 2 (0,20%) / 0,000 / −0,005 [−0,005; 0,656] | 18 / 6 (0,60%) / 0,000 / −0,005 [−0,005; 0,172] |
| ≤6 | 22 / 18 (1,80%) / 0,045 / 0,041 [0,003; 0,214] | 169 / 87 (8,70%) / 0,036 / 0,031 [0,011; 0,071] |
| ≤8 | 271 / 165 (16,50%) / 0,026 / 0,021 [0,008; 0,048] | 1.429 / 459 (45,90%) / 0,027 / 0,022 [0,015; 0,031] |

- Cặp mới ở ≤8: 1.158 cặp, chạm 404 val (40,40%), cùng nhãn 0,027 (31), implied 0,022 [0,014; 0,033]; cửa sổ thắng là lưới thêm vào ở 1.167/1.429 cặp mở rộng (1.158/1.158 cặp mới). Bậc khoảng cách mở rộng: =0: 1/0,000; =2: 5/0,000; =4: 12/0,000; =6: 151/0,040; =8: 1.260/0,025 — đảo ngược CIFAR-10 mục 21 (bậc 0/2 cùng nhãn 1,000). Ngoại suy full 10k×100k ở ≤8: chuẩn ~27.100 cặp, mở rộng ~142.900 cặp.
- Kiểm chứng hàng đợi mở rộng ≤8: opponent AUC 0,620, nMAD16 AUC 0,623 (chuẩn: 0,726/0,752; cặp mới riêng: 0,593/0,594). Opponent ≤0,026/≤0,035: 0 cặp; ≤0,075: 5 cặp/0,200 (cả 5 là cặp mới; chuẩn ≤0,075: 0 cặp); ≤0,10: 8/0,125. nMAD16 ≤15: mở rộng 72/0,069, chuẩn 10/0,200, cặp mới 62/0,048.
- Đọc kết quả: thang mở rộng ngập gấp 5,3 ở Tiny (CIFAR gấp 3,0) nhưng tỉ lệ cùng nhãn/implied không rơi — mô hình implied không phân biệt được "tìm thêm trùng thật" với "ảnh cùng lớp va chạm tỉ lệ theo số cửa sổ". Opponent không cắt sạch theo proxy như CIFAR, nhưng trùng thật ở Tiny khác nhãn (v0.24) nên proxy không phán quyết được 5 cặp opponent giữ lại. Kết luận vận hành: không xuất hàng đợi trần, không tin cut-off CIFAR là sạch ở Tiny; cần verdict tay.
- Giới hạn: một tập con; đếm cùng nhãn nhỏ; implied là cận dưới khi trùng khác nhãn tồn tại.

## 24. Embedding CLIP/DINO đối chiếu hash cổ điển (v0.31)

`benchmarks/bench_neural_cifar10.py` (~2.820 giây lần đầu; embedding checkpoint vào `--cache-dir` nên chạy lại chỉ còn ~492 giây phần segment): CLIP ViT-B/32 vision (512 chiều) + DINOv2-small CLS (384 chiều), ONNX lượng tử hoá int8, CPU batch 16, tiền xử lý resize bicubic 224 + mean/std theo preset. Đúng tập con 1.000 test × 10.000 train (stride 10/5), planted 300 nguồn (stride 33) × 8 biến đổi, hàng đợi bẩn segment ≤8 tái lập 701 cặp/319 cùng nhãn. Chi phí: embed CLIP 67 ms/ảnh, DINO 103 ms/ảnh; pHash+segment 25,3 ms/ảnh.

Planted, khoảng cách cosine trung vị (CLIP/DINO): center75 0,078/0,143; corner66 0,132/0,296; band70 0,111/0,218; center75+bright+noise 0,127/0,261; bright+noise 0,067/0,121; white_balance 0,048/0,072; saturation0.5 0,030/0,029; grayscale 0,121/0,167.

Hàng đợi bẩn: AUC cùng nhãn opponent 0,634, luma 0,695, CLIP 0,891, DINO 0,929; AUC planted (gộp 8 biến đổi) so cặp khác nhãn CLIP 0,980, DINO 0,999; ngưỡng planted recall 0,75: CLIP ≤0,127 giữ 101 cặp cùng nhãn 0,960, DINO ≤0,252 giữ 36 cặp/1,000. AP thứ tự: opponent 0,645 (P@40 0,900), luma 0,690 (0,950), CLIP 0,879 (1,000), DINO 0,935 (1,000); RRF opponent+luma 0,702, +CLIP 0,806, +DINO 0,825, cả bốn 0,874 — fusion loãng tín hiệu mạnh nhất.

Xuyên split: NN cùng nhãn pHash 0,206 (trung vị NN 16 bit), CLIP 0,866 (0,077), DINO 0,950 (0,330; NN cùng nhãn 0,324 so khác nhãn 0,450). Quét ngưỡng DINO: ≤0,10: 19 cặp/chạm 1,20%/cùng nhãn 1,000; ≤0,20: 132/6,20%/1,000; ≤0,25: 779/15,30%/1,000; ≤0,30: 3.168/35,20%/0,999; ≤0,40: 22.399/76,60%/0,994; ≤0,50: 91.496/97,20%/0,975. CLIP: ≤0,05: 77/4,10%/0,974; ≤0,08: 5.644/55,90%/0,921; ≤0,10: 31.934/84,30%/0,852. pHash tập con: r≤8: 7 cặp/0,70%/0,857; r≤12: 138/10,90%/0,420. Bất đồng ở ngưỡng planted recall 0,95 (CLIP ≤0,196, DINO ≤0,436): neural-gần & pHash>12: CLIP 1.368.457 cặp/0,413, DINO 38.876/0,990; pHash≤8 & neural-xa: 2–3 cặp; cả hai gần: 4–5 cặp/1,000.

Đọc kết quả: neural là tầng kiểm chứng/xếp hạng vượt trội và gỡ điểm mù sửa màu, nhưng cặp neural-gần chủ yếu là cùng lớp khác ảnh nên proxy cùng nhãn/implied (mục 23) mất nghĩa khi áp lên chúng — implied ~1,0 ở DINO ≤0,25 là artefact của giả định va chạm sàn ngẫu nhiên, không phải tỉ lệ trùng. Giới hạn: int8, CIFAR 32×32 phóng 224, một tập con; verdict tay mới phân biệt được trùng ngữ nghĩa thật với cùng lớp.

## 25. Nối verifier neural vào hàng đợi duyệt (v0.32)

`benchmarks/bench_neural_queue.py`: dựng lại hàng đợi bẩn segment ≤8 (701 cặp, 319 cùng nhãn) trên tập con 1.000×10.000, embedding CLIP/DINO từ cache v0.31; phần segment ~471 giây, cặp được cache (`neural_queue_pairs.json` trong `--cache-dir`) nên chạy lại phần đo thứ tự chỉ ~16 giây.

| thứ tự | AP | P@40 | R90@ |
|---|---|---|---|
| distance / pHash | 0,605 / 0,589 | 0,825 | 619 / 618 |
| opponent / luma | 0,645 / 0,690 | 0,900 / 0,950 | 625 / 569 |
| CLIP / DINO đơn | 0,879 / **0,935** | 1,000 | 418 / 399 |
| RRF cổ điển (dist+luma+opp) | 0,696 | 0,975 | 582 |
| RRF cổ điển + DINO w=1/2/3/5/10 | 0,806/0,861/0,887/0,911/0,927 | 1,000 | 486/465/441/423/437 |
| rank-percentile + DINO w=1/2/3/5/10 | 0,825/0,882/0,905/0,922/0,932 | 1,000 | 491/460/438/433/425 |
| RRF CLIP+DINO | 0,934 | 1,000 | **362** |
| RRF DINO+luma / DINO w=3+luma+opp | 0,863 / 0,900 | 1,000 | 445 / 431 |
| cascade gate DINO ≤0,05/0,10/0,15/0,25 | 0,935 (cả bốn) | 1,000 | 399 |

Thiếu embedding DINO ngẫu nhiên (20 lần rút, seed 20261218, AP trung bình): thiếu 10/30/50% — neural thiếu-xếp-cuối 0,887/0,801/0,707; hybrid có-embedding-theo-neural + thiếu-theo-RRF-cổ-điển 0,887/0,803/0,715; RRF w=3 chỉ cặp đủ 0,846/0,774/0,692; bỏ neural (RRF cổ điển) 0,696.

Đọc kết quả: fusion với tín hiệu cổ điển yếu hơn hẳn chỉ loãng neural, trọng số càng lớn càng tiệm cận DINO đơn nên mặc định RRF trọng số neural 5 và khuyến nghị `order="neural"` khi có embedding; hai encoder ngang tầm (CLIP+DINO) fusion ngang AP nhưng ngân sách recall tốt hơn; gate cascade không đổi AP vì đầu hàng đợi neural đã toàn cùng nhãn; thiếu embedding suy giảm êm, hybrid thiếu-xếp-cuối-theo-RRF tốt nhất nên được nối làm `order="neural"`. Giới hạn: proxy cùng nhãn, một tập con, int8.

## 26. Neural CLIP/DINO trên Tiny ImageNet (v0.33)

`benchmarks/bench_neural_tiny.py`: đúng tập con 1.000 val × 10.000 train (stride 10/10) của v0.24/v0.29, embedding CLIP/DINO từ cache (model ONNX int8 như v0.31), planted 300 nguồn val × 8 biến đổi, băm thang mở rộng 76 cửa sổ 11.000 ảnh 825 giây (75,0 ms/ảnh), tìm kiếm chính xác 659.253.486 evals/840 giây. Băm và tìm kiếm checkpoint theo khối (`--time-budget`, khối 250 ảnh/50 val) nên benchmark chạy qua nhiều lần gọi ngắn; tìm kiếm theo khối dùng cùng MultiIndex như `segment_match_search`, kiểm chứng matches/evals giống hệt trên dữ liệu tổng hợp. Hàng đợi tái lập: chuẩn 271 cặp/7 cùng nhãn (0,026), mở rộng 1.429 cặp/38 cùng nhãn (0,027).

Planted, trung vị khoảng cách cosine (CLIP/DINO): center75 0,087/0,127; corner66 0,131/0,243; band70 0,109/0,198; center75+bright+noise 0,115/0,222; bright+noise 0,052/0,102; white_balance 0,076/0,066; saturation0.5 0,035/0,026; grayscale 0,138/0,100. Ngưỡng planted recall 0,75/0,95: CLIP 0,131/0,215 (CIFAR-10 v0.31: 0,127/0,196), DINO 0,210/0,365 (CIFAR: 0,252/0,436).

| hàng đợi | tín hiệu | AUC cùng nhãn | AUC planted | AP | P@40 | R50@ | R90@ |
|---|---|---|---|---|---|---|---|
| chuẩn 271/7 | opponent | 0,726 | — | 0,073 | 0,075 | 44 | 257 |
| chuẩn | nMAD16 | 0,752 | — | 0,098 | 0,050 | 53 | 216 |
| chuẩn | CLIP | 0,912 | 0,980 | 0,424 | 0,150 | 24 | 100 |
| chuẩn | DINO | **0,977** | **1,000** | **0,799** | 0,150 | 4 | **44** |
| mở rộng 1.429/38 | opponent | 0,620 | — | 0,059 | 0,075 | 482 | 1.179 |
| mở rộng | nMAD16 | 0,623 | — | 0,042 | 0,025 | 498 | 1.151 |
| mở rộng | CLIP | 0,919 | 0,981 | 0,406 | 0,375 | 53 | 446 |
| mở rộng | DINO | **0,979** | **1,000** | **0,756** | **0,700** | 23 | **75** |

Ngưỡng CIFAR R75 áp lên hàng đợi mở rộng: CLIP ≤0,127 giữ 10 cặp/7 cùng nhãn (0,700, implied 0,698 [0,394; 0,892]); DINO ≤0,252 giữ 4 cặp/4 cùng nhãn (implied 1,000 [0,508; 1,000]). Hàng đợi chuẩn: CLIP ≤0,127 giữ 2/2; DINO ≤0,252 giữ 0 cặp. Opponent ≤0,075: chuẩn 0 cặp, mở rộng 5 cặp/1 cùng nhãn (khớp v0.29).

Xuyên split (sàn cùng nhãn đo thật 0,0050): NN cùng nhãn pHash 0,007 (trung vị NN 16 bit), CLIP 0,420 (0,111), DINO 0,701 (0,405; NN cùng nhãn 0,381 so khác nhãn 0,486). Quét ngưỡng toàn ma trận: DINO ≤0,10: 4 cặp/1,000; ≤0,15: 22/1,000; ≤0,20: 73/0,959; ≤0,25: 244/0,963; ≤0,30: 614/0,940; ≤0,50: 8.972/0,780. CLIP ≤0,05: 7/0,857; ≤0,08: 432/0,447; ≤0,10: 2.557/0,256; ≤0,15: 58.104/0,099. pHash tập con: r≤8: 2 cặp/0 cùng nhãn; r≤12: 31/0. Bất đồng: DINO ≤0,365 (planted R95) & pHash >12: 1.751 cặp/0,899; pHash ≤8 & DINO >0,365: 2/0,000; cả hai gần: 0 cặp.

Đọc kết quả: verifier neural chuyển qua dataset/cỡ ảnh/lớp tốt hơn hẳn tín hiệu cổ điển — DINO tách hàng đợi gần-trống của Tiny ở AUC ~0,98 trong khi opponent gần như không còn tín hiệu xếp hạng (AP 0,06–0,07 trên nền 0,026). Nhưng sinh ứng viên quyết định trần: hàng đợi chuẩn chứa 0 cặp DINO-gần, chỉ thang mở rộng mới đưa ứng viên thật vào tầm verifier. Neural-gần vẫn là cùng khái niệm (implied ~0,96 ở DINO ≤0,25 là artefact), pHash NN ở 200 lớp rơi xuống sàn ngẫu nhiên. Giới hạn: một tập con, đếm cùng nhãn 7/38, proxy đếm thiếu trùng khác nhãn.
