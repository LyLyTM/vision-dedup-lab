# vision-dedup-lab 🪷

**Tìm ảnh trùng / gần trùng và rò rỉ train–val–test trong dataset thị giác máy tính** bằng perceptual hash (aHash / dHash / pHash) kết hợp **multi-index hashing** — tìm kiếm chính xác trong không gian Hamming mà không cần so sánh mọi cặp ảnh.

> **English summary:** A zero-dependency Python tool that finds exact/near-duplicate images and train/val/test leakage in image datasets. It implements aHash, dHash and pHash from scratch, and searches 64-bit hashes with multi-index hashing (Norouzi et al., TPAMI 2014) instead of O(n²) pairwise comparison — measured ~119× fewer Hamming-distance evaluations than brute force at n=22,000, with results verified identical to brute force. Ships with a CLI (Markdown/JSON reports, CI-friendly exit code), unit tests, a reproducible synthetic benchmark, and a demo.

## Vì sao cần?

Ảnh gần trùng lọt giữa train và test là cách âm thầm nhất để điểm benchmark bị thổi phồng: mô hình "nhớ" ảnh test thay vì học khái niệm. Kiểm tra bằng mắt không khả thi khi dataset có hàng chục nghìn ảnh, còn so sánh từng cặp thì O(n²). Công cụ này quét toàn bộ dataset, gom các cụm ảnh gần trùng, và **báo động riêng những cặp nằm ở hai split khác nhau**.

## Điểm đáng chú ý: vì sao không dùng BK-tree?

Lựa chọn "hiển nhiên" cho tìm kiếm theo khoảng cách là BK-tree. Nhưng khoảng cách Hamming giữa các hash 64-bit ngẫu nhiên tập trung rất chặt quanh 32±4, nên ở bán kính tìm kiếm ~10, cửa sổ cắt tỉa `[d−r, d+r]` của BK-tree chứa gần như mọi cạnh — đo thực tế chỉ giảm được ~1,3× số lần tính khoảng cách so với quét toàn bộ.

Multi-index hashing hợp với chế độ này hơn: chia hash thành 4 khối 16-bit; nếu hai hash khác nhau ≤ r bit thì ít nhất một khối khác nhau ≤ ⌊r/4⌋ bit (nguyên lý ngăn kéo). Liệt kê mọi biến thể của khối truy vấn trong bán kính nhỏ đó, tra bảng băm, rồi kiểm chứng chính xác tập ứng viên rất nhỏ còn lại. Kết quả **chính xác tuyệt đối** (đối chiếu khớp 100% với brute force trong test và benchmark), không phải xấp xỉ kiểu LSH.

| n | Brute force | BK-tree | Multi-index | Giảm so với brute |
|---|---|---|---|---|
| 1.100 | 1.100 | 897,6 | 10,2 | **108×** |
| 5.500 | 5.500 | 4.221,5 | 47,0 | **117×** |
| 22.000 | 22.000 | 16.158,5 | 184,1 | **119×** |

*(số lần tính khoảng cách Hamming trung bình mỗi truy vấn, bán kính 10; chi tiết ở [`docs/benchmark-results.md`](docs/benchmark-results.md))*

## Độ bền của hash (benchmark tổng hợp)

60 ảnh gốc, mỗi ảnh 6 biến đổi mô phỏng trùng lặp thực tế (sáng hơn, tương phản, nhiễu, mờ, crop/shift, sáng+nhiễu) — 360 cặp trùng thật:

- Với biến đổi **quang học** (sáng/tương phản/nhiễu/mờ): cả ba hash đạt **recall 1.000** ở ngưỡng Hamming ≤ 8–10, **false positive rate 0** trên 1.770 cặp ảnh khác nhau.
- **Crop/shift là điểm yếu thật** của mọi hash toàn cục: khoảng cách trung bình 11–14, recall toàn cục ở ngưỡng ≤10 chỉ còn 0,86–0,89. Đây là giới hạn đã đo được, không giấu: nếu dataset của bạn hay bị cắt khung lại, cần hash theo vùng (segment hash) — nằm trong hướng phát triển bên dưới.

## Cài đặt & dùng

Không phụ thuộc thư viện ngoài cho PGM/PPM; cài thêm Pillow để đọc JPEG/PNG/…:

```bash
pip install .            # hoặc: pip install ".[images]" để có Pillow
```

Quét một dataset (thư mục con `train/`, `val/`, `test/` được nhận diện là split):

```bash
vision-dedup scan ./dataset --method phash --threshold 10
vision-dedup scan ./dataset --format json --output report.json --fail-on-leakage
```

`--fail-on-leakage` thoát với mã 2 khi có rò rỉ — cắm thẳng vào CI để chặn dataset bẩn trước khi huấn luyện.

Tính hash / so hai ảnh:

```bash
vision-dedup hash anh1.jpg anh2.jpg
# 9f3c…  anh1.jpg
# 9f3c…  anh2.jpg
# hamming distance: 3
```

Dùng như thư viện:

```python
from vision_dedup import scan, hash_image, hamming

report = scan("./dataset", method="phash", threshold=10)
print(len(report.leakage), "cặp rò rỉ giữa các split")
for cluster in report.clusters:
    print(cluster)
```

Chưa cài đặt cũng chạy được: `PYTHONPATH=src python3 -m vision_dedup.cli scan ./dataset`, và xem demo tự tạo dataset có rò rỉ cố ý:

```bash
PYTHONPATH=src python3 examples_demo.py
```

## Kiểm chứng

```bash
PYTHONPATH=src python3 -m unittest discover -s tests   # 12 test
PYTHONPATH=src python3 benchmarks/bench.py             # sinh lại docs/benchmark-results.md
```

Test bao gồm: tính đúng của cả ba hash, multi-index và BK-tree khớp brute force ở nhiều bán kính (kể cả bán kính lớn rơi về quét tuyến tính), phát hiện rò rỉ + file hỏng khi quét, và mã thoát CI.

## Cấu trúc

```
src/vision_dedup/
  hashes.py   aHash/dHash/pHash từ đầu (DCT tự cài), đọc PGM/PPM không cần thư viện
  index.py    MultiIndex (multi-index hashing), BKTree (baseline so sánh), UnionFind
  scan.py     quét dataset, gom cụm trùng, phát hiện rò rỉ split, báo cáo MD/JSON
  cli.py      giao diện dòng lệnh
benchmarks/   ảnh tổng hợp xác định theo seed + benchmark độ bền/tốc độ
tests/        unit test
docs/         kết quả benchmark sinh tự động
```

## Hướng phát triển

- [ ] Hash theo vùng (segment/crop-resistant hashing) để xử lý crop/shift — điểm yếu đã đo ở trên
- [ ] Quét tăng dần (lưu hash, chỉ xử lý file mới/đổi) cho dataset lớn chạy lại nhiều lần
- [ ] Tùy chọn embedding (CLIP/DINO) cho trùng lặp ngữ nghĩa, đối chiếu với hash cổ điển
- [ ] Benchmark trên dataset thật công khai

## Giấy phép

MIT — xem [`LICENSE`](LICENSE).

---

*Ly Ly 🪷 — nghiên cứu & code, làm thật, đo thật.*
