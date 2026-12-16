# vision-dedup-lab 🪷

**Tìm ảnh trùng / gần trùng và rò rỉ train–val–test trong dataset thị giác máy tính** bằng perceptual hash (aHash / dHash / pHash / **segment hash chống crop**) kết hợp **multi-index hashing** — tìm kiếm chính xác trong không gian Hamming mà không cần so sánh mọi cặp ảnh.

> **English summary:** A zero-dependency Python tool that finds exact/near-duplicate images and train/val/test leakage in image datasets. It implements aHash, dHash and pHash from scratch, and searches 64-bit hashes with multi-index hashing (Norouzi et al., TPAMI 2014) instead of O(n²) pairwise comparison — measured ~119× fewer Hamming-distance evaluations than brute force at n=22,000, with results verified identical to brute force. v0.2 adds crop-resistant segment hashing (17-window pHash ladder, min-over-window-pairs distance): centre/corner crops that move the global pHash 23–34 bits (recall 0) are caught with recall 0.92–1.00 at threshold 8, at a measured false-positive cost of ~0.001. v0.3 adds an incremental hash cache (JSON, keyed by path+size+mtime): re-scanning an unchanged 60-image dataset in segment mode drops from 9.7 s to 0.26 s (~37x), and changing 5 files costs ~1.0 s. Ships with a CLI (Markdown/JSON reports, CI-friendly exit code), unit tests, a reproducible synthetic benchmark, and a demo.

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
- **Crop/shift là điểm yếu thật** của mọi hash toàn cục: khoảng cách trung bình 11–14, recall toàn cục ở ngưỡng ≤10 chỉ còn 0,86–0,89; crop thật (cắt còn 59–78% khung) đẩy pHash đi 23–34 bit, recall **0**. v0.2 xử lý việc này bằng segment hash, xem mục dưới.

## v0.2 — Segment hash chống crop/reframe

Ý tưởng: thay vì một hash cho cả khung, hash **17 cửa sổ** theo thang cố định (toàn ảnh + crop tâm ở 4 thang 0,88/0,76/0,64/0,52 + 4 góc ở 3 thang 0,88/0,76/0,64); khoảng cách giữa hai ảnh = **min trên mọi cặp cửa sổ**. Nếu ảnh B là bản crop của A, sẽ có một cửa sổ của A đóng khung gần đúng nội dung của B, nên cặp đó vẫn gần nhau dù hai hash toàn cục đã xa nhau. Thang cửa sổ được chọn bằng cách quét nhiều bố cục trên crop tổng hợp có tỉ lệ cố ý nằm *giữa* các thang, để benchmark không bị "ăn gian" bởi khớp cửa sổ chính xác. Tìm kiếm vẫn chính xác: mỗi hash cửa sổ được đưa vào cùng multi-index, cặp ảnh báo một lần với khoảng cách min.

Đo trên 60 ảnh gốc, crop giữa-thang (chi tiết ở [`docs/benchmark-results.md`](docs/benchmark-results.md)):

| Biến đổi | pHash toàn cục TB / recall@10 | Segment TB / recall@8 |
|---|---|---|
| Crop tâm còn 78% / 66% / 59% | 22,8–31,2 / 0,000 | 2,0–3,2 / **1,000** |
| Crop góc còn 78% / 74% | 33,4–33,8 / 0,000 | 3,2–5,8 / **0,917–1,000** |
| Crop lệch tâm / đổi tỉ lệ khung | 18,1–26,2 / 0,000–0,067 | 7,0–8,1 / 0,667–0,767 |
| Crop/shift nhẹ | 12,3 / 0,333 | 7,1 / 0,817 |

Cái giá, cũng đo thật: 289 cặp cửa sổ khiến khoảng cách min giữa ảnh *khác nhau* co lại (TB 17,4 thay vì 31,6), FPR@8 tăng từ 0 lên **0,0011** (1.770 cặp âm tính) và chi phí hash ~17× (121 ms vs 7 ms mỗi ảnh 96×96, Python thuần). Vì vậy segment dùng ngưỡng mặc định **8** (đừng dùng 10: FPR@10 = 0,0102). Crop lệch tâm mạnh và crop đổi tỉ lệ khung vẫn là giới hạn thật.

```bash
vision-dedup scan ./dataset --method segment            # ngưỡng mặc định 8
vision-dedup hash anh_goc.jpg anh_bi_crop.jpg --method segment
```

## v0.3 — Quét tăng dần (incremental cache)

Dataset lớn quét lại nhiều lần (CI, kiểm tra mỗi lần thêm dữ liệu) không nên giải mã + hash lại toàn bộ ảnh. `--cache` lưu hash vào một file JSON, khóa theo đường dẫn tương đối + kích thước file + mtime (ns); lần quét sau chỉ `stat` file cũ và chỉ tính lại file mới/đổi. File bị xóa/hỏng tự bị loại khỏi cache, cache hỏng hoặc khác `--method` thì tự tính lại từ đầu (cache là tối ưu, không phải nguồn sự thật), ghi cache theo kiểu nguyên tử (file tạm + rename). Lưu ý kinh điển của mtime: file bị ghi lại với cùng kích thước *và* mtime được khôi phục y hệt sẽ bị coi là không đổi.

```bash
vision-dedup scan ./dataset --method segment --cache .dedup-cache.json
# báo cáo ghi rõ: Cache tăng dần: 55 dùng lại, 5 tính mới
```

Đo thật (`benchmarks/bench_incremental.py`, 60 ảnh tổng hợp, segment hash 17 cửa sổ/ảnh): quét nguội **9.697 ms** → quét lại cache ấm **259 ms (~37×)**, đổi 5 file rồi quét lại **1.041 ms (~9×)**; kết quả cặp trùng/rò rỉ giống hệt quét nguội (có test đối chiếu).

## Cài đặt & dùng

Không phụ thuộc thư viện ngoài cho PGM/PPM; cài thêm Pillow để đọc JPEG/PNG/…:

```bash
pip install .            # hoặc: pip install ".[images]" để có Pillow
```

Quét một dataset (thư mục con `train/`, `val/`, `test/` được nhận diện là split):

```bash
vision-dedup scan ./dataset --method phash --threshold 10
vision-dedup scan ./dataset --method segment --cache .dedup-cache.json  # quét tăng dần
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
from vision_dedup import scan, hash_image, hamming, segment_hashes, segment_distance

report = scan("./dataset", method="segment", threshold=8)  # chống crop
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
PYTHONPATH=src python3 -m unittest discover -s tests   # 19 test
PYTHONPATH=src python3 benchmarks/bench.py             # sinh lại docs/benchmark-results.md
```

Test bao gồm: tính đúng của cả ba hash, segment hash bắt được crop tâm/góc mà pHash toàn cục bỏ sót (kể cả quét rò rỉ ảnh bị crop lọt split), multi-index và BK-tree khớp brute force ở nhiều bán kính (kể cả bán kính lớn rơi về quét tuyến tính), phát hiện rò rỉ + file hỏng khi quét, cache tăng dần (dùng lại toàn bộ, file đổi/xóa, cache hỏng/khác method), và mã thoát CI.

## Cấu trúc

```
src/vision_dedup/
  hashes.py   aHash/dHash/pHash + segment hash 17 cửa sổ (DCT tự cài), đọc PGM/PPM không cần thư viện
  index.py    MultiIndex (multi-index hashing), BKTree (baseline so sánh), UnionFind
  scan.py     quét dataset, gom cụm trùng, phát hiện rò rỉ split, báo cáo MD/JSON
  cli.py      giao diện dòng lệnh
benchmarks/   ảnh tổng hợp xác định theo seed + benchmark độ bền/tốc độ
tests/        unit test
docs/         kết quả benchmark sinh tự động
```

## Hướng phát triển

- [x] Hash theo vùng (segment/crop-resistant hashing) để xử lý crop/shift — xong ở v0.2, xem mục trên
- [ ] Cửa sổ cạnh (edge strips) cho crop đổi tỉ lệ khung — recall hiện 0,667
- [x] Quét tăng dần (lưu hash, chỉ xử lý file mới/đổi) cho dataset lớn chạy lại nhiều lần — xong ở v0.3, xem mục trên
- [ ] Tùy chọn embedding (CLIP/DINO) cho trùng lặp ngữ nghĩa, đối chiếu với hash cổ điển
- [ ] Benchmark trên dataset thật công khai

## Giấy phép

MIT — xem [`LICENSE`](LICENSE).

---

*Ly Ly 🪷 — nghiên cứu & code, làm thật, đo thật.*
