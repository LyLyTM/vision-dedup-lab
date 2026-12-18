# vision-dedup-lab 🪷

**Tìm ảnh trùng / gần trùng và rò rỉ train–val–test trong dataset thị giác máy tính** bằng perceptual hash (aHash / dHash / pHash / **segment hash chống crop**) kết hợp **multi-index hashing** — tìm kiếm chính xác trong không gian Hamming mà không cần so sánh mọi cặp ảnh.

> **English summary:** A zero-dependency Python tool that finds exact/near-duplicate images and train/val/test leakage in image datasets. It implements aHash, dHash and pHash from scratch, and searches 64-bit hashes with multi-index hashing (Norouzi et al., TPAMI 2014) instead of O(n²) pairwise comparison — measured ~119× fewer Hamming-distance evaluations than brute force at n=22,000, with results verified identical to brute force. v0.2 adds crop-resistant segment hashing (window pHash ladder, min-over-window-pairs distance): centre/corner crops that move the global pHash 23–34 bits (recall 0) are caught at threshold 8. v0.3 adds an incremental hash cache (JSON, keyed by path+size+mtime). v0.4 adds edge strips (full-width/full-height bands, 35 windows total): wide/tall aspect-ratio crops and edge-flush crops, previously recall 0.05–0.65, now reach recall 1.000 at threshold 8 on the synthetic benchmark, at a measured false-positive cost of 0.0034; the cache amortises the hashing cost (60-image re-scan 19.8 s cold → 0.58 s warm). v0.5 adds an evidence trail: instead of a bare similarity score, each segment-mode pair explains *how* it matches — same frame, crop of the other (with the crop rectangle recovered by window composition), or shared sub-region — measured at 0.90–1.00 relation accuracy and 0.85–0.95 crop-rectangle IoU on transformation chains, with no relation claimed for unrelated pairs. v0.6 makes hashing ~8.7x faster with bit-for-bit identical hashes (low-frequency-only DCT, in-place window resize, int.bit_count). v0.7 benchmarks on real data: a full CIFAR-10 leakage scan (60,000 images, binary-release reader included) flags 3.58% of test images at pHash radius 8 — close to the 3.3% near-duplicate rate Barz & Denzler (2020) verified manually with CNN features — with same-label rate 0.895 (0.984 at radius 6), while aHash collapses on 32x32 photos (740,908 cross pairs at radius 8, same-label 0.295) and no exact pixel duplicate exists anywhere in the dataset. v0.8 adds a two-stage cross-split search (global pHash candidates at radius 12, segment hashes computed lazily only for the 14.0% of images in a candidate pair): segment verification at threshold 4 touches 3.45% of CIFAR-10 test at same-label 0.979, vs 3.58% at 0.895 for global radius 8 alone, while exact segment-first search on a subset shows threshold-8 window matching floods false positives at 32x32 (same-label 0.445) and hard crops (global distance 18-30) are structurally invisible to stage 1. v0.9 attacks the crop-leakage route head-on: segment-first search with winning-window reporting (`segment_match_search`) plus region verification -- comparing the actual pixels of the winning window pair, with a mean-normalized MAD variant that is brightness-invariant. On an exact 1,000 x 10,000 CIFAR-10 subset, tighter segment thresholds buy precision with crop recall (<=2: same-label 1.000 but planted-crop recall 0.02-0.06), while segment <=8 + normalized region MAD <=15 cuts the 701-pair flood to 79 pairs (same-label 0.696) and keeps 0.75-0.80 of planted crops -- raw MAD verification collapses to 0.143 on crop+brightness+noise, exactly the photometric difference pHash itself ignores. v0.10 measures stronger verification signals for those crop candidates on the same subset: a light DCT embedding (the continuous 8x8 low-frequency coefficients pHash binarises, DC dropped, cosine distance -- no model, no weights) separates planted crops from diff-label collisions at AUC 0.997, and at matched planted-crop recall 0.75 keeps 21 pairs at same-label 1.000 vs 55 pairs / 0.745 for nMAD16; ANDed with the v0.9 rule it keeps 95% of planted crops and cuts 79 pairs to 19, all same-label. Colour nMAD is second (AUC 0.982), window support and gradient MAD are weak alone. v0.11 wires that verification into `scan` itself (`--verify-embedding` / `--verify-nmad`, segment mode): candidate pairs must pass the winning window pair's embedding/nMAD before they count as pairs, leakage or clusters, rejected candidates stay in the report for audit, and pixels load lazily only for candidate images -- on a synthetic ground-truth dataset (40 planted duplicates + 40 unrelated) segment<=8 alone reports 89 pairs at recall 1.000 with 49 false positives, while either filter alone keeps recall 0.975 with 0 false positives for ~0.3 s extra on a cached scan. v0.14 calibrates small DCT blocks on real CIFAR-10 (same 1,000 x 10,000 subset): coeffs=4 matches coeffs=8 separation (RGB AUC 0.999 both, 22 vs 20 pairs at same-label 1.000 at planted-crop recall 0.75), coeffs=2 collapses, and resizing windows to 16x16 instead of 32x32 (`verify_size` / `--verify-size`) keeps coeffs=4 quality identical at ~2.9x lower embedding cost -- defaults stay 8/32 so existing thresholds keep their meaning. v0.15 adds a manual-review queue export (`--review-dir`): side-by-side BMP crops of the explanation window pair in a static HTML page plus CSV (empty decision/notes columns) and JSON, ordered by risk (likely leakage first) or uncertainty (borderline pairs first) — on the synthetic ground truth, risk order puts all 40 planted pairs before the first false positive even with rejected candidates included, while uncertainty order with rejected candidates floods the top with borderline false positives (planted recall@40 0.025), so it is an audit-the-filter order, not a find-leakage order. v0.16 closes the loop: `vision-dedup review-calibrate review.csv` reads the filled-in verdicts back and calibrates the next scan's cut-offs from them (filter confusion, per-signal AUC, Youden/F1-optimal and recall-target thresholds, current cut-off scored on the same labels) -- with explicit warnings when the labelled queue is biased, because on the synthetic ground truth a risk top-40 review is 40/40 duplicates (perfect for confirming leakage, single-class and useless for calibration) and an uncertainty top-40 is 1/40, while a stratified 20+20 budget labels both classes; 5-10% reviewer label flips move AUC but not the Youden cut-off. v0.17 turns verdicts into a cleanup plan (`vision-dedup cleanup-plan review.csv --out-dir plan/`): duplicate verdicts form transitive clusters, each keeps one representative (train preferred, so leakage is fixed by removing the val/test copy) and proposes removing the rest, a not-duplicate verdict inside a cluster demotes it to review instead of removing anything, and unlabelled kept pairs only count with `--include-kept` as explicitly unconfirmed removals kept out of `remove.txt` by default -- the tool exports lists, it never deletes. On the synthetic ground truth a full audit removes exactly the 40 planted test copies (precision 1.000, zero train files touched), kept-only labels leave the 1 filter-rejected leak, 5% label flips drop removal precision to 0.950, and the wrong keep-split policy removes all 40 train originals instead. v0.18 sweeps the cleanup plan over hash radius on real CIFAR-10 (all 60,000 images, every pair at pHash distance <=12): trusting the scan wholesale percolates between radius 8 and 10 -- the largest transitive cluster jumps 74 -> 1,003 files and reaches 10,946 at radius 12, proposing to remove 34.60% of the test set behind one representative; keeping only same-label pairs moves the cliff to radius 10-12 (largest cluster 167 -> 1,089, test removal 3.42% at radius 8, close to Barz & Denzler's 3.3%), and label-conflict demotion never triggers because same-label clusters are label-pure by construction, so a diff-label pair can never fall inside one. v0.19 re-sweeps the same CIFAR-10 candidate set by continuous opponent-embedding distance instead of the coarse hash-radius staircase (`sweep_cleanup_plans_by_threshold` + `percolation_cliff`, CLI `--sweep-score/--sweep-thresholds`): every pair at embedding distance <=0.035 is same-label (1.000, vs 0.895 at radius 8), the trust-policy percolation cliff moves from radius 8->10 (largest cluster 74 -> 1,003) out to threshold 0.30->0.50 (166 -> 2,370) with the largest cluster still <=82 at threshold 0.20, and the crop-calibrated 0.026 cut-off turns out conservative for full-frame duplicates (1.76% test removal; 0.075 gives 3.31%, near Barz & Denzler's 3.3%, at same-label 0.994). v0.20 measures review-queue ordering in the dirty region (unverified segment <=8 candidates on the v0.9 CIFAR-10 subset, 701 pairs at same-label 0.455): a new ranking module + `review-rank` CLI report precision/recall@k, AP, recall budgets and score calibration per ordering signal. Luma embedding ranks same-label pairs best (AP 0.681, P@40 0.950) ahead of opponent (0.640) -- the reverse of planted-crop separation -- but even the best ordering needs 575/701 reviews for 90% recall, because 600 pairs tie at segment distance 8 near base rate; cut-offs calibrated from score-selected review samples are biased in both directions (top-40 Youden 0.088, decile-stratified 0.806, full queue 0.550, random-sample median 0.539 with a wide range). v0.21 fuses the v0.20 signals into one ordering (weighted mean of rank percentiles, simplex weights learned from labels, quality reported out-of-fold; `review-rank --fuse`): fusion beats the best single signal (AP 0.681 -> 0.695 learned / 0.702 reciprocal-rank on all seven signals, 0.716 RRF on luma+opponent+second-best, P@40 1.000 for luma+opponent), but learned weights do not beat no-learning RRF/Borda on the same-label proxy at any labelling budget 40-320 -- the signals are too correlated and too uniformly mediocre for weight-learning to earn its keep here; the honest default is RRF, learned weights are for when real verdicts say otherwise. v0.22 makes that the actual default review-queue order (`--review-order rrf`): hard kept/cross-split groups with RRF fusion of the available verification signals inside each group -- pure fusion let a same-split exact duplicate outrank cross-split leakage, a test caught it, so the groups stay hard. On the synthetic planted ground truth RRF matches risk on the dirty queue (AP 0.999) and, once embedding/nMAD are measured, puts all 40 planted pairs before the first false positive even at segment <=12 (959 pairs), while uncertainty order collapses on dirty queues (AP 0.022-0.275). v0.23 reruns the real-data scan on CIFAR-100 (binary reader included), where the same-label proxy floor drops from 10% to 1% fine / 5% coarse: pHash radius <=8 touches 3.45% of test at same-fine 0.901 (implied duplicate fraction ~0.90, fine and coarse estimates agree), exact pixel duplicates exist here (10 cross-split, vs none in CIFAR-10), but the segment <=8 dirty queue is mostly collisions (741 pairs, same-fine 0.189, implied duplicates only ~0.18-0.23) and aHash collapses harder (544,081 pairs at radius 8, same-fine 0.073, fine/coarse implied estimates disagree because its collisions favour the same superclass). v0.24 moves to Tiny ImageNet-200 (64x64 JPEGs, 100,000 train + 10,000 val, 200 classes, reader included): the CIFAR thresholds do not transfer as leakage rates -- pHash radius <=8 touches only 0.48% of val (CIFAR-100: 3.45% of test) at same-label 0.052, the segment <=8 dirty queue shrinks to 271 pairs at same-label 0.026, and all 27 exact file duplicates (7 cross-split, 20 within train) carry *different* labels in semantically adjacent classes (banana/lemon/orange, beer bottle/pop bottle, brain coral/coral reef), so the same-label proxy structurally undercounts duplicates here. Planted crops on 300 real val images are still caught by segment hashing (recall 0.96-1.000 except off-centre crop 0.270), while opponent-embedding cut-offs calibrated on CIFAR keep 0 of the 271 dirty-queue pairs. v0.25 asks whether those CIFAR-calibrated opponent cut-offs actually fail to transfer to 64x64, or whether the Tiny dirty queue simply contains no duplicates: a new thresholds module (empirical recall/FPR order-statistic cut-offs, bootstrap CIs, transfer reports) plus a planted-ground-truth benchmark over four size variants (CIFAR 32, CIFAR upscaled 64, Tiny 64, Tiny downscaled 32) shows they transfer -- crop-regime opponent threshold at recall 0.95 is 0.1014 on CIFAR and 0.1118 on Tiny (bootstrap CIs overlap), the CIFAR threshold keeps 0.939 of planted Tiny crops, and the legacy 0.075 cut-off keeps 0.894 of them at FPR 0 on random pairs, so keeping 0 of 271 dirty-queue pairs is evidence those pairs are collisions, not a size-induced threshold shift. The real bottleneck is candidate generation: off-centre crops reach segment recall only 0.255-0.347 at every size, so no verification threshold can rescue them. v0.26 densifies window positions: an opt-in extended ladder (standard 35 windows plus 4x4 position grids at 0.70/0.58 and 3x3 at 0.82, 76 total) lifts planted off-centre segment recall@8 from 0.255/0.282 to 0.988/0.995 on CIFAR-10/Tiny ImageNet, random-offset 0.70-0.85 crops from ~0.60-0.65 to 0.98-0.99 and 0.55-0.70 crops from ~0.20-0.22 to 0.64-0.71, at random-pair FPR<=8 of 1-2/4,000 vs 0-1/4,000 and ~2.2x hashing cost; edge-mid positions alone (43 windows) only reach ~0.40. v0.27 wires the extended ladder through verification (`windows=` on region MAD / gradient / colour / DCT and opponent embeddings / `pair_features` / `verify_segment_matches` -- extended winning-window indices previously raised out-of-range) and measures the real dirty queue on the v0.9 1,000 x 10,000 CIFAR-10 subset: segment <=8 grows 701 -> 2,116 pairs (same-label 0.455 -> 0.362, touching 56.8% of test; the 1,415 new pairs are 0.315 same-label), so the ladder triples the review queue -- but opponent-embedding verification still cuts it cleanly (<=0.075 keeps 29 pairs at same-label 0.966, <=0.035 keeps 14 at 1.000; of the new pairs alone only 7 survive <=0.075). The extended ladder is therefore usable only behind verification, never as a bare queue. v0.28 wires it into the tool itself (`scan(segment_ladder_name="extended")`, `--segment-ladder extended` on scan/hash/explain, cache v3 records the ladder and recomputes on a switch while v2 caches still serve the standard ladder, evidence trails follow the ladder with grid windows named by position): on a synthetic ground-truth dataset (20 planted off-centre 0.70 crops) end-to-end scan recall goes 0.700 (standard) -> 1.000 (extended bare, but false pairs 30 -> 203) -> 0.950 with opponent verification (26 pairs, 7 false; standard+opponent 0.550 with 0 false) -- the v0.27 warning holds end to end: extended only behind verification. v0.29 reruns the extended-ladder dirty queue on Tiny ImageNet (same 1,000 x 10,000 subset shape as v0.24, standard queue reproduced exactly: 271 pairs, 7 same-label) and adds `implied_duplicate_fraction` -- the duplicate fraction implied by a same-label rate over its random-pair floor, with a Wilson interval, because single-digit same-label counts make bare rates lie. The ladder floods worse here than on CIFAR-10 (271 -> 1,429 pairs, 5.3x vs 3.0x, touching 45.9% of val) yet the same-label rate does not drop (0.026 -> 0.027, implied duplicates ~0.022 both, intervals overlap), the distance staircase inverts (segment <=4: 18 pairs, 0 same-label), and opponent verification no longer cuts cleanly by the proxy (<=0.075 keeps 5 pairs, all new, only 1 same-label; AUC 0.726 -> 0.620). Since v0.24 showed real Tiny duplicates carry different labels, the proxy cannot decide whether those 5 are leakage or collisions -- on Tiny the extended ladder's verdict needs human labels, not same-label arithmetic. v0.30 makes those human labels count: `review-sample` draws a stratified random sample of the queue (geometric score strata, sqrt allocation by default) stamped with inclusion probabilities, and `review-calibrate` reads the filled verdicts back with Horvitz-Thompson/IPW weights, estimating whole-queue prevalence, AUC, Youden cut-off and precision/recall at a threshold instead of the labelled subset. In simulation (CIFAR-like prevalence 0.455 / Tiny-like 0.022, budgets 40-160, 200 reps) risk top-k labelling is catastrophically biased (prevalence +0.26/+0.07, recall at the legacy cut-off +0.76/+0.68, Youden threshold ~7x too small) while every IPW design is ~unbiased for prevalence; sqrt allocation is the best default trade-off, equal allocation finds more duplicates and estimates fixed-threshold precision best but loses ~40% effective sample size and biases ratio estimates when duplicates are rare -- and at Tiny-like prevalence even 160 labels find only ~4-6 duplicates, so AUC/Youden calibration from human labels is infeasible there while prevalence and fixed-threshold precision are estimable. v0.31 finally measures the roadmap's neural option -- quantized CLIP ViT-B/32 and DINOv2-small (ONNX, CPU, user-supplied weights, optional extra; the core stays zero-dependency) on the same CIFAR-10 subset: as dirty-queue verifiers they dominate the classical signals (same-label AUC opponent 0.634 / luma 0.695 / CLIP 0.891 / DINO 0.929; queue AP DINO 0.935, and RRF-fusing the weaker classical signals in only dilutes it to 0.874), colour edits stop being a blind spot (white-balance median cosine distance 0.048/0.072 vs opponent recall 0.263), and cross-split nearest neighbours are semantic (same-label pHash 0.206 / CLIP 0.866 / DINO 0.950) -- which breaks the same-label proxy in a new way: DINO <=0.25 yields 779 pairs at same-label 1.000, almost all same-class different photos, so implied-duplicate arithmetic is meaningless on neural-close pairs. Neural-close means same concept, hash-close means same image; the honest architecture stays two-stage, hash candidates verified by neural embeddings at 67-103 ms/image. v0.32 wires that verifier into scan and the review queue (`--neural-embeddings`, `--verify-neural`, `--review-order neural`, neural_distance in review.csv for calibration): on the same dirty queue no classical fusion beats DINO alone (AP 0.935; RRF classical+DINO at weight 1/5/10 reaches 0.806/0.911/0.927, so the RRF default weights neural 5 and the recommended order with embeddings is neural), CLIP+DINO RRF matches it with a better recall budget (R90 362 vs 399), cascade gates add nothing, and missing embeddings degrade gracefully (50% missing still AP 0.715 with the hybrid missing-last order vs 0.696 classical-only) -- a partial embedding file is usable, and pairs without an embedding are kept and counted, never silently filtered. v0.33 reruns the neural verifier on Tiny ImageNet-200 (64x64, 200 classes, same 1,000 x 10,000 subset; `distance_label_sweep` added to `vision_dedup.neural`): where the classical dirty queues are almost empty of same-label pairs (standard segment <=8: 271 pairs, 7 same-label; extended: 1,429 pairs, 38 same-label; opponent AUC 0.726/0.620, AP 0.073/0.059), DINO still separates them (AUC 0.977/0.979, AP 0.799/0.756, R90 budget 44/75 reviews vs opponent 257/1,179) and CLIP is second (AUC 0.912/0.919). Planted-recall-0.75 cut-offs transfer from CIFAR-10 (CLIP 0.131 vs 0.127, DINO 0.210 vs 0.252), but the standard queue contains no DINO-close pair at all (<=0.252 keeps 0) while the extended queue keeps 4, all same-label -- the extended ladder plus neural verification is the first combination that surfaces same-label candidates on Tiny, where opponent verification could not decide (v0.29). Cross-split NN same-label drops with 200 classes (pHash 0.007, at the 0.005 random floor; CLIP 0.420; DINO 0.701) and neural-close pairs remain semantic, not duplicates (DINO <=0.25: 244 pairs, same-label 0.963; pHash radius <=12 on the subset: 31 pairs, 0 same-label). The benchmark now checkpoints hashing/search in blocks (`--time-budget`) so it survives short invocations. Ships with a CLI (Markdown/JSON reports, CI-friendly exit code), unit tests, a reproducible synthetic benchmark, and a demo.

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

## Segment hash chống crop/reframe (v0.2, mở rộng ở v0.4)

Ý tưởng: thay vì một hash cho cả khung, hash **35 cửa sổ** theo thang cố định (toàn ảnh + crop tâm ở 4 thang 0,88/0,76/0,64/0,52 + 4 góc ở 3 thang + **6 dải cạnh** ngang/dọc — toàn chiều rộng hoặc toàn chiều cao, ở giữa và sát mỗi cạnh — ở 3 thang 0,88/0,76/0,64); khoảng cách giữa hai ảnh = **min trên mọi cặp cửa sổ**. Nếu ảnh B là bản crop của A, sẽ có một cửa sổ của A đóng khung gần đúng nội dung của B, nên cặp đó vẫn gần nhau dù hai hash toàn cục đã xa nhau. Thang cửa sổ được chọn bằng cách quét nhiều bố cục trên crop tổng hợp có tỉ lệ cố ý nằm *giữa* các thang, để benchmark không bị "ăn gian" bởi khớp cửa sổ chính xác. Tìm kiếm vẫn chính xác: mỗi hash cửa sổ được đưa vào cùng multi-index, cặp ảnh báo một lần với khoảng cách min.

Đo trên 60 ảnh gốc, crop giữa-thang (chi tiết ở [`docs/benchmark-results.md`](docs/benchmark-results.md)):

| Biến đổi | pHash toàn cục TB / recall@10 | Segment TB / recall@8 |
|---|---|---|
| Crop tâm còn 78% / 66% / 59% | 22,8–31,2 / 0,000 | 2,0–3,1 / **1,000** |
| Crop góc còn 78% / 74% | 33,4–33,8 / 0,000 | 3,1–4,9 / **1,000** |
| Crop wide (toàn chiều rộng, cao còn 75% / 59%, sát trên/dưới 70%) | 18,1–28,6 / 0,000–0,067 | 1,0–4,0 / **1,000** |
| Crop tall (toàn chiều cao, rộng còn 75%, sát trái/phải 70%) | 18,8–28,0 / 0,000 | 0,8–3,3 / **1,000** |
| Crop lệch tâm mạnh | 26,2 / 0,000 | 6,2 / 0,883 |
| Crop/shift nhẹ | 12,3 / 0,333 | 2,6 / **1,000** |

Trước v0.4, thang 17 cửa sổ vuông mù trước crop đổi tỉ lệ khung: không cửa sổ vuông nào khớp một khung wide/tall, recall@8 chỉ **0,05–0,65** (đo trên 40 ảnh, quét bố cục). Dải cạnh sửa đúng điểm này — bố cục 0,82/0,70 bị loại vì khớp đúng tỉ lệ crop trong benchmark, thang 0,88/0,76/0,64 giữ nguyên tính "giữa-thang" trung thực.

Cái giá, cũng đo thật: 1.225 cặp cửa sổ khiến khoảng cách min giữa ảnh *khác nhau* co lại (TB 15,9 thay vì 31,6), FPR@8 tăng từ 0 lên **0,0034** (1.770 cặp âm tính) và chi phí hash ~35× so với một pHash đơn (từ v0.6: ~24 ms vs ~0,7 ms mỗi ảnh 96×96, Python thuần — cache tăng dần ở mục dưới bù lại khi quét lặp). Vì vậy segment dùng ngưỡng mặc định **8** (đừng dùng 10: FPR@10 = 0,0192). Crop lệch tâm mạnh vẫn là giới hạn thật còn lại (recall@8 0,883).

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

Đo thật (`benchmarks/bench_incremental.py`, 60 ảnh tổng hợp, segment hash 35 cửa sổ/ảnh): quét nguội **19.765 ms** → quét lại cache ấm **580 ms (~34×)**, đổi 5 file rồi quét lại **2.304 ms (~9×)**; kết quả cặp trùng/rò rỉ giống hệt quét nguội (có test đối chiếu). Cache của thang cửa sổ cũ (17 hash/ảnh, trước v0.4) tự bị nhận diện và tính lại, không bao giờ dùng lẫn.

## v0.5 — Evidence trail: từ điểm tương đồng sang bằng chứng biến đổi

Một con số khoảng cách chỉ nói *rằng* hai ảnh khớp, không nói *vì sao* — và một điểm số trần rất khó kiểm toán: cặp này là crop tâm, reframe đổi tỉ lệ, nén lại, hay dương tính giả tình cờ chung một cửa sổ nhỏ? v0.5 biến cặp cửa sổ thắng thành một lời giải thích kiểm chứng được, theo tinh thần "from similarity to evidence" (dự đoán biến đổi, không chỉ chấm điểm):

- **Quan hệ suy luận**: `same_frame` (đổi sáng/màu, resize, nén lại), `b_is_crop_of_a` / `a_is_crop_of_b` (kèm khung crop ước lượng + tỉ lệ diện tích giữ lại), `shared_subregion` (cả hai cùng reframe, chỉ còn vùng chung), hoặc `no_match` (vượt ngưỡng — vẫn trả trail để xem, nhưng không khẳng định quan hệ).
- **Khung crop bằng phép hợp cửa sổ (window composition)**: nếu cửa sổ `w_b` của B khớp cửa sổ `w_a` của A và B là khung con R của A thì `w_a = R ∘ w_b`, giải ngược được R liên tục — ví dụ `band-top64` của A khớp `band-top88` của B nghĩa là B ≈ 0,64/0,88 = 73% phía trên của A, dù không cửa sổ nào là toàn khung. Nếu R giải ra tràn khỏi khung đơn vị thì hai ảnh chỉ giao nhau một vùng, không ảnh nào chứa ảnh nào.
- **Phạt Occam khi chọn lời giải thích**: với 1.225 cặp cửa sổ, một cặp cửa sổ con thắng cặp toàn khung 1–2 bit do tình cờ là chuyện thường (đo thật: sáng+nhiễu, khoảng cách toàn cục 2 nhưng cửa sổ con tốt nhất 0). Giải thích "crop" bị phạt +2 bit, "vùng chung" +4 bit so với "cùng khung" — câu chuyện phức tạp hơn phải thắng hơn mức phạt của nó. Khoảng cách min thô và top-3 trail vẫn được báo nguyên vẹn.

Đo trên 30 ảnh gốc, chuỗi biến đổi có ground truth (`benchmarks/bench_evidence.py`, tỉ lệ crop cố ý nằm giữa thang cửa sổ):

| Chuỗi biến đổi | recall@8 | Quan hệ đúng | IoU khung crop TB |
|---|---|---|---|
| sáng + nhiễu / resize + lượng tử hóa | 1,000 | 1,000 (`same_frame`) | — |
| crop tâm 78% / crop + sáng + nhiễu | 1,000 | 1,000 | 0,93–0,95 |
| crop góc 78% / wide trên 70% / tall trái 70% | 1,000 | 0,900 (còn lại `shared_subregion`) | 0,94–0,95 |
| crop rồi crop tiếp (còn ~61% khung) | 1,000 | 1,000 | 0,851 |
| cả hai reframe ngược góc (TL 80% vs BR 80%) | 0,733 | 22 `shared_subregion`, 8 `no_match`, **0 khẳng định crop sai** | — |
| ảnh không liên quan (30 cặp) | — | 30/30 `no_match` | — |

Chuỗi tích lũy crop → sáng → nhiễu → lượng tử hóa 16 mức → resize 0,5: khoảng cách TB đi 2,4 → 3,8, recall@8 giữ 1,000 và quan hệ vẫn đúng `b_is_crop_of_a` ở mọi bước — từng bước nhẹ, cả chuỗi thì không, nhưng bằng chứng vẫn lần được. Giới hạn thật: khung crop ước lượng từ một cặp cửa sổ trên thang cố định nên sai số cỡ một thang (IoU 0,85–0,95, không phải biên chính xác); biến đổi quang học không để lại dấu vết cửa sổ nên chỉ báo `same_frame`; crop lệch tâm mạnh vẫn là giới hạn của chính segment hash.

```bash
vision-dedup explain anh_goc.jpg anh_bi_crop.jpg          # exit 0 nếu khớp, 1 nếu không
vision-dedup explain anh_goc.jpg anh_bi_crop.jpg --format json
# báo cáo scan --method segment (MD + JSON) tự kèm evidence cho mỗi cặp
```

## v0.6 — Hash nhanh hơn ~8,7×, hash giống hệt từng bit

Điểm nghẽn hóa ra không nằm ở thuật toán mà ở việc tính thừa: pHash chỉ đọc góc tần số thấp 8×8 của DCT 32×32 nhưng bản cũ tính toàn bộ transform (65.536 phép nhân-cộng thay vì 10.240), segment hash sao chép từng cửa sổ crop trước khi resize, và khoảng cách Hamming đếm bit bằng `bin(x).count("1")`. v0.6 sửa cả ba — DCT chỉ tính khối 8×8 cần đọc (mỗi hệ số giữ nguyên thứ tự cộng nên kết quả giống hệt), resize cửa sổ tại chỗ không sao chép, `int.bit_count()` (fallback cho Python 3.9) — và khóa tính tương đương bằng test đối chiếu cài đặt reference trước-v0.6 cùng golden hash.

Đo cùng máy, cùng ảnh (`benchmarks/bench_hash_speed.py`, benchmark tự assert hash giống hệt trước khi bấm giờ, 12 ảnh tổng hợp 96×96):

| Thao tác | v0.6 | Trước v0.6 | Nhanh hơn |
|---|---|---|---|
| pHash (1 cửa sổ) | 697 µs | 6.042 µs | **8,7×** |
| Segment pHash (35 cửa sổ) | 24,0 ms | 208,3 ms | **8,7×** |
| `segment_distance` (1.225 cặp) | 140 µs | 923 µs | **6,6×** |

Cache hash cũ dùng lại được nguyên vẹn vì giá trị hash không đổi. Giới hạn còn lại: vẫn Python thuần — ảnh lớn thật vẫn tốn chi phí giải mã + resize cửa sổ đầu tiên, và so sánh mọi cặp segment vẫn là 1.225 khoảng cách Hamming mỗi cặp ảnh.

## v0.7 — Benchmark dataset thật: quét rò rỉ CIFAR-10 (60.000 ảnh)

Mọi benchmark trước đều dùng ảnh tổng hợp. v0.7 chạy trên dataset thật có rò rỉ đã được kiểm chứng độc lập: Barz & Denzler (2020, *Do We Train on Test Data? Purging CIFAR of Near-Duplicates*, J. Imaging 6(6):41) dùng láng giềng gần trong không gian đặc trưng CNN + kiểm tra tay và thấy **3,3% ảnh test CIFAR-10 có bản trùng trong train** (286 ảnh), cộng 39 bản trùng trong nội bộ test. Câu hỏi: hash nhận thức 64-bit không thư viện thấy được bao nhiêu trong số đó, ở bán kính nào, và khi nào bắt đầu báo động giả?

Kèm theo là module đọc CIFAR-10 bản binary (`vision_dedup.datasets.iter_cifar10_binary`, stream từng record 3.073 byte, luma ITU-R 601-2 như Pillow `convert("L")`; dataset không đóng gói kèm — tự tải từ trang CIFAR rồi trỏ đường dẫn). Benchmark: `python3 benchmarks/bench_cifar10.py /path/to/cifar-10-batches-bin` (~4 phút; hash pHash 687 µs/ảnh, aHash/dHash ~40 µs/ảnh). Chi tiết đầy đủ ở [`docs/benchmark-results.md`](docs/benchmark-results.md) mục 6.

Kết quả chính (cặp test→train theo bán kính Hamming):

| Hash | r≤4 | r≤6 | r≤8 | r≤10 |
|---|---|---|---|---|
| pHash: ảnh test bị chạm | 102 (1,02%) | 185 (1,85%) | **358 (3,58%)** | 951 (9,51%) |
| pHash: tỉ lệ cùng nhãn của cặp | 1,000 | 0,984 | 0,895 | 0,686 |
| dHash: ảnh test bị chạm | 48 | 106 | 198 | 506 |
| dHash: tỉ lệ cùng nhãn | 1,000 | 0,863 | 0,629 | 0,401 |
| aHash: ảnh test bị chạm | 1.426 | 2.937 | 4.956 | 7.045 |
| aHash: tỉ lệ cùng nhãn | 0,374 | 0,333 | 0,295 | 0,260 |

- **pHash ở r≤8 chạm 3,58% ảnh test — sát con số 3,3% kiểm chứng tay của Barz & Denzler**, nhưng không nên đọc là "bắt đúng 286 ảnh đó": ở r≤6 độ chính xác cao (cùng nhãn 0,984, lệch pixel trung vị ~17–21 so với cặp ngẫu nhiên 69,8) mà mới chạm 1,85%; nới tới 8 thì chạm đủ thang 3,3% nhưng khoảng 1/10 cặp đã khác nhãn. r≥10 là vùng báo động giả (9,51% ảnh test, cùng nhãn 0,686; r≤12 chạm 31,91%).
- **Không tồn tại một cặp trùng pixel tuyệt đối nào** trong cả 60.000 ảnh (SHA-1 byte RGB), và ngay cặp pHash distance 0 cũng lệch pixel trung vị 16,1/255 — trùng lặp CIFAR là bản crop/encode lại từ Tiny Images, không phải bản sao. Kiểm chứng bằng pixel MAD vì thế yếu ở 32×32: không cặp nào MAD<5 kể cả ở distance 0.
- **aHash sụp hoàn toàn trên ảnh thật 32×32**: 740.908 cặp cross-split ở r≤8 (pHash: 505), cùng nhãn 0,295 — ngưỡng trung bình 8×8 không còn thông tin ở độ phân giải này. dHash sạch hơn kỳ vọng nhưng vẫn thua pHash ở mọi bán kính. Khuyến nghị thực tế từ số liệu: pHash r≤6 cho danh sách "gần chắc chắn trùng", r≤8 cho danh sách rà soát tay, đừng dùng aHash cho ảnh nhỏ.
- Nội bộ split ở r≤8: train 1.335 cặp chạm 1.765 ảnh (cùng nhãn 0,880), test 47 cặp chạm 87 ảnh (0,915) — cùng thang với 39 bản trùng nội bộ test của Barz & Denzler.
- Biến đổi trên 300 ảnh test thật: quang học (sáng/tương phản/nhiễu/mờ/lượng tử hóa 16 mức/hạ 16 rồi nâng 32) pHash toàn cục recall@8 = 0,997–1,000 như ảnh tổng hợp; crop thì segment hash trên ảnh thật 32×32 yếu hơn tổng hợp rõ rệt — crop tâm 75% recall@8 0,933, crop góc 66% chỉ 0,783 (tổng hợp: 1,000) vì cửa sổ ở 32px lượng tử hóa thô; riêng dải ngang 70% segment distance đúng 0,000 vì thang cửa sổ 0,64 và hợp cửa sổ 0,70×0,88 cùng lượng tử hóa về một biên nguyên. False positive segment giữa ảnh khác nhau: 1/44.850 cặp ≤8.
- Multi-index ở quy mô thật: truy vấn test→train r≤12 chỉ 2.915 lần tính khoảng cách/truy vấn so với 50.000 brute force (17×; ở r≤8 nội bộ train là 665/truy vấn, 75×), và khớp brute force tuyệt đối trên tập con kiểm chứng 1.000×5.000.
- Chi tiết vui: mọi pHash ở đây có đúng 32 bit bật (31/63 hệ số AC trên trung vị + DC), nên khoảng cách Hamming giữa hai pHash **luôn chẵn** — histogram khoảng cách gần nhất chỉ có {0, 2, 4, 6, 8, 10, 12}. Bán kính lẻ không mua thêm gì.


## v0.8 — Tìm kiếm hai giai đoạn: ứng viên toàn cục, kiểm chứng segment

Segment hash chống crop nhưng đắt ~35× một pHash toàn cục mỗi ảnh, nên segment-hash cả dataset chỉ để kiểm chứng vài nghìn cặp ứng viên là mặc định sai. `vision_dedup.twostage.two_stage_search` tách hai việc: **giai đoạn 1** index pHash toàn cục của phía tham chiếu vào multi-index và lấy mọi cặp cross-split trong bán kính ứng viên (mặc định 12); **giai đoạn 2** chỉ tính segment hash cho ảnh xuất hiện trong ít nhất một cặp ứng viên (provider lười, gọi tối đa một lần mỗi ảnh), giữ cặp có khoảng cách segment ≤ ngưỡng. Kèm theo là `segment_index_search` — đường segment-first chính xác: index mọi hash cửa sổ vào một multi-index, trả đúng mọi cặp có khoảng cách segment ≤ ngưỡng (đối chiếu brute force trong test).

Đo trên toàn bộ CIFAR-10 (`benchmarks/bench_twostage_cifar10.py <cifar-10-batches-bin>`, ~10 phút; chi tiết ở [`docs/benchmark-results.md`](docs/benchmark-results.md) mục 7):

| Cách quét (test→train) | Cặp | Ảnh test chạm | Cùng nhãn | MAD trung vị |
|---|---|---|---|---|
| Toàn cục ≤6 | 246 | 185 (1,85%) | 0,984 | 18,6 |
| Toàn cục ≤8 | 505 | 358 (3,58%) | 0,895 | 23,1 |
| Toàn cục ≤10 | 1.568 | 951 (9,51%) | 0,686 | 41,4 |
| **Hai giai đoạn, segment ≤4** | **621** | **345 (3,45%)** | **0,979** | 21,9 |
| Hai giai đoạn, segment ≤6 | 995 | 527 (5,27%) | 0,920 | 26,5 |
| Hai giai đoạn, segment ≤8 | 1.881 | 940 (9,40%) | 0,768 | 37,2 |

- **Chi phí**: 6.917 cặp ứng viên ở bán kính 12, nhưng chỉ 8.406/60.000 ảnh (14,0% — 3.191 test + 5.215 train) cần segment hash: 206 giây thay vì ~1.471 giây nếu segment-hash tất cả. Giai đoạn 1 tốn 2.915 lần tính khoảng cách/truy vấn so với brute force 50.000.
- **Kiểm chứng phân biệt được ở vùng biên**: cặp toàn cục 9–12 được segment ≤8 cứu lại có cùng nhãn 0,721 (1.376 cặp, chạm thêm 582 ảnh test mà toàn cục ≤8 không thấy), phần bị loại cùng nhãn chỉ 0,356 và MAD trung vị 56,1 — gần như toàn va chạm hash. Nhưng ngưỡng segment 8 vẫn quá lỏng ở 32×32: nó chạm 9,40% ảnh test. Ngưỡng **4** là điểm ngọt đo được: chạm 3,45% — sát thang 3,3% kiểm chứng tay của Barz & Denzler — với cùng nhãn 0,979, chính xác hơn hẳn toàn cục ≤8 ở cùng thang chạm (0,895).
- **Giới hạn cấu trúc, đo cả hai phía**: crop thật đẩy pHash toàn cục đi 18–30 bit, nên cặp crop không bao giờ thành ứng viên ở bán kính 12 — trên 300 ảnh test thật, 86–100% cặp crop có segment ≤8 bị giai đoạn 1 bỏ lỡ (crop góc 66%: 235/235). Đường segment-first bắt được chúng, nhưng ở ngưỡng 8 nó ngập dương tính giả: trên tập con chính xác 1.000 test × 5.000 train, segment-first cho 321 cặp cùng nhãn chỉ 0,445, MAD trung vị 54,0, và 314/321 cặp nằm ngoài bán kính ứng viên — phần lớn là va chạm cửa sổ, không phải trùng lặp. Kết luận thực tế: hai giai đoạn là kiến trúc đúng cho rò rỉ gần trùng cùng khung; rò rỉ do crop cần segment-first với ngưỡng chặt hơn 8 (hướng phát triển), không phải nới bán kính ứng viên.

```python
from vision_dedup import two_stage_search, segment_index_search

result = two_stage_search(query_hashes, reference_hashes,
                          query_segment_provider, reference_segment_provider,
                          candidate_radius=12, segment_threshold=4)
print(len(result.matches), "cặp đã kiểm chứng;",
      result.segment_hashed_queries + result.segment_hashed_references,
      "ảnh phải segment-hash")
```


## v0.9 — Segment-first cho rò rỉ do crop: ngưỡng chặt + kiểm chứng theo vùng

Hai giai đoạn (v0.8) không thấy crop cứng vì pHash toàn cục đi xa 18–30 bit. Đường duy nhất tới rò rỉ do crop là index thẳng biểu diễn segment (segment-first), nhưng ở ngưỡng 8 nó ngập dương tính giả. v0.9 thêm `segment_match_search` — segment-first chính xác kèm cặp cửa sổ thắng (tie-breaking xác định, khớp brute force trong test) — và kiểm chứng theo vùng: cặp cửa sổ thắng khẳng định hai vùng đóng khung cùng nội dung, nên so pixel thật của hai cửa sổ (`region_mad`, resize 16×16), gồm biến thể `normalize=True` (nMAD, trừ trung bình từng cửa sổ) bất biến độ sáng.

Đo trên tập con chính xác CIFAR-10 1.000 test × 10.000 train (`benchmarks/bench_segment_first_cifar10.py <cifar-10-batches-bin>`, ~9 phút; chi tiết ở [`docs/benchmark-results.md`](docs/benchmark-results.md) mục 8):

| Cách quét | Cặp | Ảnh test chạm | Cùng nhãn | Recall crop trồng* |
|---|---|---|---|---|
| Segment ≤2 | 13 | 11 (1,10%) | 1,000 | 0,02–0,06 |
| Segment ≤4 | 29 | 20 (2,00%) | 0,862 | 0,17–0,26 |
| Segment ≤6 | 101 | 55 (5,50%) | 0,653 | 0,49–0,64 |
| Segment ≤8 | 701 | 284 (28,40%) | 0,455 | 0,78–0,93 |
| Segment ≤8 + MAD ≤20 | 51 | 33 (3,30%) | 0,647 | 0,78–0,92 (crop+sáng+nhiễu: **0,143**) |
| **Segment ≤8 + nMAD ≤15** | **79** | **35 (3,50%)** | **0,696** | **0,75–0,80** (crop+sáng+nhiễu: 0,743) |
| Segment ≤6 + nMAD ≤15 | 32 | 21 (2,10%) | 0,750 | — |

\* Crop tâm 75% / góc 66% / dải ngang 70% trồng vào 300 ảnh test thật.

- **Ngưỡng chặt mua độ chính xác bằng recall crop**: ≤2 cùng nhãn 1,000 nhưng recall crop chỉ 0,02–0,06 — vô dụng cho đúng việc segment-first sinh ra để làm. Ngoại suy toàn bộ cross-split 10k×50k: ngưỡng 8 cho ~35.000 cặp, áp đảo bởi va chạm cửa sổ.
- **MAD thô sụp trước độ sáng**: bản sao sáng hơn 20 mức có MAD trung vị đúng 20,1, nên kiểm chứng MAD ≤20 giữ 0,920 crop tâm thuần nhưng chỉ 0,143 crop+sáng+nhiễu. nMAD trừ trung bình sửa đúng điểm này (sáng+nhiễu không crop: nMAD trung vị 3,1) và cắt lũ cặp 701 → 79.
- **Chi phí thật**: segment-hash 11.000 ảnh 265 giây; tìm kiếm chính xác trên 350.000 cửa sổ tốn 150,9 triệu lần tính khoảng cách (ít hơn brute force cặp cửa sổ 81 lần nhưng vẫn 152 giây) — segment-first là quét ngoại tuyến, không phải mặc định.
- Kết luận: không điểm vận hành nào ở 32×32 cho cả recall crop cao lẫn độ chính xác cao. Kiến trúc đúng: hai giai đoạn cho rò rỉ cùng khung; segment-first + nMAD làm bộ sinh ứng viên crop cho tầng kiểm chứng mạnh hơn (embedding/kiểm tra tay).

```python
from vision_dedup import segment_match_search, verify_segment_matches

result = segment_match_search(query_segments, reference_segments,
                              segment_threshold=8)
kept = verify_segment_matches(result.matches, query_image_provider,
                              reference_image_provider,
                              mad_threshold=15.0, normalize=True)
```


## v0.10 — Tầng kiểm chứng mạnh hơn: embedding DCT nhẹ thắng áp đảo

v0.9 để lại segment ≤8 + nMAD16 ≤15 ở 79 cặp / cùng nhãn 0,696. v0.10 thêm module `verify.py` — `pair_features` tính mọi tín hiệu kiểm chứng cho một cặp ứng viên (5,6 ms/cặp): hỗ trợ cửa sổ (số cặp cửa sổ khớp, miễn phí từ hash đã có), nMAD đa thang 8/16/32, MAD gradient Sobel, nMAD màu theo kênh, và **embedding DCT nhẹ**: hệ số tần số thấp 8×8 liên tục của cửa sổ thắng — đúng thông tin pHash lượng tử hoá thành bit, giữ lại độ lớn — bỏ DC, chuẩn hoá L2, so bằng khoảng cách cosine. Không model, không trọng số học.

Đo trên cùng tập con chính xác 1.000×10.000 và cùng biến đổi trồng như v0.9 (`benchmarks/bench_verify_cifar10.py`, ~8,5 phút; chi tiết ở [`docs/benchmark-results.md`](docs/benchmark-results.md) mục 9), ở recall crop trồng gộp ~0,75:

| Kiểm chứng | Cặp còn lại | Ảnh test chạm | Cùng nhãn | AUC trồng thật |
|---|---|---|---|---|
| **Embedding DCT 8×8 ≤0,045** | **21** | 16 (1,60%) | **1,000** | **0,997** |
| nMAD màu ≤13,19 | 42 | 18 (1,80%) | 0,810 | 0,982 |
| nMAD32 ≤13,04 | 49 | 20 (2,00%) | 0,796 | 0,974 |
| nMAD16 ≤12,81 (v0.9) | 55 | 23 (2,30%) | 0,745 | 0,973 |
| Hỗ trợ ≥2 cặp cửa sổ | 139 | 69 (6,90%) | 0,691 | 0,852 |

- **AND với luật v0.9**: segment ≤8 + nMAD16 ≤15 + embedding ≤0,072 giữ 95% cặp crop trồng của luật gốc, cắt 79 → **19 cặp, cùng nhãn 1,000**.
- Màu là thông tin luma vứt đi nên nMAD màu đứng thứ hai; gradient yếu nhất trong so sánh pixel; hỗ trợ cửa sổ yếu một mình (trung vị cặp trồng 3 cặp cửa sổ khớp so va chạm 1, nhưng thang thưa ở 32×32) nhưng miễn phí.
- Giới hạn: cùng nhãn vẫn là proxy, ngưỡng hiệu chuẩn trên CIFAR-10 32×32 — dataset khác hiệu chuẩn lại bằng chính benchmark này.

```python
from vision_dedup import pair_features

feats = pair_features(query_img, query_segments, match.query_window,
                      ref_img, ref_segments, match.reference_window,
                      query_channels=query_rgb,
                      reference_channels=ref_rgb)
keep = feats.nmad16 <= 15.0 and feats.embedding_distance <= 0.072
```


## v0.11 — Kiểm chứng ngay trong `scan`: từ tín hiệu đo được thành bộ lọc dùng được

v0.10 đo được embedding/nMAD tách crop thật khỏi va chạm, nhưng muốn dùng vẫn phải tự viết vòng lặp quanh `pair_features`. v0.11 đưa thẳng vào đường quét: `scan(..., verify_embedding_max=0.072, verify_nmad_max=15.0)` hoặc CLI `--verify-embedding/--verify-nmad` (chỉ `--method segment`). Ứng viên segment phải qua kiểm chứng cặp cửa sổ thắng (embedding DCT cosine và/hoặc nMAD16) mới tính là cặp gần trùng/rò rỉ/cụm; pixel chỉ đọc lười cho ảnh xuất hiện trong cặp ứng viên; cặp bị loại vẫn nằm trong báo cáo (`rejected_pairs` + bảng MD + khối `verification_filter` trong JSON) kèm số đo của chúng để kiểm toán, không biến mất lặng lẽ. Pixel đọc lại lỗi thì cặp được giữ và lỗi ghi trong entry — bộ lọc không được giấu ứng viên.

Đo đầu-cuối trên dataset tổng hợp có ground truth (`benchmarks/bench_scan_verify.py`: 40 train + 40 bản trùng trồng vào test gồm crop tâm 78%/crop góc 74%/crop+sáng+nhiễu/quang học + 40 test không liên quan, ảnh 96×96; ngưỡng CIFAR-10 v0.9/v0.10 áp nguyên vẹn; thời gian sau khi cache hash đã ấm):

| Cấu hình | Ứng viên | Giữ | Loại | Recall trồng | Dương tính giả | Rò rỉ | Thời gian |
|---|---|---|---|---|---|---|---|
| Segment ≤8 | 89 | 89 | 0 | 1,000 | 49 | 57 | 0,95 s |
| + nMAD16 ≤15 | 89 | 39 | 50 | 0,975 | **0** | 39 | 1,27 s |
| + embedding ≤0,072 | 89 | 39 | 50 | 0,975 | **0** | 39 | 1,24 s |
| + cả hai | 89 | 38 | 51 | 0,950 | **0** | 38 | 1,22 s |

- Segment ≤8 một mình ngập dương tính giả đúng như v0.8/v0.9 đã cảnh báo (49/89 cặp là va chạm cửa sổ giữa ảnh không liên quan); một bộ lọc duy nhất xóa sạch FP với giá 1/40 bản trồng, chi phí thêm ~0,3 s cho 89 ứng viên (~3,4 ms/cặp gồm đọc lại pixel).
- Phân tách số đo gần như sạch: embedding cặp trồng ≤0,0955 (kế tiếp 0,0583) so FP ≥0,0903 — chồng lấn đúng một cặp crop tâm; nMAD16 trồng ≤17,4 so FP ≥21,1, không chồng lấn. AND cả hai ngưỡng CIFAR-10 chặt hơn cần thiết ở 96×96 (recall 0,950): ngưỡng là của dataset, hiệu chuẩn lại bằng chính benchmark này trước khi dùng thật.
- `--fail-on-leakage` nay tính trên cặp đã qua kiểm chứng, nên CI không còn đỏ vì va chạm cửa sổ.

```bash
vision-dedup scan ./dataset --method segment \
    --verify-embedding 0.072 --verify-nmad 15 --fail-on-leakage
```


## v0.12 — Embedding DCT màu từng kênh: opponent chặt nhất, RGB bền sửa màu

v0.10 thắng bằng embedding DCT trên luma — nhưng luma là phép chiếu vứt màu đi trước khi kiểm chứng kịp thấy, và tín hiệu đứng thứ hai hôm đó là nMAD màu. v0.12 embed chính các kênh màu: `color_embedding` áp embedding DCT nhẹ của v0.10 cho từng mặt phẳng rồi nối lại (mỗi kênh chuẩn hoá L2 riêng, bỏ DC — nên **gain từng kênh/cân bằng trắng triệt tiêu đúng tuyệt đối**), và `opponent_channels` đổi RGB sang cơ sở opponent Y / R−G / B−(R+G)/2 để ngân sách hệ số chi một lần cho cấu trúc, một lần cho màu thay vì ba lần cho ba kênh tương quan. `pair_features` trả thêm `color_embedding_distance` + `opponent_embedding_distance`; `scan`/CLI thêm `--verify-color-embedding` và `--verify-opponent-embedding` (pixel màu đọc lười chỉ cho ảnh ứng viên, ảnh xám tự suy biến về mặt phẳng luma).

Đo trên cùng tập con chính xác 1.000×10.000 + biến đổi trồng v0.10, cộng biến đổi màu trồng mới (cân bằng trắng, bão hoà ×0,5/×1,5, bản sao mất màu, hoán kênh R/B, crop+cân bằng trắng) — `benchmarks/bench_color_embedding_cifar10.py`, ~10 phút, chi tiết ở [`docs/benchmark-results.md`](docs/benchmark-results.md) mục 11. Điểm vận hành ở recall crop trồng gộp ~0,75:

| Kiểm chứng | Ngưỡng | Cặp còn lại | Cùng nhãn | AUC trồng thật |
|---|---|---|---|---|
| **Opponent Y/R−G/B−Y** | ≤0,052 | **10** | **1,000** | **1,000** |
| RGB từng kênh | ≤0,045 | 20 | 1,000 | 0,999 |
| Luma (v0.10) | ≤0,045 | 21 | 1,000 | 0,997 |
| nMAD màu | ≤13,19 | 42 | 0,810 | 0,982 |

- **Opponent là bộ kiểm chứng chặt nhất từng đo**: AND với luật v0.9 (segment ≤8 + nMAD16 ≤15) giữ 95% crop trồng của luật gốc mà cắt 79 → **12 cặp cùng nhãn 1,000** (embedding luma: 19 cặp). Nhưng mặt phẳng chroma chuẩn hoá riêng cũng khuếch đại mọi sửa màu: recall bản trồng cân bằng trắng chỉ **0,263**, mất màu/hoán kênh **0,007**, crop+cân bằng trắng 0,083, crop+sáng+nhiễu 0,480 (nhiễu cộng dồn trong hiệu hai kênh). Opponent trả lời câu hỏi "có phải *đúng bản màu này* không", không phải "có phải cùng ảnh không".
- **RGB từng kênh là bản cân bằng**: AUC 0,999, cân bằng trắng recall 0,997 (bất biến gain đúng như thiết kế), bão hoà 0,94–0,97; vẫn thấy sửa màu mà luma mù (mất màu 0,673, hoán kênh 0,467 — so luma 1,000/0,953). Trọng số luma (0,299/0,587/0,114) mềm hơn một chút ở mọi sửa màu, AUC 0,998.
- Chọn theo định nghĩa "trùng" của dataset: rò rỉ train/test coi bản sửa màu vẫn là rò rỉ thì dùng embedding luma/RGB; kiểm chứng bản sao nguyên màu (hàng đợi duyệt tay ngắn nhất) thì opponent. Ngưỡng vẫn là của CIFAR-10 32×32, hiệu chuẩn lại theo dataset.

```bash
vision-dedup scan ./dataset --method segment --verify-color-embedding 0.045
vision-dedup scan ./dataset --method segment --verify-nmad 15 --verify-opponent-embedding 0.095
```


## v0.13 — Khối DCT nhỏ hơn + opponent nhanh hơn: chi phí kiểm chứng đo lại

Embedding kiểm chứng v0.10–v0.12 đều dùng khối DCT 8×8 (63 chiều/mặt phẳng). v0.13 cho chọn kích thước khối (`scan(..., verify_coeffs=N)`, CLI `--verify-coeffs N`, 2..32, áp dụng cho mọi kiểm chứng embedding luma/màu/opponent; báo cáo MD/JSON ghi lại N) và thêm trường rẻ 4×4 vào `pair_features` (`color_embedding4_distance`, `opponent_embedding4_distance`). Đo trên ảnh màu tổng hợp 96×96, 40 cặp trồng (crop 78%, crop+sáng+nhiễu, cân bằng trắng) vs 40 không liên quan + 40 âm tính cứng (cùng cấu trúc luma, khác tint màu) — `benchmarks/bench_coeffs_tradeoff.py`, chi tiết ở [`docs/benchmark-results.md`](docs/benchmark-results.md) mục 12:

| coeffs | chiều/mặt phẳng | AUC cứng RGB | AUC cứng opponent | opponent ms/cặp |
|---|---|---|---|---|
| 2 | 3 | 0,980 | 0,992 | 2,91 |
| 3 | 8 | **1,000** | **1,000** | 3,26 |
| 4 | 15 | **1,000** | **1,000** | 3,61 |
| 8 | 63 | 1,000 | 1,000 | 5,02 |
| 12 | 143 | 1,000 | 1,000 | 7,00 |

- Trên tổng hợp, coeffs 3–4 đã tách sạch như 8; luma trần AUC cứng 0,943 (coeffs 6) vì âm tính cứng dùng chung cấu trúc. Nhưng chi phí không giảm theo số chiều: resize cửa sổ về 32×32 chi phối, nên coeffs 4 chỉ rẻ hơn 8 khoảng 1,3–1,5× chứ không phải 4×. Ngưỡng phải hiệu chuẩn lại khi đổi coeffs, và kết luận "3–4 là đủ" cần kiểm chứng trên dữ liệu thật trước khi hạ mặc định (vẫn 8).
- **Opponent nhanh hơn ~1,9× mà khoảng cách giống hệt**: biến đổi opponent là tổ hợp tuyến tính từng pixel, resize song tuyến cũng tuyến tính, nên hai phép hoán đổi được — `region_opponent_embedding_distance` resize cửa sổ từng kênh về 32×32 rồi mới dựng mặt phẳng opponent ở 32×32, thay vì dựng opponent toàn ảnh rồi resize (9,57 → 5,02 ms/cặp ở coeffs 8, test đối chiếu hai đường khớp 1e-9). `scan` và `pair_features` đã dùng đường nhanh.

```bash
vision-dedup scan ./dataset --method segment --verify-opponent-embedding 0.066 --verify-coeffs 4
```

## v0.14 — Hiệu chuẩn coeffs nhỏ trên CIFAR-10 thật + resize 16×16

v0.13 để ngỏ câu hỏi: coeffs 3–4 bão hoà trên tổng hợp 96×96, nhưng trên ảnh thật 32×32 thì sao, và resize cửa sổ về 16×16 thay 32×32 (chi phí chi phối) có phá chất lượng không? `benchmarks/bench_coeffs_cifar10.py` đo cả hai trên đúng tập con 1.000×10.000 + crop trồng như v0.9–v0.12 (701 cặp ứng viên segment ≤8, chi tiết ở [`docs/benchmark-results.md`](docs/benchmark-results.md) mục 13). Điểm vận hành ở recall crop trồng 0,75:

| Biến thể | AUC trồng RGB | Cặp giữ RGB | AUC trồng opponent | Cặp giữ opponent | ms/embedding opponent |
|---|---|---|---|---|---|
| coeffs 2, resize 32 | 0,964 | 70 (cùng nhãn 0,814) | 0,987 | 23 (0,870) | 1,45 |
| coeffs 3, resize 32 | 0,997 | 31 (1,000) | 0,999 | 9 (1,000) | 1,50 |
| coeffs 4, resize 32 | **0,999** | 22 (1,000) | **0,999** | 11 (1,000) | 1,62 |
| coeffs 8, resize 32 (mặc định cũ) | 0,999 | 20 (1,000) | 1,000 | 10 (1,000) | 2,40 |
| coeffs 4, resize 16 | **0,999** | 22 (1,000) | **0,999** | 10 (1,000) | **0,55** |
| coeffs 8, resize 16 | 0,998 | 22 (1,000) | 0,999 | 10 (1,000) | 0,88 |

- **Coeffs 4 là đủ trên dữ liệu thật, coeffs 2 thì không**: AUC và điểm vận hành của coeffs 4 ngang coeffs 8 ở cả luma/RGB/opponent (AND với luật v0.9: RGB 18 cặp, opponent 11 cặp, đều cùng nhãn 1,000), trong khi coeffs 2 sụp (luma AUC 0,939, 96 cặp cùng nhãn 0,729). Coeffs 3 dùng được cho opponent (9 cặp) nhưng RGB/luma bắt đầu lỏng (31/36 cặp).
- **Resize 16×16 giữ nguyên chất lượng, rẻ ~2,9×**: coeffs 4/size 16 cho AUC, số cặp và ngưỡng gần như trùng coeffs 4/size 32 (ngưỡng RGB 0,024 cả hai, opponent 0,026 so 0,027) với chi phí embedding 0,48 so 1,33 ms (RGB), 0,55 so 1,62 ms (opponent). Ngay cả coeffs 8/size 16 cũng ngang coeffs 8/size 32 mà rẻ 2,7×. Tham số mới: `scan(..., verify_size=N)`, CLI `--verify-size N` (coeffs..64), và `size=` trên mọi hàm embedding trong `vision_dedup.verify`; báo cáo MD/JSON ghi lại size.
- **Mặc định vẫn coeffs 8 / size 32** để ngưỡng đã hiệu chuẩn không đổi nghĩa; cấu hình khuyến nghị cho quét lớn là coeffs 4 + size 16 với ngưỡng riêng (CIFAR-10: RGB ≤0,024, opponent ≤0,026 ở recall crop trồng 0,75; AND nMAD16 ≤15 giữ 95% crop trồng: RGB ≤0,044, opponent ≤0,057). Đánh đổi còn lại: opponent coeffs nhỏ phạt sửa màu nặng hơn nữa (cân bằng trắng recall 0,143 ở coeffs 4 so 0,263 ở coeffs 8) — sửa màu vẫn là trùng thì dùng RGB.

```bash
vision-dedup scan ./dataset --method segment --verify-color-embedding 0.024 --verify-coeffs 4 --verify-size 16
vision-dedup scan ./dataset --method segment --verify-nmad 15 --verify-opponent-embedding 0.057 --verify-coeffs 4 --verify-size 16
```


## v0.15 — Hàng đợi duyệt tay: crop cửa sổ thắng cạnh nhau

Báo cáo điểm số không đủ để người duyệt ra verdict: phải thấy hai ảnh, đúng vùng đã khớp, theo thứ tự đáng xem trước. `--review-dir DIR` xuất một thư mục tự chứa: `index.html` (crop của cặp cửa sổ *giải thích* — cặp evidence trail suy luận quan hệ từ đó, nên bản crop hiện vùng chung chứ không phải hai khung khác nhau — đặt cạnh nhau kèm khoảng cách/split/quan hệ/số kiểm chứng), `review.csv` (một dòng một cặp, cột `decision`/`notes` để trống cho người duyệt điền), `review.json` và `crops/NNNN_a.bmp`/`NNNN_b.bmp` (BMP 24-bit ghi bằng thư viện chuẩn, không cần Pillow để ghi, mọi trình duyệt đều hiện; resize vừa hộp 192px giữ tỉ lệ, không phóng to). Crop không đọc lại được thì cặp vẫn ở trong hàng đợi kèm `crop_error` — thumbnail thiếu không được giấu ứng viên.

Ba thứ tự, vì ba câu hỏi khác nhau: `rrf` (mặc định từ v0.22) — nhóm ưu tiên cứng như `risk` nhưng trong nhóm xếp bằng gộp hạng RRF mọi tín hiệu kiểm chứng có mặt; `risk` — rò rỉ chắc chắn trước (cặp giữ cross-split → giữ cùng split → bị loại cross-split → bị loại cùng split, trong nhóm khoảng cách nhỏ trước); `uncertainty` — cặp sát ngưỡng Hamming/cut-off kiểm chứng trước, nơi verdict tự động kém tin nhất. Cặp bị bộ lọc kiểm chứng loại chỉ vào hàng đợi khi `--review-include-rejected` (kiểm toán âm tính giả của bộ lọc), `--review-limit N` cắt đầu hàng đợi.

Đo trên ground truth tổng hợp v0.11 (40 train + 40 trồng + 40 không liên quan, segment ≤8 + embedding ≤0,072: 89 ứng viên → 39 giữ, 50 loại; `benchmarks/bench_review_queue.py`):

| Thứ tự | Kèm cặp bị loại | Hàng đợi | Recall trồng @10/@20/@40 | Dương tính giả đầu tiên |
|---|---|---|---|---|
| risk | không | 39 | 0,250 / 0,500 / 0,975 | — (không có) |
| risk | có | 89 | 0,250 / 0,500 / **1,000** | hạng 41 |
| uncertainty | không | 39 | 0,250 / 0,500 / 0,975 | — (không có) |
| uncertainty | có | 89 | 0,025 / 0,025 / 0,025 | hạng 1 |

- **Risk là thứ tự tìm rò rỉ**: kể cả khi kèm 50 cặp bị loại, cả 40 cặp trồng (39 giữ + 1 bị bộ lọc loại oan) nằm trong 40 hạng đầu, dương tính giả đầu tiên ở hạng 41 — người duyệt xem 40 cặp đầu là xác nhận xong toàn bộ rò rỉ trồng.
- **Uncertainty kèm cặp bị loại là thứ tự kiểm toán bộ lọc, không phải tìm rò rỉ**: đầu hàng đợi ngập dương tính giả sát ngưỡng (recall trồng @40 chỉ 0,025) — đúng bản chất của nó: những cặp đó là nơi cut-off embedding quyết định thay người, xem chúng để hiệu chuẩn lại ngưỡng, đừng xem để tìm trùng lặp. Chỉ cặp đã giữ thì hai thứ tự cho cùng recall ở đây vì hàng đợi không còn dương tính giả.
- Chi phí xuất: 89 cặp, 178 crop, ~3,1 MB (BMP không nén, ảnh gốc 96×96), 2,08 giây (~23 ms/cặp) — rẻ đủ để sinh lại mỗi lần quét; dataset ảnh lớn nên hạ `crop_box` qua API nếu dung lượng là vấn đề.

```bash
vision-dedup scan ./dataset --method segment --verify-embedding 0.072 \
    --review-dir review/                 # rrf mặc định, chỉ cặp đã giữ
vision-dedup scan ./dataset --method segment --verify-embedding 0.072 \
    --review-dir review-audit/ --review-order uncertainty \
    --review-include-rejected            # kiểm toán bộ lọc
# mở review/index.html, điền verdict vào review/review.csv
```


## v0.16 — Đọc lại verdict: hiệu chuẩn ngưỡng từ nhãn duyệt tay

v0.15 xuất hàng đợi với cột `decision` trống; v0.16 khép vòng. Người duyệt điền `duplicate` / `not_duplicate` / `unsure` (vài alias hiển nhiên được chấp nhận, gõ sai là lỗi chứ không lặng lẽ thành nhãn âm), rồi:

```bash
vision-dedup review-calibrate review/review.csv --current-embedding 0.072
vision-dedup review-calibrate review/review.json --format json
```

Báo cáo gồm: confusion của bộ lọc tự động trên tập đã nhãn (precision/recall của cặp giữ), và cho từng tín hiệu (khoảng cách Hamming, embedding, nMAD16, embedding màu/opponent — `review.csv` nay xuất đủ các cột này) AUC, cut-off tối ưu Youden và F1, cut-off nhỏ nhất đạt recall 0,90/0,95/1,00, cùng điểm vận hành của ngưỡng hiện tại chấm trên chính nhãn đó — gợi ý in sẵn dạng cờ CLI cho lần quét sau. `unsure`/chưa nhãn được đếm nhưng loại khỏi mọi tỉ lệ; cặp trùng lặp trong file là lỗi.

Điểm quan trọng nhất là cảnh báo thiên lệch, đo trên ground truth tổng hợp v0.11/v0.15 (89 ứng viên, 40 trồng; `benchmarks/bench_verdict_calibration.py`, ~9 giây):

| Ngân sách duyệt | Nhãn trùng/không | Bộ lọc P/R trên nhãn | Embedding AUC | Youden embedding |
|---|---|---|---|---|
| Kiểm toán toàn bộ 89 | 40/49 | 1,000 / 0,975 | ~1,000 | ≤0,0955 (P 0,976, R 1,000) |
| Risk top-40 | **40/0** | 1,000 / 0,975 | — (một lớp) | — |
| Uncertainty top-40 | **1/39** | 1,000 / 1,000 | 1,000 | ≤0,0583 (lớp thiểu số 1) |
| Chỉ cặp giữ (39) | 39/0 | 1,000 / 1,000 | — (một lớp) | — |
| Phân tầng 20 risk + 20 uncertainty | 21/19 | 1,000 / 1,000 | 1,000 | ≤0,0583 |
| Toàn bộ + lật nhãn 5% / 10% | 40/49, 37/52 | 0,949/0,925, 0,795/0,838 | 0,936 / 0,816 | ≤0,0955 (không đổi) |

- **Thứ tự duyệt quyết định việc hiệu chuẩn có làm được không**: risk top-40 hoàn hảo để *xác nhận rò rỉ* nhưng toàn nhãn trùng — không ước lượng được cut-off nào; uncertainty top-40 ngược lại gần toàn nhãn âm. Công cụ cảnh báo rõ cả hai (một lớp / lớp thiểu số <5 / chỉ phủ cặp giữ) thay vì in ngưỡng giả chính xác.
- **Ngân sách phân tầng 20+20 nhãn được cả hai lớp** (21/19) với cùng 40 verdict — nhưng cut-off Youden 0,0583 vẫn thấp hơn kiểm toán toàn bộ 0,0955 vì cặp trồng khó nhất (embedding 0,0955, chính cặp bị bộ lọc loại oan) không vào mẫu: mẫu phân tầng ước lượng được hướng chỉnh, đuôi phân phối vẫn cần kiểm toán cặp bị loại.
- **Lỗi người duyệt làm AUC sụp nhưng cut-off đứng yên**: lật ngẫu nhiên 5%/10% nhãn kéo AUC embedding 1,000 → 0,936/0,816 và precision đo được xuống 0,949/0,795, nhưng Youden vẫn ≤0,0955 — cut-off tối ưu bền hơn điểm số tóm tắt, miễn nhãn sai không hệ thống.
- Ngưỡng hiện tại ≤0,072 trên kiểm toán toàn bộ: P 1,000 / R 0,975; nới tới Youden 0,0955 mua recall 1,000 giá 1 dương tính giả (P 0,976) — đúng đánh đổi người vận hành cần thấy, nay tính từ nhãn của chính dataset thay vì ngưỡng mượn từ CIFAR-10.


## v0.17 — Kế hoạch làm sạch dataset từ verdict

Hiệu chuẩn ngưỡng (v0.16) trả lời "quét lần sau dùng ngưỡng nào"; câu hỏi vận hành còn lại là "**loại file nào?**". `cleanup-plan` đọc cùng file verdict đã điền và xuất kế hoạch giữ/loại/xem lại — chỉ xuất danh sách, không bao giờ tự xóa:

```bash
vision-dedup cleanup-plan review/review.csv --out-dir plan/
vision-dedup cleanup-plan review/review.csv --out-dir plan/ --include-kept  # tin cả cặp kept chưa duyệt
# plan/cleanup.csv  một dòng mỗi file: action/split/cụm/giữ-thay-bằng/confirmed/lý do
# plan/cleanup.json kế hoạch đầy đủ kèm cạnh bằng chứng
# plan/cleanup.md   bản đọc cho người
# plan/remove.txt   mỗi dòng một đường dẫn (chỉ loại đã duyệt tay; --include-unconfirmed mới thêm phần chưa duyệt)
```

Chính sách, cố ý bảo thủ:

- Chỉ cặp người duyệt ghi `duplicate` mới tạo cạnh loại mặc định. `--include-kept` tin thêm cặp bộ lọc giữ mà chưa ai duyệt, nhưng đánh dấu `unconfirmed` và không đưa vào `remove.txt` trừ khi thêm `--include-unconfirmed`.
- Cạnh trùng tạo **cụm bắc cầu** (A~B, B~C thì A/B/C một cụm dù A~C chưa ai xem); mỗi cụm giữ đúng một đại diện — ưu tiên split `--keep-split` (mặc định `train`: sửa rò rỉ bằng cách loại bản val/test, không loại bản huấn luyện), rồi bậc trùng cao, rồi thứ tự từ điển để kế hoạch xác định.
- Verdict `not_duplicate` nằm **trong** một cụm duplicate là xung đột bắc cầu — nhãn không thể cùng đúng — nên cả cụm hạ xuống `review`, không đề xuất loại file nào trong cụm.
- Cặp `unsure`/chưa nhãn ngoài cụm trùng vào danh sách cặp cần xem lại, không bao giờ thành đề xuất loại.

Đo trên ground truth tổng hợp v0.11/v0.15 (`benchmarks/bench_cleanup_plan.py`, ~8 giây):

| Kịch bản | Cụm | Đề xuất loại | Precision loại | Rò rỉ còn lại | File train bị loại |
|---|---|---|---|---|---|
| Kiểm toán toàn bộ 89 nhãn | 40 | 40 (đã duyệt) | 1,000 | 0/40 | 0 |
| Chỉ nhãn cặp giữ (39) | 39 | 39 | 1,000 | 1/40 (cặp bộ lọc loại oan) | 0 |
| Risk top-40 nhãn | 40 | 40 | 1,000 | 0/40 | 0 |
| Không nhãn + `--include-kept` | 39 | 39 (chưa duyệt) | 1,000 | 1/40 | 0 |
| Toàn bộ + lật nhãn 5% | 36 | 40 | 0,950 | 2/40 | 2 |
| Toàn bộ, `--keep-split test` (sai chính sách) | 40 | 40 | 0,000 | 40/40 | **40** |
| Chuỗi xung đột A~B, B~C, A≁C | 1 (xung đột) | 0 | — | — | 0 (3 file xem lại) |

- **Kế hoạch đúng phía của rò rỉ**: giữ đại diện train loại đúng 40 bản test trồng, không đụng file train nào; đảo chính sách giữ test thì loại sạch 40 bản gốc train và rò rỉ còn nguyên — lựa chọn đại diện không phải chi tiết trình bày, nó là quyết định sửa dataset.
- **Ngân sách duyệt quyết định phần rò rỉ còn sót**: nhãn chỉ-cặp-giữ không bao giờ thấy cặp trồng bị bộ lọc loại oan nên kế hoạch để sót đúng 1/40; risk top-40 (gồm cả cặp bị loại) sửa hết. Muốn kế hoạch sạch hoàn toàn phải duyệt cả vùng bị loại, không chỉ vùng giữ.
- **Lỗi nhãn đi thẳng vào danh sách loại**: lật 5% verdict kéo precision loại xuống 0,950 và loại oan 2 file train (cặp dương tính giả bị lật thành duplicate nối vào cụm thật) — khác cut-off hiệu chuẩn ở v0.16 vốn đứng yên trước cùng mức lật nhãn. Đây là lý do `remove.txt` mặc định chỉ chứa loại đã duyệt tay và xung đột nhãn chặn cả cụm thay vì đoán.


## v0.18 — Quét bán kính kế hoạch làm sạch trên CIFAR-10 thật: vách percolation

Kế hoạch v0.17 đo trên ground truth tổng hợp, nơi verdict là nhãn người duyệt. Câu hỏi vận hành còn lại: nếu "verdict" đến thẳng từ một lần quét hash trên dataset thật — không ai duyệt — thì kế hoạch loại bao nhiêu, và ở bán kính nào cụm bắc cầu **percolate** thành cụm khổng lồ giữ một đại diện rồi đề xuất loại hàng nghìn file không liên quan?

`vision_dedup.cleanup.sweep_cleanup_plans(items, radii)` dựng một kế hoạch cho mỗi bán kính (item mang `distance`; item không có distance — verdict người duyệt — tham gia mọi bán kính), trả summary kèm `remove_by_split`/`review_by_split` và `largest_component` (trường mới trong summary v0.18, cùng sửa gom cạnh theo gốc cụm một lần thay vì quét mọi cạnh cho mỗi cụm — O(cụm × cạnh) là thứ vỡ đầu tiên khi kế hoạch dựng từ quét toàn dataset).

Đo trên CIFAR-10 thật (`benchmarks/bench_cleanup_cifar10.py`, ~288 giây): pHash đủ 60.000 ảnh, mọi cặp trong/cross split ở khoảng cách ≤12 qua multi-index chính xác (24.787 cặp, 6.917 cross-split — khớp v0.8), quét bán kính 0/2/4/6/8/10/12 dưới ba chính sách verdict bao quanh thực tế vận hành. Nhãn là proxy, không phải ground truth: cặp cùng nhãn chưa chắc trùng, cặp khác nhãn ở khoảng cách 2 gần như chắc chắn trùng (nhãn sai/ảnh mơ hồ). Điểm cần nhìn là hình dạng đường quét.

| Chính sách | r | Cặp | Cụm | Cụm lớn nhất | Loại test | Loại train | Review |
|---|---|---|---|---|---|---|---|
| trust-hash | 6 | 887 | 579 | 28 | 207 (2,07%) | 535 | 0 |
| trust-hash | 8 | 1.887 | 1.001 | 74 | 389 (3,89%) | 1.067 | 0 |
| trust-hash | 10 | 5.570 | 2.090 | **1.003** | 1.038 (10,38%) | 3.251 | 0 |
| trust-hash | 12 | 24.787 | 3.978 | **10.946** | 3.460 (34,60%) | 13.590 | 0 |
| same-label | 8 | 1.670 | 887 | 74 | 342 (3,42%) | 928 | 0 |
| same-label | 10 | 3.896 | 1.521 | 167 | 695 (6,95%) | 2.160 | 0 |
| same-label | 12 | 11.578 | 2.709 | **1.089** | 1.658 (16,58%) | 5.951 | 0 |
| conflict | 8–12 | như trust-hash | như same-label | như same-label | như same-label | như same-label | **0** |

- **Vách percolation nằm giữa r=8 và r=10 nếu tin hash nguyên vẹn**: cụm lớn nhất nhảy 74 → 1.003 file (r=12: 10.946 file, 18% dataset, kế hoạch loại 17.050 file = 28% dataset sau một đại diện mỗi cụm). Số loại không tăng trơn theo bán kính — nó nhảy bậc khi các cụm nối nhau thành cụm khổng lồ. Đây là lý do không bao giờ tin `remove.txt` ở một bán kính chưa quét: cùng một pipeline, r=8 loại 3,89% test (gần mốc 3,3% Barz & Denzler kiểm chứng tay), r=12 loại 34,60%.
- **Lọc cùng nhãn dời vách đi một bậc bán kính, không xóa vách**: same-label ở r=8 loại 3,42% test, r=10 cụm lớn nhất mới 167 (so 1.003), nhưng r=12 vẫn percolate (cụm 1.089, loại 16,58% test). Bộ lọc rẻ mua thêm đúng một bậc an toàn; muốn đi xa hơn phải kiểm chứng thật (embedding v0.10–v0.14) hoặc duyệt tay (v0.15), không phải nới bán kính.
- **Xung đột nhãn không bao giờ kích hoạt với proxy theo nhãn** — và đó là bài học: cụm dựng từ cạnh cùng-nhãn thì thuần một nhãn theo cấu trúc, nên cặp khác-nhãn không bao giờ nằm trong một cụm để mà xung đột; chính sách conflict cho kết quả giống hệt same-label ở mọi bán kính, review = 0. Cơ chế hạ cụm xuống review của v0.17 chỉ có tác dụng với verdict người duyệt thật, nơi một cặp bị ghi `not_duplicate` có thể nối hai đầu của một chuỗi duplicate — đừng kỳ vọng nó cứu một kế hoạch dựng tự động từ nhãn/hash.
- Ngay cả ở bán kính "đúng" r=8, kế hoạch loại 928–1.067 file train (trùng nội bộ train + chuỗi bắc cầu) — làm sạch rò rỉ và làm sạch trùng nội bộ là hai quyết định khác nhau; kế hoạch gộp cả hai, người vận hành phải đọc `remove_by_split` trước khi áp dụng.

## v0.19 — Quét kế hoạch theo ngưỡng embedding: vách percolation dời đi bao xa?

Bán kính hash v0.18 là cầu thang thô (khoảng cách pHash trên CIFAR-10 toàn số chẵn) và xếp hạng cặp kém: hai cặp cùng khoảng cách 10 có thể là một bản gần trùng và một va chạm ngẫu nhiên, bán kính nhận cả hai hoặc không nhận cặp nào. v0.19 tổng quát hóa quét thành `sweep_cleanup_plans_by_threshold(items, thresholds, score_key=...)` — quét theo bất kỳ điểm liên tục nào item mang theo (`opponent_embedding_distance`, `nmad16`, …; cặp không có điểm, tức verdict người duyệt, tham gia mọi ngưỡng; điểm dạng chuỗi bị từ chối thay vì so sánh sai lặng lẽ) — kèm `percolation_cliff(rows)` tìm bước nhảy cụm-lớn-nhất theo tỉ lệ (percolation là nhân, không phải cộng: 74 → 1.003 là sự kiện, 1.003 → 10.946 chỉ là thêm của cùng một chế độ). CLI: `vision-dedup cleanup-plan review.csv --sweep-score opponent_embedding_distance --sweep-thresholds 0.01,0.02,0.05` in bảng quét + vách, không ghi `remove.txt` — quét để chọn ngưỡng trước, chạy lại không quét để xuất kế hoạch.

Đo trên CIFAR-10 thật (`benchmarks/bench_cleanup_embedding_cifar10.py`, ~325 giây): cùng tập ứng viên v0.18 (mọi cặp pHash ≤12, 24.787 cặp, 21.028 ảnh liên quan), chấm lại bằng khoảng cách embedding opponent coeffs=4/size=16 khung đầy đủ (cấu hình rẻ v0.14 hiệu chuẩn, cut-off khuyến nghị ≤0,026), quét ngưỡng 0,005–0,5 dưới cùng ba chính sách. Giới hạn cấu trúc: ứng viên vẫn do hash sinh, cặp hash không đề xuất (crop cứng v0.8/v0.9) vẫn vô hình ở mọi ngưỡng embedding.

| Ngưỡng | Cặp | Cùng nhãn | Cụm lớn nhất (trust) | Loại test (trust) | Loại test (same-label) |
|---|---|---|---|---|---|
| 0,026 | 617 | **1,000** | 8 | 176 (1,76%) | 176 (1,76%) |
| 0,05 | 1.096 | 0,999 | 26 | 275 (2,75%) | 275 (2,75%) |
| 0,075 | 1.497 | 0,994 | 51 | 331 (3,31%) | 329 (3,29%) |
| 0,10 | 1.881 | 0,986 | 70 | 392 (3,92%) | 385 (3,85%) |
| 0,20 | 3.151 | 0,933 | 82 | 614 (6,14%) | 565 (5,65%) |
| 0,30 | 4.524 | 0,856 | 166 | 852 (8,52%) | 694 (6,94%) |
| 0,50 | 8.366 | 0,716 | **2.370** | 1.463 (14,63%) | 1.002 (10,02%) |

- **Thứ tự embedding sạch hơn hẳn thứ tự bán kính**: mọi cặp embedding ≤0,035 (823 cặp) đều cùng nhãn 1,000, ≤0,05 vẫn 0,999 — trong khi bán kính r≤8 đã 0,895 và r≤10 tụt 0,686. Điểm liên tục xếp cặp trùng thật lên trước va chạm; cầu thang Hamming trộn chúng.
- **Vách percolation không biến mất, nó dời ra xa**: trust-embedding giữ cụm lớn nhất ≤82 tới ngưỡng 0,20 (3.151 cặp, loại 6,14% test) và chỉ nhảy 166 → 2.370 (×14,28) giữa 0,30 và 0,50 — so với trust-hash nhảy 74 → 1.003 ngay giữa r=8 (1.887 cặp) và r=10. Cùng một dataset, cùng tập ứng viên: đổi trục quét từ bán kính sang embedding mua thêm một vùng vận hành rộng mà kế hoạch vẫn ở chế độ cụm nhỏ. Nhưng ngưỡng đủ lỏng thì cụm khổng lồ vẫn đến, nên quét-trước-khi-tin vẫn là quy tắc, không phải tùy chọn.
- **Cut-off v0.14 (0,026) bảo thủ cho khung đầy đủ**: loại 1,76% test, khoảng một nửa mốc 3,3% Barz & Denzler; ngưỡng 0,075 cho loại test 3,31% với cặp cùng nhãn 0,994 và cụm lớn nhất 51. Ngưỡng hiệu chuẩn trên cặp cửa sổ crop trồng (v0.14) không chuyển nguyên sang trùng khung đầy đủ — mỗi hình học cặp một hiệu chuẩn.
- Conflict lại trùng hệt same-label ở mọi ngưỡng (review = 0), xác nhận lại bài học v0.18: proxy theo nhãn không bao giờ tự xung đột; cơ chế hạ cụm xuống review chỉ sống với verdict người duyệt thật.

## v0.20 — Hàng đợi vùng bẩn trên CIFAR-10 thật: thứ tự nào đáng ngân sách duyệt tay?

Thứ tự hàng đợi v0.15 và hiệu chuẩn v0.16 đều đo nơi hàng đợi đã sạch (tổng hợp, cặp giữ không còn dương tính giả) — ở đó thứ tự nào hợp lý cũng trông hoàn hảo. Vùng bẩn thật là ứng viên segment ≤8 **chưa kiểm chứng**: trên tập con chính xác 1.000×10.000 của v0.9 đó là 701 cặp cùng nhãn 0,455. v0.20 thêm module `vision_dedup.ranking` (`precision_recall_at_k`, `average_precision`, `budget_for_recall`, `calibration_bins` theo mốc cố định hoặc bin đều số lượng, `evaluate_rankings` so mọi tín hiệu xếp hạng cạnh nhau, điểm thiếu đếm riêng không nuốt lặng) và CLI `vision-dedup review-rank review.csv` chấm lại thứ tự trên verdict người duyệt thật (P@k/R@k/AP từng tín hiệu + hiệu chuẩn theo bin). Benchmark `benchmarks/bench_dirty_queue_cifar10.py` (~439 giây) dựng lại đúng tập ứng viên đó — tái lập 701 cặp, 319 cùng nhãn — chấm mỗi cặp bằng mọi tín hiệu hàng đợi có thể xếp theo. Nhãn là proxy cùng lớp, không phải ground truth trùng: số dưới đây là "thứ tự nào đưa cặp cùng nhãn lên trước", bản thay thế đo được cho tới khi có người gắn nhãn thật cho hàng đợi này.

| Thứ tự | AP | P@40/R@40 | P@80/R@80 | Ngân sách R50 | Ngân sách R90 |
|---|---|---|---|---|---|
| embedding luma c4/s16 | **0,681** | **0,950/0,119** | **0,850/0,213** | 263 | **575** |
| embedding opponent c4/s16 | 0,640 | 0,850/0,107 | 0,825/0,207 | 262 | 618 |
| second-best window | 0,637 | 0,850/0,107 | 0,762/0,191 | 265 | 597 |
| window support | 0,627 | 0,825/0,103 | 0,750/0,188 | 262 | 611 |
| segment → opponent (risk v0.15) | 0,628 | 0,875/0,110 | 0,688/0,172 | 263 | 617 |
| segment distance | 0,605 | 0,825/0,103 | 0,713/0,179 | 295 | 619 |
| nMAD16 | 0,598 | 0,825/0,103 | 0,700/0,175 | 283 | 597 |
| global pHash distance | 0,589 | 0,825/0,103 | 0,738/0,185 | 312 | 618 |
| uncertainty (segment giảm dần) | 0,538 | 0,800/0,100 | 0,600/0,150 | 336 | 660 |
| ngẫu nhiên (200 lần trộn) | 0,459 | 0,448/— | — | — | — |

- **Embedding luma thắng opponent trên nhãn proxy — ngược thứ hạng khi tách crop trồng**: ở v0.10–v0.14 opponent chặt nhất cho cặp trùng thật, nhưng cặp *cùng lớp* (phần lớn không phải bản trùng) giống nhau ở cấu trúc sáng hơn là ở màu, nên luma AP 0,681 so opponent 0,640, P@40 0,950 so 0,850. Tín hiệu "tốt nhất" phụ thuộc định nghĩa nhãn đang xếp hạng theo; đừng chuyển thứ hạng tín hiệu giữa hai bài toán.
- **Thứ tự chỉ cứu phần đầu hàng đợi**: ngay thứ tự tốt nhất cũng cần duyệt 263/701 cặp để chạm 50% cặp cùng nhãn và 575/701 (82%) để chạm 90%. Nguyên nhân nằm ở hiệu chuẩn: 600/701 cặp nằm ở đúng segment = 8 (cùng nhãn 0,422, gần tỉ lệ nền 0,455) — khối hoà điểm khổng lồ mà không thứ tự nào tách được bằng khoảng cách Hamming (chỉ 5 giá trị phân biệt). Cầu thang segment đơn điệu thật (0/2: 1,000; 4: 0,750; 6: 0,569; 8: 0,422) nhưng 86% hàng đợi dồn ở bậc cuối.
- **Embedding là tín hiệu phần đầu, không phải thước đo toàn hàng đợi**: opponent ≤0,075 cho 22 cặp cùng nhãn 1,000 và decile đầu (≤0,248) đạt 0,859, nhưng các decile sau phẳng 0,26–0,53 không đơn điệu — ngoài phần đầu, điểm embedding gần như không còn nói gì về cùng nhãn. nMAD16 đơn điệu đều hơn (0–10: 0,773 → >40: 0,309) nhưng AP thấp hơn. Hệ quả vận hành: duyệt tay theo embedding cho ngân sách nhỏ; muốn bao phủ đuôi phải lọc bằng ngưỡng (v0.11) hoặc chấp nhận duyệt gần hết.
- **Hiệu chuẩn cut-off từ mẫu duyệt vẫn thiên lệch ở vùng bẩn, và lệch cả hai phía**: Youden opponent trên toàn hàng đợi (proxy) là ≤0,550; mẫu top-40 theo opponent cho ≤0,088 (nhãn 34/6 — vùng bẩn không một lớp như tổng hợp v0.16, nhưng vẫn hụt đuôi), top-40 segment ≤0,242, phân tầng theo decile điểm ≤0,806, ngẫu nhiên 50 seed trung vị ≤0,539 nhưng khoảng 0,163–1,107. Mẫu chọn theo chính điểm đang hiệu chuẩn thì cut-off suy ra không đại diện, dù chọn kiểu risk hay phân tầng; mẫu ngẫu nhiên đúng trung vị nhưng phương sai lớn ở ngân sách 40–80. Và cut-off proxy 0,550 không phải ngưỡng trùng (cut-off trùng thật v0.14 là 0,026) — hiệu chuẩn trên nhãn proxy trả lời câu hỏi khác.

## v0.21 — Gộp tín hiệu thành một thứ tự: học trọng số có thắng gộp không học?

v0.20 xếp hàng đợi vùng bẩn theo từng tín hiệu riêng lẻ và không tín hiệu nào thắng khắp nơi (luma thắng phần đầu, nMAD đơn điệu hơn ở đuôi, segment là cầu thang 5 bậc). v0.21 gộp chúng thành **một thứ tự duy nhất**: điểm gộp là trung bình có trọng số của *rank-percentile* từng tín hiệu (0 tốt nhất, 1 tệ nhất, hoà lấy hạng trung bình — thang thô Hamming/embedding/support không so trực tiếp được), trọng số nằm trên simplex (không âm, tổng 1: tín hiệu được phép bị bỏ qua, không được đảo chiều — đảo chiều nghĩa là chiều tín hiệu khai báo sai, đó là phát hiện phải báo, không phải trọng số để giấu). Trọng số học bằng logistic loss + Adam tự cài, prior kéo về trọng số đều; chất lượng báo **out-of-fold** (5 fold phân tầng, trọng số + phân phối percentile tham chiếu chỉ học trên phần train của fold) vì trọng số học và chấm trên cùng nhãn thì tự khen. Baseline không học: gộp đều (Borda), reciprocal-rank fusion (RRF), tín hiệu đơn tốt nhất (lạc quan do chọn lựa, ghi rõ). CLI: `vision-dedup review-rank review.csv --fuse` học lại trọng số trên verdict thật (không gộp `queue_rank` — hàng đợi không tự chấm bài của mình). Benchmark `benchmarks/bench_fusion_cifar10.py` (~553 giây) dựng lại đúng hàng đợi 701 cặp của v0.20, nhãn vẫn là proxy cùng lớp.

| Bộ tín hiệu | Gộp học trọng số (OOF) AP/P@40 | Borda đều AP | RRF AP/P@40 | Đơn tốt nhất AP |
|---|---|---|---|---|
| luma + opponent | 0,681 / **1,000** | 0,678 | **0,695** / 1,000 | 0,681 (luma) |
| luma + opponent + second-best | 0,698 / 0,875 | 0,699 | **0,716** / 0,975 | 0,681 |
| tín hiệu review.csv (segment, luma, opponent, nMAD) | 0,681 / 0,875 | 0,682 | **0,700** / 0,875 | 0,681 |
| cả bảy tín hiệu | 0,695 / 0,875 | 0,694 | 0,702 / 0,900 | 0,681 |

- **Gộp thắng tín hiệu đơn, học trọng số thì không thắng gộp không học**: mọi bộ tín hiệu, RRF (không học gì) đều trên trọng số học out-of-fold; Borda đều ngang ngửa trọng số học (0,694 so 0,695 ở cả bảy). Trọng số học được cũng gần đều (luma 0,181 cao nhất, global 0,115 thấp nhất, đều là 0,143) và bỏ prior (prior=0, trọng số tản 0,024–0,278) OOF AP vẫn 0,694 — tín hiệu quá tương quan và quá "trung bình đều" trên nhãn proxy để việc học trọng số kiếm được gì. RRF thắng vì nó nhấn hạng đầu phi tuyến (1/(60+rank)): ở hàng đợi mà chỉ phần đầu có tín hiệu (v0.20), nhấn đầu đúng là thứ cần.
- **Phần đầu sạch hẳn khi gộp đúng cặp**: luma+opponent cho P@40 = 1,000 (40/40 cùng nhãn) so luma đơn 0,950; thêm second-best RRF đạt AP 0,716, P@40 0,975, ngân sách R50 227 (đơn tốt nhất 263). Nhưng đuôi vẫn không cứu được: ngân sách R90 tốt nhất 554–575/701 tùy bộ — gộp cải thiện thứ tự, không tạo thông tin ở khối hoà segment=8.
- **Đường cong học phẳng**: gắn nhãn mẫu phân tầng 40/80/160/320 cặp rồi xếp phần còn lại, trọng số học không thắng Borda ở bất kỳ ngân sách nào (trung vị AP 0,689–0,694 so Borda 0,691–0,697, 5 seed). Với verdict thật, nếu định nghĩa "trùng" làm một tín hiệu vượt trội hẳn (như opponent với crop trồng v0.10–v0.14), trọng số học mới có đất diễn; trên proxy cùng lớp thì mặc định trung thực là RRF.
- **Bền vững**: trọng số theo fold dao động hẹp (luma 0,169–0,193), OOF AP theo seed chia fold 0,692–0,695 (10 seed), lật nhãn 5–10% rồi học lại trọng số vẫn cho AP trên nhãn thật 0,698 — lỗi duyệt ngẫu nhiên không phá thứ tự gộp, cùng bài học với cut-off v0.16. Khoảng tự khen in-sample so OOF chỉ ~0,001–0,003 AP ở cỡ hàng đợi này, nhưng vẫn báo OOF làm số trích dẫn.


## v0.22 — RRF thành thứ tự mặc định của hàng đợi duyệt

v0.21 kết luận "mặc định trung thực là RRF" nhưng mặc định thật của `--review-order` vẫn là `risk`. v0.22 đổi mặc định thành `rrf`: **nhóm cứng** kept-cross-split → kept-cùng-split → rejected-cross-split → rejected-cùng-split (như `risk`), và **trong mỗi nhóm** xếp bằng reciprocal-rank fusion của mọi tín hiệu khả năng trùng mà hàng đợi thật sự có — khoảng cách Hamming cộng các khoảng cách kiểm chứng (embedding, nMAD16, embedding màu, opponent) có mặt trên *mọi* cặp. Tín hiệu thiếu ở một số cặp bị loại khỏi phép gộp thay vì điền số đoán; danh sách tín hiệu đã dùng ghi vào từng item (`fusion_signals`, `fusion_score` trong CSV/JSON/HTML). Bản nháp gộp thuần (cross-split chỉ là một tín hiệu mềm) bị test bắt lỗi thật: cặp trùng sáng cùng split khoảng cách 0 nhảy lên trước rò rỉ crop cross-split — nên nhóm ưu tiên giữ cứng, fusion chỉ xếp trong nhóm, đúng nơi v0.21 đo được lợi thế. `risk`/`uncertainty` vẫn chọn tay được.

Benchmark `benchmarks/bench_rrf_queue.py` (~54 giây) đo trên ground truth tổng hợp v0.11 (40 cặp trồng, verdict biết chính xác) ở ba chế độ: hàng đợi bẩn segment ≤8/10/12 chưa kiểm chứng, đo-tín-hiệu-nhưng-không-lọc (cut-off lỏng tới mức không cặp nào bị loại, embedding/nMAD có trên toàn hàng đợi bẩn — chế độ của số CIFAR-10 v0.21), và hàng đợi đã lọc embedding ≤0,072 kèm/không kèm cặp bị loại; cộng ablation RRF toàn cục bỏ nhóm cứng.

| Chế độ | RRF (mặc định mới) | risk | uncertainty |
|---|---|---|---|
| bẩn segment ≤8 (89 cặp) | AP 0,999, P@40 0,975, FP đầu hạng 40 | AP 0,999, P@40 0,975, FP đầu 40 | AP 0,275, P@40 0,000 |
| bẩn segment ≤12 (959 cặp) | AP 0,999, P@40 0,975, FP đầu 40 | AP 0,999, P@40 0,975, FP đầu 40 | AP 0,022, ngân sách R90 955 |
| đo không lọc segment ≤12 (959 cặp) | **AP 1,000, P@40 1,000, FP đầu 41** | AP 1,000, P@40 1,000, FP đầu 41 | AP 0,022 |
| đã lọc + kèm cặp bị loại (89 cặp) | AP 1,000, R@40 1,000, FP đầu 41 | AP 1,000, R@40 1,000, FP đầu 41 | AP 0,283, R@40 0,025 |

- **Trên tổng hợp dễ tách, RRF không thua risk ở đâu và thắng đúng chỗ tín hiệu xuất hiện**: hàng đợi bẩn chỉ có khoảng cách Hamming thì hai thứ tự trùng nhau ở phần đầu (cặp trồng khó nhất nằm hạng 41 sau một FP hạng 40); khi embedding/nMAD được đo trên toàn hàng đợi, RRF đưa đủ 40/40 cặp trồng lên trước FP đầu tiên ngay cả ở segment ≤12 với 959 cặp — risk cũng đạt nhờ tie-break embedding, nên tổng hợp này chỉ chứng minh "mặc định mới không gây hại", còn bằng chứng RRF thắng nằm ở hàng đợi bẩn CIFAR-10 v0.21 (AP 0,681 → 0,702–0,716) nơi các tín hiệu bất đồng thật.
- **Nhóm cứng không tốn gì trên benchmark này** (ablation RRF toàn cục cho số giống hệt ở mọi chế độ, vì cặp trồng đều cross-split và khoảng cách đã tách sẵn) nhưng bảo vệ trường hợp tổng hợp không có: trùng hệt cùng split không được phép nhảy trước rò rỉ cross-split. Giá của nhóm cứng chỉ lộ khi hàng đợi có nhiều trùng cùng split thật và ít rò rỉ — khi đó nó là lựa chọn chính sách, không phải lỗi xếp hạng.
- **Uncertainty sụp hẳn ở hàng đợi bẩn** (AP 0,022 ở segment ≤12, ngân sách R90 955/959 — duyệt gần hết hàng đợi mới thấy 90% cặp trồng): nó vẫn là thứ tự kiểm toán bộ lọc/hiệu chuẩn như v0.15 đã ghi, tuyệt đối không phải mặc định tìm rò rỉ.


## v0.23 — CIFAR-100: proxy cùng nhãn sạch hơn 10 lần

Mọi con số "cùng nhãn" trên CIFAR-10 đều có sàn 10%: cặp ngẫu nhiên cùng lớp một phần mười số lần, nên segment ≤8 ở mức 0,455 (v0.9) trộn trùng thật với trùng nhãn ngẫu nhiên theo tỉ lệ không biết. CIFAR-100 cùng cỡ ảnh 32×32, cùng split 50.000/10.000 nhưng 100 lớp mịn trong 20 siêu lớp: sàn ngẫu nhiên đo thật 0,0096 fine / 0,0499 coarse (200.000 cặp mẫu). Nếu tỉ lệ same-fine vẫn cao khi sàn giảm 10 lần thì cặp là trùng thật; sụp về gần sàn thì số CIFAR-10 chủ yếu là ngẫu nhiên. Với trùng thật luôn same-fine và va chạm same-fine ở mức sàn b, tỉ lệ r suy ra tỉ lệ trùng ≈ (r−b)/(1−b); ước lượng fine (b=0,01) và coarse (b=0,05) báo cạnh nhau để đối chiếu — chúng chỉ khớp khi giả định va chạm đều theo lớp đứng vững.

Reader mới `iter_cifar100_binary` (record 3.074 byte: coarse trước, fine sau — thứ tự trên đĩa ngược trực giác, có test khóa), `cifar100_record_to_gray/rgb`, `cifar100_class_counts`, `cifar100_label_names`; 5 test mới, tổng 123 test. Benchmark `benchmarks/bench_cifar100.py` (~596 giây): quét toàn bộ 60.000 ảnh như v0.7 + hàng đợi bẩn segment-first tập con 1.000×10.000 như v0.9.

| pHash cross-split | ≤4 | ≤6 | ≤8 | ≤10 | ≤12 |
|---|---|---|---|---|---|
| cặp | 113 | 240 | 484 | 1.253 | 4.745 |
| ảnh test bị chạm | 105 (1,05%) | 198 (1,98%) | **345 (3,45%)** | 786 (7,86%) | 2.596 (25,96%) |
| same-fine / same-coarse | 0,929/0,982 | 0,950/0,979 | **0,901/0,928** | 0,682/0,721 | 0,334/0,391 |
| implied trùng (fine/coarse) | 0,93/0,98 | 0,95/0,98 | **0,90/0,92** | 0,68/0,71 | 0,33/0,36 |

- **Cặp pHash ≤8 là trùng thật, không phải trùng nhãn**: same-fine 0,901 trên sàn 0,01 (CIFAR-10: same-label 0,895 trên sàn 0,10 — cùng một con số, ý nghĩa khác hẳn), implied trùng fine/coarse khớp nhau 0,90/0,92, và 345 ảnh test bị chạm (3,45%) sát 358 (3,58%) của CIFAR-10. Láng giềng gần nhất ở khoảng cách 2 và 4 đồng thuận fine **1,000** (33 + 51 ảnh), khoảng cách 6 là 0,968, 8 là 0,803, 10 sụp 0,381, 12 còn 0,103 — vẫn gấp 10 lần sàn. Riêng khoảng cách 0 lại chỉ 0,619 fine (0,905 coarse): hash trùng hệt ở 32×32 thường là ảnh phẳng/ít cấu trúc va chạm, kém tin hơn khoảng cách 2–4.
- **CIFAR-100 có trùng pixel tuyệt đối, CIFAR-10 thì không**: SHA-1 pixel thô thấy 10 cặp cross-split, 14 cặp nội bộ train, 2 cặp nội bộ test (v0.7: 0 trên toàn CIFAR-10). Nội bộ train pHash ≤8: 1.129 cặp same-fine 0,880; nội bộ test 40 cặp/0,850.
- **Hàng đợi bẩn segment ≤8 chủ yếu là va chạm**: tập con 1.000×10.000 cho 741 cặp same-fine **0,189** (CIFAR-10: 701 cặp, 0,455) — implied trùng chỉ 0,18 (fine) / 0,23 (coarse), thấp hơn implied 0,39 suy từ CIFAR-10; cầu thang khoảng cách 2/4/6/8: 1,000 (6 cặp) / 0,526 (19) / 0,236 (110) / 0,162 (606) — bậc 8 vẫn gấp 16 lần sàn nhưng 82% hàng đợi không phải trùng. Đây là lý do ngân sách duyệt tay v0.20 không bao giờ chạm recall cao: phần lớn hàng đợi không có gì để tìm. Opponent coeffs4/size16 trên hàng đợi này AUC same-fine 0,681 (segment distance 0,580); cut-off ≤0,035 giữ 14 cặp same-fine 1,000, ≤0,075 giữ 32 cặp/0,750 — ngưỡng hiệu chuẩn CIFAR-10 chuyển sang dataset khác vẫn đứng.
- **aHash sụp nặng hơn và lộ giả định va chạm đều**: aHash ≤8 cho 544.081 cặp chạm 51,37% test, same-fine 0,073 — implied fine 0,063 nhưng coarse 0,175, lệch nhau gần 3 lần vì va chạm aHash thiên về cùng siêu lớp (ảnh sáng/tối giống nhau), không đều theo lớp. dHash ≤8: 4.027 cặp chạm 4,96% same-fine 0,356, thua pHash mọi bán kính như CIFAR-10. MAD pixel trung vị: cặp ≤4 là 13,4, dải 5–8 là 21,6, 9–12 là 54,5, ngẫu nhiên 73,9.
- Giới hạn: implied trùng vẫn là suy luận từ proxy, không phải nhãn người duyệt; hai dataset khác nhau về tỉ lệ trùng gốc nên so sánh implied giữa CIFAR-10/100 chỉ là thang độ lớn. Muốn số thật vẫn cần verdict tay trên hàng đợi (mục roadmap còn mở).

## v0.24 — Tiny ImageNet-200: ảnh 64×64, 200 lớp, và proxy cùng nhãn gãy

CIFAR-10/100 đều 32×32; mọi ngưỡng trong repo hiệu chuẩn ở cỡ đó, và hàng đợi bẩn segment ≤8 chủ yếu là va chạm vì cửa sổ 16×16 mang quá ít tín hiệu. Tiny ImageNet-200 gấp đôi mỗi chiều (JPEG 64×64, 100.000 train + 10.000 val, 200 lớp cân bằng 500/50, sàn cùng nhãn ngẫu nhiên 0,5%) kiểm chứng cùng lúc độ phân giải và độ sạch proxy. Reader mới `iter_tiny_imagenet` (thứ tự lớp theo `wnids.txt`, nhãn val từ `val_annotations.txt`, từ chối wnid lạ/file thiếu/thừa; pixel để `load_grayscale`/`load_rgb` giải mã JPEG bằng Pillow), `tiny_imagenet_wnids/words/class_counts`; 5 test mới, tổng 128 test. Benchmark `benchmarks/bench_tiny_imagenet.py` (~1.240 giây): quét toàn bộ 110.000 ảnh + hàng đợi bẩn segment-first 1.000×10.000 + biến đổi trồng trên 300 ảnh val thật.

| pHash val→train | ≤4 | ≤6 | ≤8 | ≤10 | ≤12 |
|---|---|---|---|---|---|
| cặp | 8 | 16 | 58 | 413 | 3.523 |
| ảnh val bị chạm | 8 (0,08%) | 15 (0,15%) | **48 (0,48%)** | 328 (3,28%) | 2.333 (23,33%) |
| cùng nhãn | 0,125 | 0,125 | **0,052** | 0,039 | 0,020 |

- **Ngưỡng CIFAR không chuyển thành tỉ lệ rò rỉ**: pHash ≤8 chỉ chạm 0,48% val (CIFAR-100: 3,45% test, CIFAR-10: 3,58%) và cùng nhãn chỉ 0,052 trên sàn 0,005 — vẫn gấp 10 lần sàn nhưng tuyệt đối là 3/58 cặp. Láng giềng gần nhất: 76,67% val không có ảnh train nào trong bán kính 12 (CIFAR-100: 74,04%), đồng thuận nhãn ở d=8 là 0,030, d=10 là 0,036, d=12 là 0,015. Tiny ImageNet gần như không có trùng gần cross-split theo nghĩa CIFAR, hoặc trùng của nó nằm ngoài bán kính hash toàn cục. Nội bộ train pHash ≤8: 229 cặp/403 ảnh cùng nhãn 0,061; nội bộ val: 4 cặp cùng nhãn 0,000.
- **Cả 27 trùng file tuyệt đối đều khác nhãn**: SHA-1 file (và SHA-1 grayscale đã giải mã, khớp nhau) thấy 7 cặp cross-split + 20 cặp nội bộ train, và *không cặp nào* cùng lớp — toàn lớp kề ngữ nghĩa: banana↔lemon↔orange, beer bottle↔pop bottle, brain coral↔coral reef, slug↔snail, black widow↔spider web, flagpole↔pole, fur coat↔miniskirt. Ảnh nhiều vật thể được gán hai lớp khác nhau ở hai bản sao. Hệ quả: giả định "trùng thật luôn cùng nhãn" đứng sau implied-duplicate của v0.23 **gãy trên dataset này** — proxy cùng nhãn đếm thiếu trùng một cách hệ thống, và 7 cặp pHash khoảng cách 0 cùng nhãn 0,000 chính là 7 trùng cross-split đó. Muốn đo trùng ở đây phải duyệt tay hoặc dùng tín hiệu không phụ thuộc nhãn.
- **Hàng đợi bẩn co lại nhưng vẫn chủ yếu va chạm**: segment ≤8 tập con 1.000×10.000 cho 271 cặp (CIFAR-10: 701, CIFAR-100: 741) cùng nhãn **0,026** (7 cặp); cầu thang d=6: 0,050 (20 cặp), d=8: 0,024 (249 cặp). Cửa sổ 64×64 ít va chạm hơn hẳn, nhưng vì trùng thật gần như vắng mặt nên độ chính xác proxy vẫn thấp. Opponent coeffs4/size16 AUC cùng nhãn 0,727 (chỉ 7 dương tính — nhiễu), và cut-off hiệu chuẩn CIFAR (≤0,026–0,075) giữ **0/271** cặp, ≤0,10 giữ 2 cặp khác nhãn: ngưỡng embedding không chuyển nguyên vẹn qua cỡ ảnh/dataset.
- **aHash vẫn sụp, dHash sạch bất thường**: aHash ≤8: 434.707 cặp chạm 37,67% val cùng nhãn 0,017; dHash ≤8 chỉ 487 cặp chạm 0,97% cùng nhãn 0,029, ≤10: 2.108 cặp/0,026 — ở 64×64 dHash ít cặp hơn pHash ở cùng bán kính nhưng cùng nhãn thấp hơn, không hash nào cứu được proxy.
- **Crop trồng trên ảnh thật 64×64**: biến đổi quang học recall pHash ≤8 là 0,997–1,000 (trừ crop_shift toàn cục 0,073, trung vị khoảng cách 14); segment ≤8 bắt crop tâm/góc/wide/tall recall **0,960–1,000**, nhưng crop lệch tâm (offcenter) chỉ **0,270** (trung vị 10) — trên ảnh thật khó hơn hẳn tổng hợp (0,883). MAD pixel trung vị: cặp ≤4 là 0,0 (trùng tuyệt đối), dải 5–8 là 50,8, 9–12 là 61,6, ngẫu nhiên 74,2.
- Giới hạn: cùng nhãn là proxy đã biết gãy ở đây (xem trùng tuyệt đối khác nhãn); số cặp dương tính nhỏ (3–7) nên mọi tỉ lệ đều nhiễu; chưa đo verdict tay. Dataset không đóng gói kèm repo.

## v0.25 — Ngưỡng kiểm chứng có chuyển qua cỡ ảnh không? Có; hàng đợi bẩn Tiny là va chạm thật

v0.24 để lại câu hỏi mở: cut-off opponent hiệu chuẩn trên CIFAR (coeffs4/size16: 0,026 crop trồng v0.14, 0,035/0,075 khung đầy đủ v0.19) giữ **0/271** cặp hàng đợi bẩn Tiny ImageNet — vì cặp đó là va chạm, hay vì phân phối khoảng cách dịch chuyển khi ảnh gấp đôi mỗi chiều? v0.25 trả lời bằng ground truth trồng trên ảnh thật. Module mới `vision_dedup.thresholds`: AUC Mann–Whitney có hoà, ngưỡng theo recall/FPR bằng thống kê thứ tự (báo recall/FPR *đạt được* cạnh mục tiêu; ngân sách FPR nhỏ hơn một dương tính giả thì trả `-inf` thay vì số nói dối), khoảng tin cậy bootstrap cho ngưỡng, và `transfer_report` chấm một ngưỡng trên phân phối nguồn/đích. `opponent_embedding` thành API công khai để nhúng một lần chấm nhiều cặp. 8 test mới, tổng 136 test.

Benchmark `benchmarks/bench_threshold_transfer.py` (~691 giây): 400 ảnh CIFAR-10 test + 400 ảnh Tiny val, bốn biến thể tách "số pixel" khỏi "nội dung" — cifar32 (gốc), cifar64up (phóng 64), tiny64 (gốc), tiny32down (thu 32); biến đổi áp ở độ phân giải của biến thể. Hai chế độ: quang học khung đầy đủ (sáng/tương phản/nhiễu/mờ/cân bằng trắng/lượng tử hóa 16 mức, 2.400 cặp trồng/biến thể) và crop tại cặp cửa sổ segment thắng (tâm/góc/lệch tâm/wide, 1.600 cặp); âm tính là cặp ngẫu nhiên khác ảnh (4.000/2.000 cặp).

| opponent c4/s16 | cifar32 | cifar64up | tiny64 | tiny32down |
|---|---|---|---|---|
| AUC khung đầy đủ / crop | 0,998 / 0,999 | 0,998 / 1,000 | 0,999 / 0,999 | 0,999 / 1,000 |
| ngưỡng recall 0,95 khung đầy đủ | 0,1588 | 0,1597 | 0,1257 | 0,1203 |
| ngưỡng recall 0,95 crop (CI bootstrap) | 0,1014 [0,0913–0,1137] | 0,0898 [0,0809–0,0966] | 0,1118 [0,1008–0,1242] | 0,1069 [0,0955–0,1215] |
| recall crop trồng tại legacy ≤0,075 | 0,917 | 0,934 | 0,894 | 0,906 |
| recall crop trồng tại legacy ≤0,026 | 0,682 | 0,765 | 0,706 | 0,689 |

- **Ngưỡng chuyển qua được**: ngưỡng crop recall-0,95 của CIFAR (0,1014) áp lên Tiny giữ 0,939 crop trồng, FPR 0/2.000 cặp ngẫu nhiên; chiều ngược lại giữ 0,959. CI bootstrap hai phía chồng lấn. Legacy ≤0,075 giữ 0,894 crop trồng Tiny (0,917 CIFAR) — nếu trong 271 cặp hàng đợi bẩn v0.24 có trùng kiểu crop trồng, cut-off đó đã giữ ~9/10 số chúng. Giữ 0/271 vì vậy là **bằng chứng cặp đó là va chạm**, không phải ngưỡng lệch theo cỡ ảnh. Kết luận v0.24 "ngưỡng không chuyển nguyên vẹn" được sửa lại ở đây.
- **Nội dung quan trọng hơn số pixel**: tiny32down bám tiny64 (ngưỡng crop 0,1069 so 0,1118; khung đầy đủ 0,1203 so 0,1257) và cifar64up bám cifar32 ở khung đầy đủ (0,1597 so 0,1588). Ngoại lệ duy nhất là crop trên ảnh phóng to: cifar64up ngưỡng 0,0898 thấp hơn hẳn — phóng to làm mịn ảnh và căn cửa sổ mịn hơn, một artefact của upscaling chứ không phải tính chất của ảnh 64 thật.
- **Đuôi phân phối do một biến đổi chi phối**: ngưỡng khung đầy đủ 0,12–0,16 trông lớn vì recall-0,95 bị kéo bởi cân bằng trắng (recall tại ngưỡng chỉ 0,73–0,80, đúng điểm yếu opponent đã biết từ v0.12) trong khi năm biến đổi còn lại đạt 0,97–1,000. Legacy ≤0,026 giữ 0,843–0,851 mọi biến thể. Hiệu chuẩn một ngưỡng gộp cho mọi biến đổi là hiệu chuẩn theo biến đổi khó nhất; báo cáo theo từng biến đổi (benchmark in sẵn) mới là số dùng được.
- **Luma/RGB dịch theo độ phân giải gốc, opponent thì không**: ngưỡng khung đầy đủ luma c4/s16 tiny64 là 0,0051 gấp ~4 lần cifar32 0,0013 (tiny32down quay về 0,0019 — resize 64→16 giữ lại cấu trúc tần số cao hơn), nhưng tuyệt đối vẫn nhỏ và AUC 1,000; ở chế độ crop luma thua opponent ở mọi biến thể (FPR tại recall 0,95 là 0,003–0,010 so 0,0000). Opponent c8/s32 ngưỡng thấp hơn c4/s16 một chút ở Tiny (0,1093 so 0,1257 khung đầy đủ).
- **Nút thắt thật là sinh ứng viên, không phải kiểm chứng**: crop lệch tâm segment recall chỉ 0,255 (cifar32) / 0,347 (cifar64up) / 0,282 (tiny64) / 0,280 (tiny32down) — ở mọi cỡ ảnh, ~3/4 crop lệch tâm không bao giờ vào hàng đợi để ngưỡng kiểm chứng được xét. Cặp ngẫu nhiên gần như không bao giờ đạt segment ≤8 (0–1/2.000 cặp), khớp tỉ lệ 701/10 triệu cặp của v0.9.
- Giới hạn: dương tính là biến đổi trồng (một họ biến đổi hữu hạn, cân bằng trắng là ca khó nhất đã biết); âm tính là cặp ngẫu nhiên, không phải va chạm đã qua segment ≤8 — phân phối âm tính có điều kiện đó cần mẫu lớn hơn nhiều mới đo được (271 cặp v0.24 chính là mẫu đó, và opponent của chúng nằm trên 0,10 gần như toàn bộ).


## v0.26 — Cửa sổ lệch tâm: làm dày vị trí gỡ nút thắt sinh ứng viên

v0.25 kết luận nút thắt là sinh ứng viên: crop lệch tâm segment recall@8 chỉ 0,255–0,347 vì thang 35 cửa sổ có vị trí tâm và góc nhưng không có gì ở giữa — crop lệch tâm không khớp cửa sổ nào, và kiểm chứng không cứu được cặp không bao giờ được sinh ra. v0.26 tổng quát hoá `segment_hashes(img, windows=...)` / `hash_image_segments(..., windows=...)`, thêm `edge_mid_windows(frac)` (sát một cạnh, tâm trục còn lại) và `grid_windows(frac, steps)` (lưới vị trí steps×steps), cùng thang mở rộng chọn-tường-minh `EXTENDED_SEGMENT_WINDOWS`: 35 cửa sổ chuẩn giữ nguyên thứ tự ở đầu (chỉ số cửa sổ cũ giữ nguyên nghĩa, cache/index cũ không bị diễn giải lại lặng lẽ) + lưới 4×4 tại 0,70 và 0,58 + lưới 3×3 tại 0,82 = 76 cửa sổ. 5 test mới, tổng 141 test.

Benchmark `benchmarks/bench_offcenter_windows.py` (~405 giây): 400 ảnh CIFAR-10 test + 400 Tiny val, mọi thang là tập con của một thang hợp 113 cửa sổ nên mỗi ảnh băm một lần và khoảng cách từng thang là chính xác. Crop trồng: lệch tâm v0.25 (0,18, 0,04)–(0,93, 0,79), crop lệch ngẫu nhiên 0,70–0,85 và 0,55–0,70 khung (vị trí đều, đa số rơi giữa các bậc thang), tâm/góc 0,78 làm đối chứng; âm tính 4.000 cặp ngẫu nhiên.

| thang | cửa sổ | ms/ảnh | FPR≤8 / ≤12 | lệch tâm | ngẫu nhiên 0,70–0,85 | ngẫu nhiên 0,55–0,70 |
|---|---|---|---|---|---|---|
| chuẩn (CIFAR / Tiny) | 35 | 24,9 / 24,4 | 0–1 / 10–14 trên 4.000 | 0,255 / 0,282 | 0,645 / 0,598 | 0,200 / 0,217 |
| +edge-mid 0,76/0,64 | 43 | 30,6 / 29,9 | 0–1 / 14–19 | 0,405 / 0,395 | 0,838 / 0,777 | 0,307 / 0,300 |
| +lưới 0,70 4×4 + 0,82 3×3 | 60 | 42,7 / 41,8 | 0–1 / 32–37 | 0,973 / 0,990 | 0,960 / 0,955 | 0,403 / 0,417 |
| **mở rộng (+lưới 0,58 4×4)** | **76** | **54,1 / 52,9** | **1–2 / 58–60** | **0,988 / 0,995** | **0,990 / 0,978** | **0,710 / 0,640** |

- **Vị trí dày thắng vị trí thêm ít**: edge-mid (thêm đúng 4 vị trí mỗi bậc) chỉ nâng lệch tâm 0,255→0,405 — crop lệch tâm thật rơi ở vị trí tùy ý, không phải chỉ sát cạnh. Lưới vị trí tại thang *giữa* các bậc (0,70/0,82/0,58) mới khớp: lệch tâm 0,988/0,995, tâm/góc 1,000. Recall@6 cũng nhảy: lệch tâm 0,083/0,080 → 0,833/0,902.
- **Chi phí ngập đo được nhưng nhỏ ở ngưỡng vận hành**: FPR cặp ngẫu nhiên ≤8 là 1–2/4.000 (chuẩn 0–1/4.000) — cùng bậc độ lớn; nhưng đuôi ≤12 phình 10–14 → 58–60/4.000 (~4–6 lần), nên thang mở rộng chỉ nên dùng với ngưỡng ≤8 kèm tầng kiểm chứng, không nới ngưỡng segment. Hàng đợi bẩn ở quy mô dataset sẽ lớn hơn vài lần; tầng kiểm chứng opponent v0.12–v0.25 là nơi cắt nó.
- **Crop sâu vẫn là giới hạn**: crop ngẫu nhiên 0,55–0,70 chỉ đạt 0,64–0,71 dù đã có lưới 0,58 — dưới ~0,6 khung, nội dung còn lại quá ít cho pHash 64-bit ở bất kỳ vị trí nào. Muốn sâu hơn cần tín hiệu khác (embedding cửa sổ trượt), không phải thêm cửa sổ.
- Giới hạn: dương tính là crop trồng trên 400+400 ảnh; FPR≤8 dựa trên 1–2 cặp nên tỉ lệ ngập thật ở quy mô 10 triệu cặp chưa đo trực tiếp với thang mở rộng (việc tiếp theo: segment-first thang mở rộng trên tập con 1.000×10.000 như v0.9 để đếm hàng đợi bẩn thật). Thang mở rộng chưa nối vào `scan`/CLI/cache — cố ý chọn-tường-minh qua API trước khi đo hàng đợi thật.

## v0.27 — Hàng đợi bẩn thang mở rộng: gấp 3 cặp, kiểm chứng opponent vẫn cắt sạch

v0.26 đo FPR thang mở rộng trên 4.000 cặp ngẫu nhiên (1–2/4.000 ở ≤8) và để ngỏ câu hỏi quyết định: ở quy mô dataset, 41 cửa sổ lưới thêm vào làm hàng đợi ứng viên thật phình bao nhiêu? Đồng thời lộ một lỗ hổng API thật: cửa sổ thắng của thang mở rộng có chỉ số ≥35, nhưng mọi hàm kiểm chứng (`region_mad`, gradient, màu, embedding DCT/opponent, `pair_features`, `verify_segment_matches`) khóa cứng thang 35 nên ném lỗi out-of-range — sinh ứng viên được mà không kiểm chứng được. v0.27 nối `windows=` xuyên suốt tầng kiểm chứng (mặc định thang chuẩn, giá trị ở chỉ số tiền tố 35 giống hệt tuyệt đối, thang quá ngắn cho chỉ số thắng thì lỗi rõ ràng thay vì kiểm chứng nhầm vùng), 4 test mới, tổng 145 test.

Benchmark `benchmarks/bench_extended_dirty_queue.py` (~1.380 giây): đúng tập con v0.9/v0.20 (1.000 test × 10.000 train CIFAR-10), băm thang 76 một lần (51,9 ms/ảnh), tìm kiếm segment-first chính xác (760.000 cửa sổ index, 694,9 triệu eval — ít hơn brute force cặp cửa sổ 83×, 804 giây); hàng đợi thang chuẩn khôi phục từ cùng lần chạy vì 35 cửa sổ chuẩn là tiền tố (khoảng cách mở rộng ≤ khoảng cách chuẩn từng cặp). Kiểm chứng opponent c4/s16 + nMAD16 trên cặp cửa sổ thắng.

| segment ≤8 | cặp | test chạm | cùng nhãn | ngoại suy 10k×50k |
|---|---|---|---|---|
| chuẩn 35 cửa sổ | 701 | 284 (28,40%) | 0,455 | ~35.050 |
| **mở rộng 76 cửa sổ** | **2.116** | **568 (56,80%)** | **0,362** | **~105.800** |
| cặp mới (chuẩn >8) | 1.415 | 488 (48,80%) | 0,315 | — |

- **Ngập thật, đúng bậc dự đoán**: hàng đợi gấp 3,0 lần ở ≤8 (≤6: 101→248, ≤4: 29→50), chạm hơn nửa số ảnh test. Cửa sổ thắng là cửa sổ lưới thêm vào ở 1.454/2.116 cặp. Cầu thang khoảng cách vẫn là nơi tín hiệu nằm: =0/2 cùng nhãn 1,000 (18 cặp), =4: 0,688, =6: 0,495, =8: 0,336 (1.868/2.116 cặp) — phần phình gần như toàn bộ ở bậc 8.
- **Kiểm chứng opponent cắt sạch cả lũ mới**: opponent ≤0,075 giữ 29 cặp cùng nhãn 0,966 (chuẩn: 22 cặp/1,000), ≤0,035 giữ 14 cặp/1,000, ≤0,026 giữ 11/1,000. Riêng 1.415 cặp mới: chỉ 7 cặp qua ≤0,075 (cùng nhãn 0,857), 1 cặp qua ≤0,035, 0 cặp qua ≤0,026 — tức thang mở rộng gần như không thêm rò rỉ thật nào *thấy được qua proxy* trên tập con này, nó thêm ứng viên cho kiểm chứng loại bỏ. AUC opponent hàng đợi mở rộng 0,607 (chuẩn 0,631), nMAD16 0,617; nMAD ≤15 giữ 192 cặp/0,573 (chuẩn 79/0,696) — nMAD yếu đi rõ khi cửa sổ thắng nhỏ/lệch hơn, opponent là tầng cắt đúng.
- **Kết luận vận hành**: thang mở rộng chỉ dùng được sau kiểm chứng opponent (sinh ứng viên crop lệch tâm recall 0,99 ở v0.26 → cắt ≤0,075), không bao giờ xuất hàng đợi trần cho người duyệt — ngân sách duyệt tay gấp 3 mà phần thêm gần như toàn va chạm. Chi phí tìm kiếm cũng gấp ~5 lần v0.9 (804 giây so 152 giây cùng tập con) vì eval tăng theo tích số cửa sổ hai phía.
- Giới hạn: cùng nhãn vẫn là proxy (rò rỉ crop thật khác nhãn bị đếm thiếu); nối thang mở rộng vào `scan`/CLI/cache làm ở v0.28, còn đo trên Tiny ImageNet và verdict tay vẫn để ngỏ.

## v0.28 — Thang mở rộng vào scan/CLI/cache: dùng được thật, vẫn chỉ sau kiểm chứng

v0.26–v0.27 đo thang 76 cửa sổ ở tầng thư viện/benchmark nhưng người dùng chưa chạy được: `scan` và CLI khóa cứng thang chuẩn 35, cache không ghi thang nào đã sinh hash (đổi thang là diễn giải lại lặng lẽ), và evidence trail từ chối tuple 76 hash. v0.28 nối trọn: `scan(..., segment_ladder_name="extended")`, `--segment-ladder {standard,extended}` cho `scan`/`hash`/`explain` (extended với method khác segment thì lỗi rõ), registry `SEGMENT_LADDERS`/`segment_ladder()`, cache v3 ghi `ladder` và tính lại khi đổi thang (cache v2 cũ vẫn phục vụ thang chuẩn nó đã ghi), báo cáo MD/JSON + `review.json` ghi thang, evidence/`window_name` theo thang — cửa sổ lưới đặt tên theo vị trí thật (`grid70@0.10,0.20`) thay vì gọi nhầm tâm/góc. Mặc định vẫn thang chuẩn, hành vi cũ không đổi. 6 test mới, tổng 151 test.

Benchmark `benchmarks/bench_extended_scan.py` (~34 giây): dataset tổng hợp ghi ra đĩa thật (40 train, 20 bản test crop lệch tâm 0,70 tại vị trí lưới + sáng/nhiễu, 20 test không liên quan, 100×100), quét segment ≤8 đầu-cuối gồm băm/cache/kiểm chứng/evidence:

| quét | cặp | rò rỉ | recall trồng | cặp giả |
|---|---|---|---|---|
| chuẩn 35 trần | 44 | 23 | 14/20 = 0,700 | 30 |
| mở rộng 76 trần | 223 | 118 | **20/20 = 1,000** | **203** |
| chuẩn + opponent ≤0,075 (c4/s16) | 11 | 11 | 11/20 = 0,550 | 0 |
| **mở rộng + opponent ≤0,075** | **26** | **20** | **19/20 = 0,950** | **7** |

- **Cảnh báo v0.27 đúng nguyên ở đầu-cuối**: thang mở rộng trần recall trọn nhưng cặp giả gấp 6,8 lần trên ảnh tổng hợp mịn (va chạm nhiều hơn CIFAR-10 thật, nơi hàng đợi gấp 3,0); sau opponent, recall 0,950 so 0,550 của thang chuẩn cùng bộ lọc, đổi lại 7 cặp giả. Vận hành đúng không đổi: `--segment-ladder extended --verify-opponent-embedding 0.075 --verify-coeffs 4 --verify-size 16`, không xuất hàng đợi trần.
- Evidence của 167/223 cặp mở rộng trần gọi tên cửa sổ lưới; cache mở rộng lạnh 0 hit/80 miss → ấm 80/0, cùng file chuyển sang chuẩn 0/80 (tính lại, không dùng lại lặng lẽ).
- Giới hạn: ảnh tổng hợp mịn va chạm mạnh hơn ảnh thật nên tỉ lệ cặp giả không chuyển thẳng sang dataset thật (số CIFAR-10 v0.27 là mốc); PGM xám nên opponent suy biến về luma ở benchmark này; thang mở rộng trên Tiny ImageNet và verdict tay vẫn chưa đo.

## v0.29 — Thang mở rộng trên Tiny ImageNet: ngập hơn CIFAR, proxy hết phán quyết được

v0.27 đo hàng đợi bẩn thang mở rộng trên CIFAR-10 (gấp 3,0, opponent cắt sạch theo proxy) và để ngỏ Tiny ImageNet — nơi cửa sổ có nhiều pixel hơn (64×64 JPEG), sàn cùng nhãn thấp hơn 20 lần (0,005), và proxy đã biết là gãy (v0.24: cả 27 trùng tuyệt đối đều khác nhãn). v0.29 chạy đúng tập con v0.24 (1.000 val × 10.000 train, hàng đợi chuẩn tái lập nguyên vẹn 271 cặp/7 cùng nhãn) với thang 76 cửa sổ, đồng thời thêm `implied_duplicate_fraction(same, total, base_rate)` vào `thresholds`: tỉ lệ trùng suy ra từ tỉ lệ cùng nhãn trên sàn ngẫu nhiên kèm khoảng Wilson — vì đếm cùng nhãn một chữ số thì tỉ lệ trần nói dối (7/271 cho implied 0,021 nhưng khoảng [0,008; 0,048]; dưới sàn thì ước lượng âm, không kẹp về 0 để giấu). 2 test mới, tổng 153 test.

Benchmark `benchmarks/bench_extended_tiny_queue.py` (~1.368 giây: băm 604,1 giây/54,9 ms/ảnh, tìm kiếm 748,7 giây/659,3 triệu eval, kiểm chứng 14,6 giây):

| ngưỡng | chuẩn 35w cặp/val/cùng nhãn | mở rộng 76w cặp/val/cùng nhãn |
|---|---|---|
| ≤4 | 2 / 2 (0,20%) / 0,000 | 18 / 6 (0,60%) / 0,000 |
| ≤6 | 22 / 18 (1,80%) / 0,045 | 169 / 87 (8,70%) / 0,036 |
| ≤8 | 271 / 165 (16,50%) / 0,026 | **1.429 / 459 (45,90%) / 0,027** |

- **Ngập nặng hơn CIFAR-10 nhưng tỉ lệ không rơi**: hàng đợi ≤8 gấp **5,3 lần** (CIFAR gấp 3,0), chạm 45,90% val, ngoại suy full ~142.900 cặp; vậy mà cùng nhãn 0,026 → 0,027, implied trùng 0,021 [0,008; 0,048] → 0,022 [0,015; 0,031] — khoảng chồng lấn, cặp mới 1.158 cũng 0,027. Đọc trung thực: hoặc thang mở rộng thật sự tìm thêm trùng cùng tỉ lệ, hoặc ảnh cùng lớp tương tự ngữ nghĩa va chạm cửa sổ tỉ lệ với số cửa sổ như va chạm ngẫu nhiên — mô hình implied (trùng thì cùng nhãn chắc chắn, va chạm thì ở sàn) không phân biệt được hai khả năng này.
- **Cầu thang khoảng cách đảo ngược CIFAR**: bậc =0/2/4 cho 18 cặp, **0 cùng nhãn** (CIFAR bậc 0/2 là 1,000); tín hiệu nằm ở =6 (151 cặp/0,040) và =8 (1.260/0,025). Ngưỡng segment chặt không mua độ chính xác ở Tiny như ở CIFAR.
- **Opponent không còn cắt sạch theo proxy**: AUC hàng đợi mở rộng 0,620 (chuẩn 0,726, nMAD16 0,623/0,752); opponent ≤0,075 giữ **5 cặp — cả 5 đều là cặp mới, chỉ 1 cùng nhãn** (CIFAR: 29 cặp/0,966), ≤0,035 giữ 0. Nhưng v0.24 đã chứng minh trùng thật ở Tiny mang nhãn khác, nên 4 cặp khác nhãn kia có thể là rò rỉ thật mà proxy đếm là giả — số liệu này không kết luận được thang mở rộng tốt hay tệ trên Tiny, nó kết luận **proxy hết dùng được để phán quyết ở đây**.
- Vận hành: trên dataset kiểu Tiny (nhiều lớp, nhãn kề ngữ nghĩa), đừng xuất hàng đợi mở rộng trần (gấp 5,3), và đừng tin opponent≤0,075 là sạch chỉ vì CIFAR nói vậy — cần verdict tay trên chính hàng đợi đó (mục roadmap còn mở) mới biết 5 cặp kia là gì.
- Giới hạn: một tập con, đếm cùng nhãn nhỏ (khoảng Wilson đã ghi kèm mọi tỉ lệ); implied là cận dưới khi trùng khác nhãn tồn tại.

## v0.30 — Lấy mẫu duyệt tay phân tầng + ước lượng IPW: nhãn người đếm được toàn hàng đợi

v0.29 kết luận verdict ở Tiny cần nhãn người, v0.20 đã đo nhãn người lấy theo top-k thì lệch cả hai phía (Youden top-40: 0,088; phân tầng decile: 0,806; toàn hàng đợi: 0,550). v0.30 đóng vòng bằng thống kê lấy mẫu khảo sát: module mới `vision_dedup.sampling` — `stratified_review_sample` chia hàng đợi thành tầng điểm có cỡ tăng hình học về đuôi (tỉ lệ 1,35/tầng, đầu hàng đợi chia mịn nhất), rút mẫu ngẫu nhiên có seed trong từng tầng theo allocation `proportional`/`sqrt`/`equal`, đóng dấu `inclusion_probability` + `sampling_weight` lên từng cặp; `weighted_estimates` đọc verdict đã điền bằng trọng số Horvitz–Thompson/IPW: cỡ hàng đợi, tỉ lệ trùng, AUC có trọng số, cut-off Youden có trọng số, P/R/FPR tại ngưỡng — kèm số gây thơ không trọng số để thấy độ lệch chọn mẫu, và cỡ mẫu hiệu dụng (Σw)²/Σw². CLI: `vision-dedup review-sample review.csv --budget 80 --score opponent_embedding_distance --out sampled.csv`, người duyệt điền `decision`, `review-calibrate` tự thêm báo cáo IPW khi file có trọng số. Tầng nào 0 nhãn bị từ chối thẳng: xác suất vào mẫu bằng 0 cho cả một lát hàng đợi là đúng cơ chế làm top-k nói dối. 6 test mới, tổng **159 test pass**.

Benchmark `benchmarks/bench_review_sampling.py` (~68 giây): mô phỏng hàng đợi bẩn có ground truth ở hai chế độ đã đo — CIFAR-like (n=701, tỉ lệ trùng 0,455, AUC opponent ~0,65) và Tiny-like (n=1.429, tỉ lệ 0,022 implied v0.29, AUC ~0,70), điểm lognormal hỗn hợp, ngân sách nhãn 40/80/160, 200 rep/ô, sai số so với toàn hàng đợi của chính rep đó:

- **Top-k gây thơ lệch thảm họa ở mọi ngân sách**: tỉ lệ trùng lệch **+0,261/+0,066** (CIFAR/Tiny, ngân sách 40) và vẫn +0,183/+0,038 ở 160; recall tại cut-off 0,075 lệch **+0,756/+0,681** (người duyệt chỉ thấy đầu hàng đợi nên tưởng cut-off bắt gần hết); log ngưỡng Youden lệch −2,06/−2,03, tức ngưỡng hiệu chuẩn nhỏ hơn thật ~7 lần; AUC lệch −0,093/−0,134. Duyệt top-k để *tìm* rò rỉ thì đúng (v0.15), để *hiệu chuẩn* thì sai có hệ thống.
- **Mọi thiết kế IPW đều ~không lệch tỉ lệ trùng** (|bias| ≤0,010 mọi ô) và cỡ hàng đợi ước lượng đúng tuyệt đối theo cấu trúc tầng. Khác biệt nằm ở phương sai: `sqrt` là mặc định cân bằng nhất — CIFAR ngân sách 80: RMSE tỉ lệ trùng 0,055 (proportional 0,047, equal 0,063), RMSE precision@0,075 0,083 (0,115/0,074), ESS 69,9/80; Tiny ngân sách 160: RMSE AUC 0,144 và log-Youden 0,689, tốt nhất trong ba allocation.
- **`equal` tìm trùng giỏi nhất nhưng trả giá**: Tiny ngân sách 160 tìm 6,3 cặp trùng (sqrt 4,7, proportional 3,5), RMSE precision@0,075 0,025 tốt nhất — nhưng ESS chỉ 97,2/160 và ước lượng tỉ số lệch khi lớp dương hiếm: bias AUC +0,056, recall +0,056 (ngân sách 40: AUC +0,122, recall +0,223). IPW không lệch cho *tổng* (tỉ lệ trùng), chỉ xấp xỉ không lệch cho *tỉ số*, và xấp xỉ tệ nhất đúng khi trùng hiếm + trọng số chênh lệch lớn.
- **Giới hạn cứng ở chế độ Tiny**: ngân sách 160 nhãn chỉ tìm 3,5–6,3 cặp trùng thật, RMSE AUC vẫn 0,144–0,157 và log-Youden 0,66–0,84 — hiệu chuẩn AUC/cut-off từ nhãn người là không khả thi ở tỉ lệ trùng ~2% với ngân sách trăm nhãn; cái ước lượng được là tỉ lệ trùng (RMSE ~0,010) và precision tại ngưỡng cố định đã chọn trước. Muốn phán quyết 5 cặp opponent ≤0,075 của v0.29 thì duyệt tay chính 5 cặp đó (top-k đúng việc), đừng kỳ vọng 160 nhãn ngẫu nhiên hiệu chuẩn lại cut-off.


## v0.31 — Embedding CLIP/DINO đối chiếu hash cổ điển: thắng lớn ở kiểm chứng, nhưng proxy cùng nhãn gãy theo cách mới

Mục roadmap mở từ đầu: mọi tín hiệu tới v0.30 đều không trọng số nên mù trước trùng lặp ngữ nghĩa (cùng vật/cảnh, chụp lại khác). v0.31 thêm module tùy chọn `vision_dedup.neural`: lõi vẫn không dependency (cosine, láng giềng gần chính xác, cặp dưới ngưỡng, file embedding JSON kèm tên model làm provenance — ngưỡng cosine không chuyển giữa các encoder), `OnnxEmbedder` lazy-import extra `[neural]` (onnxruntime + numpy + Pillow) chạy vision encoder ONNX do người dùng cung cấp với preset tiền xử lý tường minh `clip-vit-b32`/`dinov2-small` (sai mean/std làm embedding tệ âm thầm nên bắt buộc chọn); gói không tải trọng số. CLI: `vision-dedup embed ... --model model.onnx --preset dinov2-small --out embeddings.json` rồi `vision-dedup embed-pairs embeddings.json --max-distance 0.10`. 6 test mới, tổng **165 test pass**.

Benchmark `benchmarks/bench_neural_cifar10.py` (~2.820 giây lần đầu, embedding checkpoint để chạy lại chỉ còn ~492 giây phần segment): CLIP ViT-B/32 vision + DINOv2-small, bản ONNX lượng tử hoá int8, CPU, trên đúng tập con 1.000 test × 10.000 train của v0.9–v0.21, planted 300 ảnh × 8 biến đổi (crop v0.10 + sửa màu v0.12), hàng đợi bẩn segment ≤8 tái lập nguyên vẹn 701 cặp/319 cùng nhãn:

- **Kiểm chứng hàng đợi bẩn: neural thắng áp đảo.** AUC cùng nhãn: opponent 0,634, luma DCT 0,695, CLIP **0,891**, DINO **0,929**; AUC planted so cặp khác nhãn: CLIP 0,980, DINO **0,999**. Tại ngưỡng giữ 75% planted: DINO ≤0,252 giữ 36 cặp cùng nhãn **1,000**, CLIP ≤0,127 giữ 101 cặp/0,960. Thứ tự hàng đợi: AP opponent 0,645, luma 0,690, CLIP 0,879, DINO **0,935** (P@40 1,000) — và gộp RRF với tín hiệu cổ điển làm *loãng* neural: opponent+luma 0,702, +CLIP 0,806, +DINO 0,825, cả bốn 0,874, đều thua DINO một mình. Bài học v0.21 đảo ngược khi một tín hiệu mạnh hơn hẳn phần còn lại: fusion chỉ thắng khi các tín hiệu ngang tầm.
- **Biến đổi trồng: sửa màu không còn là điểm mù.** Khoảng cách cosine trung vị — saturation 0,5: CLIP/DINO 0,030/0,029; cân bằng trắng: 0,048/0,072 (opponent recall chỉ 0,263 ở v0.12); mất màu: 0,121/0,167 (opponent 0,007); crop góc 66% khó nhất: 0,132/0,296. Thang khoảng cách hai model khác hẳn nhau (DINO ~gấp đôi CLIP) nên ngưỡng phải hiệu chuẩn riêng từng model, đúng lý do file embedding ghi tên model.
- **Láng giềng gần xuyên split là ngữ nghĩa, không phải trùng lặp.** NN cùng nhãn: pHash 0,206, CLIP 0,866, DINO **0,950**. Nhưng quét ngưỡng phơi bày cái bẫy: DINO ≤0,25 cho 779 cặp chạm 15,3% test cùng nhãn **1,000**, ≤0,40 cho 22.399 cặp/0,994 — implied-duplicate suy ra ~1,0, vô lý: giả định va chạm cùng nhãn ở sàn ngẫu nhiên của v0.29 gãy vì cặp neural-gần cùng nhãn do *giống lớp*, không phải do trùng. Vùng bất đồng xác nhận: DINO ≤0,436 (ngưỡng planted recall 95%) mà pHash >12 có tới 38.876 cặp cùng nhãn 0,990 — gần như toàn bộ là ảnh cùng lớp khác nhau, không phải rò rỉ. Neural-close là "cùng khái niệm", hash-close mới là "cùng ảnh"; dùng ngưỡng neural để sinh cặp trùng sẽ ngập hàng đợi bằng ảnh cùng lớp, và mọi thống kê proxy cùng nhãn (implied, precision ước lượng) đều mất nghĩa ở đó. Chỗ neural đúng việc: kiểm chứng/xếp hạng ứng viên hash sinh ra, và tìm trùng ngữ nghĩa khi đó thật sự là câu hỏi (kèm verdict tay).
- **Chi phí**: embedding CLIP 67 ms/ảnh, DINO 103 ms/ảnh (CPU, batch 16, ảnh 32×32 phóng 224) so pHash+segment Python thuần 25,3 ms/ảnh — chỉ gấp 2,6–4,1× vì segment hash Python cũng đắt; so pHash đơn ~0,7 ms/ảnh thì gấp ~100×. Kiến trúc hợp lý vẫn là hai giai đoạn v0.8: hash sinh ứng viên rẻ, neural kiểm chứng tập ứng viên nhỏ.
- Giới hạn: model lượng tử hoá int8, một dataset 32×32 phóng to (ảnh thật 224+ có thể khác), proxy cùng nhãn không phán quyết được cặp neural-gần là trùng hay cùng lớp — muốn số thật vẫn cần verdict tay trên chính các cặp đó, nay lấy mẫu phân tầng được bằng v0.30.

## v0.32 — Nối verifier neural vào scan + hàng đợi duyệt: thứ tự neural thắng mọi fusion

v0.31 đo neural thắng nhưng chưa nối vào công cụ. v0.32 nối trọn: `scan(neural_embeddings={đường_dẫn_tương_đối: vector}, neural_model=..., verify_neural_max=...)` đo `neural_distance` toàn khung cho mọi cặp ứng viên ở mọi method (không cần segment), `--verify-neural MAX` biến nó thành bộ lọc, không có ngưỡng thì chỉ đo để xếp hàng đợi; cặp thiếu embedding một phía được **giữ và đếm riêng** (`neural_pairs_missing`) — file embedding thiếu một phần không được thành bộ lọc âm thầm. Hàng đợi duyệt có `order="neural"`/`--review-order neural` (nhóm cứng kept/cross-split, trong nhóm neural tăng dần, cặp thiếu embedding xếp cuối nhóm theo RRF cổ điển), cột `neural_distance` trong review.csv/JSON/HTML, và `neural_distance` vào danh sách tín hiệu của `review-calibrate`/`review-rank` (gợi ý `--verify-neural` từ verdict). CLI: `vision-dedup scan ./dataset --method segment --neural-embeddings embeddings.json --review-dir review/ --review-order neural` (khóa embedding phải khớp đường dẫn tương đối trong dataset; khóa lệch thì báo số cặp đo được/thiếu ngay trên stderr). 4 test mới, tổng **169 test pass**.

Benchmark `benchmarks/bench_neural_queue.py` (dựng lại hàng đợi bẩn 701 cặp/319 cùng nhãn từ cache embedding v0.31, ~471 giây phần segment, cache cặp để chạy lại ~16 giây) so mọi cách nối trước khi chốt mặc định:

- **Không fusion cổ điển nào thắng DINO một mình.** AP: distance 0,605, pHash 0,589, opponent 0,645, luma 0,690, CLIP 0,879, DINO **0,935** (R90@399). RRF cổ điển (distance+luma+opponent) 0,696; thêm DINO trọng số 1/2/3/5/10 → 0,806/0,861/0,887/**0,911**/0,927; rank-percentile có trọng số tương tự (w=10: 0,932). Càng tăng trọng số neural càng tiến về DINO đơn — tín hiệu cổ điển chỉ còn vai phá hoà. Mặc định RRF vì vậy cho `neural_distance` trọng số **5** (`NEURAL_RRF_WEIGHT`, chỉnh được, 0 = loại khỏi fusion), và khuyến nghị thẳng: có embedding thì dùng `order="neural"`. RRF CLIP+DINO đạt AP 0,934 ngang DINO nhưng ngân sách R90 tốt hơn (362 so 399) — hai encoder ngang tầm thì fusion lại đúng bài học v0.21.
- **Cascade gate không thêm gì**: cặp DINO ≤0,05–0,25 (3–36 cặp, đều cùng nhãn) xếp trước theo RRF cổ điển cho AP y nguyên 0,935 — đầu hàng đợi neural đã sạch sẵn, gate chỉ là thứ tự neural đội lốt.
- **Thiếu embedding không sụp**: mô phỏng thiếu ngẫu nhiên 10/30/50% (20 lần rút, seed cố định) — thứ tự neural cặp-thiếu-xếp-cuối AP 0,887/0,801/**0,707**, vẫn trên RRF cổ điển bỏ-neural 0,696 ngay cả khi thiếu một nửa; hybrid cặp-có-embedding-theo-neural + cặp-thiếu-theo-RRF-cổ-điển (cách `order="neural"` đã nối) tốt nhất 0,887/0,803/**0,715**; RRF trọng số 3 chỉ-trên-cặp-có-đủ tệ hơn (0,846/0,774/0,692) vì cặp thiếu bị chìm không thứ tự. File embedding phủ một phần dataset vẫn dùng được, phủ càng nhiều càng tốt.
- Giới hạn giữ nguyên từ v0.31: proxy cùng nhãn, một tập con CIFAR-10, neural-gần là cùng khái niệm chứ không phải cùng ảnh — `order="neural"` đưa cặp trùng ngữ nghĩa lên đầu cho người phán, `--verify-neural` cần ngưỡng hiệu chuẩn bằng verdict của chính dataset đó.

## v0.33 — Neural CLIP/DINO trên Tiny ImageNet: DINO tìm thấy tín hiệu nơi hàng đợi cổ điển gần như trống

v0.31/v0.32 đo neural trên CIFAR-10 (32×32, 10 lớp, sàn cùng nhãn 0,10). v0.33 chạy lại trên Tiny ImageNet-200 (64×64 JPEG, 200 lớp, sàn 0,005) đúng tập con 1.000 val × 10.000 train của v0.24/v0.29, thêm `distance_label_sweep`/`LabelSweepRow` vào `vision_dedup.neural` (quét ngưỡng khoảng cách kèm tỉ lệ cùng nhãn + implied + CI). Benchmark `benchmarks/bench_neural_tiny.py` nay checkpoint theo khối (`--time-budget GIÂY`: băm khối 250 ảnh, tìm kiếm khối 50 val, trạng thái trong `--cache-dir`, chạy lại cùng lệnh là resume; tìm kiếm theo khối dùng cùng MultiIndex cửa sổ train như `segment_match_search`, đã kiểm chứng matches/evals giống hệt) vì băm 825 giây + tìm kiếm 840 giây (659.253.486 evals) vượt một lần chạy ngắn. Hàng đợi tái lập nguyên vẹn v0.24/v0.29: chuẩn 271 cặp/7 cùng nhãn, mở rộng 1.429 cặp/38 cùng nhãn. 3 test mới, tổng **172 test pass**.

- **DINO vẫn tách được nơi cổ điển sụp.** Hàng đợi chuẩn/mở rộng: opponent AUC 0,726/0,620, AP 0,073/0,059, ngân sách R90 257/1.179 lượt duyệt; nMAD 0,752/0,623; CLIP AUC 0,912/0,919, AP 0,424/0,406, R90 100/446; DINO AUC **0,977/0,979**, AP **0,799/0,756**, R90 chỉ **44/75**. AUC planted so cặp khác nhãn: CLIP 0,980/0,981, DINO 1,000 cả hai hàng đợi. Ở CIFAR-10 DINO AP 0,935 trên hàng đợi tỉ lệ nền 0,455; ở Tiny tỉ lệ nền chỉ 0,026 nên AP 0,756–0,799 là mức tách tương đối còn mạnh hơn.
- **Ngưỡng planted chuyển qua được, nhưng hàng đợi chuẩn không chứa cặp neural-gần nào.** Ngưỡng recall trồng 0,75: CLIP ≤0,131 (CIFAR 0,127), DINO ≤0,210 (CIFAR 0,252); trung vị biến đổi trồng CLIP/DINO: center75 0,087/0,127, corner66 0,131/0,243, cân bằng trắng 0,076/0,066, mất màu 0,138/0,100. Áp ngưỡng CIFAR lên hàng đợi mở rộng: DINO ≤0,252 giữ 4 cặp đều cùng nhãn, CLIP ≤0,127 giữ 10 cặp/7 cùng nhãn (0,700); hàng đợi chuẩn DINO giữ **0 cặp**, CLIP giữ 2/2. Thang mở rộng + kiểm chứng neural là tổ hợp đầu tiên lôi ra ứng viên cùng nhãn ở Tiny — đúng chỗ opponent v0.29 không phán quyết được (≤0,075 giữ 5 cặp chỉ 1 cùng nhãn). Sinh ứng viên vẫn là nút thắt: không có thang mở rộng thì verifier mạnh nhất cũng không có gì để kiểm chứng.
- **Neural-gần vẫn là ngữ nghĩa, không phải trùng.** NN xuyên split cùng nhãn: pHash **0,007** (sàn ngẫu nhiên 0,005 — pHash NN ở Tiny là tung đồng xu), CLIP 0,420, DINO 0,701 (CIFAR-10: 0,206/0,866/0,950). Quét toàn ma trận tập con: DINO ≤0,15 cho 22 cặp cùng nhãn 1,000, ≤0,25 cho 244 cặp/0,963, ≤0,50 cho 8.972 cặp/0,780; CLIP ≤0,08 cho 432 cặp/0,447. Implied-duplicate ở các ngưỡng này (~0,96) vẫn là artefact cùng lớp như v0.31. Ngược lại pHash bán kính ≤12 trên tập con chỉ 31 cặp và **0 cặp cùng nhãn** — ở Tiny, hash-gần và neural-gần gần như không giao nhau (DINO ≤0,365 mà pHash >12: 1.751 cặp cùng nhãn 0,899; cả hai gần: 0 cặp).
- Giới hạn: một tập con, đếm cùng nhãn nhỏ (7/38) nên AUC/AP có phương sai lớn, trùng thật khác nhãn (v0.24: cả 27 trùng tuyệt đối đều khác nhãn) làm proxy đếm thiếu — 4 cặp DINO giữ lại là cận dưới của ứng viên thật, verdict tay vẫn là phán quyết cuối.

## Cài đặt & dùng

Không phụ thuộc thư viện ngoài cho PGM/PPM; cài thêm Pillow để đọc JPEG/PNG/…:

```bash
pip install .            # hoặc: pip install ".[images]" để có Pillow
```

Quét một dataset (thư mục con `train/`, `val/`, `test/` được nhận diện là split):

```bash
vision-dedup scan ./dataset --method phash --threshold 10
vision-dedup scan ./dataset --method segment --cache .dedup-cache.json  # quét tăng dần
vision-dedup scan ./dataset --method segment --verify-embedding 0.072 --verify-nmad 15  # v0.11 lọc ứng viên
vision-dedup scan ./dataset --method segment --segment-ladder extended --verify-opponent-embedding 0.075 --verify-coeffs 4 --verify-size 16  # v0.28 crop lệch tâm, chỉ sau kiểm chứng
vision-dedup scan ./dataset --method segment --verify-color-embedding 0.045  # v0.12 embedding màu RGB
vision-dedup scan ./dataset --format json --output report.json --fail-on-leakage
```

Embedding thần kinh tùy chọn (v0.31, cần `pip install ".[neural]"` và file ONNX của vision encoder do bạn cung cấp — gói không tải trọng số):

```bash
vision-dedup embed anh1.jpg anh2.jpg anh3.jpg --model clip-vit-b32-vision.onnx --preset clip-vit-b32 --out embeddings.json
vision-dedup embed-pairs embeddings.json --max-distance 0.10
# v0.32: khóa embedding = đường dẫn tương đối trong dataset
vision-dedup scan ./dataset --method segment --neural-embeddings embeddings.json --review-dir review/ --review-order neural
vision-dedup scan ./dataset --method segment --neural-embeddings embeddings.json --verify-neural 0.25  # lọc ứng viên theo neural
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
from vision_dedup import scan, hash_image, hamming, segment_hashes, segment_distance, explain_pair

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
PYTHONPATH=src python3 -m unittest discover -s tests   # 136 test
PYTHONPATH=src python3 benchmarks/bench.py             # sinh lại docs/benchmark-results.md
python3 benchmarks/bench_hash_speed.py                 # v0.6 vs trước-v0.6, tự assert hash giống hệt
python3 benchmarks/bench_cifar10.py <cifar-10-batches-bin>  # v0.7 quét rò rỉ CIFAR-10 thật (~4 phút)
python3 benchmarks/bench_twostage_cifar10.py <cifar-10-batches-bin>  # v0.8 hai giai đoạn (~10 phút)
python3 benchmarks/bench_segment_first_cifar10.py <cifar-10-batches-bin>  # v0.9 segment-first + kiểm chứng vùng (~9 phút)
python3 benchmarks/bench_verify_cifar10.py <cifar-10-batches-bin>  # v0.10 tầng kiểm chứng mạnh hơn (~8,5 phút)
python3 benchmarks/bench_scan_verify.py                # v0.11 bộ lọc kiểm chứng trong scan, ground truth tổng hợp
python3 benchmarks/bench_color_embedding_cifar10.py <cifar-10-batches-bin>  # v0.12 embedding màu RGB/opponent (~10 phút)
python3 benchmarks/bench_coeffs_tradeoff.py            # v0.13 khối DCT 2..12 + opponent nhanh, tổng hợp
python3 benchmarks/bench_coeffs_cifar10.py <cifar-10-batches-bin>  # v0.14 hiệu chuẩn coeffs + resize 16 (~10 phút)
python3 benchmarks/bench_review_queue.py               # v0.15 thứ tự hàng đợi duyệt tay + chi phí xuất
python3 benchmarks/bench_verdict_calibration.py        # v0.16 hiệu chuẩn ngưỡng từ verdict + thiên lệch mẫu duyệt
python3 benchmarks/bench_cleanup_plan.py               # v0.17 kế hoạch làm sạch từ verdict (precision loại/rò rỉ còn lại)
python3 benchmarks/bench_cleanup_cifar10.py <cifar-10-batches-bin>  # v0.18 quét bán kính kế hoạch trên CIFAR-10 thật (~5 phút)
python3 benchmarks/bench_cleanup_embedding_cifar10.py <cifar-10-batches-bin>  # v0.19 quét ngưỡng embedding, vách percolation dời bao xa (~5,5 phút)
python3 benchmarks/bench_dirty_queue_cifar10.py <cifar-10-batches-bin>  # v0.20 hàng đợi vùng bẩn segment ≤8: recall@k + hiệu chuẩn (~7,5 phút)
python3 benchmarks/bench_fusion_cifar10.py <cifar-10-batches-bin>       # v0.21 gộp tín hiệu: trọng số học OOF vs Borda/RRF (~9 phút)
python3 benchmarks/bench_rrf_queue.py                  # v0.22 RRF mặc định vs risk/uncertainty, verdict trồng
python3 benchmarks/bench_cifar100.py <cifar-100-binary>      # v0.23 proxy cùng nhãn sàn 1% (~10 phút)
python3 benchmarks/bench_tiny_imagenet.py <tiny-imagenet-200>  # v0.24 ảnh 64x64/200 lớp, cần Pillow (~21 phút)
python3 benchmarks/bench_threshold_transfer.py <cifar-10-batches-bin> <tiny-imagenet-200>  # v0.25 ngưỡng kiểm chứng chuyển qua cỡ ảnh? (~11,5 phút)
python3 benchmarks/bench_review_sampling.py            # v0.30 ngân sách nhãn người: top-k vs phân tầng IPW (~68 giây)
```

Test bao gồm: v0.25 (AUC hoà/hướng, ngưỡng recall thống kê thứ tự + độ hạt mẫu, ngưỡng FPR tôn trọng ngân sách kể cả hoà tại biên và `-inf` khi ngân sách <1 FP, hiệu chuẩn gộp + Youden + markdown, CI bootstrap chứa ước lượng và co lại theo n, transfer delta, opponent_embedding công khai khớp khoảng cách trực tiếp), v0.22 (mặc định rrf + tín hiệu gộp ghi rõ + nhóm cứng rò rỉ trước trùng cùng split, tín hiệu kiểm chứng nhập phép gộp khi có mặt, CLI mặc định rrf), v0.21 (rank-percentile hoà/đảo chiều, fuse weighted/RRF/thiếu tín hiệu/trọng số âm bị từ chối, học trọng số phân biệt tín hiệu thật vs nhiễu + OOF thắng Borda/RRF trên tổng hợp + đếm cặp loại + hàng đợi một lớp bị từ chối, CLI review-rank --fuse), v0.20 (P@k/R@k/AP/ngân sách recall đúng số, recall/AP không xác định khi không có dương tính, bin hiệu chuẩn mốc cố định + đều số lượng + điểm ngoài khoảng bị từ chối, evaluate_rankings đếm điểm thiếu/đảo chiều/khối hoà, CLI review-rank), v0.15 (thứ tự risk rò rỉ trước + đủ cặp giữ, uncertainty giảm dần + cặp bị loại chỉ khi opt-in + limit, file HTML/CSV/JSON + crop BMP đúng hộp, crop thiếu vẫn giữ cặp kèm crop_error, CLI review-dir/order/limit), v0.14 (size resize embedding luma/màu/opponent — mặc định 32 không đổi, opponent nhanh khớp đường chậm ở size 16, bất biến gain từng kênh ở size 16, từ chối coeffs/size sai, verify_size trong scan/CLI/báo cáo), v0.13 (opponent đường nhanh khớp đường chậm 1e-9 ở coeffs 2/4/8, trường màu 4×4 trong pair_features + NaN khi không có màu, verify_coeffs trong scan/CLI/báo cáo + từ chối giá trị ngoài 2..32), embedding màu v0.12 (bất biến gain từng kênh đúng tuyệt đối, hoán kênh xa, thấy màu mà luma bỏ sót kể cả khi luma giống hệt, ảnh xám suy biến về khoảng cách luma, trọng số kênh, reader RGB PNM, bộ lọc màu/opponent trong scan/CLI giữ bản cân bằng trắng loại bản hoán kênh), bộ lọc kiểm chứng v0.11 trong scan/CLI (giữ bản sao đúng, loại crop ở ngưỡng chặt, rò rỉ/cụm chỉ tính cặp đã giữ, báo cáo MD/JSON kèm cặp bị loại, từ chối method không phải segment), tầng kiểm chứng v0.10 (hỗ trợ cửa sổ khớp brute force, gradient bất biến độ sáng, nMAD màu thấy điều luma bỏ sót, embedding DCT dấu hệ số khớp bit pHash + cửa sổ phẳng, bundle pair_features, reader RGB), segment-first kèm cửa sổ thắng (khớp brute force kể cả tie-breaking, region MAD/nMAD bất biến độ sáng, kiểm chứng giữ crop loại va chạm, provider lười), tìm kiếm hai giai đoạn (provider lười chỉ gọi cho ảnh trong cặp ứng viên, cặp biên toàn cục 9–12 chỉ giữ khi có cửa sổ khớp, crop cứng bị giai đoạn 1 bỏ lỡ nhưng segment-index bắt được, segment-index khớp brute force), reader CIFAR-10 binary (trọng số luma từng kênh, split/index/nhãn/raw bytes, file cắt cụt/thiếu bị từ chối, histogram nhãn), tối ưu tốc độ v0.6 không đổi hash (DCT khối thấp vs DCT đầy đủ, segment tại chỗ vs crop-rồi-hash, Hamming/`segment_distance` vs reference, ảnh rỗng bị từ chối), evidence trail khớp biến đổi thật (cùng khung/crop tâm/crop wide/cả hai reframe/không liên quan, khung crop trong một thang, CLI `explain`, evidence trong báo cáo scan), tính đúng của cả ba hash, segment hash bắt được crop tâm/góc/wide/tall/sát cạnh mà pHash toàn cục bỏ sót (kể cả quét rò rỉ ảnh bị crop lọt split), multi-index và BK-tree khớp brute force ở nhiều bán kính (kể cả bán kính lớn rơi về quét tuyến tính), phát hiện rò rỉ + file hỏng khi quét, cache tăng dần (dùng lại toàn bộ, file đổi/xóa, cache hỏng/khác method/thang cửa sổ cũ), và mã thoát CI.

## Cấu trúc

```
src/vision_dedup/
  hashes.py   aHash/dHash/pHash + segment hash 35 cửa sổ (DCT tự cài), đọc PGM/PPM không cần thư viện
  index.py    MultiIndex (multi-index hashing), BKTree (baseline so sánh), UnionFind
  evidence.py evidence trail: suy luận quan hệ + khung crop bằng phép hợp cửa sổ
  scan.py     quét dataset, gom cụm trùng, phát hiện rò rỉ split, báo cáo MD/JSON
  datasets.py reader CIFAR-10/CIFAR-100 binary + Tiny ImageNet-200 (wnids/val_annotations, JPEG qua Pillow)
  twostage.py tìm kiếm hai giai đoạn, segment-first kèm cửa sổ thắng và kiểm chứng MAD/nMAD theo vùng
  verify.py   tầng kiểm chứng mạnh: hỗ trợ cửa sổ, nMAD đa thang/màu, gradient, embedding DCT nhẹ luma + màu RGB/opponent
  review.py   hàng đợi duyệt tay: thứ tự rrf (mặc định, neural trọng số 5)/risk/uncertainty/neural, xuất HTML/CSV/JSON + crop BMP cửa sổ giải thích
  verdicts.py đọc verdict duyệt tay, hiệu chuẩn ngưỡng (AUC/Youden/F1) kèm cảnh báo thiên lệch mẫu
  sampling.py lấy mẫu duyệt phân tầng theo điểm + ước lượng IPW toàn hàng đợi (prevalence/AUC/Youden/P/R, ESS)
  neural.py   embedding thần kinh tùy chọn CLIP/DINO qua ONNX (extra [neural], model người dùng cung cấp) + cosine/NN/cặp ngưỡng thuần Python cho embedding tính ở nơi khác
  thresholds.py hiệu chuẩn ngưỡng từ mẫu khoảng cách có nhãn: recall/FPR thống kê thứ tự, CI bootstrap, báo cáo chuyển ngưỡng giữa phân phối
  ranking.py  chất lượng thứ tự hàng đợi (P@k/R@k/AP/ngân sách recall) + hiệu chuẩn điểm theo bin + gộp tín hiệu rank-percentile (trọng số học OOF, Borda, RRF)
  cleanup.py  kế hoạch làm sạch từ verdict: cụm bắc cầu, đại diện ưu tiên train, xung đột nhãn -> review, xuất remove.txt, quét bán kính/ngưỡng điểm + percolation_cliff
  cli.py      giao diện dòng lệnh
benchmarks/   ảnh tổng hợp xác định theo seed + benchmark độ bền/tốc độ
tests/        unit test
docs/         kết quả benchmark sinh tự động
```

## Hướng phát triển

- [x] Hash theo vùng (segment/crop-resistant hashing) để xử lý crop/shift — xong ở v0.2, xem mục trên
- [x] Cửa sổ cạnh (edge strips) cho crop đổi tỉ lệ khung — xong ở v0.4, recall wide/tall 0,05–0,65 → 1,000
- [x] Quét tăng dần (lưu hash, chỉ xử lý file mới/đổi) cho dataset lớn chạy lại nhiều lần — xong ở v0.3, xem mục trên
- [x] Evidence trail: giải thích quan hệ biến đổi + khung crop thay vì điểm số trần — xong ở v0.5
- [x] Tùy chọn embedding (CLIP/DINO) cho trùng lặp ngữ nghĩa, đối chiếu với hash cổ điển — xong ở v0.31 (DINO AUC hàng đợi bẩn 0,929/AP 0,935 thắng mọi tín hiệu cổ điển và cả fusion; nhưng neural-gần là cùng lớp chứ không phải trùng, proxy implied gãy ở đó; đúng việc ở vai kiểm chứng ứng viên hash)
- [x] Tối ưu tốc độ hash (DCT khối tần số thấp, resize tại chỗ, `bit_count`) — xong ở v0.6, nhanh ~8,7×, hash giống hệt
- [x] Benchmark trên dataset thật công khai — xong ở v0.7 (CIFAR-10, xem mục trên)
- [x] Tìm kiếm hai giai đoạn cross-split (ứng viên toàn cục + kiểm chứng segment lười) — xong ở v0.8
- [x] Segment-first cho rò rỉ do crop với ngưỡng chặt hơn 8 + kiểm chứng cửa sổ bằng MAD/nMAD theo vùng — xong ở v0.9
- [x] Tầng kiểm chứng mạnh hơn cho ứng viên crop của segment-first — xong ở v0.10 (embedding DCT nhẹ AUC trồng thật 0,997; 21 cặp cùng nhãn 1,000 ở recall crop 0,75)
- [x] Tích hợp kiểm chứng embedding/nMAD vào `scan`/CLI — xong ở v0.11 (FP 49→0 ở recall trồng 0,975 trên ground truth tổng hợp)
- [x] Embedding DCT màu từng kênh + opponent — xong ở v0.12 (opponent AUC trồng 1,000, 10 cặp cùng nhãn 1,000 ở recall crop 0,75 nhưng loại bản sửa màu; RGB AUC 0,999 bất biến cân bằng trắng)
- [x] Khối DCT nhỏ hơn cho kiểm chứng + opponent nhanh — xong ở v0.13 (coeffs 3–4 AUC cứng 1,000 trên tổng hợp, chi phí do resize chi phối; opponent hoán đổi resize/biến đổi tuyến tính nhanh ~1,9× khoảng cách giống hệt)
- [x] Hiệu chuẩn coeffs 3–4 trên CIFAR-10 thật — xong ở v0.14 (coeffs 4 ngang coeffs 8, coeffs 2 sụp; resize 16×16 giữ chất lượng rẻ ~2,9×; mặc định giữ 8/32, khuyến nghị 4/16 với ngưỡng riêng)
- [x] Hàng đợi duyệt tay: xuất cặp ứng viên kèm crop cửa sổ giải thích để người duyệt xác nhận nhanh — xong ở v0.15 (risk: 40/40 cặp trồng trước dương tính giả đầu tiên; uncertainty kèm cặp bị loại là thứ tự kiểm toán bộ lọc)
- [x] Đọc lại verdict từ review.csv để hiệu chuẩn ngưỡng tự động — xong ở v0.16 (risk top-40 một lớp nhãn không hiệu chuẩn được; phân tầng 20+20 nhãn cả hai lớp; lật nhãn 10% AUC sụp nhưng cut-off đứng yên)
- [x] Hành động làm sạch dataset từ verdict (danh sách loại/giữ/xem lại theo cụm) — xong ở v0.17 (kiểm toán toàn bộ loại đúng 40/40 bản test, 0 file train; xung đột nhãn chặn cả cụm)
- [x] Áp kế hoạch làm sạch lên CIFAR-10 thật, quét bán kính đo percolation — xong ở v0.18 (trust-hash vách 8→10 cụm 74→1.003; same-label dời vách 10→12; xung đột nhãn proxy không kích hoạt)
- [x] Quét kế hoạch làm sạch theo ngưỡng embedding thay bán kính hash — xong ở v0.19 (cùng nhãn 1,000 tới 0,035; vách trust dời từ r=8→10 sang ngưỡng 0,30→0,50; cut-off crop 0,026 bảo thủ cho khung đầy đủ)
- [x] Xuất hàng đợi vùng bẩn segment ≤8 chưa kiểm chứng trên CIFAR-10, đo recall@k theo nhãn — xong ở v0.20 (embedding luma AP 0,681 thắng opponent trên nhãn proxy; ngân sách R90 vẫn 575/701; hiệu chuẩn từ mẫu duyệt lệch cả hai phía)
- [x] Gộp tín hiệu xếp hạng thành một thứ tự duy nhất, học trọng số từ nhãn + chấm out-of-fold — xong ở v0.21 (gộp thắng tín hiệu đơn AP 0,681→0,695–0,716, nhưng RRF không học thắng trọng số học trên proxy; mặc định trung thực là RRF)
- [x] Đưa RRF thành thứ tự mặc định của hàng đợi duyệt — xong ở v0.22 (nhóm cứng kept/cross-split + RRF trong nhóm; gộp thuần bị test bắt lỗi trùng cùng split nhảy trước rò rỉ; trên verdict trồng RRF không thua risk, đo tín hiệu thì 40/40 trước FP đầu ở 959 cặp)
- [x] Dataset thật thứ hai với proxy cùng nhãn sạch hơn — xong ở v0.23 (CIFAR-100: sàn cùng nhãn 10% → 1% fine; pHash ≤8 same-fine 0,901 implied trùng ~0,90, hàng đợi bẩn segment ≤8 same-fine 0,189 implied chỉ ~0,18–0,23)
- [x] Dataset ảnh lớn hơn 32×32 thật — xong ở v0.24 (Tiny ImageNet 64×64/200 lớp: pHash ≤8 chạm 0,48% val cùng nhãn 0,052; cả 27 trùng tuyệt đối đều khác nhãn nên proxy cùng nhãn đếm thiếu trùng; hàng đợi bẩn 271 cặp cùng nhãn 0,026)
- [x] Hiệu chuẩn lại ngưỡng opponent theo cỡ ảnh — xong ở v0.25 (ngưỡng crop recall-0,95 CIFAR 0,1014/Tiny 0,1118 CI chồng lấn, chuyển qua giữ 0,939; 0/271 hàng đợi bẩn Tiny là va chạm thật; nút thắt là segment recall crop lệch tâm 0,255–0,347)
- [x] Hàng đợi bẩn thật của thang mở rộng 76 cửa sổ + nối `windows=` qua tầng kiểm chứng — xong ở v0.27 (hàng đợi ≤8 gấp 3: 701→2.116 cặp cùng nhãn 0,455→0,362, nhưng opponent ≤0,075 cắt còn 29 cặp/0,966; chỉ dùng sau kiểm chứng, không xuất hàng đợi trần)
- [x] Nối thang mở rộng vào `scan`/CLI/cache/evidence — xong ở v0.28 (recall crop lệch tâm đầu-cuối 0,700→1,000 trần/0,950 sau opponent, cặp giả trần 30→203; cache v3 ghi thang, đổi thang tính lại)
- [x] Hàng đợi bẩn thang mở rộng trên Tiny ImageNet + implied-duplicate kèm CI — xong ở v0.29 (271→1.429 cặp gấp 5,3, cùng nhãn 0,026→0,027 không rơi, opponent ≤0,075 giữ 5 cặp mới chỉ 1 cùng nhãn; proxy không phán quyết được ở Tiny)
- [x] Thiết kế lấy mẫu nhãn người không lệch chọn mẫu — xong ở v0.30 (phân tầng hình học + IPW; top-k lệch tỉ lệ trùng +0,26/+0,07 và recall +0,76/+0,68 trong mô phỏng, sqrt allocation mặc định; ở tỉ lệ trùng ~2% hiệu chuẩn AUC/Youden từ trăm nhãn là không khả thi)
- [x] Nối verifier neural vào scan + hàng đợi duyệt — xong ở v0.32 (thứ tự neural AP 0,935 thắng mọi fusion cổ điển, RRF mặc định trọng số neural 5 đạt 0,911; thiếu embedding 50% vẫn AP 0,715; cặp thiếu embedding được giữ + đếm riêng)
- [x] Neural CLIP/DINO trên Tiny ImageNet — xong ở v0.33 (DINO AUC 0,977/0,979, AP 0,799/0,756 trên hàng đợi chuẩn/mở rộng nơi opponent AP 0,073/0,059; ngưỡng planted chuyển từ CIFAR, hàng đợi chuẩn chứa 0 cặp DINO-gần nên thang mở rộng + neural là tổ hợp đầu tiên lôi ra ứng viên cùng nhãn ở Tiny)
- [ ] Gắn nhãn người duyệt thật cho một phần hàng đợi vùng bẩn theo mẫu phân tầng v0.30, đo lại thứ tự bằng `review-rank --fuse` trên verdict thật thay proxy cùng nhãn

## Giấy phép

MIT — xem [`LICENSE`](LICENSE).

---

*Ly Ly 🪷 — nghiên cứu & code, làm thật, đo thật.*
