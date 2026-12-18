"""Command-line interface: `vision-dedup scan|hash|explain|review-sample|review-calibrate|review-rank|cleanup-plan|embed|embed-pairs`."""
from __future__ import annotations

import argparse
import csv
import json
import sys

from .evidence import explain_pair
from .hashes import (format_hash, hamming, hash_image,
                     hash_image_segments, segment_distance,
                     segment_ladder)
from .cleanup import (build_cleanup_plan, cleanup_to_markdown,
                      export_cleanup_plan, percolation_cliff,
                      sweep_cleanup_plans_by_threshold)
from .review import export_review_queue
from .ranking import (evaluate_rankings, fit_fusion_weights,
                      fusion_to_markdown, ranking_to_markdown)
from .verdicts import (SIGNALS, calibrate_thresholds,
                       calibration_to_markdown, load_review_verdicts)
from .sampling import (ALLOCATIONS, stratified_review_sample,
                       weighted_estimates, weighted_to_markdown)
from .neural import (PRESETS, OnnxEmbedder, load_embeddings,
                     pairs_below_threshold, save_embeddings)
from .scan import scan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vision-dedup",
        description="Tìm ảnh trùng/gần trùng và rò rỉ train/val/test "
                    "bằng perceptual hash + multi-index hashing.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="quét một thư mục dataset")
    p_scan.add_argument("root")
    p_scan.add_argument("--method",
                        choices=["ahash", "dhash", "phash", "segment"],
                        default="phash",
                        help="segment = hash theo cửa sổ, chống crop/reframe")
    p_scan.add_argument("--segment-ladder",
                        choices=["standard", "extended"],
                        default="standard",
                        help="thang cửa sổ segment: standard 35 cửa sổ "
                             "(mặc định) hoặc extended 76 cửa sổ lưới "
                             "vị trí bắt crop lệch tâm (v0.26 recall "
                             "0,255→0,988) — hàng đợi ứng viên chưa "
                             "kiểm chứng gấp ~3 (v0.27) nên dùng kèm "
                             "--verify-opponent-embedding")
    p_scan.add_argument("--threshold", type=int, default=None,
                        help="ngưỡng Hamming tối đa để coi là gần trùng "
                             "(mặc định 10; segment: 8)")
    p_scan.add_argument("--format", choices=["md", "json"], default="md")
    p_scan.add_argument("--output", help="ghi báo cáo ra file thay vì stdout")
    p_scan.add_argument("--cache", metavar="PATH",
                        help="cache hash tăng dần (JSON): quét lại chỉ "
                             "tính file mới/đổi, file cũ dùng lại hash")
    p_scan.add_argument("--verify-embedding", type=float, default=None,
                        metavar="MAX",
                        help="chỉ segment: loại cặp ứng viên có khoảng "
                             "cách embedding DCT cửa sổ thắng > MAX "
                             "(v0.10 CIFAR-10: 0.072; hiệu chuẩn lại "
                             "theo dataset)")
    p_scan.add_argument("--verify-nmad", type=float, default=None,
                        metavar="MAX",
                        help="chỉ segment: loại cặp ứng viên có nMAD16 "
                             "cửa sổ thắng > MAX (v0.9 CIFAR-10: 15)")
    p_scan.add_argument("--verify-color-embedding", type=float,
                        default=None, metavar="MAX",
                        help="chỉ segment: loại cặp ứng viên có khoảng "
                             "cách embedding DCT màu từng kênh > MAX "
                             "(hiệu chuẩn theo dataset)")
    p_scan.add_argument("--verify-opponent-embedding", type=float,
                        default=None, metavar="MAX",
                        help="chỉ segment: loại cặp ứng viên có khoảng "
                             "cách embedding DCT opponent Y/R-G/B-Y "
                             "> MAX (chặt nhất nhưng loại cả bản "
                             "trùng đã sửa màu; hiệu chuẩn theo "
                             "dataset)")
    p_scan.add_argument("--verify-coeffs", type=int, default=8,
                        metavar="N",
                        help="kích thước khối DCT NxN cho mọi kiểm "
                             "chứng embedding (2..32, mặc định 8; "
                             "4 rẻ hơn nhưng phải hiệu chuẩn lại "
                             "ngưỡng)")
    p_scan.add_argument("--verify-size", type=int, default=32,
                        metavar="N",
                        help="kích thước resize cửa sổ NxN cho kiểm "
                             "chứng embedding (coeffs..64, mặc định "
                             "32; v0.14 CIFAR-10: coeffs 4 + size 16 "
                             "ngang coeffs 8 + size 32 mà rẻ ~3 lần, "
                             "ngưỡng riêng)")
    p_scan.add_argument("--review-dir", metavar="DIR",
                        help="xuất hàng đợi duyệt tay vào DIR: "
                             "index.html (crop cửa sổ thắng cạnh nhau) "
                             "+ review.csv (cột decision/notes) + "
                             "review.json + crops/*.bmp")
    p_scan.add_argument("--neural-embeddings", metavar="FILE",
                        help="file JSON embedding CLIP/DINO (từ lệnh "
                             "embed; khóa phải khớp đường dẫn tương "
                             "đối trong dataset) — đo neural_distance "
                             "cho mọi cặp ứng viên, cặp thiếu "
                             "embedding được giữ và đếm riêng")
    p_scan.add_argument("--verify-neural", type=float, default=None,
                        metavar="MAX",
                        help="loại cặp ứng viên có neural_distance > "
                             "MAX (cần --neural-embeddings; ngưỡng "
                             "theo model/dataset, hiệu chuẩn bằng "
                             "verdict duyệt tay)")
    p_scan.add_argument("--review-order",
                        choices=["rrf", "risk", "uncertainty", "neural"],
                        default="rrf",
                        help="rrf = gộp hạng mọi tín hiệu kiểm chứng "
                             "(mặc định v0.22, thắng tín hiệu đơn và "
                             "trọng số học ở v0.21; neural_distance "
                             "vào gộp với trọng số 5 ở v0.32); risk = "
                             "rò rỉ chắc chắn trước; uncertainty = cặp "
                             "sát ngưỡng (khó quyết nhất) trước; "
                             "neural = neural_distance tăng dần trong "
                             "nhóm cứng, thiếu embedding xếp cuối nhóm")
    p_scan.add_argument("--review-include-rejected", action="store_true",
                        help="đưa cả cặp bị kiểm chứng loại vào hàng "
                             "đợi (kiểm toán âm tính giả của bộ lọc)")
    p_scan.add_argument("--review-limit", type=int, default=None,
                        metavar="N", help="chỉ xuất N cặp đầu hàng đợi")
    p_scan.add_argument("--fail-on-leakage", action="store_true",
                        help="thoát mã 2 nếu phát hiện rò rỉ (dùng cho CI)")

    p_hash = sub.add_parser("hash", help="tính hash của một hoặc hai ảnh")
    p_hash.add_argument("images", nargs="+")
    p_hash.add_argument("--method",
                        choices=["ahash", "dhash", "phash", "segment"],
                        default="phash")
    p_hash.add_argument("--segment-ladder",
                        choices=["standard", "extended"],
                        default="standard",
                        help="thang cửa sổ segment: standard 35 cửa sổ "
                             "(mặc định) hoặc extended 76 cửa sổ lưới "
                             "vị trí bắt crop lệch tâm (v0.26 recall "
                             "0,255→0,988) — hàng đợi ứng viên chưa "
                             "kiểm chứng gấp ~3 (v0.27) nên dùng kèm "
                             "--verify-opponent-embedding")

    p_explain = sub.add_parser(
        "explain", help="giải thích vì sao hai ảnh khớp (evidence trail)")
    p_explain.add_argument("image_a")
    p_explain.add_argument("image_b")
    p_explain.add_argument("--threshold", type=int, default=8,
                           help="ngưỡng Hamming cửa sổ (mặc định 8)")
    p_explain.add_argument("--format", choices=["text", "json"],
                           default="text")
    p_explain.add_argument("--segment-ladder",
                        choices=["standard", "extended"],
                        default="standard",
                        help="thang cửa sổ segment: standard 35 cửa sổ "
                             "(mặc định) hoặc extended 76 cửa sổ lưới "
                             "vị trí bắt crop lệch tâm (v0.26 recall "
                             "0,255→0,988) — hàng đợi ứng viên chưa "
                             "kiểm chứng gấp ~3 (v0.27) nên dùng kèm "
                             "--verify-opponent-embedding")


    p_sample = sub.add_parser(
        "review-sample",
        help="chọn mẫu duyệt tay phân tầng theo điểm từ hàng đợi "
             "chưa nhãn, ghi trọng số thiết kế để hiệu chuẩn IPW "
             "không lệch chọn mẫu như duyệt top-k")
    p_sample.add_argument("review_file",
                          help="review.csv hoặc review.json chưa nhãn")
    p_sample.add_argument("--budget", type=int, required=True,
                          help="số cặp người duyệt sẽ gắn nhãn")
    p_sample.add_argument("--score", default="distance",
                          help="cột điểm để phân tầng (mặc định "
                               "distance; vd opponent_embedding_distance)")
    p_sample.add_argument("--strata", type=int, default=10,
                          help="số tầng điểm (mặc định 10, tầng đầu "
                               "mịn hơn tầng đuôi)")
    p_sample.add_argument("--allocation", choices=list(ALLOCATIONS),
                          default="sqrt",
                          help="phân bổ nhãn giữa các tầng (mặc định "
                               "sqrt: cân bằng tìm trùng và cỡ mẫu "
                               "hiệu dụng)")
    p_sample.add_argument("--seed", type=int, default=0,
                          help="seed lấy mẫu, ghi lại để tái lập")
    p_sample.add_argument("--out", required=True,
                          help="file CSV mẫu đã chọn để người duyệt "
                               "điền decision")

    p_cal = sub.add_parser(
        "review-calibrate",
        help="đọc verdict đã điền trong review.csv/review.json, "
             "hiệu chuẩn ngưỡng cho lần quét sau")
    p_cal.add_argument("review_file",
                       help="review.csv hoặc review.json đã điền decision")
    p_cal.add_argument("--format", choices=["md", "json"], default="md")
    p_cal.add_argument("--output", help="ghi báo cáo ra file thay vì stdout")
    p_cal.add_argument("--current-threshold", type=float, default=None,
                       help="ngưỡng Hamming đang dùng, để chấm trên nhãn")
    p_cal.add_argument("--current-embedding", type=float, default=None)
    p_cal.add_argument("--current-nmad", type=float, default=None)
    p_cal.add_argument("--current-color-embedding", type=float,
                       default=None)
    p_cal.add_argument("--current-opponent-embedding", type=float,
                       default=None)
    p_cal.add_argument("--current-neural", type=float, default=None)

    p_rank = sub.add_parser(
        "review-rank",
        help="đọc verdict đã điền, chấm chất lượng thứ tự hàng đợi "
             "(P@k/R@k/AP từng tín hiệu + hiệu chuẩn điểm theo bin)")
    p_rank.add_argument("review_file",
                        help="review.csv hoặc review.json đã điền decision")
    p_rank.add_argument("--ks", default="10,20,40,80,160",
                        help="các ngân sách duyệt k, cách nhau dấu phẩy")
    p_rank.add_argument("--bins", type=int, default=10,
                        help="số bin hiệu chuẩn đều số lượng")
    p_rank.add_argument("--format", choices=["md", "json"], default="md")
    p_rank.add_argument("--output", help="ghi báo cáo ra file thay vì stdout")
    p_rank.add_argument("--fuse", action="store_true",
                        help="học trọng số gộp mọi tín hiệu thành một "
                             "thứ tự duy nhất (rank-percentile, trọng "
                             "số không âm) và chấm out-of-fold so với "
                             "gộp đều/RRF/tín hiệu đơn tốt nhất; cần "
                             "ít nhất 5 cặp mỗi lớp đủ tín hiệu")
    p_rank.add_argument("--fuse-folds", type=int, default=5,
                        help="số fold phân tầng cho --fuse (mặc định 5)")

    p_clean = sub.add_parser(
        "cleanup-plan",
        help="từ verdict đã điền, xuất kế hoạch giữ/loại/xem lại "
             "theo cụm trùng (chỉ xuất danh sách, không xóa file)")
    p_clean.add_argument("review_file",
                         help="review.csv hoặc review.json đã điền decision")
    p_clean.add_argument("--out-dir", metavar="DIR",
                         help="ghi cleanup.csv/json/md + remove.txt vào DIR")
    p_clean.add_argument("--include-kept", action="store_true",
                         help="tin cả cặp kept chưa duyệt tay "
                              "(đánh dấu unconfirmed, mặc định không "
                              "vào remove.txt)")
    p_clean.add_argument("--include-unconfirmed", action="store_true",
                         help="đưa cả đề xuất loại chưa duyệt tay vào remove.txt")
    p_clean.add_argument("--keep-split", default="train",
                         help="split ưu tiên giữ đại diện cụm (mặc định train)")
    p_clean.add_argument("--sweep-thresholds", metavar="T1,T2,...",
                         help="thay vì một kế hoạch, quét kế hoạch theo "
                              "các ngưỡng điểm này (vd 0.01,0.02,0.05) "
                              "để thấy vách percolation trước khi tin "
                              "một ngưỡng duy nhất")
    p_clean.add_argument("--sweep-score", default="distance",
                         help="cột điểm để quét (mặc định distance; vd "
                              "opponent_embedding_distance, nmad16). "
                              "Cặp không có điểm này — verdict người "
                              "duyệt — tham gia mọi ngưỡng")
    p_clean.add_argument("--format", choices=["md", "json"], default="md")

    p_embed = sub.add_parser(
        "embed",
        help="embedding thần kinh (CLIP/DINO qua ONNX, extra tùy chọn "
             "[neural]) cho các file ảnh -> JSON; model do người dùng "
             "cung cấp, gói không tải trọng số")
    p_embed.add_argument("images", nargs="+")
    p_embed.add_argument("--model", required=True,
                         help="file .onnx của vision encoder")
    p_embed.add_argument("--preset", required=True,
                         choices=sorted(PRESETS),
                         help="họ tiền xử lý của model (mean/std/crop); "
                              "sai preset làm embedding tệ đi âm thầm "
                              "nên bắt buộc chọn tường minh")
    p_embed.add_argument("--out", required=True,
                         help="file JSON embedding đầu ra (ghi kèm tên "
                              "preset làm provenance)")
    p_embed.add_argument("--batch-size", type=int, default=16)

    p_pairs = sub.add_parser(
        "embed-pairs",
        help="từ file embedding JSON, liệt kê cặp cosine distance "
             "<= ngưỡng (chính xác O(n^2), hợp hàng đợi ứng viên; "
             "quét ngưỡng trước khi tin một ngưỡng — v0.18)")
    p_pairs.add_argument("embeddings_file")
    p_pairs.add_argument("--max-distance", type=float, required=True)
    p_pairs.add_argument("--format", choices=["md", "json"], default="md")

    args = parser.parse_args(argv)


    if args.command == "review-sample":
        try:
            items = load_review_verdicts(args.review_file)
            sample = stratified_review_sample(
                items, budget=args.budget, score_key=args.score,
                strata=args.strata, allocation=args.allocation,
                seed=args.seed)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        fields = ["rank", "a", "b", "status", "cross_split",
                  "split_a", "split_b", "leakage", *SIGNALS,
                  "stratum", "stratum_size", "inclusion_probability",
                  "sampling_weight", "decision", "notes"]
        with open(args.out, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields,
                                    extrasaction="ignore")
            writer.writeheader()
            for item in sample:
                writer.writerow({**item, "decision": item["decision"]})
        print(f"Đã chọn {len(sample)}/{len(items)} cặp phân tầng theo "
              f"`{args.score}` (allocation {args.allocation}, seed "
              f"{args.seed}) -> {args.out}; điền decision rồi chạy "
              "review-calibrate để nhận ước lượng IPW toàn hàng đợi.")
        return 0

    if args.command == "cleanup-plan":
        try:
            items = load_review_verdicts(args.review_file)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.sweep_thresholds:
            if args.out_dir:
                parser.error("--sweep-thresholds không ghi --out-dir: "
                             "quét để chọn ngưỡng trước, rồi chạy lại "
                             "không quét để xuất kế hoạch")
            try:
                thresholds = [float(t) for t in
                              args.sweep_thresholds.split(",") if t.strip()]
            except ValueError:
                parser.error("--sweep-thresholds phải là danh sách số "
                             "cách nhau bằng dấu phẩy")
            if not thresholds:
                parser.error("--sweep-thresholds rỗng")
            try:
                rows = sweep_cleanup_plans_by_threshold(
                    items, thresholds, score_key=args.sweep_score,
                    keep_split=args.keep_split,
                    include_kept=args.include_kept)
            except ValueError as exc:
                parser.error(str(exc))
            cliff = percolation_cliff(rows)
            if args.format == "json":
                print(json.dumps({"score_key": args.sweep_score,
                                  "rows": rows, "cliff": cliff},
                                 ensure_ascii=False, indent=2))
            else:
                print(f"# Quét kế hoạch làm sạch theo "
                      f"`{args.sweep_score}`\n")
                print("| ngưỡng | cặp | cụm | cụm lớn nhất | loại | "
                      "xem lại |")
                print("|---:|---:|---:|---:|---:|---:|")
                for row in rows:
                    print(f"| {row['threshold']:g} | "
                          f"{row['pairs_used']} | {row['components']} | "
                          f"{row['largest_component']} | "
                          f"{row['remove']} | {row['review_files']} |")
                if cliff:
                    print(f"\nVách percolation (cụm lớn nhất): "
                          f"{cliff['before']} → {cliff['after']} "
                          f"(×{cliff['ratio']:.2f}) khi ngưỡng qua "
                          f"{cliff['from_threshold']:g} → "
                          f"{cliff['to_threshold']:g}. Ngưỡng ngay "
                          f"trước vách là ngưỡng cuối còn ở chế độ "
                          f"cụm nhỏ — chưa chắc là ngưỡng nên dùng, "
                          f"còn phụ thuộc độ chính xác tại đó.")
            return 0
        plan = build_cleanup_plan(items, include_kept=args.include_kept,
                                  keep_split=args.keep_split)
        if args.out_dir:
            paths = export_cleanup_plan(
                plan, args.out_dir,
                include_unconfirmed=args.include_unconfirmed)
            print(cleanup_to_markdown(plan))
            print("Đã ghi: " + ", ".join(paths.values()))
        elif args.format == "json":
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        else:
            print(cleanup_to_markdown(plan))
        return 0

    if args.command == "review-rank":
        try:
            items = load_review_verdicts(args.review_file)
            ks = [int(t) for t in args.ks.split(",") if t.strip()]
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if not ks or args.bins < 1:
            parser.error("--ks phải là danh sách số nguyên dương, "
                         "--bins >= 1")
        rows = []
        for item in items:
            row = {"label": (True if item["decision"] == "duplicate"
                             else False
                             if item["decision"] == "not_duplicate"
                             else None)}
            try:
                row["queue_rank"] = float(item["rank"])
            except (TypeError, ValueError):
                row["queue_rank"] = None
            for signal in SIGNALS:
                row[signal] = item.get(signal)
            rows.append(row)
        score_keys = (["queue_rank"] if any(
            r["queue_rank"] is not None for r in rows) else []) + [
            s for s in SIGNALS if any(r[s] is not None for r in rows)]
        if not score_keys:
            parser.error("file verdict không có cột điểm/rank nào để chấm")
        try:
            result = evaluate_rankings(rows, label_key="label",
                                       score_keys=score_keys, ks=ks,
                                       n_bins=args.bins)
            if args.fuse:
                # queue_rank is the order being audited, not a
                # signal to learn from -- fusing it in would let
                # the queue grade its own homework.
                fuse_keys = [s for s in SIGNALS
                             if any(r[s] is not None for r in rows)]
                result["fusion"] = fit_fusion_weights(
                    rows, label_key="label", score_keys=fuse_keys,
                    ks=ks, folds=args.fuse_folds)
        except ValueError as exc:
            parser.error(str(exc))
        if args.format == "json":
            text = json.dumps(result, ensure_ascii=False, indent=2)
        else:
            text = ranking_to_markdown(result)
            if "fusion" in result:
                text += "\n" + fusion_to_markdown(result["fusion"])
        if args.output:
            with open(args.output, "w", encoding="utf-8") as fh:
                fh.write(text + ("" if text.endswith("\n") else "\n"))
            print(f"Đã ghi chấm thứ tự: {args.output} "
                  f"({result['labelled']}/{result['total']} cặp đã nhãn)")
        else:
            print(text, end="" if text.endswith("\n") else "\n")
        return 0 if result["labelled"] else 1

    if args.command == "review-calibrate":
        try:
            items = load_review_verdicts(args.review_file)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        current = {"distance": args.current_threshold,
                   "embedding_distance": args.current_embedding,
                   "nmad16": args.current_nmad,
                   "color_embedding_distance":
                       args.current_color_embedding,
                   "opponent_embedding_distance":
                       args.current_opponent_embedding,
                   "neural_distance": args.current_neural}
        result = calibrate_thresholds(items, current=current)
        weighted = {}
        if any(item.get("sampling_weight") is not None
               for item in items):
            for signal in SIGNALS:
                if any(item.get(signal) is not None
                       and item["decision"] in ("duplicate",
                                                "not_duplicate")
                       for item in items):
                    try:
                        weighted[signal] = weighted_estimates(
                            items, score_key=signal,
                            threshold=current.get(signal))
                    except ValueError:
                        pass
        if weighted:
            result["weighted"] = weighted
        if args.format == "json":
            text = json.dumps(result, ensure_ascii=False, indent=2)
        else:
            text = calibration_to_markdown(result)
            for signal, est in weighted.items():
                text += "\n" + weighted_to_markdown(est)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as fh:
                fh.write(text + ("" if text.endswith("\n") else "\n"))
            print(f"Đã ghi hiệu chuẩn: {args.output} "
                  f"({result['labelled']}/{result['total']} cặp đã nhãn)")
        else:
            print(text, end="" if text.endswith("\n") else "\n")
        return 0 if result["labelled"] else 1

    if args.command == "explain":
        if not 0 <= args.threshold <= 64:
            parser.error("--threshold phải nằm trong 0..64")
        windows = segment_ladder(args.segment_ladder)
        evidence = explain_pair(
            hash_image_segments(args.image_a, windows=windows),
            hash_image_segments(args.image_b, windows=windows),
            threshold=args.threshold, windows=windows)
        if args.format == "json":
            print(json.dumps(evidence.to_dict(),
                             ensure_ascii=False, indent=2))
        else:
            print(f"{args.image_a} ↔ {args.image_b}")
            print(evidence.summary())
            for m in evidence.trail:
                d = m.to_dict()
                print(f"  trail: {d['window_a']} ↔ {d['window_b']} "
                      f"distance={d['distance']}")
        return 0 if evidence.is_match else 1

    if args.command == "hash":
        if args.segment_ladder != "standard" \
                and args.method != "segment":
            parser.error("--segment-ladder extended chỉ dùng với "
                         "--method segment")
        if args.method == "segment":
            seg_values = []
            for path in args.images:
                segs = hash_image_segments(
                    path, windows=segment_ladder(args.segment_ladder))
                seg_values.append(segs)
                print(" ".join(format_hash(h) for h in segs) + f"  {path}")
            if len(seg_values) == 2:
                print("segment distance (min over window pairs): "
                      f"{segment_distance(seg_values[0], seg_values[1])}")
            return 0
        values = []
        for path in args.images:
            value = hash_image(path, args.method)
            values.append(value)
            print(f"{format_hash(value)}  {path}")
        if len(values) == 2:
            print(f"hamming distance: {hamming(values[0], values[1])}")
        return 0

    if args.command == "embed":
        try:
            embedder = OnnxEmbedder(args.model, args.preset,
                                    batch_size=args.batch_size)
            embeddings = embedder.embed_paths(args.images)
        except (OSError, ValueError, ImportError) as exc:
            parser.error(str(exc))
        save_embeddings(args.out, embeddings, model=args.preset)
        dim = len(next(iter(embeddings.values())))
        print(f"Đã embedding {len(embeddings)} ảnh "
              f"({args.preset}, {dim} chiều) -> {args.out}; "
              f"dùng embed-pairs --max-distance để liệt kê cặp gần.")
        return 0

    if args.command == "embed-pairs":
        try:
            model, embeddings = load_embeddings(args.embeddings_file)
            pairs = pairs_below_threshold(embeddings, args.max_distance)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.format == "json":
            print(json.dumps(
                {"model": model, "max_distance": args.max_distance,
                 "pairs": [{"a": a, "b": b, "cosine_distance": d}
                           for a, b, d in pairs]},
                ensure_ascii=False, indent=2))
        else:
            print(f"# Cặp embedding gần (model: {model or 'không ghi'}, "
                  f"cosine distance <= {args.max_distance:g})\n")
            print("| a | b | cosine distance |")
            print("|---|---|---:|")
            for a, b, d in pairs:
                print(f"| {a} | {b} | {d:.4f} |")
            print(f"\n{len(pairs)} cặp / {len(embeddings)} embedding.")
        return 0

    threshold = args.threshold
    if threshold is None:
        threshold = 8 if args.method == "segment" else 10
    if not 0 <= threshold <= 64:
        parser.error("--threshold phải nằm trong 0..64")
    if args.segment_ladder != "standard" and args.method != "segment":
        parser.error("--segment-ladder extended chỉ dùng với "
                     "--method segment")
    if (args.verify_embedding is not None or args.verify_nmad is not None
            or args.verify_color_embedding is not None
            or args.verify_opponent_embedding is not None) \
            and args.method != "segment":
        parser.error("--verify-embedding/--verify-nmad/"
                     "--verify-color-embedding/"
                     "--verify-opponent-embedding chỉ dùng với "
                     "--method segment")
    if args.verify_embedding is not None \
            and not 0.0 <= args.verify_embedding <= 2.0:
        parser.error("--verify-embedding phải nằm trong 0..2")
    if args.verify_nmad is not None and args.verify_nmad < 0:
        parser.error("--verify-nmad phải >= 0")
    if args.verify_color_embedding is not None \
            and not 0.0 <= args.verify_color_embedding <= 2.0:
        parser.error("--verify-color-embedding phải nằm trong 0..2")
    if args.verify_opponent_embedding is not None \
            and not 0.0 <= args.verify_opponent_embedding <= 2.0:
        parser.error("--verify-opponent-embedding phải nằm trong 0..2")
    if not 2 <= args.verify_coeffs <= 32:
        parser.error("--verify-coeffs phải nằm trong 2..32")
    if not args.verify_coeffs <= args.verify_size <= 64:
        parser.error("--verify-size phải nằm trong coeffs..64")
    if args.review_limit is not None and args.review_limit < 1:
        parser.error("--review-limit phải >= 1")
    if args.verify_neural is not None and not args.neural_embeddings:
        parser.error("--verify-neural cần --neural-embeddings")
    if (args.verify_neural is not None
            and not 0.0 <= args.verify_neural <= 2.0):
        parser.error("--verify-neural phải nằm trong 0..2")
    neural_model, neural_embeddings = None, None
    if args.neural_embeddings:
        try:
            neural_model, neural_embeddings = load_embeddings(
                args.neural_embeddings)
        except (OSError, ValueError) as exc:
            parser.error(f"--neural-embeddings: {exc}")
    report = scan(args.root, method=args.method, threshold=threshold,
                  cache_path=args.cache,
                  verify_embedding_max=args.verify_embedding,
                  verify_nmad_max=args.verify_nmad,
                  verify_color_embedding_max=args.verify_color_embedding,
                  verify_opponent_embedding_max=
                  args.verify_opponent_embedding,
                  verify_coeffs=args.verify_coeffs,
                  verify_size=args.verify_size,
                  segment_ladder_name=args.segment_ladder,
                  neural_embeddings=neural_embeddings,
                  neural_model=neural_model,
                  verify_neural_max=args.verify_neural)
    if neural_embeddings is not None:
        print(f"Neural verifier: model {neural_model}, đo được "
              f"{report.neural_pairs_measured} cặp, thiếu embedding "
              f"{report.neural_pairs_missing} cặp"
              + (" (khóa embedding phải khớp đường dẫn tương đối "
                 "trong dataset)" if report.neural_pairs_missing
                 and not report.neural_pairs_measured else ""),
              file=sys.stderr)
    if args.review_dir:
        items = export_review_queue(
            report, args.review_dir,
            include_rejected=args.review_include_rejected,
            order=args.review_order, limit=args.review_limit)
        print(f"Đã xuất hàng đợi duyệt tay: {args.review_dir} "
              f"({len(items)} cặp, thứ tự {args.review_order})",
              file=sys.stderr)
    text = (json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
            if args.format == "json" else report.to_markdown())
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text + ("\n" if not text.endswith("\n") else ""))
        print(f"Đã ghi báo cáo: {args.output} "
              f"({len(report.records)} ảnh, {len(report.pairs)} cặp gần trùng, "
              f"{len(report.leakage)} cặp rò rỉ"
              + (f", {len(report.rejected_pairs)} cặp bị kiểm chứng loại"
                 if report.verification_enabled else "") + ")")
    else:
        print(text)
    if args.fail_on_leakage and report.leakage:
        print(f"LEAKAGE: {len(report.leakage)} cặp ảnh gần trùng nằm ở "
              "hai split khác nhau.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
