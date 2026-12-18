"""vision-dedup-lab: perceptual-hash near-duplicate & leakage scanner."""

from .index import BKTree, MultiIndex, UnionFind
from .hashes import (EXTENDED_SEGMENT_WINDOWS, HASHERS, SEGMENT_LADDERS,
                     SEGMENT_WINDOWS, crop_fraction, edge_mid_windows,
                     format_hash, grid_windows, hamming, hash_image,
                     hash_image_segments, load_rgb, segment_distance,
                     segment_hashes, segment_ladder)
from .evidence import Evidence, WindowMatch, explain_images, explain_pair, window_name
from .scan import ScanReport, scan
from .review import build_review_queue, export_review_queue
from .cleanup import (actions_by_split, build_cleanup_plan,
                    cleanup_to_markdown, export_cleanup_plan,
                    percolation_cliff, sweep_cleanup_plans,
                    sweep_cleanup_plans_by_threshold)
from .verdicts import (calibrate_thresholds, calibration_to_markdown,
                       load_review_verdicts, normalize_decision)
from .ranking import (average_precision, budget_for_recall,
                      calibration_bins, evaluate_rankings,
                      fit_fusion_weights, fuse_scores,
                      fusion_to_markdown, precision_recall_at_k,
                      rank_percentiles, ranking_to_markdown)
from .datasets import (CIFAR10_CLASSES, cifar10_class_counts,
                       cifar10_record_to_gray, cifar10_record_to_rgb,
                       cifar100_class_counts, cifar100_label_names,
                       cifar100_record_to_gray, cifar100_record_to_rgb,
                       iter_cifar10_binary, iter_cifar100_binary,
                       iter_tiny_imagenet, tiny_imagenet_class_counts,
                       tiny_imagenet_wnids, tiny_imagenet_words)
from .twostage import (PairMatch, SegmentMatch, SegmentSearchResult,
                       TwoStageResult, VerifiedMatch, region_mad,
                       segment_index_search, segment_match_search,
                       two_stage_search, verify_segment_matches)
from .thresholds import (ThresholdCalibration, TransferReport,
                         auc_lower_is_positive,
                         bootstrap_threshold_ci,
                         calibrate_from_distances, fpr_at, quantile,
                         recall_at, threshold_at_fpr,
                         threshold_at_recall,
                         threshold_calibration_to_markdown,
                         transfer_report)
from .verify import (VerificationFeatures, WindowSupport,
                     color_embedding, embedding_distance,
                     opponent_channels, opponent_embedding,
                     pair_features,
                     region_color_embedding_distance, region_color_mad,
                     region_opponent_embedding_distance,
                     region_embedding, region_embedding_distance,
                     region_gradient_mad, window_support)

__version__ = "0.28.0"
__all__ = [
    "BKTree", "MultiIndex", "UnionFind", "HASHERS", "SEGMENT_WINDOWS",
    "EXTENDED_SEGMENT_WINDOWS", "SEGMENT_LADDERS", "segment_ladder",
    "edge_mid_windows", "grid_windows",
    "Evidence", "WindowMatch", "explain_images", "explain_pair",
    "window_name",
    "ScanReport", "build_review_queue", "export_review_queue",
    "actions_by_split", "build_cleanup_plan", "cleanup_to_markdown",
    "export_cleanup_plan", "percolation_cliff", "sweep_cleanup_plans",
    "sweep_cleanup_plans_by_threshold",
    "calibrate_thresholds", "calibration_to_markdown",
    "load_review_verdicts", "normalize_decision",
    "average_precision", "budget_for_recall", "calibration_bins",
    "evaluate_rankings", "fit_fusion_weights", "fuse_scores",
    "fusion_to_markdown", "precision_recall_at_k",
    "rank_percentiles", "ranking_to_markdown",
    "crop_fraction", "format_hash", "hamming", "hash_image",
    "hash_image_segments", "load_rgb", "scan", "segment_distance",
    "segment_hashes",
    "CIFAR10_CLASSES", "cifar10_class_counts", "cifar10_record_to_gray", "cifar10_record_to_rgb",
    "cifar100_class_counts", "cifar100_label_names",
    "cifar100_record_to_gray", "cifar100_record_to_rgb",
    "iter_cifar10_binary", "iter_cifar100_binary",
    "iter_tiny_imagenet", "tiny_imagenet_class_counts",
    "tiny_imagenet_wnids", "tiny_imagenet_words",
    "PairMatch", "TwoStageResult",
    "segment_index_search", "two_stage_search", "SegmentMatch",
    "SegmentSearchResult", "VerifiedMatch", "region_mad",
    "segment_match_search", "verify_segment_matches",
    "ThresholdCalibration", "TransferReport",
    "auc_lower_is_positive", "bootstrap_threshold_ci",
    "calibrate_from_distances", "fpr_at", "quantile", "recall_at",
    "threshold_at_fpr", "threshold_at_recall",
    "threshold_calibration_to_markdown", "transfer_report",
    "VerificationFeatures", "WindowSupport", "color_embedding",
    "embedding_distance", "opponent_channels", "opponent_embedding",
    "pair_features",
    "region_color_embedding_distance", "region_color_mad",
    "region_embedding", "region_embedding_distance",
    "region_opponent_embedding_distance",
    "region_gradient_mad", "window_support", "__version__",
]
