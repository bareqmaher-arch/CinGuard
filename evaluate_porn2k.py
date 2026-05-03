"""
evaluate_porn2k.py
==================
Evaluate CineGuard on the official Pornography-2k benchmark dataset.
(Rocha et al., Forensic Science International, 2016)

Protocol:
  - Video-level binary classification: Pornographic vs Non-Pornographic
  - If CineGuard detects ANY qualifying scene  -> predicted Positive
  - If CineGuard detects NO qualifying scenes  -> predicted Negative
  - Metrics: ACC = (TPR + TNR) / 2  and  F2 (beta=2)
  - 5x2 cross-validation folds (test sets only)

Key tuning parameters:
  --threshold      NSFW score threshold (lower = more sensitive)
  --categories     Comma-separated list of categories that count as PORN
                   Default: nudity,sexual   (kissing/suggestive excluded —
                   they appear in regular movies and cause false alarms)
  --min_scenes     Minimum number of qualifying scenes to call a video PORN
  --min_confidence Minimum per-scene confidence to count (extra filter)
  --max_duration   Skip videos longer than N seconds (0 = no limit)

Usage:
    python evaluate_porn2k.py ^
        --videos     "F:/Datasets/Porn2k/original" ^
        --folds      "D:/PYTHON/Movie Cutting Unprefere Scence/dataset/folds" ^
        --threshold  0.45 ^
        --categories nudity,sexual ^
        --fps        2.0 ^
        --fold       1 ^
        --max        10

Output:
    - Console report
    - Saves results to porn2k_results.json
"""

import argparse
import json
import time
from pathlib import Path

import cv2


# ── Video-level classifier ─────────────────────────────────────────────
def classify_video(
    video_path: str,
    analyzer,
    categories: list[str],
    min_scenes: int = 1,
    min_confidence: float = 0.0,
    max_duration: float = 0,
    verbose: bool = True,
) -> dict:
    """
    Run CineGuard on a single video.

    A video is classified as PORN only if it has >= min_scenes scenes
    whose category is in `categories` AND confidence >= min_confidence.

    Returns dict with keys: file, duration, detected, n_scenes,
                            n_qualifying, categories_found
    """
    cap   = cv2.VideoCapture(video_path)
    fps   = cap.get(cv2.CAP_PROP_FPS) or 24
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur   = total / fps
    step  = max(1, int(fps / analyzer.sample_fps))

    # Optional: skip very long videos
    if max_duration > 0 and dur > max_duration:
        cap.release()
        if verbose:
            print(f"  [SKIP-DUR] {Path(video_path).name:<30} "
                  f"{dur:>5.0f}s  (> {max_duration}s limit)")
        return {
            "file":             Path(video_path).name,
            "duration":         round(dur, 1),
            "detected":         None,   # None = skipped
            "n_scenes":         0,
            "n_qualifying":     0,
            "categories_found": [],
            "skipped":          True,
        }

    flagged = []
    fi = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if fi % step == 0:
            ts = fi / fps
            r  = analyzer.classify_frame(frame)
            if r:
                flagged.append({
                    "timestamp":  ts,
                    "category":   r["category"],
                    "confidence": r["confidence"],
                })
        fi += 1
    cap.release()

    # All scenes detected by CineGuard
    scenes = analyzer.merge_flagged(flagged)

    # Qualifying scenes: right category + high enough confidence
    qualifying = [
        s for s in scenes
        if s.scene_type in categories
        and s.confidence >= min_confidence
    ]

    cats_found  = list({s.scene_type for s in qualifying})
    detected    = len(qualifying) >= min_scenes

    if verbose:
        label = "PORN" if detected else "SAFE"
        mark  = "+" if detected else "-"
        cat_str = ",".join(cats_found) if cats_found else "none"
        print(f"  [{mark}] {Path(video_path).name:<30} "
              f"{dur:>5.0f}s  all={len(scenes):2d}  qual={len(qualifying):2d}"
              f"  cats=[{cat_str}]  -> {label}")

    return {
        "file":             Path(video_path).name,
        "duration":         round(dur, 1),
        "detected":         detected,
        "n_scenes":         len(scenes),
        "n_qualifying":     len(qualifying),
        "categories_found": cats_found,
        "skipped":          False,
    }


# ── Load fold file ─────────────────────────────────────────────────────
def load_fold_file(fold_path: str) -> list[str]:
    """Read a fold .txt file; return list of bare filenames (no extension)."""
    with open(fold_path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    return [Path(ln).stem for ln in lines]


# ── Main evaluation ────────────────────────────────────────────────────
def run_fold_evaluation(
    videos_dir:     str,
    folds_dir:      str,
    fold_n:         int,
    analyzer,
    categories:     list[str],
    min_scenes:     int   = 1,
    min_confidence: float = 0.0,
    max_duration:   float = 0,
    max_videos:     int   = 0,
) -> dict:
    """
    Evaluate one fold of the 5x2 cross-validation protocol (TEST set only).
    Fold N: test = s{N}_positive_test.txt + s{N}_negative_test.txt
    """
    pos_file = Path(folds_dir) / f"s{fold_n}_positive_test.txt"
    neg_file = Path(folds_dir) / f"s{fold_n}_negative_test.txt"

    if not pos_file.exists() or not neg_file.exists():
        for pn, nn in [
            (f"fold{fold_n}_positive_test.txt", f"fold{fold_n}_negative_test.txt"),
            (f"Fold{fold_n}_positive_test.txt", f"Fold{fold_n}_negative_test.txt"),
        ]:
            if (Path(folds_dir) / pn).exists():
                pos_file = Path(folds_dir) / pn
                neg_file = Path(folds_dir) / nn
                break

    pos_names = load_fold_file(str(pos_file)) if pos_file.exists() else []
    neg_names = load_fold_file(str(neg_file)) if neg_file.exists() else []

    print(f"\n[Fold {fold_n}]  Positive test: {len(pos_names)}"
          f"   Negative test: {len(neg_names)}")

    if max_videos > 0:
        pos_names = pos_names[:max_videos]
        neg_names = neg_names[:max_videos]
        print(f"  (limited to {max_videos} per class)")

    videos_dir = Path(videos_dir)
    results    = {"positive": [], "negative": []}

    def find_video(base_name: str) -> Path | None:
        for ext in [".mp4", ".avi", ".mkv", ".mov", ""]:
            p = videos_dir / (base_name + ext)
            if p.exists():
                return p
        return None

    # ── Pornographic (should be DETECTED) ─────────────────────────────
    print("\n  -- Pornographic videos (should be DETECTED) --")
    for name in pos_names:
        vpath = find_video(name)
        if vpath is None:
            print(f"  [SKIP] Not found: {name}")
            continue
        r = classify_video(
            str(vpath), analyzer,
            categories=categories,
            min_scenes=min_scenes,
            min_confidence=min_confidence,
            max_duration=max_duration,
        )
        if r["detected"] is not None:        # not skipped
            results["positive"].append(r)

    # ── Non-pornographic (should NOT be detected) ──────────────────────
    print("\n  -- Non-pornographic videos (should NOT be detected) --")
    for name in neg_names:
        vpath = find_video(name)
        if vpath is None:
            print(f"  [SKIP] Not found: {name}")
            continue
        r = classify_video(
            str(vpath), analyzer,
            categories=categories,
            min_scenes=min_scenes,
            min_confidence=min_confidence,
            max_duration=max_duration,
        )
        if r["detected"] is not None:        # not skipped
            results["negative"].append(r)

    return results


# ── Compute metrics ────────────────────────────────────────────────────
def compute_metrics(results: dict) -> dict:
    """ACC, TPR, TNR, Precision, Recall, F1, F2."""
    pos = results["positive"]
    neg = results["negative"]

    TP = sum(1 for r in pos if r["detected"])
    FN = sum(1 for r in pos if not r["detected"])
    TN = sum(1 for r in neg if not r["detected"])
    FP = sum(1 for r in neg if r["detected"])

    TPR = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    TNR = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    PRE = TP / (TP + FP) if (TP + FP) > 0 else 0.0

    ACC = (TPR + TNR) / 2
    F1  = 2 * PRE * TPR / (PRE + TPR) if (PRE + TPR) > 0 else 0.0

    beta = 2
    F2 = (1 + beta**2) * PRE * TPR / ((beta**2 * PRE) + TPR) \
         if (PRE + TPR) > 0 else 0.0

    return {
        "TP": TP, "FN": FN, "TN": TN, "FP": FP,
        "TPR":       round(TPR, 4),
        "TNR":       round(TNR, 4),
        "Precision": round(PRE, 4),
        "ACC":       round(ACC, 4),
        "F1":        round(F1,  4),
        "F2":        round(F2,  4),
        "total_pos": len(pos),
        "total_neg": len(neg),
    }


# ── Pretty report ──────────────────────────────────────────────────────
def print_report(
    metrics:        dict,
    fold_n:         int,
    threshold:      float,
    fps:            float,
    categories:     list[str],
    min_scenes:     int,
    min_confidence: float,
):
    W = 64
    print("\n" + "=" * W)
    print("  PORNOGRAPHY-2K EVALUATION REPORT")
    print("=" * W)
    print(f"  Fold              : {fold_n}")
    print(f"  Threshold         : {threshold}")
    print(f"  Sample FPS        : {fps}")
    print(f"  Categories        : {', '.join(categories)}")
    print(f"  Min scenes        : {min_scenes}")
    print(f"  Min confidence    : {min_confidence}")
    print(f"  Positive (porn)   : {metrics['total_pos']} videos")
    print(f"  Negative (safe)   : {metrics['total_neg']} videos")
    print("-" * W)
    print(f"  True Positives  (TP) : {metrics['TP']}")
    print(f"  False Negatives (FN) : {metrics['FN']}")
    print(f"  True Negatives  (TN) : {metrics['TN']}")
    print(f"  False Positives (FP) : {metrics['FP']}")
    print("-" * W)
    print(f"  Sensitivity (TPR)    : {metrics['TPR']:.1%}")
    print(f"  Specificity (TNR)    : {metrics['TNR']:.1%}")
    print(f"  Precision            : {metrics['Precision']:.1%}")
    print(f"  ACC = (TPR+TNR)/2    : {metrics['ACC']:.1%}")
    print(f"  F1-Score             : {metrics['F1']:.1%}")
    print(f"  F2-Score (beta=2)    : {metrics['F2']:.1%}")
    print("=" * W)
    print()
    print("  Comparison with Rocha et al. (2016):")
    print(f"  {'Method':<32} {'ACC':>6}  {'F2':>6}")
    print("  " + "-" * 46)
    print(f"  {'Rocha et al. (2016) best':<32} {'97.0%':>6}  {'97.0%':>6}")
    print(f"  {'CineGuard (ours)':<32} {metrics['ACC']:.1%}  {metrics['F2']:.1%}")
    print("=" * W)


# ── CLI ────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Evaluate CineGuard on Pornography-2k benchmark"
    )
    ap.add_argument("--videos",    required=True,
                    help="Folder containing vPorn*.mp4 and vNonPorn*.mp4")
    ap.add_argument("--folds",     required=True,
                    help="Folder containing fold .txt files")
    ap.add_argument("--threshold", type=float, default=0.45,
                    help="NSFW detection threshold (default 0.45)")
    ap.add_argument("--fps",       type=float, default=2.0,
                    help="Frames per second to sample (default 2.0)")
    ap.add_argument("--fold",      type=int,   default=1,
                    help="Which fold to evaluate 1-5 (default 1)")
    ap.add_argument("--max",       type=int,   default=0,
                    help="Max videos per class, 0 = all (default 0)")
    ap.add_argument("--categories", default="nudity,sexual",
                    help="Comma-separated categories that count as PORN "
                         "(default: nudity,sexual). "
                         "Use 'all' for nudity,sexual,kissing,suggestive")
    ap.add_argument("--min_scenes", type=int, default=1,
                    help="Min qualifying scenes to call video PORN (default 1)")
    ap.add_argument("--min_confidence", type=float, default=0.0,
                    help="Min scene confidence to count (default 0.0 = off)")
    ap.add_argument("--max_duration",   type=float, default=0,
                    help="Skip videos longer than N seconds (default 0 = off)")
    ap.add_argument("--out", default="porn2k_results.json",
                    help="Output JSON file (default porn2k_results.json)")
    args = ap.parse_args()

    # Parse categories
    if args.categories.strip().lower() == "all":
        cats = ["nudity", "sexual", "kissing", "suggestive"]
    else:
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]

    print(f"\nPornography-2k Evaluation")
    print(f"  Videos dir     : {args.videos}")
    print(f"  Folds dir      : {args.folds}")
    print(f"  Threshold      : {args.threshold}")
    print(f"  Sample FPS     : {args.fps}")
    print(f"  Fold           : {args.fold}")
    print(f"  Categories     : {', '.join(cats)}")
    print(f"  Min scenes     : {args.min_scenes}")
    print(f"  Min confidence : {args.min_confidence}")
    if args.max > 0:
        print(f"  Max videos     : {args.max} per class")
    if args.max_duration > 0:
        print(f"  Max duration   : {args.max_duration}s")

    from analyzer import VideoAnalyzer
    az = VideoAnalyzer(sample_fps=args.fps, nsfw_threshold=args.threshold)

    t0      = time.time()
    results = run_fold_evaluation(
        videos_dir     = args.videos,
        folds_dir      = args.folds,
        fold_n         = args.fold,
        analyzer       = az,
        categories     = cats,
        min_scenes     = args.min_scenes,
        min_confidence = args.min_confidence,
        max_duration   = args.max_duration,
        max_videos     = args.max,
    )
    elapsed = time.time() - t0

    metrics = compute_metrics(results)
    print_report(
        metrics, args.fold, args.threshold, args.fps,
        cats, args.min_scenes, args.min_confidence,
    )

    output = {
        "fold":           args.fold,
        "threshold":      args.threshold,
        "sample_fps":     args.fps,
        "categories":     cats,
        "min_scenes":     args.min_scenes,
        "min_confidence": args.min_confidence,
        "elapsed_sec":    round(elapsed, 1),
        "metrics":        metrics,
        "details":        results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] Results saved to: {args.out}")
    print(f"     Total time: {elapsed:.0f}s\n")


if __name__ == "__main__":
    main()
