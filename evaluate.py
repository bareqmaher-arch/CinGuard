"""
evaluate.py – Automated evaluation of the Movie Content Filter system.

Usage:
    python evaluate.py --gt dataset/ground_truth.csv --threshold 0.45

Steps:
  1. Reads the ground-truth CSV created by dataset_builder.py
  2. Runs VideoAnalyzer on every unique video in the CSV
  3. Matches system detections to GT annotations using temporal IoU
  4. Prints and saves a full metrics report (Precision / Recall / F1)
     broken down by category — ready for inclusion in a research paper.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2


# ── IoU helper ────────────────────────────────────────────────────────

def temporal_iou(pred_start, pred_end, gt_start, gt_end) -> float:
    overlap = max(0.0, min(pred_end, gt_end) - max(pred_start, gt_start))
    union   = (pred_end - pred_start) + (gt_end - gt_start) - overlap
    return overlap / union if union > 0 else 0.0


# ── Run detector on one video ─────────────────────────────────────────

def run_detector(video_path: str, analyzer, verbose: bool = True) -> list[dict]:
    """Run VideoAnalyzer on a single file; return list of detection dicts."""
    cap   = cv2.VideoCapture(video_path)
    fps   = cap.get(cv2.CAP_PROP_FPS) or 24
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur   = total / fps
    step  = max(1, int(fps / analyzer.sample_fps))
    total_s = max(1, total // step)

    flagged = []
    fi = si = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if fi % step == 0:
            ts = fi / fps
            r  = analyzer.classify_frame(frame)
            if r:
                flagged.append({"timestamp": ts,
                                "category":  r["category"],
                                "confidence": r["confidence"]})
            si += 1
            if verbose and (si % 20 == 0 or si >= total_s):
                elapsed = time.time() - t0
                eta     = elapsed / si * (total_s - si) if si else 0
                print(f"  [{si}/{total_s}] {ts:.0f}/{dur:.0f}s  "
                      f"flagged={len(flagged)}  "
                      f"ETA={eta:.0f}s", end="\r", flush=True)
        fi += 1

    cap.release()
    if verbose:
        print()

    scenes = analyzer.merge_flagged(flagged)
    return [{"video": Path(video_path).name,
             "start_sec": s.start_time,
             "end_sec":   s.end_time,
             "category":  s.scene_type,
             "confidence": s.confidence}
            for s in scenes]


# ── Evaluation core ───────────────────────────────────────────────────

def evaluate(gt_csv: str, predictions: list[dict],
             iou_threshold: float = 0.50) -> dict:
    """
    Compare predictions against ground-truth.

    gt_csv       : path to ground_truth.csv from dataset_builder.py
    predictions  : list of dicts {"video", "start_sec", "end_sec", "category"}
    iou_threshold: minimum IoU to count as a match

    Returns full metrics dict.
    """
    # Load ground truth
    gt_records = []
    with open(gt_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gt_records.append({
                "video":    row["video_name"],
                "start":    float(row["start_sec"]),
                "end":      float(row["end_sec"]),
                "category": row["category"],
                "matched":  False,
            })

    # Per-category counters
    cats = list({r["category"] for r in gt_records} |
                {p["category"] for p in predictions})
    per_cat = {c: {"TP": 0, "FP": 0, "FN": 0} for c in cats}

    TP = FP = 0

    for pred in predictions:
        best_iou   = 0.0
        best_gt    = None

        for gt in gt_records:
            if gt["video"] != pred["video"]:
                continue
            if gt["matched"]:
                continue
            iou = temporal_iou(pred["start_sec"], pred["end_sec"],
                               gt["start"],       gt["end"])
            if iou > best_iou:
                best_iou = iou
                best_gt  = gt

        if best_iou >= iou_threshold and best_gt is not None:
            TP += 1
            best_gt["matched"] = True
            # Count as TP for the *predicted* category
            pcat = pred["category"]
            if pcat not in per_cat:
                per_cat[pcat] = {"TP": 0, "FP": 0, "FN": 0}
            per_cat[pcat]["TP"] += 1
        else:
            FP += 1
            pcat = pred["category"]
            if pcat not in per_cat:
                per_cat[pcat] = {"TP": 0, "FP": 0, "FN": 0}
            per_cat[pcat]["FP"] += 1

    FN = 0
    for gt in gt_records:
        if not gt["matched"]:
            FN += 1
            gcat = gt["category"]
            per_cat[gcat]["FN"] += 1

    def _prf(tp, fp, fn):
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2*p*r / (p+r) if (p+r) > 0 else 0.0
        return round(p, 4), round(r, 4), round(f1, 4)

    p_overall, r_overall, f1_overall = _prf(TP, FP, FN)

    cat_metrics = {}
    for c, counts in per_cat.items():
        p, r, f1 = _prf(counts["TP"], counts["FP"], counts["FN"])
        cat_metrics[c] = {"TP": counts["TP"], "FP": counts["FP"], "FN": counts["FN"],
                           "Precision": p, "Recall": r, "F1": f1}

    return {
        "iou_threshold": iou_threshold,
        "TP": TP, "FP": FP, "FN": FN,
        "Precision":  p_overall,
        "Recall":     r_overall,
        "F1":         f1_overall,
        "per_category": cat_metrics,
        "total_gt":   len(gt_records),
        "total_pred": len(predictions),
    }


# ── Pretty printer ────────────────────────────────────────────────────

def print_report(metrics: dict):
    W = 62
    print("\n" + "=" * W)
    print("  CONTENT FILTER EVALUATION REPORT")
    print("=" * W)
    print(f"  IoU threshold : {metrics['iou_threshold']:.2f}")
    print(f"  Ground-truth  : {metrics['total_gt']} scenes")
    print(f"  Predictions   : {metrics['total_pred']} scenes")
    print("-" * W)
    print(f"  True Positives  (TP) : {metrics['TP']}")
    print(f"  False Positives (FP) : {metrics['FP']}")
    print(f"  False Negatives (FN) : {metrics['FN']}")
    print("-" * W)
    print(f"  Precision : {metrics['Precision']:.1%}")
    print(f"  Recall    : {metrics['Recall']:.1%}")
    print(f"  F1-Score  : {metrics['F1']:.1%}")
    print("=" * W)
    print("  Per-category breakdown:")
    print(f"  {'Category':<14}  {'TP':>4}  {'FP':>4}  {'FN':>4}  "
          f"{'P':>7}  {'R':>7}  {'F1':>7}")
    print("  " + "-" * 56)
    for cat, m in sorted(metrics["per_category"].items()):
        print(f"  {cat:<14}  {m['TP']:>4}  {m['FP']:>4}  {m['FN']:>4}  "
              f"{m['Precision']:>7.1%}  {m['Recall']:>7.1%}  {m['F1']:>7.1%}")
    print("=" * W)


# ── CLI entry point ───────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Evaluate Movie Content Filter against ground-truth CSV")
    ap.add_argument("--gt",        required=True,
                    help="Path to ground_truth.csv (from dataset_builder.py)")
    ap.add_argument("--threshold", type=float, default=0.45,
                    help="NSFW detection threshold (default 0.45)")
    ap.add_argument("--fps",       type=float, default=2.0,
                    help="Frames per second to sample (default 2.0)")
    ap.add_argument("--iou",       type=float, default=0.50,
                    help="Temporal IoU match threshold (default 0.50)")
    ap.add_argument("--out",       default="evaluation_results.json",
                    help="Where to save JSON results")
    args = ap.parse_args()

    gt_path = Path(args.gt)
    if not gt_path.exists():
        print(f"[ERROR] Ground-truth file not found: {gt_path}")
        return

    # Discover unique videos in the GT file
    video_paths: dict[str, str] = {}   # name → full path
    with open(gt_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vname = row["video_name"]
            vpath = row["video_path"]
            if vname not in video_paths:
                video_paths[vname] = vpath

    print(f"\nGround truth: {gt_path}")
    print(f"Videos to process: {len(video_paths)}")
    print(f"Detection threshold: {args.threshold}  |  sample_fps: {args.fps}")
    print(f"IoU threshold: {args.iou}\n")

    # Load analyzer once
    from analyzer import VideoAnalyzer
    az = VideoAnalyzer(sample_fps=args.fps, nsfw_threshold=args.threshold)

    all_predictions: list[dict] = []

    for i, (vname, vpath) in enumerate(video_paths.items(), 1):
        if not Path(vpath).exists():
            print(f"[{i}/{len(video_paths)}] ⚠️  File not found: {vpath}")
            continue
        print(f"[{i}/{len(video_paths)}] Analyzing: {vname}")
        t0   = time.time()
        preds = run_detector(vpath, az, verbose=True)
        elapsed = time.time() - t0
        print(f"  → {len(preds)} scenes detected in {elapsed:.1f}s")
        all_predictions.extend(preds)

    print(f"\nTotal predictions: {len(all_predictions)}")

    # Evaluate
    metrics = evaluate(str(gt_path), all_predictions, iou_threshold=args.iou)

    # Display
    print_report(metrics)

    # Save
    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Results saved to: {out_path}")


if __name__ == "__main__":
    main()
