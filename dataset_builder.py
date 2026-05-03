"""
Dataset Builder Tool
Build a ground-truth CSV for evaluating the Movie Content Filter system.
"""
import cv2
import csv
import json
import os
from pathlib import Path
from datetime import datetime


CATEGORIES = ["nudity", "sexual", "kissing", "suggestive", "safe"]


def time_to_seconds(t: str) -> float:
    """Convert HH:MM:SS or MM:SS to seconds."""
    parts = t.strip().split(":")
    if len(parts) == 3:
        return int(parts[0])*3600 + int(parts[1])*60 + float(parts[2])
    elif len(parts) == 2:
        return int(parts[0])*60 + float(parts[1])
    return float(parts[0])


def extract_frame_at(video_path: str, timestamp: float, out_path: str):
    """Extract a single frame from video at given timestamp."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(timestamp * fps))
    ret, frame = cap.read()
    cap.release()
    if ret:
        cv2.imwrite(out_path, frame)
        return True
    return False


def build_dataset_interactive():
    """
    Interactive CLI: manually annotate videos and save a ground_truth.csv.
    """
    print("=" * 60)
    print("  Movie Content Filter — Dataset Builder")
    print("=" * 60)

    dataset_dir = Path("dataset")
    dataset_dir.mkdir(exist_ok=True)
    (dataset_dir / "frames").mkdir(exist_ok=True)

    csv_path  = dataset_dir / "ground_truth.csv"
    json_path = dataset_dir / "dataset_info.json"

    records = []

    # Load existing records if file already exists
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            records = list(reader)
        print(f"\n✅ Loaded {len(records)} existing record(s).")

    print("\nEnter video data (type 'done' to finish)\n")

    while True:
        print("-" * 40)
        video_path = input("Video path (or 'done' to finish): ").strip().strip('"').strip("'")
        if video_path.lower() == "done":
            break

        if not Path(video_path).exists():
            print(f"⚠️  File not found: {video_path}")
            continue

        video_name = Path(video_path).name
        cap = cv2.VideoCapture(video_path)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 24)
        cap.release()
        print(f"✅ Video duration: {duration/60:.1f} min")

        print("\nAdd scenes (type 'next' to move to the next video)")
        while True:
            print(f"\nCategories: {', '.join(CATEGORIES)}")
            category = input("Scene type (or 'next'): ").strip().lower()
            if category == "next":
                break
            if category not in CATEGORIES:
                print(f"⚠️  Invalid category. Choose from: {CATEGORIES}")
                continue

            start = input("Start time (e.g. 00:05:30): ").strip()
            end   = input("End time   (e.g. 00:05:45): ").strip()

            try:
                start_sec = time_to_seconds(start)
                end_sec   = time_to_seconds(end)
            except Exception:
                print("⚠️  Invalid time format. Use HH:MM:SS or MM:SS.")
                continue

            if end_sec <= start_sec:
                print("⚠️  End time must be greater than start time.")
                continue

            mid_sec    = (start_sec + end_sec) / 2
            frame_name = f"{video_name}_{int(start_sec)}_{category}.jpg"
            frame_path = dataset_dir / "frames" / frame_name
            saved      = extract_frame_at(video_path, mid_sec, str(frame_path))
            thumb_note = f" (thumbnail saved)" if saved else " (thumbnail failed)"

            record = {
                "video_name":   video_name,
                "video_path":   video_path,
                "category":     category,
                "start_time":   start,
                "end_time":     end,
                "start_sec":    round(start_sec, 2),
                "end_sec":      round(end_sec, 2),
                "duration_sec": round(end_sec - start_sec, 2),
                "frame_path":   str(frame_path),
                "annotated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            records.append(record)
            print(f"✅ Added: [{category}]  {start} → {end}{thumb_note}")

    if not records:
        print("\n⚠️  No records added. Exiting without saving.")
        return

    # Save CSV
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # Statistics
    stats: dict[str, int] = {}
    for r in records:
        stats[r["category"]] = stats.get(r["category"], 0) + 1

    info = {
        "total_scenes": len(records),
        "categories":   stats,
        "videos":       list(set(r["video_name"] for r in records)),
        "created_at":   datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"✅ Dataset saved: {csv_path}")
    print(f"📊 Statistics:")
    for cat, count in sorted(stats.items()):
        print(f"   {cat:<12}: {count} scene(s)")
    print(f"   {'TOTAL':<12}: {len(records)} scene(s)")
    print("=" * 60)


def evaluate_system(csv_path: str, system_results: list,
                    iou_threshold: float = 0.5) -> dict:
    """
    Compare system results against ground truth and compute accuracy metrics.

    system_results: list of dicts
        [{"video": "movie.mp4", "start_sec": 5.0, "end_sec": 10.0, "category": "nudity"}, ...]

    iou_threshold: minimum temporal IoU to count a detection as correct (default 0.5 = 50%)
    """
    # Load ground truth
    gt_records = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt_records.append({
                "video":    row["video_name"],
                "start":    float(row["start_sec"]),
                "end":      float(row["end_sec"]),
                "category": row["category"],
                "matched":  False,
            })

    TP = FP = FN = 0
    category_stats: dict[str, dict] = {}

    def _cat(c):
        if c not in category_stats:
            category_stats[c] = {"TP": 0, "FP": 0, "FN": 0}
        return category_stats[c]

    for pred in system_results:
        best_iou = 0.0
        best_gt  = None

        for gt in gt_records:
            if gt["video"] != pred.get("video", ""):
                continue
            if gt["matched"]:
                continue

            # Temporal IoU
            overlap_start = max(pred["start_sec"], gt["start"])
            overlap_end   = min(pred["end_sec"],   gt["end"])
            overlap = max(0.0, overlap_end - overlap_start)
            union   = (pred["end_sec"] - pred["start_sec"]) + \
                      (gt["end"] - gt["start"]) - overlap
            iou = overlap / union if union > 0 else 0.0

            if iou > best_iou:
                best_iou = iou
                best_gt  = gt

        if best_iou >= iou_threshold and best_gt is not None:
            TP += 1
            best_gt["matched"] = True
            _cat(pred.get("category", "unknown"))["TP"] += 1
        else:
            FP += 1
            _cat(pred.get("category", "unknown"))["FP"] += 1

    for gt in gt_records:
        if not gt["matched"]:
            FN += 1
            _cat(gt["category"])["FN"] += 1

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) \
                if (precision + recall) > 0 else 0.0

    print("\n" + "=" * 60)
    print("  System Evaluation Results")
    print("=" * 60)
    print(f"  Ground-truth scenes : {len(gt_records)}")
    print(f"  System predictions  : {len(system_results)}")
    print(f"  IoU threshold       : {iou_threshold:.2f}")
    print("-" * 60)
    print(f"  True Positives  (TP): {TP}")
    print(f"  False Positives (FP): {FP}")
    print(f"  False Negatives (FN): {FN}")
    print("-" * 60)
    print(f"  Precision : {precision:.1%}")
    print(f"  Recall    : {recall:.1%}")
    print(f"  F1-Score  : {f1:.1%}")
    if category_stats:
        print("-" * 60)
        print(f"  {'Category':<14} {'TP':>4} {'FP':>4} {'FN':>4}")
        for cat, s in sorted(category_stats.items()):
            print(f"  {cat:<14} {s['TP']:>4} {s['FP']:>4} {s['FN']:>4}")
    print("=" * 60)

    return {
        "TP": TP, "FP": FP, "FN": FN,
        "Precision":    round(precision, 4),
        "Recall":       round(recall, 4),
        "F1":           round(f1, 4),
        "per_category": category_stats,
    }


if __name__ == "__main__":
    build_dataset_interactive()
