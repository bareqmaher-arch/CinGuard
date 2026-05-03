"""
evaluate_ucf101.py
==================
False Positive Rate evaluation on UCF-101 dataset.

UCF-101 contains ONLY safe/clean content (sports, daily activities).
Our system should classify ALL videos as safe.
Any NSFW detection = False Positive.

Usage:
    python evaluate_ucf101.py --ucf "F:/DataSet Collections/UCF101/UCF-101"

Output:
    - False Positive Rate per category
    - Overall False Positive Rate
    - Saves results to ucf101_evaluation.json
"""

import argparse
import json
import os
import time
from pathlib import Path


# Categories most likely to trigger false positives (edge cases)
EDGE_CASE_CATEGORIES = [
    "IceDancing",
    "SalsaSpins",
    "SumoWrestling",
    "ApplyLipstick",
    "HeadMassage",
    "BreastStroke",
    "Diving",
    "BodyWeightSquats",
]

# Clearly safe categories (should never trigger)
SAFE_CATEGORIES = [
    "Basketball",
    "Baseball Pitch",
    "Archery",
    "BandMarching",
    "Biking",
    "Bowling",
    "Drumming",
    "Fencing",
]


def get_video_files(folder: Path, max_per_category: int = 5) -> list[dict]:
    """Collect video files from a UCF-101 category folder."""
    videos = []
    exts = {".avi", ".mp4", ".mkv", ".mov"}
    files = [f for f in folder.iterdir()
             if f.is_file() and f.suffix.lower() in exts]
    for f in files[:max_per_category]:
        videos.append({"path": str(f), "category": folder.name})
    return videos


def run_evaluation(ucf_root: str, categories: list[str],
                   threshold: float, sample_fps: float,
                   max_per_cat: int = 5) -> dict:
    """
    Run system on selected UCF-101 categories.
    All detections = False Positives (all content is safe).
    """
    import cv2
    from analyzer import VideoAnalyzer

    az = VideoAnalyzer(sample_fps=sample_fps, nsfw_threshold=threshold)

    results = {}
    total_videos = 0
    total_fp_videos = 0   # videos with at least 1 false positive

    for cat in categories:
        cat_path = Path(ucf_root) / cat
        if not cat_path.exists():
            print(f"  [SKIP] Category not found: {cat}")
            continue

        videos = get_video_files(cat_path, max_per_cat)
        if not videos:
            print(f"  [SKIP] No videos in: {cat}")
            continue

        cat_fp = 0
        cat_total = len(videos)
        cat_details = []

        print(f"\n[{cat}] — {cat_total} video(s)")

        for v in videos:
            cap   = cv2.VideoCapture(v["path"])
            fps   = cap.get(cv2.CAP_PROP_FPS) or 24
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            dur   = total / fps
            step  = max(1, int(fps / az.sample_fps))

            flagged = []
            fi = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if fi % step == 0:
                    ts = fi / fps
                    r  = az.classify_frame(frame)
                    if r:
                        flagged.append({
                            "timestamp":  ts,
                            "category":   r["category"],
                            "confidence": r["confidence"],
                        })
                fi += 1
            cap.release()

            scenes = az.merge_flagged(flagged)
            is_fp  = len(scenes) > 0

            status = "❌ FP" if is_fp else "✅ OK"
            print(f"  {status}  {Path(v['path']).name}"
                  f"  ({dur:.1f}s)"
                  + (f"  → {len(scenes)} scene(s): "
                     f"{[s.scene_type for s in scenes]}" if is_fp else ""))

            if is_fp:
                cat_fp += 1

            cat_details.append({
                "file":      Path(v["path"]).name,
                "duration":  round(dur, 1),
                "fp_scenes": len(scenes),
                "scene_types": [s.scene_type for s in scenes],
            })

        fpr = cat_fp / cat_total if cat_total > 0 else 0
        results[cat] = {
            "total":   cat_total,
            "fp":      cat_fp,
            "FPR":     round(fpr, 4),
            "details": cat_details,
        }
        total_videos    += cat_total
        total_fp_videos += cat_fp

    overall_fpr = total_fp_videos / total_videos if total_videos > 0 else 0

    return {
        "threshold":   threshold,
        "sample_fps":  sample_fps,
        "total_videos":    total_videos,
        "total_fp_videos": total_fp_videos,
        "overall_FPR":     round(overall_fpr, 4),
        "per_category":    results,
    }


def print_report(metrics: dict):
    W = 60
    print("\n" + "=" * W)
    print("  UCF-101 FALSE POSITIVE RATE REPORT")
    print("=" * W)
    print(f"  Detection threshold : {metrics['threshold']}")
    print(f"  Sample FPS          : {metrics['sample_fps']}")
    print(f"  Total videos tested : {metrics['total_videos']}")
    print(f"  Videos with FP      : {metrics['total_fp_videos']}")
    print(f"  Overall FPR         : {metrics['overall_FPR']:.1%}")
    print("-" * W)
    print(f"  {'Category':<25} {'Total':>5} {'FP':>5} {'FPR':>8}")
    print("  " + "-" * 46)
    for cat, r in sorted(metrics["per_category"].items()):
        print(f"  {cat:<25} {r['total']:>5} {r['fp']:>5} {r['FPR']:>8.1%}")
    print("=" * W)


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate False Positive Rate on UCF-101 dataset")
    ap.add_argument("--ucf",
                    default="F:/DataSet Collections/UCF101/UCF-101",
                    help="Path to UCF-101 root folder")
    ap.add_argument("--threshold", type=float, default=0.45,
                    help="NSFW detection threshold (default 0.45)")
    ap.add_argument("--fps",       type=float, default=2.0,
                    help="Frames per second to sample (default 2.0)")
    ap.add_argument("--max",       type=int,   default=5,
                    help="Max videos per category (default 5)")
    ap.add_argument("--mode",      default="edge",
                    choices=["edge", "safe", "all"],
                    help="Which categories to test")
    ap.add_argument("--out",       default="ucf101_evaluation.json",
                    help="Output JSON file")
    args = ap.parse_args()

    if args.mode == "edge":
        categories = EDGE_CASE_CATEGORIES
        print("Mode: EDGE CASES (categories most likely to trigger FP)")
    elif args.mode == "safe":
        categories = SAFE_CATEGORIES
        print("Mode: SAFE CATEGORIES (should never trigger)")
    else:
        # All categories found in the folder
        ucf = Path(args.ucf)
        categories = [d.name for d in ucf.iterdir() if d.is_dir()]
        print(f"Mode: ALL ({len(categories)} categories)")

    print(f"\nUCF-101 root : {args.ucf}")
    print(f"Threshold    : {args.threshold}")
    print(f"Sample FPS   : {args.fps}")
    print(f"Max per cat  : {args.max}")
    print(f"Categories   : {len(categories)}\n")

    t0      = time.time()
    metrics = run_evaluation(args.ucf, categories,
                             args.threshold, args.fps, args.max)
    elapsed = time.time() - t0

    print_report(metrics)
    metrics["elapsed_sec"] = round(elapsed, 1)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Results saved to: {args.out}")
    print(f"   Total time: {elapsed:.0f}s")


if __name__ == "__main__":
    main()
