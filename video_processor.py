"""
Video processing: cut scenes or export timestamps using FFmpeg.
"""
import subprocess
import shutil
import os
import json
from pathlib import Path
from analyzer import DetectedScene


def _ffmpeg() -> str:
    """Return ffmpeg executable path."""
    path = shutil.which("ffmpeg")
    if not path:
        raise EnvironmentError("ffmpeg not found. Install it and add to PATH.")
    return path


def get_video_duration(video_path: str) -> float:
    """Return video duration in seconds via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        # Fallback: use ffmpeg
        import cv2
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        return frames / fps

    result = subprocess.run(
        [ffprobe, "-v", "quiet", "-print_format", "json",
         "-show_format", video_path],
        capture_output=True, text=True
    )
    info = json.loads(result.stdout)
    return float(info["format"]["duration"])


def cut_scenes(
    video_path: str,
    scenes: list[DetectedScene],
    output_path: str,
    progress_callback=None,
) -> str:
    """
    Remove detected scenes from video and save result.
    Uses FFmpeg concat demuxer to avoid re-encoding (fast).

    Returns: path to output file.
    """
    duration = get_video_duration(video_path)
    keep_segments = _invert_scenes(scenes, duration)

    if not keep_segments:
        raise ValueError("No segments to keep — all content was flagged.")

    tmp_dir  = Path(output_path).parent / "_tmp_segments"
    tmp_dir.mkdir(exist_ok=True)
    segments = []

    total = len(keep_segments)
    for i, (start, end) in enumerate(keep_segments):
        seg_path = str(tmp_dir / f"seg_{i:04d}.mp4")
        cmd = [
            _ffmpeg(), "-y",
            "-ss", str(start),
            "-to", str(end),
            "-i", video_path,
            "-c", "copy",          # fast stream copy
            "-avoid_negative_ts", "1",
            seg_path,
        ]
        subprocess.run(cmd, capture_output=True)
        segments.append(seg_path)

        if progress_callback:
            progress_callback(i + 1, total, f"Extracting segment {i+1}/{total}")

    # Write concat list
    list_file = str(tmp_dir / "segments.txt")
    with open(list_file, "w") as f:
        for seg in segments:
            f.write(f"file '{seg}'\n")

    # Concatenate
    concat_cmd = [
        _ffmpeg(), "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", list_file,
        "-c", "copy",
        output_path,
    ]
    subprocess.run(concat_cmd, capture_output=True)

    # Cleanup temp files
    import shutil as sh
    sh.rmtree(tmp_dir, ignore_errors=True)

    return output_path


def export_timestamps(
    scenes: list[DetectedScene],
    output_path: str,
) -> str:
    """Export scene timestamps as a text report."""
    label_map = {
        "nudity":     "عري / Nudity",
        "sexual":     "محتوى جنسي / Sexual",
        "kissing":    "تقبيل / Kissing",
        "suggestive": "إيحائي / Suggestive",
    }
    lines = ["=" * 60,
             "تقرير المشاهد غير المرغوبة / Detected Scene Report",
             "=" * 60, ""]

    for i, scene in enumerate(scenes, 1):
        label = label_map.get(scene.scene_type, scene.scene_type)
        lines.append(f"مشهد {i} / Scene {i}")
        lines.append(f"  النوع / Type       : {label}")
        lines.append(f"  البداية / Start    : {scene.start_str}")
        lines.append(f"  النهاية / End      : {scene.end_str}")
        lines.append(f"  المدة / Duration   : {scene.duration:.1f}s")
        lines.append(f"  الثقة / Confidence : {scene.confidence:.1%}")
        lines.append("")

    lines.append(f"المجموع / Total scenes: {len(scenes)}")

    text = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    return output_path


def _invert_scenes(scenes: list[DetectedScene], total_duration: float) -> list[tuple]:
    """Return time segments that are NOT flagged."""
    sorted_scenes = sorted(scenes, key=lambda s: s.start_time)
    keep = []
    cursor = 0.0

    for scene in sorted_scenes:
        if scene.start_time > cursor + 0.1:
            keep.append((cursor, scene.start_time))
        cursor = max(cursor, scene.end_time)

    if cursor < total_duration - 0.1:
        keep.append((cursor, total_duration))

    return keep
