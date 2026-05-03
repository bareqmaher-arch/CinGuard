"""
CineGuard — Automated Video Content Filter
Professional NSFW scene detection & removal using zero-shot AI (CLIP)
Version 1.0  |  Research Edition
"""
import asyncio
import gradio as gr
import traceback
import tempfile
import threading
import queue
from pathlib import Path
from analyzer import VideoAnalyzer, DetectedScene, extract_thumbnail
from video_processor import cut_scenes, export_timestamps
from dataset_builder import evaluate_system

_state = {"scenes": [], "video_path": None, "analyzer": None}

CATEGORY_LABELS = {
    "nudity":     "Nudity",
    "sexual":     "Sexual Content",
    "kissing":    "Kissing / Intimacy",
    "suggestive": "Suggestive Content",
}

CUSTOM_CSS = """
/* ── Base & Reset ─────────────────────────────────────────── */
.gradio-container {
    max-width: 1160px !important;
    margin: 0 auto !important;
    background: #f2efe9 !important;
    font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif !important;
}
body { background: #f2efe9 !important; }

/* ── Application Header ───────────────────────────────────── */
.app-header {
    background: #111110;
    padding: 0;
    margin-bottom: 32px;
}
.app-header-inner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 22px 40px;
    border-bottom: 3px solid #8c1c13;
}
.app-header-inner h1 {
    color: #f2efe9 !important;
    font-size: 1.55em !important;
    font-weight: 700 !important;
    letter-spacing: 1.5px !important;
    margin: 0 !important;
    text-transform: uppercase;
}
.app-header-inner .tagline {
    color: #888480;
    font-size: 0.78em;
    letter-spacing: 0.5px;
    text-align: right;
    line-height: 1.6;
}
.app-header-meta {
    background: #1c1b1a;
    padding: 10px 40px;
    display: flex;
    gap: 28px;
}
.meta-item {
    color: #6b6560;
    font-size: 0.72em;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}
.meta-item span {
    color: #c8bfb0;
    font-weight: 600;
}

/* ── Section Headers ──────────────────────────────────────── */
.sec-wrap {
    background: #ffffff;
    border: 1px solid #d6d0c8;
    border-radius: 4px;
    margin: 20px 0 4px 0;
    overflow: hidden;
}
.sec-head {
    background: #111110;
    padding: 11px 20px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.sec-num {
    background: #8c1c13;
    color: #f2efe9;
    font-size: 0.7em;
    font-weight: 700;
    padding: 2px 8px;
    letter-spacing: 1px;
    font-family: monospace;
}
.sec-head-title {
    color: #f2efe9 !important;
    font-size: 0.88em !important;
    font-weight: 600 !important;
    letter-spacing: 1.2px !important;
    text-transform: uppercase !important;
    margin: 0 !important;
}
.sec-body {
    padding: 20px 24px 24px 24px;
    background: #ffffff;
}

/* ── Tip / Info Bar ───────────────────────────────────────── */
.info-bar {
    background: #f9f6f0;
    border: 1px solid #d6d0c8;
    border-left: 3px solid #8c1c13;
    padding: 10px 16px;
    font-size: 0.84em;
    color: #4a4540;
    margin: 8px 0 16px 0;
    line-height: 1.55;
    border-radius: 0 3px 3px 0;
}

/* ── Gallery ──────────────────────────────────────────────── */
.scene-gallery img {
    border-radius: 3px !important;
    border: 1px solid #d6d0c8 !important;
    transition: opacity 0.15s ease !important;
}
.scene-gallery img:hover {
    opacity: 0.88 !important;
    border-color: #8c1c13 !important;
}

/* ── Status / Progress box ────────────────────────────────── */
.status-mono textarea {
    font-family: 'Consolas', 'Courier New', monospace !important;
    font-size: 0.84em !important;
    background: #fafaf8 !important;
    border: 1px solid #d6d0c8 !important;
    color: #2a2520 !important;
}

/* ── Inputs ───────────────────────────────────────────────── */
input[type="text"], textarea {
    background: #fafaf8 !important;
    border-color: #d6d0c8 !important;
}

/* ── Buttons override ─────────────────────────────────────── */
.btn-black {
    background: #111110 !important;
    color: #f2efe9 !important;
    border: none !important;
    border-radius: 3px !important;
    font-size: 0.88em !important;
    letter-spacing: 0.6px !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
    transition: background 0.15s ease !important;
}
.btn-black:hover { background: #2a2520 !important; }

.btn-outline {
    background: transparent !important;
    color: #111110 !important;
    border: 1.5px solid #111110 !important;
    border-radius: 3px !important;
    font-size: 0.88em !important;
    letter-spacing: 0.6px !important;
    font-weight: 600 !important;
    transition: background 0.15s ease, color 0.15s ease !important;
}
.btn-outline:hover {
    background: #111110 !important;
    color: #f2efe9 !important;
}

/* ── Footer ───────────────────────────────────────────────── */
.app-footer {
    background: #111110;
    color: #4a4540;
    font-size: 0.72em;
    letter-spacing: 0.8px;
    text-align: center;
    padding: 18px 40px;
    margin-top: 36px;
    line-height: 2;
    text-transform: uppercase;
}
.app-footer span { color: #8c1c13; }
"""


# ── Analyzer cache ─────────────────────────────────────────────────────
def _get_analyzer(sample_fps: float = 2.0, threshold: float = 0.45):
    cached = _state["analyzer"]
    if (cached is None
            or cached.sample_fps != sample_fps
            or cached.nsfw_threshold != threshold):
        _state["analyzer"] = VideoAnalyzer(
            sample_fps=sample_fps,
            nsfw_threshold=threshold,
        )
    return _state["analyzer"]


def _scene_table(scenes):
    return [[i + 1,
             CATEGORY_LABELS.get(s.scene_type, s.scene_type),
             s.start_str, s.end_str,
             f"{s.duration:.1f}s",
             f"{s.confidence:.0%}"]
            for i, s in enumerate(scenes)]


# ── Background worker ──────────────────────────────────────────────────
def _worker(video_path: str, q: queue.Queue, sample_fps: float, threshold: float):
    try:
        import cv2
        q.put(("msg", "Loading model..."))
        az  = _get_analyzer(sample_fps, threshold)
        cap = cv2.VideoCapture(video_path)
        fps     = cap.get(cv2.CAP_PROP_FPS) or 24
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur     = total_f / fps
        step    = max(1, int(fps / az.sample_fps))
        total_s = max(1, total_f // step)

        flagged = []
        fi = si = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if fi % step == 0:
                ts = fi / fps
                r  = az.classify_frame(frame)
                if r:
                    flagged.append({"timestamp":  ts,
                                    "category":   r["category"],
                                    "confidence": r["confidence"]})
                si += 1
                if si % 5 == 0 or si >= total_s:
                    q.put(("msg",
                           f"Analyzing: {ts:.0f}s / {dur:.0f}s "
                           f"({min(si, total_s)/total_s:.0%})  —  "
                           f"Detections so far: {len(flagged)}"))
            fi += 1
        cap.release()

        print(f"[worker] done. flagged={len(flagged)}", flush=True)
        scenes = az.merge_flagged(flagged)
        print(f"[worker] merged. scenes={len(scenes)}", flush=True)
        q.put(("done", scenes))

    except Exception as e:
        print(traceback.format_exc(), flush=True)
        q.put(("err", str(e)))


# ── Async analysis generator ───────────────────────────────────────────
async def analyze_video(video_file, sensitivity: str, sample_fps_sel: str):
    if video_file is None:
        yield "⚠️ Please upload a video file first.", [], ""
        return

    threshold_map = {
        "Maximum (0.35) — Catches most":   0.35,
        "High (0.45) — Recommended":       0.45,
        "Balanced (0.55) — Moderate":      0.55,
        "Conservative (0.65) — Strict":    0.65,
    }
    fps_map = {"1 fps": 1.0, "2 fps": 2.0, "3 fps": 3.0}

    threshold  = threshold_map.get(sensitivity, 0.45)
    sample_fps = fps_map.get(sample_fps_sel, 2.0)

    _state["video_path"] = video_file
    _state["scenes"]     = []

    q      = queue.Queue()
    thread = threading.Thread(
        target=_worker,
        args=(video_file, q, sample_fps, threshold),
        daemon=True,
    )
    thread.start()

    while True:
        await asyncio.sleep(0.3)

        batch = []
        while True:
            try:
                batch.append(q.get_nowait())
            except queue.Empty:
                break

        if not batch:
            if not thread.is_alive():
                while True:
                    try:
                        batch.append(q.get_nowait())
                    except queue.Empty:
                        break
                if not batch:
                    yield "⚠️ Analysis finished with no results.", [], ""
                    return
            else:
                continue

        for kind, data in batch:
            if kind == "msg":
                yield data, [], ""

            elif kind == "err":
                yield f"❌ Error: {data}", [], ""
                return

            elif kind == "done":
                scenes           = data
                _state["scenes"] = scenes

                if not scenes:
                    yield "✅ No inappropriate scenes detected.", [], ""
                    return

                table  = _scene_table(scenes)
                status = (f"✅ Analysis complete — "
                          f"{len(scenes)} scene(s) detected")
                hint   = "👇 Review the table below, then proceed to **Actions**."
                await asyncio.sleep(0.1)
                yield status, table, hint
                return


# ── Thumbnails ─────────────────────────────────────────────────────────
def load_thumbnails():
    video  = _state["video_path"]
    scenes = _state["scenes"]
    if not scenes or not video:
        return []
    tmp = Path(tempfile.gettempdir()) / "mf_thumbs"
    tmp.mkdir(exist_ok=True)
    items = []
    for i, s in enumerate(scenes):
        p   = str(tmp / f"t{i}.jpg")
        img = extract_thumbnail(video, s.best_ts)
        if img:
            img.convert("RGB").save(p, "JPEG", quality=70)
            label = f"#{i+1}  {CATEGORY_LABELS.get(s.scene_type, '')}  |  {s.start_str}"
            items.append((p, label))
    return items


def on_gallery_select(evt: gr.SelectData):
    scenes = _state["scenes"]
    i      = evt.index
    if not scenes or i >= len(scenes):
        return ""
    s = scenes[i]
    return (f"### Scene {i+1} — {CATEGORY_LABELS.get(s.scene_type, s.scene_type)}\n\n"
            f"| Field | Value |\n|---|---|\n"
            f"| **Start** | `{s.start_str}` |\n"
            f"| **End** | `{s.end_str}` |\n"
            f"| **Duration** | {s.duration:.1f}s |\n"
            f"| **Confidence** | {s.confidence:.0%} |")


# ── Cut & Export ────────────────────────────────────────────────────────
def on_cut(idx_str):
    scenes = _state["scenes"]
    video  = _state["video_path"]
    if not scenes or not video:
        return None, "⚠️ Please analyze a video first."
    to_cut = scenes
    if idx_str.strip():
        try:
            idxs   = [int(x.strip()) - 1 for x in idx_str.split(",") if x.strip()]
            to_cut = [scenes[i] for i in idxs if 0 <= i < len(scenes)]
        except Exception:
            pass
    if not to_cut:
        return None, "⚠️ No scenes selected."
    ext = Path(video).suffix or ".mp4"
    out = str(Path(video).with_name(Path(video).stem + "_filtered" + ext))
    try:
        cut_scenes(str(video), to_cut, out)
        return out, f"✅ Filtered video saved to:\n`{out}`"
    except Exception as e:
        print(traceback.format_exc(), flush=True)
        return None, f"❌ {e}"


def on_report():
    scenes = _state["scenes"]
    video  = _state["video_path"]
    if not scenes:
        return None, "⚠️ No scenes available."
    out = str(Path(video).with_suffix(".txt")) if video else "report.txt"
    try:
        export_timestamps(scenes, out)
        return out, f"✅ Timestamps report saved to:\n`{out}`"
    except Exception as e:
        return None, f"❌ {e}"


# ── Evaluation ──────────────────────────────────────────────────────────
def on_evaluate(gt_file, iou_thr):
    if gt_file is None:
        return "⚠️ Please upload a ground_truth.csv file first."
    scenes = _state["scenes"]
    video  = _state["video_path"]
    if not scenes or not video:
        return "⚠️ Please analyze a video before running evaluation."

    gt_path    = gt_file if isinstance(gt_file, str) else getattr(gt_file, "name", str(gt_file))
    video_name = Path(video).name
    system_results = [
        {"video":     video_name,
         "start_sec": s.start_time,
         "end_sec":   s.end_time,
         "category":  s.scene_type}
        for s in scenes
    ]
    try:
        m = evaluate_system(gt_path, system_results, iou_threshold=float(iou_thr))
        lines = [
            "## 📊 Evaluation Results",
            "",
            f"| Metric | Value |",
            f"|---|---|",
            f"| **True Positives (TP)** | {m['TP']} |",
            f"| **False Positives (FP)** | {m['FP']} |",
            f"| **False Negatives (FN)** | {m['FN']} |",
            f"| **Precision** | {m['Precision']:.1%} |",
            f"| **Recall** | {m['Recall']:.1%} |",
            f"| **F1-Score** | {m['F1']:.1%} |",
            "",
            "### Per-Category Breakdown",
            "",
            "| Category | TP | FP | FN |",
            "|---|---|---|---|",
        ]
        for cat, stats in m.get("per_category", {}).items():
            cat_en = CATEGORY_LABELS.get(cat, cat)
            lines.append(f"| **{cat_en}** | {stats['TP']} | {stats['FP']} | {stats['FN']} |")
        return "\n".join(lines)
    except Exception as e:
        return f"❌ {e}"


# ── UI Build ────────────────────────────────────────────────────────────
def build_ui():
    with gr.Blocks(
        title="CineGuard — Video Content Filter",
        css=CUSTOM_CSS,
    ) as demo:

        # ── Header ───────────────────────────────────────────────────
        gr.HTML("""
        <div class="app-header">
            <div class="app-header-inner">
                <h1>CineGuard</h1>
                <div class="tagline">
                    Automated Video Content Filter<br>
                    CLIP Zero-Shot &mdash; Research Edition v1.0
                </div>
            </div>
            <div class="app-header-meta">
                <div class="meta-item">Model <span>CLIP ViT-B/32</span></div>
                <div class="meta-item">Detection <span>Nudity &nbsp; Sexual &nbsp; Kissing &nbsp; Suggestive</span></div>
                <div class="meta-item">Method <span>Zero-Shot Classification</span></div>
                <div class="meta-item">Output <span>Temporal Localization</span></div>
            </div>
        </div>
        """)

        # ── Section 1: Upload & Analysis ─────────────────────────────
        gr.HTML("""
        <div class="sec-wrap">
          <div class="sec-head">
            <span class="sec-num">01</span>
            <span class="sec-head-title">Upload &amp; Analysis</span>
          </div>
          <div class="sec-body" id="sec1-body"></div>
        </div>
        """)

        video_input = gr.Video(label="Video File", height=300)

        with gr.Row():
            sensitivity = gr.Radio(
                choices=[
                    "Maximum (0.35) — Catches most",
                    "High (0.45) — Recommended",
                    "Balanced (0.55) — Moderate",
                    "Conservative (0.65) — Strict",
                ],
                value="High (0.45) — Recommended",
                label="Detection Sensitivity",
            )
            sample_fps_sel = gr.Radio(
                choices=["1 fps", "2 fps", "3 fps"],
                value="2 fps",
                label="Sampling Rate (frames / second)",
            )

        gr.HTML("""
        <div class="info-bar">
            Recommended: <strong>Maximum + 3 fps</strong> for highest recall.
            Higher sampling rate increases processing time proportionally.
            Default: <strong>High + 2 fps</strong>.
        </div>
        """)

        analyze_btn = gr.Button("▶   Run Analysis", variant="primary", size="lg",
                                elem_classes=["btn-black"])
        status_box  = gr.Textbox(
            label="Analysis Progress",
            interactive=False,
            placeholder="Status updates will appear here...",
            lines=2,
            elem_classes=["status-mono"],
        )

        # ── Section 2: Detection Results ─────────────────────────────
        gr.HTML("""
        <div class="sec-wrap">
          <div class="sec-head">
            <span class="sec-num">02</span>
            <span class="sec-head-title">Detection Results</span>
          </div>
        </div>
        """)

        hint_box    = gr.Markdown("")
        scene_table = gr.Dataframe(
            headers=["#", "Type", "Start", "End", "Duration", "Confidence"],
            datatype=["number", "str", "str", "str", "str", "str"],
            interactive=False,
            wrap=True,
            label="Detected Scenes",
        )

        preview_btn = gr.Button("◈   Scene Previews", variant="secondary",
                                elem_classes=["btn-outline"])
        gallery     = gr.Gallery(
            columns=4,
            height=540,
            object_fit="cover",
            label="Thumbnails — select a frame to view details",
            elem_classes=["scene-gallery"],
        )
        scene_detail = gr.Markdown()
        gallery.select(fn=on_gallery_select, outputs=scene_detail)
        preview_btn.click(fn=load_thumbnails, outputs=gallery)

        # ── Section 3: Actions ───────────────────────────────────────
        gr.HTML("""
        <div class="sec-wrap">
          <div class="sec-head">
            <span class="sec-num">03</span>
            <span class="sec-head-title">Actions</span>
          </div>
        </div>
        """)

        indices_input = gr.Textbox(
            label="Scene numbers to remove (comma-separated)",
            placeholder="e.g.  1, 3, 5  — leave empty to remove ALL detected scenes",
        )
        with gr.Row():
            cut_btn    = gr.Button("✕   Cut & Export Filtered Video",  variant="primary",
                                   elem_classes=["btn-black"])
            report_btn = gr.Button("≡   Export Timestamps Report",     variant="secondary",
                                   elem_classes=["btn-outline"])

        output_video  = gr.Video(label="Filtered Video Output")
        output_status = gr.Markdown()
        output_file   = gr.File(label="Report File")

        # ── Section 4: Evaluation ────────────────────────────────────
        gr.HTML("""
        <div class="sec-wrap">
          <div class="sec-head">
            <span class="sec-num">04</span>
            <span class="sec-head-title">System Evaluation &nbsp;&mdash;&nbsp; Research / Benchmarking</span>
          </div>
        </div>
        """)

        gr.HTML("""
        <div class="info-bar">
            Upload a <strong>ground_truth.csv</strong> file (generated by dataset_builder.py)
            to benchmark detection accuracy against annotated ground truth.
            Computes Precision, Recall, and F1-Score using temporal IoU matching.
        </div>
        """)

        with gr.Row():
            gt_upload  = gr.File(label="Ground Truth CSV", file_types=[".csv"])
            iou_slider = gr.Slider(
                minimum=0.1, maximum=0.9, value=0.5, step=0.05,
                label="Temporal IoU Threshold",
            )
        eval_btn    = gr.Button("∑   Run Evaluation", variant="secondary",
                                elem_classes=["btn-outline"])
        eval_output = gr.Markdown()

        eval_btn.click(
            fn=on_evaluate,
            inputs=[gt_upload, iou_slider],
            outputs=eval_output,
        )

        # ── Footer ───────────────────────────────────────────────────
        gr.HTML("""
        <div class="app-footer">
            CINEGUARD v1.0 &nbsp;<span>&mdash;</span>&nbsp;
            ZERO-SHOT VIDEO CONTENT MODERATION &nbsp;<span>&mdash;</span>&nbsp;
            CLIP ViT-B/32 &nbsp;<span>&mdash;</span>&nbsp; RESEARCH EDITION
            <br>
            DETECTS &nbsp;<span>/</span>&nbsp; NUDITY &nbsp;<span>/</span>&nbsp;
            SEXUAL CONTENT &nbsp;<span>/</span>&nbsp;
            KISSING &nbsp;<span>/</span>&nbsp; SUGGESTIVE CONTENT
        </div>
        """)

        # ── Wire callbacks ────────────────────────────────────────────
        analyze_btn.click(
            fn=analyze_video,
            inputs=[video_input, sensitivity, sample_fps_sel],
            outputs=[status_box, scene_table, hint_box],
        )
        cut_btn.click(
            fn=on_cut,
            inputs=[indices_input],
            outputs=[output_video, output_status],
        )
        report_btn.click(
            fn=on_report,
            outputs=[output_file, output_status],
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.queue(max_size=1)
    ui.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(),
    )
