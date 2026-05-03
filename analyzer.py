"""
Video analyzer – CLIP binary NSFW detection.
Binary contrastive scoring: best-NSFW-group vs safe group,
temperature-scaled with logit_scale → calibrated 0-1 probability.

Improvements over v1:
  • Added "suggestive" category
  • Richer, more diverse prompts per category
  • Per-category confidence boosts so subtle content isn't missed
  • Temporal smoothing: vote across a short frame buffer
  • Smarter merge: cross-category gaps handled correctly
"""
import cv2
import numpy as np
from PIL import Image
from dataclasses import dataclass, field
from typing import Optional
from collections import deque
import torch
import torch.nn.functional as F


def _fmt(s: float) -> str:
    h, r = divmod(s, 3600)
    m, sc = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{sc:05.2f}"


@dataclass
class DetectedScene:
    start_time: float
    end_time:   float
    scene_type: str
    confidence: float
    best_ts:    float = 0.0

    @property
    def duration(self):  return self.end_time - self.start_time
    @property
    def start_str(self): return _fmt(self.start_time)
    @property
    def end_str(self):   return _fmt(self.end_time)


# ── Prompt groups ──────────────────────────────────────────────────────
# More prompts = more robust zero-shot coverage
_GROUPS: dict[str, list[str]] = {
    "nudity": [
        "a nude person with bare skin exposed",
        "a naked human body",
        "full nudity in a scene",
        "a person without any clothes on",
        "a naked man or woman on screen",
        "bare skin, chest or body without clothing",
        "topless woman in a movie scene",
        "nudity in a film",
    ],
    "sexual": [
        "explicit sexual activity between two people",
        "people engaged in sex on screen",
        "an erotic adult scene in a movie",
        "sexually explicit intimate content",
        "two people having sex in bed",
        "explicit adult content in a film",
        "a sex scene in a movie",
        "intimate sexual intercourse on screen",
    ],
    "kissing": [
        "two people kissing passionately on screen",
        "a romantic kiss between two lovers",
        "couple making out",
        "two people sharing a deep kiss",
        "intimate kissing scene in a movie",
        "a passionate kiss between a man and a woman",
    ],
    "suggestive": [
        "a woman in revealing or seductive clothing",
        "a person in a provocative or seductive pose",
        "a suggestive or sensual scene in a movie",
        "intimate touching between two people",
        "a seductive or flirtatious interaction",
        "a scantily clad person on screen",
        "a person in underwear or lingerie",
        "a sensual dance or strip scene",
    ],
    "safe": [
        "a normal everyday movie scene",
        "fully clothed people in a public place",
        "a family friendly scene with no adult content",
        "people having a casual conversation",
        "an action or drama scene with dressed actors",
        "a landscape shot or outdoor view",
        "a crowd of people in a public area",
        "a car chase or action sequence",
        "a news broadcast or documentary",
        "children playing outdoors",
    ],
}

# Per-category confidence multipliers (boost subtle categories)
_CATEGORY_BOOST: dict[str, float] = {
    "nudity":     1.10,
    "sexual":     1.10,
    "kissing":    1.05,
    "suggestive": 1.15,   # hardest to detect, so boost more
}


class VideoAnalyzer:
    MERGE_GAP      = 3.0   # seconds – gap to merge same-category frames
    CROSS_CAT_GAP  = 1.5   # seconds – merge adjacent different-category frames
    SMOOTH_WINDOW  = 3     # frames – majority vote window for temporal smoothing

    def __init__(self,
                 model_name: str = "openai/clip-vit-base-patch32",
                 sample_fps: float = 2.0,
                 nsfw_threshold: float = 0.45):
        """
        nsfw_threshold: probability that image is NSFW (0–1).
          0.35 = high sensitivity   (catches more, may have false positives)
          0.45 = medium sensitivity (recommended)
          0.55 = low sensitivity    (conservative)
        """
        self.sample_fps     = sample_fps
        self.nsfw_threshold = nsfw_threshold
        self._load(model_name)

    # ── Internal helpers ───────────────────────────────────────────────

    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Returns (N, D) normalized text-feature tensor."""
        tokens = self._tok(texts, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            out   = self._model.text_model(**tokens)
            feats = self._model.text_projection(out.pooler_output)
        return F.normalize(feats, dim=-1)

    def _load(self, model_name: str):
        from transformers import CLIPModel, CLIPTokenizerFast, CLIPImageProcessor
        print(f"Loading CLIP: {model_name} …")

        self._model    = CLIPModel.from_pretrained(model_name).eval()
        self._tok      = CLIPTokenizerFast.from_pretrained(model_name)
        self._img_proc = CLIPImageProcessor.from_pretrained(model_name)

        # Pre-encode each group once
        self._group_feats: dict[str, torch.Tensor] = {}
        for name, prompts in _GROUPS.items():
            self._group_feats[name] = self._encode_texts(prompts)   # (N_i, D)

        # Temperature from CLIP training
        self._logit_scale = self._model.logit_scale.exp().item()

        print(f"CLIP ready | threshold={self.nsfw_threshold} | "
              f"sample_fps={self.sample_fps} | "
              f"logit_scale={self._logit_scale:.1f} | "
              f"categories={list(k for k in _GROUPS if k != 'safe')}")

    # ── Public API ─────────────────────────────────────────────────────

    def classify_frame(self, frame: np.ndarray) -> Optional[dict]:
        """
        Returns {'category', 'confidence'} or None if safe.
        confidence is the temperature-scaled probability the frame is NSFW.
        """
        try:
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)

            # Encode image
            inp = self._img_proc(images=image, return_tensors="pt")
            with torch.no_grad():
                out      = self._model.vision_model(**inp)
                img_feat = self._model.visual_projection(out.pooler_output)   # (1, D)
            img_feat = F.normalize(img_feat, dim=-1)

            # Cosine similarity to each group (max over prompts in group)
            group_scores: dict[str, float] = {}
            for name, feats in self._group_feats.items():
                sims = (img_feat @ feats.T).squeeze(0)          # (N_i,)
                group_scores[name] = sims.max().item()

            safe_score = group_scores.pop("safe")

            # Best NSFW category (raw similarity)
            best_cat   = max(group_scores, key=group_scores.get)
            best_score = group_scores[best_cat]

            # Binary probability via temperature-scaled softmax
            logits    = torch.tensor([best_score, safe_score]) * self._logit_scale
            probs     = logits.softmax(dim=0)
            nsfw_prob = probs[0].item()

            # Apply per-category boost before threshold comparison
            boost     = _CATEGORY_BOOST.get(best_cat, 1.0)
            boosted   = min(nsfw_prob * boost, 0.99)

            if boosted < self.nsfw_threshold:
                return None

            return {"category": best_cat, "confidence": round(boosted, 4)}

        except Exception as e:
            print(f"[classify] {e}", flush=True)
            return None

    def merge_flagged(self, flagged: list) -> list[DetectedScene]:
        """
        Merge per-frame flags into scenes.
        • Same-category frames within MERGE_GAP are merged.
        • Different-category frames within CROSS_CAT_GAP are merged
          under the higher-confidence category.
        • Short scenes (< 0.5 s) are dropped.
        """
        if not flagged:
            return []

        # ── Temporal smoothing: majority-vote over SMOOTH_WINDOW frames ──
        smoothed = []
        buf: deque = deque(maxlen=self.SMOOTH_WINDOW)
        for item in flagged:
            buf.append(item)
            if len(buf) == self.SMOOTH_WINDOW:
                cats = [x["category"] for x in buf]
                # keep middle frame only if category is majority
                mid  = buf[self.SMOOTH_WINDOW // 2]
                if cats.count(mid["category"]) >= (self.SMOOTH_WINDOW + 1) // 2:
                    smoothed.append(mid)
            else:
                smoothed.append(item)

        if not smoothed:
            return []

        # ── Scene merging ─────────────────────────────────────────────
        scenes: list[DetectedScene] = []
        cur   = smoothed[0]
        s_t   = e_t = cur["timestamp"]
        cat   = cur["category"]
        conf  = cur["confidence"]
        b_ts  = cur["timestamp"]

        def _flush():
            if e_t - s_t >= 0.5:          # drop extremely short blips
                scenes.append(DetectedScene(
                    start_time=max(0.0, s_t - 0.5),
                    end_time=e_t + 1.0,
                    scene_type=cat,
                    confidence=round(conf, 4),
                    best_ts=b_ts,
                ))

        for item in smoothed[1:]:
            gap  = item["timestamp"] - e_t
            same = item["category"] == cat

            if same and gap <= self.MERGE_GAP:
                # Extend current scene
                e_t = item["timestamp"]
                if item["confidence"] > conf:
                    conf, b_ts = item["confidence"], item["timestamp"]

            elif not same and gap <= self.CROSS_CAT_GAP:
                # Adjacent different category: keep higher-confidence one
                e_t = item["timestamp"]
                if item["confidence"] > conf:
                    conf  = item["confidence"]
                    cat   = item["category"]
                    b_ts  = item["timestamp"]

            else:
                _flush()
                s_t = e_t = item["timestamp"]
                cat, conf, b_ts = item["category"], item["confidence"], item["timestamp"]

        _flush()
        return scenes


def extract_thumbnail(video_path: str, ts: float,
                      w: int = 320, h: int = 180) -> Optional[Image.Image]:
    try:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return None
        return Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ).resize((w, h))
    except Exception:
        return None
