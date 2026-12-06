"""Headless benchmark of the live webcam pipeline on a recorded clip.

Runs the same per-frame path as the live preview worker
(modules/ui.py, _ProcessingWorker.run, single-source branch): fast detection
every few frames, swap_face, optional enhancer, apply_post_processing.
Nothing here touches the UI, so runs are repeatable.

Two passes over the clip:
  speed    -- frames are decoded ahead in a thread; only processing is timed.
              Per-stage timings, FPS, GPU memory/utilisation, CPU load.
  quality  -- the same pipeline again with a fresh state, writing a
              side-by-side video and a contact sheet, and scoring identity
              (ArcFace similarity to the source), coverage and flicker.
              With models/glintr100.onnx present, identity is also scored by
              that second recognizer (identity2_*), see IndependentId.

Usage:
  .venv/Scripts/python bench/run_bench.py --video bench/media/clip.mp4 \
      --source bench/media/sources/a.jpg --label baseline
"""
from __future__ import annotations

import _bootstrap  # noqa: F401  (must run before onnxruntime is imported)
from _bootstrap import RESULTS, ROOT

import argparse
import datetime as dt
import json
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import psutil

import modules.globals as G
from modules.processors.frame.facefusion_swapper import MODELS as FACEFUSION_MODELS

ENHANCERS = {
    "gfpgan": ("face_enhancer", "face_enhancer"),
    "gpen256": ("face_enhancer_gpen256", "face_enhancer_gpen256"),
    "gpen512": ("face_enhancer_gpen512", "face_enhancer_gpen512"),
}
WARMUP_FRAMES = 30


class IndependentId:
    """Identity by a recognizer the swap models weren't built around.

    The main identity score uses buffalo_l's ArcFace (w600k_r50), the same
    embedding inswapper and HyperSwap take as their source input, so it can
    favour one model over another for reasons a person wouldn't see. This one
    is glintr100 from insightface's antelopev2 pack: a ResNet-100 trained on
    another dataset (Glint360K). Runs on CUDA (a TensorRT engine for it would
    take minutes to build for a bench-only model).
    """

    PATH = ROOT / "models" / "glintr100.onnx"

    def __init__(self) -> None:
        from insightface.model_zoo import get_model
        self.model = get_model(str(self.PATH),
                               providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.model.prepare(ctx_id=0)

    def __call__(self, img: np.ndarray, face) -> np.ndarray:
        from insightface.utils import face_align
        aimg = face_align.norm_crop(img, landmark=face.kps, image_size=self.model.input_size[0])
        feat = self.model.get_feat(aimg).ravel()
        return feat / np.linalg.norm(feat)


# --------------------------------------------------------------------------
# helpers

class StageTimer:
    """Collects wall-clock milliseconds per named stage."""

    def __init__(self) -> None:
        self.ms: dict[str, list[float]] = defaultdict(list)
        self.enabled = True

    def wrap(self, name: str, fn):
        def timed(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                if self.enabled:
                    self.ms[name].append((time.perf_counter() - t0) * 1000.0)
        timed.__wrapped__ = fn
        return timed

    def summary(self) -> dict:
        out = {}
        for name, values in self.ms.items():
            a = np.asarray(values)
            out[name] = {
                "n": int(a.size),
                "mean": round(float(a.mean()), 2),
                "p50": round(float(np.percentile(a, 50)), 2),
                "p95": round(float(np.percentile(a, 95)), 2),
                "max": round(float(a.max()), 2),
            }
        return out


class TimedSession:
    """Proxy around an onnxruntime session that times run()."""

    def __init__(self, session, timer: StageTimer, name: str) -> None:
        object.__setattr__(self, "_s", session)
        object.__setattr__(self, "run", timer.wrap(name, session.run))

    def __getattr__(self, item):
        return getattr(self._s, item)


class GpuSampler(threading.Thread):
    """Polls nvidia-smi for used memory and utilisation."""

    def __init__(self, interval: float = 0.25) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self.ok = shutil.which("nvidia-smi") is not None

    @staticmethod
    def query() -> tuple[float, float] | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits", "-i", "0"],
                capture_output=True, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout.strip()
            mem, util = (float(x) for x in out.split(","))
            return mem, util
        except Exception:
            return None

    def run(self) -> None:
        while not self._stop.is_set():
            s = self.query()
            if s:
                self.samples.append(s)
            self._stop.wait(self.interval)

    def stop(self) -> dict:
        self._stop.set()
        self.join(timeout=2)
        if not self.samples:
            return {}
        mem = [s[0] for s in self.samples]
        util = [s[1] for s in self.samples]
        return {"vram_peak_mb": max(mem), "gpu_util_mean": round(float(np.mean(util)), 1)}


def frame_reader(path: Path, q: queue.Queue, limit: int | None) -> threading.Thread:
    def run() -> None:
        cap = cv2.VideoCapture(str(path))
        n = 0
        while limit is None or n < limit:
            ok, frame = cap.read()
            if not ok:
                break
            q.put(frame)
            n += 1
        cap.release()
        q.put(None)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(float(cap.get(cv2.CAP_PROP_FPS)) or 30.0, 2),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    return {
        "commit": git("rev-parse", "--short", "HEAD"),
        "subject": git("log", "-1", "--format=%s"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def system_info() -> dict:
    import onnxruntime
    gpu = ""
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True,
        ).stdout.strip()
    return {
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
        "cpu": platform.processor(),
        "gpu": gpu,
    }


def load_segments(video: Path, fps: float) -> list[dict]:
    """Segments written by record.py next to the clip, as frame ranges."""
    seg_path = video.with_suffix(".segments.json")
    if not seg_path.exists():
        return []
    data = json.loads(seg_path.read_text(encoding="utf-8"))
    return [
        {"name": s["name"], "start": int(s["start_s"] * fps), "end": int(s["end_s"] * fps)}
        for s in data["segments"]
    ]


# --------------------------------------------------------------------------
# pipeline

class Pipeline:
    """The live worker's single-source loop, minus the Qt plumbing."""

    def __init__(self, args, timer: StageTimer) -> None:
        from modules import face_analyser as fa
        from modules.processors.frame import face_swapper as fs
        import importlib

        self.fa, self.fs, self.timer = fa, fs, timer
        self.det_interval_arg = args.det_interval
        self.det_interval = 1
        self.fps = 30.0
        self.smoother = None
        self.no_track = args.no_track
        if args.smooth:
            mc, beta = (float(v) for v in args.smooth.split(","))
            self.smoother = fa.KeypointSmoother(min_cutoff=mc, beta=beta)
        self.many = args.many_faces
        self.enhancer = None
        if args.enhancer != "none":
            mod_name, ui_key = ENHANCERS[args.enhancer]
            self.enhancer = importlib.import_module(f"modules.processors.frame.{mod_name}")
            G.fp_ui[ui_key] = True
            if not self.enhancer.pre_check():
                sys.exit(f"enhancer {args.enhancer}: model missing")

        self.detect_one = timer.wrap("detect", fa.detect_one_face_fast)
        self.detect_many = timer.wrap("detect", fa.detect_many_faces_fast)
        self.landmarks = timer.wrap("landmarks", fa.ensure_landmarks)
        self.swap = timer.wrap("swap_face", fs.swap_face)
        self.post = timer.wrap("post", fs.apply_post_processing)
        if self.enhancer is not None:
            self.enhance = timer.wrap("enhancer", self.enhancer.process_frame)
        # paste_swapped_face is looked up as a module global inside
        # swap_face, so patching the module attribute times it in place.
        fs.paste_swapped_face = timer.wrap("paste", fs.paste_swapped_face)
        self.reset()

    def set_camera_fps(self, fps: float) -> None:
        # Same rule as the live worker: detect about every 80 ms.
        self.det_interval = self.det_interval_arg or max(1, round(fps * 0.08))
        self.fps = fps

    def reset(self) -> None:
        if self.smoother is not None:
            self.smoother.reset()
        self.det_count = 0
        self.face = None
        self.faces = None
        self.fs.PREVIOUS_FRAME_RESULT = None

    def __call__(self, frame: np.ndarray, source_face) -> tuple[np.ndarray, list]:
        self.det_count += 1
        if self.det_count % self.det_interval == 0 or self.det_count == 1:
            if self.many:
                self.face, self.faces = None, self.detect_many(frame)
            else:
                self.face, self.faces = self.detect_one(frame, None if self.no_track else self.face), None
                if self.smoother is not None:
                    self.face = self.smoother(self.face, self.det_count / self.fps)
        targets = self.faces if self.faces else ([self.face] if self.face is not None else [])
        if G.mouth_mask and targets:
            self.landmarks(frame, targets)

        out = frame
        if targets:
            out = frame.copy() if self.many else frame
            for t in targets:
                out = self.swap(source_face, t, out)
        if self.enhancer is not None:
            out = self.enhance(None, out, detected_faces=targets or None)
        bboxes = [t.bbox.astype(int) for t in targets]
        out = self.post(out, bboxes)
        return out, targets


def decode_providers(short: str) -> list[str]:
    """Same matching as modules.core.decode_execution_providers (which can't be
    imported here: modules.core pulls in the whole Qt UI)."""
    import onnxruntime
    names = onnxruntime.get_available_providers()
    picked = [n for n in names if short in n.replace("ExecutionProvider", "").lower()]
    if not picked:
        sys.exit(f"provider '{short}' not available, have: {names}")
    from modules.platform_info import with_cuda_fallback
    return with_cuda_fallback(picked)


def configure_globals(args) -> None:
    G.execution_providers = decode_providers(args.provider)
    G.frame_processors = ["face_swapper"]
    G.many_faces = args.many_faces
    G.mouth_mask = args.mouth_mask
    G.mouth_mask_size = args.mouth_mask_size if args.mouth_mask else 0.0
    G.poisson_blend = args.poisson
    G.sharpness = args.sharpness
    G.opacity = args.opacity
    G.det_size = args.det_size
    G.swap_model = args.swap_model
    G.identity_weight = args.identity_weight
    if args.trt_fp32:
        from modules.processors.frame import face_swapper as fs
        fs.FP32_MODELS.add(args.swap_model)
    G.swap_mask = args.swap_mask
    G.colour_match = args.colour_match == "on"
    G.pixel_boost = args.pixel_boost
    G.headless = True


def session_providers(pipe: Pipeline) -> dict:
    """Providers each ONNX session actually got: catches a silent CPU fallback."""
    out = {}
    analyser = pipe.fa.get_face_analyser()
    for name, model in analyser.models.items():
        out[f"analyser.{name}"] = model.session.get_providers()[0]
    swapper = pipe.fs.get_face_swapper()
    sess = swapper.session
    sess = getattr(sess, "_s", sess)
    sess = getattr(sess, "_underlying", sess)
    out["swapper"] = sess.get_providers()[0]
    return out


# --------------------------------------------------------------------------
# passes

def speed_pass(args, video: Path, pipe: Pipeline, timer: StageTimer, source_face) -> dict:
    q: queue.Queue = queue.Queue(maxsize=16)
    frame_reader(video, q, args.frames)
    proc = psutil.Process()
    proc.cpu_percent(None)
    gpu = GpuSampler()
    totals: list[float] = []
    swapped = 0
    n = 0
    t_start = None
    while True:
        frame = q.get()
        if frame is None:
            break
        n += 1
        if n == WARMUP_FRAMES + 1:
            timer.ms.clear()
            totals.clear()
            swapped = 0
            proc.cpu_percent(None)
            if gpu.ok:
                gpu.start()
            t_start = time.perf_counter()
        t0 = time.perf_counter()
        _, targets = pipe(frame, source_face)
        if n > WARMUP_FRAMES:
            totals.append((time.perf_counter() - t0) * 1000.0)
            swapped += bool(targets)
    wall = time.perf_counter() - t_start if t_start else 0.0
    if not totals:
        sys.exit(f"clip too short: need more than {WARMUP_FRAMES} frames")
    a = np.asarray(totals)
    res = {
        "frames": len(totals),
        "fps": round(len(totals) / sum(totals) * 1000.0, 1),
        "frame_ms": {
            "mean": round(float(a.mean()), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2),
        },
        "stages_ms": timer.summary(),
        "cpu_percent": round(proc.cpu_percent(None) / psutil.cpu_count(), 1),
        "wall_s": round(wall, 1),
        "coverage": round(swapped / len(totals), 4),
    }
    res.update(gpu.stop() if gpu.ok else {})
    return res


class Writer:
    """Side-by-side H.264 via ffmpeg, falling back to OpenCV mp4v."""

    def __init__(self, path: Path, w: int, h: int, fps: float) -> None:
        self.ff = None
        self.cv = None
        if shutil.which("ffmpeg"):
            self.ff = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                 "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                 "-pix_fmt", "yuv420p", str(path)],
                stdin=subprocess.PIPE,
            )
        else:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, frame: np.ndarray) -> None:
        if self.ff:
            self.ff.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self) -> None:
        if self.ff:
            self.ff.stdin.close()
            self.ff.wait()
        else:
            self.cv.release()


def face_crop(img: np.ndarray, bbox: np.ndarray, size: int = 128) -> np.ndarray | None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    pad = 0.1 * max(x2 - x1, y2 - y1)
    x1, y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    x2, y2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return cv2.resize(img[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def quality_pass(args, video: Path, pipe: Pipeline, timer: StageTimer, source_face, out_dir: Path,
                 info: dict, segments: list[dict], indep=None) -> dict:
    """``indep`` is (IndependentId, source embedding from it) or None."""
    timer.enabled = False
    pipe.reset()
    half_w = min(960, info["width"])
    half_h = int(round(info["height"] * half_w / info["width"] / 2) * 2)
    writer = None if args.no_video else Writer(out_dir / "side_by_side.mp4", half_w * 2, half_h, info["fps"])
    total = min(info["frames"], args.frames or info["frames"])
    sheet_at = set(np.linspace(WARMUP_FRAMES, max(WARMUP_FRAMES, total - 1), 8).astype(int).tolist())
    sheet: list[np.ndarray] = []

    src_emb = source_face.normed_embedding
    ident_out, ident_in, ident2_in = [], [], []
    per_frame = []  # (index, swapped, identity or None, flicker or None, identity2 or None)
    prev_residual = None
    q: queue.Queue = queue.Queue(maxsize=16)
    frame_reader(video, q, args.frames)
    i = -1
    while True:
        frame = q.get()
        if frame is None:
            break
        i += 1
        original = frame.copy()
        out, targets = pipe(frame, source_face)
        ident = flick = ident2 = None
        if targets:
            crop_out = face_crop(out, targets[0].bbox)
            crop_in = face_crop(original, targets[0].bbox)
            if crop_out is not None and crop_in is not None:
                residual = crop_out - crop_in
                if prev_residual is not None:
                    flick = float(np.mean(np.abs(residual - prev_residual)))
                prev_residual = residual
            else:
                prev_residual = None
            if i % args.id_every == 0:
                got = pipe.fa.get_one_face(out)
                if got is not None and got.normed_embedding is not None:
                    ident = float(np.dot(src_emb, got.normed_embedding))
                    ident_out.append(ident)
                    if indep is not None:
                        ident2 = float(np.dot(indep[1], indep[0](out, got)))
                got_in = pipe.fa.get_one_face(original)
                if got_in is not None and got_in.normed_embedding is not None:
                    ident_in.append(float(np.dot(src_emb, got_in.normed_embedding)))
                    if indep is not None:
                        ident2_in.append(float(np.dot(indep[1], indep[0](original, got_in))))
        else:
            prev_residual = None
        per_frame.append((i, bool(targets), ident, flick, ident2))

        if writer or i in sheet_at:
            pair = np.hstack([cv2.resize(original, (half_w, half_h), interpolation=cv2.INTER_AREA),
                              cv2.resize(out, (half_w, half_h), interpolation=cv2.INTER_AREA)])
            if writer:
                writer.write(pair)
            if i in sheet_at:
                sheet.append(cv2.resize(pair, (half_w, half_h // 2), interpolation=cv2.INTER_AREA))
    if writer:
        writer.close()
    if sheet:
        cv2.imwrite(str(out_dir / "sheet.jpg"), np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 90])
    timer.enabled = True

    def agg(rows) -> dict:
        rows = list(rows)
        ids = [r[2] for r in rows if r[2] is not None]
        fl = [r[3] for r in rows if r[3] is not None]
        ids2 = [r[4] for r in rows if r[4] is not None]
        out = {
            "frames": len(rows),
            "coverage": round(sum(r[1] for r in rows) / max(1, len(rows)), 4),
            "identity_mean": round(float(np.mean(ids)), 4) if ids else None,
            "identity_p10": round(float(np.percentile(ids, 10)), 4) if ids else None,
            "flicker": round(float(np.mean(fl)), 3) if fl else None,
        }
        if indep is not None:
            out["identity2_mean"] = round(float(np.mean(ids2)), 4) if ids2 else None
            out["identity2_p10"] = round(float(np.percentile(ids2, 10)), 4) if ids2 else None
        return out

    res = agg(per_frame)
    res["identity_input_mean"] = round(float(np.mean(ident_in)), 4) if ident_in else None
    if indep is not None:
        res["identity2_input_mean"] = round(float(np.mean(ident2_in)), 4) if ident2_in else None
    if segments:
        res["segments"] = {
            s["name"]: agg(r for r in per_frame if s["start"] <= r[0] < s["end"])
            for s in segments
        }
    return res


# --------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, nargs="+", required=True,
                   help="one or more clips; models load once, each clip gets its own result")
    p.add_argument("--source", type=Path, required=True, help="photo of the face to swap in")
    p.add_argument("--label", default="run")
    p.add_argument("--frames", type=int, help="limit frames (default: whole clip)")
    p.add_argument("--provider", default="cuda", help="cuda | cpu | tensorrt | dml ...")
    p.add_argument("--det-size", type=int, default=G.DEFAULT_DET_SIZE)
    p.add_argument("--det-interval", type=int, help="detect every N frames (default: as live, from fps)")
    p.add_argument("--smooth", help="One Euro keypoint smoothing 'min_cutoff,beta' (Hz, 1/face width), e.g. 1.0,1.0")
    p.add_argument("--no-track", action="store_true", help="no low-threshold detection near the last face (as before 2026-12-06)")
    p.add_argument("--many-faces", action="store_true")
    p.add_argument("--mouth-mask", action="store_true")
    p.add_argument("--mouth-mask-size", type=float, default=30.0)
    p.add_argument("--poisson", action="store_true")
    p.add_argument("--sharpness", type=float, default=0.0)
    p.add_argument("--opacity", type=float, default=1.0)
    p.add_argument("--swap-model", default="inswapper_128",
                   choices=["inswapper_128", *FACEFUSION_MODELS])
    p.add_argument("--identity-weight", type=float, default=0.5,
                   help="FaceFusion swapper weight: 0.5 off (the app defaults to 0.75), 1.0 pushes the swap furthest from the face in the frame")
    p.add_argument("--trt-fp32", action="store_true", help="build the swap model's TensorRT engine in fp32")
    p.add_argument("--swap-mask", default="ellipse", choices=["ellipse", "model", "both"],
                   help="paste mask for HyperSwap: ellipse, the model's own mask, or both")
    p.add_argument("--pixel-boost", action="store_true", help="HyperSwap at 512 px as 4 interleaved 256 px swaps")
    p.add_argument("--colour-match", default="off", choices=["off", "on"],
                   help="match the swapped face colour to the frame")
    p.add_argument("--enhancer", choices=["none", *ENHANCERS], default="none")
    p.add_argument("--id-every", type=int, default=5, help="identity score every N frames")
    p.add_argument("--skip-speed", action="store_true")
    p.add_argument("--skip-quality", action="store_true")
    p.add_argument("--no-video", action="store_true", help="quality pass without side_by_side.mp4")
    args = p.parse_args()
    videos = [v.resolve() for v in args.video]
    args.source = args.source.resolve()
    for path in (*videos, args.source):
        if not path.exists():
            sys.exit(f"not found: {path}")

    configure_globals(args)
    timer = StageTimer()
    gpu_idle = GpuSampler.query()
    busy = []
    for _ in range(4):
        s = GpuSampler.query()
        if s:
            busy.append(s[1])
        time.sleep(0.25)
    gpu_busy_before = round(float(np.mean(busy)), 1) if busy else None
    if gpu_busy_before and gpu_busy_before > 10:
        print(f"[bench] warning: GPU is already {gpu_busy_before}% busy before the run"
              " (game, video, OBS?); timings will be noisy")
    t0 = time.perf_counter()
    pipe = Pipeline(args, timer)
    from modules.face_analyser import get_face_analyser, get_one_face
    get_face_analyser()
    swapper = pipe.fs.get_face_swapper()
    if swapper is None:
        sys.exit("face swapper failed to load")
    if args.swap_model in FACEFUSION_MODELS and getattr(swapper, "name", None) != args.swap_model:
        # get_face_swapper falls back to inswapper_128 when a model fails to
        # load: results under this label would measure the wrong model.
        sys.exit(f"{args.swap_model} failed to load (got {getattr(swapper, 'name', 'inswapper_128')})")
    if hasattr(swapper, "run_model"):
        # FaceFusion models may run through a CUDA graph io binding, not session.run
        swapper.run_model = timer.wrap("swap_model", swapper.run_model)
        if args.pixel_boost:
            swapper.prepare_boost(2, wait=True)
    else:
        swapper.session = TimedSession(swapper.session, timer, "swap_model")
    load_s = time.perf_counter() - t0

    # np.fromfile + imdecode: cv2.imread can't open non-ASCII paths on Windows.
    src_img = cv2.imdecode(np.fromfile(str(args.source), dtype=np.uint8), cv2.IMREAD_COLOR)
    source_face = get_one_face(src_img) if src_img is not None else None
    if source_face is None:
        sys.exit(f"no face found in {args.source}")
    source_face.source_image = src_img  # UniFace and BlendSwap take the photo itself
    indep = None
    if not args.skip_quality and IndependentId.PATH.exists():
        ind = IndependentId()
        indep = (ind, ind(src_img, source_face))
    providers = session_providers(pipe)
    print(f"[bench] providers: {providers}")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    summaries = []
    for video in videos:
        info = video_info(video)
        if not info["frames"]:
            print(f"[bench] cannot read {video}, skipped (non-ASCII path?)")
            continue
        pipe.set_camera_fps(info["fps"])
        label = f"{args.label}_{video.stem}" if len(videos) > 1 else args.label
        out_dir = RESULTS / f"{stamp}_{label}"
        out_dir.mkdir(parents=True, exist_ok=True)
        result = {
            "label": label,
            "time": stamp,
            "git": git_state(),
            "system": system_info(),
            "video": {"path": str(video), **info},
            "source": str(args.source),
            "settings": {
                "provider": args.provider,
                "swap_model": args.swap_model,
                "swap_mask": args.swap_mask,
                "colour_match": args.colour_match,
                "pixel_boost": args.pixel_boost,
                "trt_fp32": args.trt_fp32,
                "identity_weight": args.identity_weight,
                "det_size": args.det_size,
                "det_interval": pipe.det_interval,
                "smooth": args.smooth,
                "track": not args.no_track,
                "many_faces": args.many_faces,
                "mouth_mask": args.mouth_mask,
                "poisson": args.poisson,
                "sharpness": args.sharpness,
                "opacity": args.opacity,
                "enhancer": args.enhancer,
            },
            "session_providers": providers,
            "load_s": round(load_s, 2),
            "vram_idle_mb": gpu_idle[0] if gpu_idle else None,
            "gpu_busy_before": gpu_busy_before,
        }
        segments = load_segments(video, info["fps"])
        print(f"[bench] {video.name}: {info['width']}x{info['height']} @ {info['fps']} fps,"
              f" {info['frames']} frames", flush=True)
        if not args.skip_speed:
            print("[bench]   speed pass...", flush=True)
            timer.ms.clear()
            pipe.reset()
            result["speed"] = speed_pass(args, video, pipe, timer, source_face)
        if not args.skip_quality:
            print("[bench]   quality pass...", flush=True)
            pipe.reset()
            result["quality"] = quality_pass(args, video, pipe, timer, source_face, out_dir, info, segments, indep)
        (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        summaries.append((result, out_dir))

    for result, out_dir in summaries:
        print_summary(result)
        print(f"  -> {out_dir}")


def print_summary(r: dict) -> None:
    s, q = r.get("speed"), r.get("quality")
    print()
    print(f"== {r['label']}  ({r['git']['commit']}{' dirty' if r['git']['dirty'] else ''})")
    if s:
        print(f"  FPS {s['fps']}   frame p50 {s['frame_ms']['p50']} ms  p95 {s['frame_ms']['p95']} ms")
        for name, st in sorted(s["stages_ms"].items(), key=lambda kv: -kv[1]["mean"]):
            print(f"    {name:12s} mean {st['mean']:7.2f}  p95 {st['p95']:7.2f}  n={st['n']}")
        print(f"  VRAM peak {s.get('vram_peak_mb')} MB (idle {r.get('vram_idle_mb')})"
              f"  GPU {s.get('gpu_util_mean')}%  CPU {s['cpu_percent']}%")
    if q:
        print(f"  coverage {q['coverage']:.1%}  identity {q['identity_mean']} (p10 {q['identity_p10']},"
              f" input {q['identity_input_mean']})  flicker {q['flicker']}")
        if "identity2_mean" in q:
            print(f"  identity2 (glintr100) {q['identity2_mean']} (p10 {q['identity2_p10']},"
                  f" input {q['identity2_input_mean']})")
        for name, seg in (q.get("segments") or {}).items():
            print(f"    {name:14s} coverage {seg['coverage']:.0%}  identity {seg['identity_mean']}"
                  f"  flicker {seg['flicker']}")


if __name__ == "__main__":
    main()
