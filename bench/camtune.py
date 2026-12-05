"""Find the webcam driver settings that work best for face swapping in the
current light. Sit in front of the camera, face it, keep still-ish.

For each candidate setting it measures, over a short window: real fps,
face brightness, noise, sharpness and, most importantly, how reliably and
confidently the app's own face detector (insightface buffalo_l) finds the
face. Settings with fps below --min-fps lose; among the rest the most
confident detection wins, noise breaks ties.

The camera's current settings are backed up first (bench/media/camera_*.json,
restore with camctl.py restore). The winner is applied at the end unless
--no-apply.

  .venv/Scripts/python bench/camtune.py 0
  .venv/Scripts/python bench/camtune.py 0 1          # several cameras, compared
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
from _bootstrap import RESULTS

import argparse
import datetime as dt
import itertools
import json
import threading
import time

import cv2
import numpy as np

import modules.globals as G
from camctl import Camera, backup_path


class Grabber(threading.Thread):
    """Keeps the newest frame and counts frames for an fps figure."""

    def __init__(self, index: int, w: int, h: int, fps: int) -> None:
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW, [
            cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"),
            cv2.CAP_PROP_FRAME_WIDTH, w, cv2.CAP_PROP_FRAME_HEIGHT, h, cv2.CAP_PROP_FPS, fps])
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index} did not open")
        self.lock = threading.Lock()
        self.frame = None
        self.stamps: list[float] = []
        self.running = True

    def run(self) -> None:
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
                    self.stamps.append(time.perf_counter())

    def fps_since(self, t0: float) -> float:
        with self.lock:
            s = [t for t in self.stamps if t >= t0]
        return (len(s) - 1) / (s[-1] - s[0]) if len(s) > 2 else 0.0

    def latest(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self) -> None:
        self.running = False
        self.join(timeout=2)
        self.cap.release()


def measure(grab: Grabber, det, settle: float, window: float) -> dict:
    time.sleep(settle)
    t0 = time.perf_counter()
    scores, lumas, noises, chromas, sharps = [], [], [], [], []
    frames = hits = 0
    crop_keep = None
    while time.perf_counter() - t0 < window:
        f = grab.latest()
        if f is None:
            time.sleep(0.01)
            continue
        frames += 1
        bboxes, _ = det.detect(f, max_num=0, metric="default")
        if bboxes.shape[0]:
            hits += 1
            b = bboxes[int(np.argmax(bboxes[:, 4]))]
            scores.append(float(b[4]))
            x1, y1, x2, y2 = (int(max(0, v)) for v in b[:4])
            face = f[y1:y2, x1:x2]
            if face.size > 1200:
                ycc = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2YCrCb), (128, 128),
                                 interpolation=cv2.INTER_AREA).astype(np.float32)
                hf = ycc - cv2.GaussianBlur(ycc, (5, 5), 0)
                lumas.append(float(ycc[..., 0].mean()))
                noises.append(float(np.std(hf[..., 0])))
                chromas.append(float(np.std(hf[..., 1:])))
                sharps.append(float(cv2.Laplacian(ycc[..., 0], cv2.CV_32F).var()))
                crop_keep = face
        time.sleep(0.03)
    return {
        "fps": round(grab.fps_since(t0), 1),
        "det_rate": round(hits / max(1, frames), 3),
        "det_score": round(float(np.mean(scores)), 3) if scores else 0.0,
        "face_luma": round(float(np.mean(lumas)), 1) if lumas else None,
        "noise": round(float(np.mean(noises)), 2) if noises else None,
        "chroma_noise": round(float(np.mean(chromas)), 2) if chromas else None,
        "sharpness": round(float(np.mean(sharps)), 1) if sharps else None,
        "_crop": crop_keep,
    }


LUMA_OK = 90.0  # face brightness (0-255) from which a face counts as well lit


def score(m: dict, min_fps: float) -> float:
    """Detection confidence, discounted for a dark face, for noise relative
    to the face brightness, for colour noise and for fps below min_fps.

    Detection alone is not enough: the detector still finds a face that is
    nearly black, but the swap built from it looks dark and blocky."""
    if not m["det_rate"] or m["face_luma"] is None:
        return 0.0
    luma = m["face_luma"]
    q = m["det_rate"] * m["det_score"] * min(1.0, luma / LUMA_OK)
    q -= 0.5 * m["noise"] / max(luma, 10.0)
    q -= 0.03 * (m["chroma_noise"] or 0.0)
    q *= min(1.0, m["fps"] / min_fps)
    return round(max(q, 0.0), 4)


def pick(values: list[int], lo: int, hi: int) -> list[int]:
    return sorted({v for v in values if lo <= v <= hi})


def candidates_a(cam: Camera) -> list[dict]:
    """Stage A: exposure x gain, plus the camera's own auto exposure."""
    c = cam.controls
    exps = pick(list(range(-8, -2)), c["exposure"]["min"], c["exposure"]["max"])
    gains = [None]
    if "gain" in c:
        lo, hi = c["gain"]["min"], c["gain"]["max"]
        gains = sorted({lo, (lo + hi) // 2, hi})
    out = [{"exposure": "auto", "gain": g} for g in gains]
    out += [{"exposure": e, "gain": g} for e, g in itertools.product(exps, gains)]
    return out


def candidates_b(cam: Camera, base: dict) -> list[dict]:
    """Stage B: on top of a stage A winner, gamma / brightness / backlight."""
    c = cam.controls
    axes = {}
    if "gamma" in c:
        axes["gamma"] = sorted({c["gamma"]["min"], c["gamma"]["default"], c["gamma"]["max"]})
    if "brightness" in c:
        d = c["brightness"]["default"]
        axes["brightness"] = pick([d, d + 40], c["brightness"]["min"], c["brightness"]["max"])
    if "backlight" in c:
        axes["backlight"] = sorted({c["backlight"]["min"], c["backlight"]["max"]})
    keys = list(axes)
    return [{**base, **dict(zip(keys, combo))} for combo in itertools.product(*axes.values())]


def apply(cam: Camera, cfg: dict, defaults: dict) -> None:
    for prop, value in {**defaults, **cfg}.items():
        if prop not in cam.controls or value is None:
            continue
        if value == "auto":
            cam.set(prop, auto=True)
        else:
            cam.set(prop, value)


def label(cfg: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in cfg.items() if v is not None)


def tune(index: int, args, det) -> dict:
    cam = Camera(index)
    print(f"\n=== [{index}] {cam.name}")
    bk = backup_path(cam)
    if not bk.exists():
        bk.parent.mkdir(parents=True, exist_ok=True)
        bk.write_text(json.dumps({"name": cam.name, "settings": cam.snapshot()}, indent=2), encoding="utf-8")
    print(f"backup: {bk}")
    original = cam.snapshot()

    # Everything not being swept stays at the driver default during the
    # sweep, so stage A results don't depend on what was set before.
    defaults = {p: cam.controls[p]["default"] for p in ("brightness", "contrast", "gamma", "backlight", "sharpness",
                                                       "saturation") if p in cam.controls}
    if "white_balance" in cam.controls:
        defaults["white_balance"] = "auto"

    grab = Grabber(index, args.width, args.height, args.fps)
    grab.start()
    rows = []
    try:
        for stage, cands in (("A", candidates_a(cam)), ("B", None)):
            if cands is None:
                # Stage A runs gamma/brightness at their defaults, which can
                # leave a short (fast) exposure looking too dark to win even
                # though gamma/brightness would fix it. So stage B refines the
                # overall top two *and* the best setting that keeps --min-fps.
                stage_a = sorted((r for r in rows if r["stage"] == "A"), key=lambda r: -r["score"])
                top = stage_a[:2]
                fast = [r for r in stage_a if r["fps"] >= args.min_fps and r["det_rate"] > 0]
                if fast and fast[0] not in top:
                    top.append(fast[0])
                cands = [c for t in top for c in candidates_b(cam, t["cfg"])]
            for cfg in cands:
                apply(cam, cfg, defaults)
                m = measure(grab, det, args.settle, args.window)
                m["score"] = score(m, args.min_fps)
                rows.append({"stage": stage, "cfg": cfg, **m})
                print(f"  {stage} {label(cfg):52s} fps {m['fps']:5.1f}  det {m['det_rate']:.0%}"
                      f" {m['det_score']:.3f}  luma {m['face_luma']}  noise {m['noise']}"
                      f" chroma {m['chroma_noise']}  -> {m['score']}")
    finally:
        best = max(rows, key=lambda r: r["score"]) if rows else None
        if best and not args.no_apply:
            apply(cam, best["cfg"], defaults)
        else:
            cam.apply(original)
        grab.stop()

    crops = [r.pop("_crop") for r in rows]
    best_i = rows.index(best)
    print(f"best: {label(best['cfg'])}  fps {best['fps']}  det {best['det_rate']:.0%} {best['det_score']}"
          f"  {'(applied)' if not args.no_apply else '(not applied, original restored)'}")
    return {"index": index, "name": cam.name, "backup": str(bk), "best": best,
            "rows": rows, "crops": crops, "best_i": best_i}


def sheet(results: list[dict], path) -> None:
    """Face crops: per camera, auto-exposure baseline vs the winner."""
    tiles = []
    for r in results:
        auto_i = next((i for i, row in enumerate(r["rows"]) if row["cfg"].get("exposure") == "auto"), None)
        for i, tag in ((auto_i, "auto"), (r["best_i"], "best")):
            crop = r["crops"][i] if i is not None else None
            tile = np.zeros((256, 256, 3), np.uint8)
            if crop is not None and crop.size:
                tile = cv2.resize(crop, (256, 256))
            cv2.putText(tile, f"cam{r['index']} {tag}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            tiles.append(tile)
    cv2.imwrite(str(path), np.hstack(tiles))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cameras", type=int, nargs="+")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--min-fps", type=float, default=27.0)
    p.add_argument("--settle", type=float, default=1.0, help="seconds to let the sensor adapt")
    p.add_argument("--window", type=float, default=1.5, help="seconds measured per setting")
    p.add_argument("--no-apply", action="store_true", help="restore the original settings at the end")
    args = p.parse_args()

    G.execution_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    from modules.face_analyser import get_face_analyser
    det = get_face_analyser().det_model

    results = [tune(i, args, det) for i in args.cameras]
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS / f"{stamp}_camtune"
    out.mkdir(parents=True, exist_ok=True)
    sheet(results, out / "faces.jpg")
    (out / "camtune.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k not in ("crops", "best_i")} for r in results],
        indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== summary")
    for r in results:
        b = r["best"]
        auto = next((row for row in r["rows"] if row["cfg"].get("exposure") == "auto"), None)
        print(f"[{r['index']}] {r['name']}")
        if auto:
            print(f"   auto : fps {auto['fps']:5.1f}  det {auto['det_rate']:.0%} {auto['det_score']}"
                  f"  luma {auto['face_luma']}  noise {auto['noise']}")
        print(f"   best : fps {b['fps']:5.1f}  det {b['det_rate']:.0%} {b['det_score']}"
              f"  luma {b['face_luma']}  noise {b['noise']}   {label(b['cfg'])}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
