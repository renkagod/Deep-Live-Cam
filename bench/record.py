"""Record a benchmark clip from the webcam with on-screen prompts.

The preview shows what to do next and a countdown; the recorded file is
clean (no overlay). Next to the clip a .segments.json is written so
run_bench.py can report coverage/identity/flicker per segment
(e.g. how often the face is lost while turning to profile).

One clip per lighting condition, same movements in each, so the light is
the only thing that changes between them:

  .venv/Scripts/python bench/record.py bright      # room light on
  .venv/Scripts/python bench/record.py monitor     # room dark, monitor only
  .venv/Scripts/python bench/record.py lowlight    # dim lamp / dusk
  .venv/Scripts/python bench/record.py --list      # list cameras

Keys: Esc aborts (nothing is kept), Space skips to the next prompt.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
from _bootstrap import MEDIA

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# (segment name, seconds, prompt shown on screen)
SCRIPT = [
    ("frontal", 8, "Сиди как обычно, смотри в камеру, спокойно считай вслух до 20"),
    ("turn_lr", 8, "Медленно поворачивай голову влево и вправо, примерно до 45°"),
    ("tilt", 6, "Кивай вверх-вниз, наклоняй голову к левому и правому плечу"),
    ("expressions", 7, "Улыбнись с зубами, поморгай, широко открой рот, нахмурься"),
    ("talk_fast", 6, "Говори быстро и с эмоциями, как в споре в дискорде"),
    ("occlusion", 7, "Проводи ладонью перед лицом, трогай подбородок и щёку"),
    ("distance", 8, "Откинься на спинку как можно дальше, потом наклонись к камере"),
    ("profile", 6, "Резко поворачивайся в профиль и обратно, в обе стороны"),
    ("partial", 6, "Прикрой пол-лица: кружка у рта, рука у лба, капюшон или очки"),
    ("still", 4, "Замри и смотри в камеру"),
]
COUNTDOWN_S = 3


def font(size: int) -> ImageFont.ImageFont:
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


FONT_BIG, FONT_SMALL = font(34), font(22)


def overlay(frame: np.ndarray, title: str, sub: str, progress: float, rec: bool) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = 1280 / w if w > 1280 else 1.0
    view = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale != 1.0 else frame.copy()
    vh, vw = view.shape[:2]
    view[: 110] = (view[: 110] * 0.35).astype(np.uint8)
    img = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    d.text((20, 14), title, font=FONT_BIG, fill=(255, 255, 255))
    d.text((20, 66), sub, font=FONT_SMALL, fill=(200, 200, 200))
    if rec:
        d.ellipse((vw - 44, 20, vw - 20, 44), fill=(230, 40, 40))
    out = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    cv2.rectangle(out, (0, vh - 8), (int(vw * progress), vh), (60, 200, 60), -1)
    return out


def list_cameras() -> None:
    from pygrabber.dshow_graph import FilterGraph
    for i, name in enumerate(FilterGraph().get_input_devices()):
        print(f"{i}: {name}")


def open_writer(path: Path, w: int, h: int, fps: float):
    if shutil.which("ffmpeg"):
        # Near-lossless so the bench measures the pipeline, not our encoder.
        return subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p",
             str(path)],
            stdin=subprocess.PIPE,
        )
    print("ffmpeg not found, writing mp4v via OpenCV (lower quality)")
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("name", nargs="?", default="clip",
                   help="clip name, saved as bench/media/<name>.mp4 (e.g. bright, monitor, lowlight)")
    p.add_argument("--out", type=Path, help="explicit output path instead of the name")
    p.add_argument("--list", action="store_true", help="list cameras and exit")
    args = p.parse_args()
    if args.list:
        list_cameras()
        return
    args.out = args.out or MEDIA / f"{args.name}.mp4"
    if args.out.exists():
        print(f"{args.out} already exists, it will be replaced if you finish the recording")

    from modules.video_capture import VideoCapturer
    cap = VideoCapturer(args.camera)
    if not cap.start(args.width, args.height, args.fps):
        sys.exit("camera failed to start")
    w, h, fps = cap.actual_width, cap.actual_height, cap.actual_fps
    fps = round(fps) if abs(fps - round(fps)) < 1.5 else fps
    print(f"camera: {w}x{h} @ {fps:.1f} fps")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".part.mp4")
    win = "record (Esc - cancel, Space - next)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    # Countdown: preview only.
    t_end = time.perf_counter() + COUNTDOWN_S
    while (left := t_end - time.perf_counter()) > 0:
        ok, frame = cap.read()
        if not ok:
            continue
        first = SCRIPT[0][2]
        cv2.imshow(win, overlay(frame, f"Старт через {left:.0f}…", f"Первым: {first}", 0.0, False))
        if cv2.waitKey(1) == 27:
            cap.release()
            return

    writer = open_writer(tmp, w, h, fps)
    total_s = sum(s[1] for s in SCRIPT)
    segments = []
    n_frames = 0
    aborted = False
    t_rec = time.perf_counter()
    for idx, (name, dur, prompt) in enumerate(SCRIPT):
        seg_start = n_frames / fps
        t_seg = time.perf_counter()
        nxt = SCRIPT[idx + 1][2] if idx + 1 < len(SCRIPT) else "конец"
        while (elapsed := time.perf_counter() - t_seg) < dur:
            ok, frame = cap.read()
            if not ok:
                continue
            if isinstance(writer, subprocess.Popen):
                writer.stdin.write(frame.tobytes())
            else:
                writer.write(frame)
            n_frames += 1
            done = (time.perf_counter() - t_rec) / total_s
            sub = f"{idx + 1}/{len(SCRIPT)} · ещё {dur - elapsed:.0f} с · дальше: {nxt}"
            cv2.imshow(win, overlay(frame, prompt, sub, min(1.0, done), True))
            key = cv2.waitKey(1)
            if key == 27:
                aborted = True
                break
            if key == 32:
                break
        segments.append({"name": name, "prompt": prompt, "start_s": round(seg_start, 3),
                         "end_s": round(n_frames / fps, 3)})
        if aborted:
            break

    real_s = time.perf_counter() - t_rec
    if isinstance(writer, subprocess.Popen):
        writer.stdin.close()
        writer.wait()
    else:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()

    if aborted:
        tmp.unlink(missing_ok=True)
        print("cancelled, nothing kept")
        return
    tmp.replace(args.out)
    real_fps = n_frames / real_s
    meta = {"camera": args.camera, "width": w, "height": h, "fps": fps,
            "measured_fps": round(real_fps, 2), "frames": n_frames, "segments": segments}
    args.out.with_suffix(".segments.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out} ({n_frames} frames, {real_fps:.1f} fps measured)")
    if abs(real_fps - fps) > 2:
        print(f"warning: camera delivered {real_fps:.1f} fps, file is tagged {fps}; "
              "segment timings are approximate. Try a lower --width/--height.")


if __name__ == "__main__":
    main()
