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
  .venv/Scripts/python bench/record.py --settings  # camera driver settings (exposure etc.)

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


class Preview:
    """Preview window on Qt: requirements.txt installs opencv-python-headless,
    which replaces cv2's own windows (cv2.imshow raises "not implemented").

    Under the picture: the camera driver's settings dialog and a button that
    brings back the saved preset (bench/media/camera_<i>_<name>.preset.json)."""

    def __init__(self, title: str, camera: int) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QPushButton,
                                       QSizePolicy, QVBoxLayout, QWidget)

        self.app = QApplication.instance() or QApplication(sys.argv)
        self.camera = camera
        self.key: str | None = None
        self.closed = False
        self._dialog_open = False
        preview = self

        class Window(QWidget):
            def keyPressEvent(self, e):  # noqa: N802 (Qt name)
                if e.key() == Qt.Key.Key_Escape:
                    preview.key = "esc"
                elif e.key() == Qt.Key.Key_Space:
                    preview.key = "space"

            def closeEvent(self, e):  # noqa: N802
                preview.closed = True
                e.accept()

        self.window = Window()
        self.window.setWindowTitle(title)
        self.window.setStyleSheet("background: black; color: #ddd;")
        self.window.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # The frame is scaled to the label, so the window can be any size.
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.label.setMinimumSize(320, 180)

        self.buttons = []
        bar = QHBoxLayout()
        bar.setContentsMargins(8, 0, 8, 0)
        for text, slot in (("Настройки камеры", self._open_dialog),
                           ("Вернуть мои значения", self._restore_preset)):
            b = QPushButton(text)
            # No focus, so Space keeps going to the window, not to the button.
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setStyleSheet("background: #333; padding: 6px 14px;")
            b.clicked.connect(slot)
            bar.addWidget(b)
            self.buttons.append(b)
        self.status = QLabel("")
        bar.addWidget(self.status, 1)

        lay = QVBoxLayout(self.window)
        lay.setContentsMargins(0, 0, 0, 6)
        lay.addWidget(self.label, 1)
        lay.addLayout(bar)

        self._aspect = Qt.AspectRatioMode.KeepAspectRatio
        self._smooth = Qt.TransformationMode.SmoothTransformation
        screen = self.app.primaryScreen().availableGeometry()
        w = min(1280, int(screen.width() * 0.8))
        self.window.resize(w, w * 9 // 16 + 44)
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()

    def _open_dialog(self) -> None:
        # The driver dialog is modal with its own message loop: run it in a
        # thread so the preview keeps updating while the sliders move.
        if self._dialog_open:
            return
        import threading

        def run():
            import comtypes
            comtypes.CoInitialize()
            try:
                from camctl import Camera
                Camera(self.camera).dialog()
            except Exception as e:  # noqa: BLE001
                print(f"camera settings: {e}")
            finally:
                self._dialog_open = False
                comtypes.CoUninitialize()

        self._dialog_open = True
        threading.Thread(target=run, daemon=True).start()

    def _restore_preset(self) -> None:
        from camctl import Camera, preset_path
        cam = Camera(self.camera)
        path = preset_path(cam)
        if not path.exists():
            self.status.setText(f"нет пресета {path.name}")
            return
        cam.apply(json.loads(path.read_text(encoding="utf-8"))["settings"])
        self.status.setText("вернул значения из пресета")

    def lock_settings(self) -> None:
        """No settings changes while recording: they would spoil the clip."""
        for b in self.buttons:
            b.setEnabled(False)
        self.status.setText("идёт запись, настройки заблокированы")

    def show(self, bgr: np.ndarray) -> str | None:
        """Draw a frame, pump Qt events, return 'esc', 'space' or None."""
        from PySide6.QtGui import QImage, QPixmap

        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(self.label.size(), self._aspect, self._smooth)
        self.label.setPixmap(pixmap)
        self.app.processEvents()
        if self.closed:
            return "esc"
        key, self.key = self.key, None
        return key

    def close(self) -> None:
        self.window.close()
        self.app.processEvents()


def camera_names() -> list[str]:
    from pygrabber.dshow_graph import FilterGraph
    return FilterGraph().get_input_devices()


def list_cameras() -> None:
    for i, name in enumerate(camera_names()):
        print(f"{i}: {name}")


def camera_settings(index: int) -> None:
    """Open the driver's own settings dialog (the one OBS shows under
    "Configure Video"). Settings live in the driver, so they stay after
    the dialog closes and apply to every app."""
    name = camera_names()[index]
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "dshow",
                        "-show_video_device_dialog", "true", "-i", f"video={name}",
                        "-frames:v", "1", "-f", "null", "-"])
        return
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_SETTINGS, 1)
    cap.release()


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
    p.add_argument("--settings", action="store_true",
                   help="open the camera driver's settings dialog and exit")
    args = p.parse_args()
    if args.list:
        list_cameras()
        return
    if args.settings:
        camera_settings(args.camera)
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
    win = Preview("record: Esc - cancel, Space - next prompt", args.camera)

    # Wait for Space so there is time to sit down and set the light.
    first = SCRIPT[0][2]
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        key = win.show(overlay(frame, "Сядь как обычно и нажми Пробел",
                               f"Esc - выход · первым: {first}", 0.0, False))
        if key == "esc":
            cap.release()
            win.close()
            print("cancelled")
            return
        if key == "space":
            break

    win.lock_settings()
    # Countdown: preview only.
    t_end = time.perf_counter() + COUNTDOWN_S
    while (left := t_end - time.perf_counter()) > 0:
        ok, frame = cap.read()
        if not ok:
            continue
        if win.show(overlay(frame, f"Старт через {left:.0f}…", f"Первым: {first}", 0.0, False)) == "esc":
            cap.release()
            win.close()
            print("cancelled")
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
            key = win.show(overlay(frame, prompt, sub, min(1.0, done), True))
            if key == "esc":
                aborted = True
                break
            if key == "space":
                break
        segments.append({"name": name, "prompt": prompt, "start_s": round(seg_start, 3),
                         "end_s": round(n_frames / fps, 3)})
        if aborted:
            break

    real_s = time.perf_counter() - t_rec
    # Driver settings as they were while recording (exposure, gain...).
    try:
        from camctl import Camera
        _cam = Camera(args.camera)
        cam_name, cam_settings = _cam.name, _cam.snapshot()
    except Exception:
        cam_name, cam_settings = None, None
    if isinstance(writer, subprocess.Popen):
        writer.stdin.close()
        writer.wait()
    else:
        writer.release()
    cap.release()
    win.close()

    if aborted:
        tmp.unlink(missing_ok=True)
        print("cancelled, nothing kept")
        return
    tmp.replace(args.out)
    real_fps = n_frames / real_s
    meta = {"camera": args.camera, "camera_name": cam_name, "camera_settings": cam_settings,
            "width": w, "height": h, "fps": fps,
            "measured_fps": round(real_fps, 2), "frames": n_frames, "segments": segments}
    args.out.with_suffix(".segments.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out} ({n_frames} frames, {real_fps:.1f} fps measured)")
    if abs(real_fps - fps) > 0.5:
        # Auto exposure in dim light slows the camera down (30 -> 24/15 fps).
        retag(args.out, real_fps)


def retag(clip: Path, real_fps: float) -> None:
    """The file is written at the requested fps, but the camera may deliver
    fewer frames. Rewrite the timestamps (no re-encode) so it plays at real
    speed, and move segment times to match. Frames stay the same."""
    meta_path = clip.with_suffix(".segments.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tagged = meta["fps"]
    real_fps = round(real_fps, 2)
    if shutil.which("ffmpeg"):
        tmp = clip.with_suffix(".retag.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-itsscale", f"{tagged / real_fps:.6f}",
                        "-i", str(clip), "-c", "copy", str(tmp)], check=True)
        tmp.replace(clip)
    k = tagged / real_fps
    for s in meta["segments"]:
        s["start_s"], s["end_s"] = round(s["start_s"] * k, 3), round(s["end_s"] * k, 3)
    meta["fps"] = real_fps
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"camera delivered {real_fps} fps, clip retagged from {tagged} to {real_fps} fps")


if __name__ == "__main__":
    main()
