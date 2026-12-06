"""Read and change webcam driver settings (Windows, DirectShow).

The same controls as the driver's settings dialog (and OBS "Configure
Video"), but scriptable: exposure, gain, brightness, gamma... with their
ranges and auto/manual flags. Settings live in the driver and apply to
every app.

  .venv/Scripts/python bench/camctl.py show 0
  .venv/Scripts/python bench/camctl.py backup 0            # -> bench/media/camera_0_<name>.json
  .venv/Scripts/python bench/camctl.py restore 0 <file.json>
  .venv/Scripts/python bench/camctl.py set 0 exposure=-5 gain=64 gamma=auto
  .venv/Scripts/python bench/camctl.py preset 0            # current -> camera_0_<name>.preset.json
  .venv/Scripts/python bench/camctl.py restore 0 preset    # back to the preset
  .venv/Scripts/python bench/camctl.py dialog 0            # driver settings window
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  (project root on sys.path)
from modules.camera_controls import Camera


def backup_path(cam: Camera) -> Path:
    from _bootstrap import MEDIA
    slug = re.sub(r"[^A-Za-z0-9]+", "_", cam.name).strip("_")
    return MEDIA / f"camera_{cam.index}_{slug}.json"


def preset_path(cam: Camera) -> Path:
    """Settings picked for recording; record.py can bring them back."""
    return backup_path(cam).with_suffix(".preset.json")


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cmd, cam = sys.argv[1], Camera(int(sys.argv[2]))
    if cmd == "show":
        print(cam.describe())
    elif cmd == "backup":
        path = Path(sys.argv[3]) if len(sys.argv) > 3 else backup_path(cam)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": cam.name, "settings": cam.snapshot()}, indent=2), encoding="utf-8")
        print(f"saved {path}")
    elif cmd == "preset":
        path = preset_path(cam)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": cam.name, "settings": cam.snapshot()}, indent=2), encoding="utf-8")
        print(f"saved {path}")
    elif cmd == "dialog":
        cam.dialog()
    elif cmd == "restore":
        arg = sys.argv[3] if len(sys.argv) > 3 else None
        path = preset_path(cam) if arg == "preset" else Path(arg) if arg else backup_path(cam)
        cam.apply(json.loads(path.read_text(encoding="utf-8"))["settings"])
        print(cam.describe())
    elif cmd == "set":
        for item in sys.argv[3:]:
            prop, value = item.split("=", 1)
            if value == "auto":
                cam.set(prop, auto=True)
            else:
                cam.set(prop, int(value))
        print(cam.describe())
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
