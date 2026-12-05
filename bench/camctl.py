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

import ctypes
import json
import re
import sys
from ctypes import POINTER, Structure, c_long, c_ulong, c_void_p, c_wchar_p
from ctypes.wintypes import DWORD, HWND, UINT
from pathlib import Path

from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

AUTO, MANUAL = 0x1, 0x2

# name -> (interface, property id); ids from strmif.h
CAMERA_CONTROL = {"pan": 0, "tilt": 1, "roll": 2, "zoom": 3, "exposure": 4, "iris": 5, "focus": 6}
VIDEO_PROC_AMP = {"brightness": 0, "contrast": 1, "hue": 2, "saturation": 3, "sharpness": 4,
                  "gamma": 5, "color_enable": 6, "white_balance": 7, "backlight": 8, "gain": 9}


def _iface(name: str, iid: str):
    methods = [
        COMMETHOD([], HRESULT, "GetRange",
                  (["in"], c_long, "Property"),
                  (["out"], POINTER(c_long), "pMin"), (["out"], POINTER(c_long), "pMax"),
                  (["out"], POINTER(c_long), "pStep"), (["out"], POINTER(c_long), "pDefault"),
                  (["out"], POINTER(c_long), "pCaps")),
        COMMETHOD([], HRESULT, "Set",
                  (["in"], c_long, "Property"), (["in"], c_long, "lValue"), (["in"], c_long, "Flags")),
        COMMETHOD([], HRESULT, "Get",
                  (["in"], c_long, "Property"),
                  (["out"], POINTER(c_long), "lValue"), (["out"], POINTER(c_long), "Flags")),
    ]
    return type(name, (IUnknown,), {"_iid_": GUID(iid), "_methods_": methods})


IAMCameraControl = _iface("IAMCameraControl", "{C6E13370-30AC-11d0-A18C-00A0C9118956}")
IAMVideoProcAmp = _iface("IAMVideoProcAmp", "{C6E13360-30AC-11d0-A18C-00A0C9118956}")


class CAUUID(Structure):
    _fields_ = [("cElems", c_ulong), ("pElems", POINTER(GUID))]


class ISpecifyPropertyPages(IUnknown):
    _iid_ = GUID("{B196B28B-BAB4-101A-B69C-00AA00341D07}")
    _methods_ = [COMMETHOD([], HRESULT, "GetPages", (["out"], POINTER(CAUUID), "pPages"))]


class Camera:
    """Driver controls of the DirectShow video input device at ``index``
    (the same index cv2.CAP_DSHOW and pygrabber use)."""

    def __init__(self, index: int) -> None:
        from pygrabber.dshow_graph import SystemDeviceEnum
        from pygrabber.dshow_ids import DeviceCategories

        base, self.name = SystemDeviceEnum().get_filter_by_index(DeviceCategories.VideoInputDevice, index)
        self.index = index
        self._base = base
        self._ifaces = {}
        for iface in (IAMCameraControl, IAMVideoProcAmp):
            try:
                self._ifaces[iface] = base.QueryInterface(iface)
            except Exception:
                pass
        self.controls: dict[str, dict] = {}
        for table, iface in ((CAMERA_CONTROL, IAMCameraControl), (VIDEO_PROC_AMP, IAMVideoProcAmp)):
            com = self._ifaces.get(iface)
            if com is None:
                continue
            for prop, pid in table.items():
                try:
                    lo, hi, step, default, caps = com.GetRange(pid)
                except Exception:
                    continue
                self.controls[prop] = {"com": com, "id": pid, "min": lo, "max": hi, "step": step,
                                       "default": default, "can_auto": bool(caps & AUTO),
                                       "can_manual": bool(caps & MANUAL)}

    def get(self, prop: str) -> tuple[int, bool]:
        c = self.controls[prop]
        value, flags = c["com"].Get(c["id"])
        return value, bool(flags & AUTO)

    def set(self, prop: str, value: int | None = None, auto: bool = False) -> None:
        """Set a manual value, or switch to auto (value kept as is)."""
        c = self.controls[prop]
        if auto:
            current, _ = self.get(prop)
            c["com"].Set(c["id"], current if value is None else value, AUTO)
            return
        value = max(c["min"], min(c["max"], int(value)))
        c["com"].Set(c["id"], value, MANUAL)

    def snapshot(self) -> dict:
        out = {}
        for prop in self.controls:
            try:
                value, auto = self.get(prop)
            except Exception:
                continue
            out[prop] = {"value": value, "auto": auto}
        return out

    def apply(self, snap: dict) -> None:
        for prop, st in snap.items():
            if prop in self.controls:
                try:
                    self.set(prop, st["value"], auto=st["auto"])
                except Exception as e:
                    print(f"  {prop}: {e}")

    def dialog(self, hwnd: int = 0) -> None:
        """Show the driver's own settings dialog (the one OBS opens under
        "Configure Video"). Blocks until it is closed. Works while another
        app or thread streams from the camera."""
        pages = self._base.QueryInterface(ISpecifyPropertyPages).GetPages()
        frame = ctypes.windll.oleaut32.OleCreatePropertyFrame
        frame.argtypes = [HWND, UINT, UINT, c_wchar_p, c_ulong, POINTER(POINTER(IUnknown)),
                          c_ulong, POINTER(GUID), DWORD, DWORD, c_void_p]
        frame.restype = HRESULT
        objects = (POINTER(IUnknown) * 1)(self._base.QueryInterface(IUnknown))
        try:
            frame(hwnd, 0, 0, self.name, 1, objects, pages.cElems, pages.pElems, 0, 0, None)
        finally:
            ctypes.windll.ole32.CoTaskMemFree(ctypes.cast(pages.pElems, c_void_p))

    def describe(self) -> str:
        lines = [f"[{self.index}] {self.name}"]
        for prop, c in self.controls.items():
            try:
                value, auto = self.get(prop)
            except Exception:
                value, auto = "?", False
            modes = "/".join(m for m, ok in (("auto", c["can_auto"]), ("manual", c["can_manual"])) if ok)
            lines.append(f"  {prop:14s} {str(value):>6s}{' (auto)' if auto else '       '}"
                         f"  range {c['min']}..{c['max']} step {c['step']} default {c['default']}  [{modes}]")
        return "\n".join(lines)


def backup_path(cam: Camera) -> Path:
    from _bootstrap import MEDIA
    slug = re.sub(r"[^A-Za-z0-9]+", "_", cam.name).strip("_")
    return MEDIA / f"camera_{cam.index}_{slug}.json"


def preset_path(cam: Camera) -> Path:
    """Settings picked for recording; record.py can bring them back."""
    return backup_path(cam).with_suffix(".preset.json")


def main() -> None:
    import _bootstrap  # noqa: F401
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
