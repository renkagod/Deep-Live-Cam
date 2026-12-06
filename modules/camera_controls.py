"""Webcam driver settings on Windows (DirectShow): exposure, gain,
brightness, gamma, white balance... with their ranges and auto/manual
flags, the same controls as the driver's own settings dialog. Settings live
in the driver and apply to every app.

Named presets per camera (one setting doesn't suit every light) are kept in
camera_presets.json next to switch_states.json. The preset picked last for
a camera is applied again when Live opens it: some drivers reset part of
their settings each time a stream opens (seen: gamma back to 130).
"""
from __future__ import annotations

import ctypes
import json
import os
from typing import Optional

AUTO, MANUAL = 0x1, 0x2

# name -> property id; ids from strmif.h
CAMERA_CONTROL = {"pan": 0, "tilt": 1, "roll": 2, "zoom": 3, "exposure": 4, "iris": 5, "focus": 6}
VIDEO_PROC_AMP = {"brightness": 0, "contrast": 1, "hue": 2, "saturation": 3, "sharpness": 4,
                  "gamma": 5, "color_enable": 6, "white_balance": 7, "backlight": 8, "gain": 9}

# Shown in the settings window and kept in presets, in this order. Pan, tilt,
# roll, zoom, iris and colour on/off are left to the driver's own dialog.
PRESET_CONTROLS = ["exposure", "gain", "brightness", "contrast", "gamma", "saturation",
                   "sharpness", "white_balance", "backlight", "hue", "focus"]
# Controls that go back to auto (where the camera can) on "Defaults".
AUTO_BY_DEFAULT = {"exposure", "white_balance", "focus"}

PRESETS_FILE = "camera_presets.json"

_INTERFACES: dict = {}


def _interfaces():
    """COM interface classes, built on first use (comtypes is Windows-only)."""
    if _INTERFACES:
        return _INTERFACES
    from ctypes import POINTER, Structure, c_long, c_ulong
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

    def iface(name: str, iid: str):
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

    class CAUUID(Structure):
        _fields_ = [("cElems", c_ulong), ("pElems", POINTER(GUID))]

    class ISpecifyPropertyPages(IUnknown):
        _iid_ = GUID("{B196B28B-BAB4-101A-B69C-00AA00341D07}")
        _methods_ = [COMMETHOD([], HRESULT, "GetPages", (["out"], POINTER(CAUUID), "pPages"))]

    _INTERFACES.update(
        camera=iface("IAMCameraControl", "{C6E13370-30AC-11d0-A18C-00A0C9118956}"),
        procamp=iface("IAMVideoProcAmp", "{C6E13360-30AC-11d0-A18C-00A0C9118956}"),
        pages=ISpecifyPropertyPages,
    )
    return _INTERFACES


class Camera:
    """Driver controls of the DirectShow video input device at ``index``
    (the same index cv2.CAP_DSHOW and pygrabber use)."""

    def __init__(self, index: int) -> None:
        from pygrabber.dshow_graph import SystemDeviceEnum
        from pygrabber.dshow_ids import DeviceCategories

        base, self.name = SystemDeviceEnum().get_filter_by_index(DeviceCategories.VideoInputDevice, index)
        self.index = index
        self._base = base
        ifs = _interfaces()
        self.controls: dict[str, dict] = {}
        for table, iface in ((CAMERA_CONTROL, ifs["camera"]), (VIDEO_PROC_AMP, ifs["procamp"])):
            try:
                com = base.QueryInterface(iface)
            except Exception:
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

    def set(self, prop: str, value: Optional[int] = None, auto: bool = False) -> None:
        """Set a manual value, or switch to auto (value kept as is)."""
        c = self.controls[prop]
        if auto:
            current, _ = self.get(prop)
            c["com"].Set(c["id"], current if value is None else int(value), AUTO)
            return
        value = max(c["min"], min(c["max"], int(value)))
        c["com"].Set(c["id"], value, MANUAL)

    def snapshot(self, props=None) -> dict:
        out = {}
        for prop in self.controls:
            if props is not None and prop not in props:
                continue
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
                    print(f"[camera] {self.name} {prop}: {e}")

    def reset_defaults(self) -> None:
        for prop in PRESET_CONTROLS:
            c = self.controls.get(prop)
            if c is None:
                continue
            try:
                if prop in AUTO_BY_DEFAULT and c["can_auto"]:
                    self.set(prop, c["default"], auto=True)
                elif c["can_manual"]:
                    self.set(prop, c["default"])
            except Exception as e:
                print(f"[camera] {self.name} {prop}: {e}")

    def dialog(self, hwnd: int = 0) -> None:
        """Show the driver's own settings dialog (the one OBS opens under
        "Configure Video"). Blocks until it is closed. Works while another
        app or thread streams from the camera."""
        from ctypes import POINTER, c_ulong, c_void_p, c_wchar_p
        from ctypes.wintypes import DWORD, HWND, UINT
        from comtypes import GUID, HRESULT, IUnknown

        pages = self._base.QueryInterface(_interfaces()["pages"]).GetPages()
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


# ── presets ──────────────────────────────────────────────────────────────


class Presets:
    """{camera name: {"presets": {preset name: snapshot}, "active": name or None}}
    in a JSON file."""

    def __init__(self, path: str = PRESETS_FILE) -> None:
        self.path = path
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = {}
        self.data = data if isinstance(data, dict) else {}

    def _camera(self, camera: str) -> dict:
        entry = self.data.get(camera)
        if not isinstance(entry, dict) or not isinstance(entry.get("presets"), dict):
            entry = {"presets": {}, "active": None}
            self.data[camera] = entry
        return entry

    def names(self, camera: str) -> list:
        return sorted(self._camera(camera)["presets"], key=str.lower)

    def get(self, camera: str, name: str) -> Optional[dict]:
        snap = self._camera(camera)["presets"].get(name)
        return snap if isinstance(snap, dict) else None

    def active(self, camera: str) -> Optional[str]:
        name = self._camera(camera).get("active")
        return name if name in self._camera(camera)["presets"] else None

    def set_active(self, camera: str, name: Optional[str]) -> None:
        self._camera(camera)["active"] = name
        self.save()

    def put(self, camera: str, name: str, snapshot: dict) -> None:
        entry = self._camera(camera)
        entry["presets"][name] = snapshot
        entry["active"] = name
        self.save()

    def delete(self, camera: str, name: str) -> None:
        entry = self._camera(camera)
        entry["presets"].pop(name, None)
        if entry.get("active") == name:
            entry["active"] = None
        self.save()

    def save(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)


def apply_active_preset(index: int, presets: Optional[Presets] = None) -> Optional[str]:
    """Apply the camera's last picked preset, if any; its name, or None."""
    cam = Camera(index)
    presets = presets or Presets()
    name = presets.active(cam.name)
    if name:
        cam.apply(presets.get(cam.name, name) or {})
    return name
