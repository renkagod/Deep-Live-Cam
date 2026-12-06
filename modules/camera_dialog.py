"""Camera settings window: driver sliders with Auto, and named presets per
camera (see modules/camera_controls.py). Changes go to the driver at once,
so they show in the Live preview while you move a slider."""
from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from modules.camera_controls import PRESET_CONTROLS, Camera, Presets

LABELS = {
    "exposure": "Exposure",
    "gain": "Gain",
    "brightness": "Brightness",
    "contrast": "Contrast",
    "gamma": "Gamma",
    "saturation": "Saturation",
    "sharpness": "Sharpness",
    "white_balance": "White balance",
    "backlight": "Backlight compensation",
    "hue": "Hue",
    "focus": "Focus",
}


class CameraSettingsDialog(QDialog):
    def __init__(self, parent, camera_index: int, tr: Callable[[str], str] = lambda s: s,
                 presets: Optional[Presets] = None) -> None:
        super().__init__(parent)
        self._ = tr
        self.cam = Camera(camera_index)
        self.presets = presets or Presets()
        self.setWindowTitle(f"{tr('Camera settings')}: {self.cam.name}")
        self.setMinimumWidth(520)
        self._rows: dict = {}

        layout = QVBoxLayout(self)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel(tr("Preset:")))
        self.cb_preset = QComboBox()
        self.cb_preset.setToolTip(tr(
            "Settings saved under a name, e.g. one for daylight and one for "
            "the monitor at night. The preset picked last is applied again "
            "each time Live opens this camera."))
        # activated, not currentIndexChanged: picking the same preset again
        # after moving a slider has to put the preset back.
        self.cb_preset.activated.connect(self._on_preset)
        preset_row.addWidget(self.cb_preset, 1)
        btn_save = QPushButton(tr("Save as..."))
        btn_save.clicked.connect(self._on_save)
        preset_row.addWidget(btn_save)
        self.btn_delete = QPushButton(tr("Delete"))
        self.btn_delete.setObjectName("secondary")
        self.btn_delete.clicked.connect(self._on_delete)
        preset_row.addWidget(self.btn_delete)
        layout.addLayout(preset_row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        row = 0
        for prop in PRESET_CONTROLS:
            c = self.cam.controls.get(prop)
            if c is None or c["max"] <= c["min"]:
                continue
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(c["min"], c["max"])
            slider.setSingleStep(max(1, c["step"]))
            slider.setPageStep(max(1, c["step"]) * max(1, (c["max"] - c["min"]) // 10 // max(1, c["step"])))
            value_label = QLabel()
            value_label.setMinimumWidth(48)
            value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            auto = QCheckBox(tr("Auto")) if c["can_auto"] else None
            slider.setEnabled(c["can_manual"])
            slider.valueChanged.connect(lambda v, p=prop: self._on_slider(p, v))
            if auto is not None:
                auto.toggled.connect(lambda on, p=prop: self._on_auto(p, on))
            grid.addWidget(QLabel(tr(LABELS.get(prop, prop))), row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(value_label, row, 2)
            if auto is not None:
                grid.addWidget(auto, row, 3)
            self._rows[prop] = (slider, value_label, auto)
            row += 1
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        if not self._rows:
            layout.addWidget(QLabel(tr("This camera has no adjustable settings.")))

        buttons = QHBoxLayout()
        btn_defaults = QPushButton(tr("Defaults"))
        btn_defaults.setObjectName("secondary")
        btn_defaults.setToolTip(tr("The camera's own default values; exposure and white balance back to auto."))
        btn_defaults.clicked.connect(self._on_defaults)
        buttons.addWidget(btn_defaults)
        btn_driver = QPushButton(tr("Driver settings..."))
        btn_driver.setObjectName("secondary")
        btn_driver.setToolTip(tr("The camera driver's own settings window, with every control it has."))
        btn_driver.clicked.connect(self._on_driver_dialog)
        buttons.addWidget(btn_driver)
        buttons.addStretch(1)
        btn_close = QPushButton(tr("Close"))
        btn_close.clicked.connect(self.accept)
        buttons.addWidget(btn_close)
        layout.addLayout(buttons)

        self._fill_presets(self.presets.active(self.cam.name))
        self._refresh()

    # ── state ────────────────────────────────────────────────────────────

    def _refresh(self) -> None:
        """Show what the driver holds now."""
        for prop, (slider, value_label, auto) in self._rows.items():
            try:
                value, is_auto = self.cam.get(prop)
            except Exception:
                continue
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            slider.setEnabled(self.cam.controls[prop]["can_manual"] and not is_auto)
            value_label.setText(str(value))
            if auto is not None:
                auto.blockSignals(True)
                auto.setChecked(is_auto)
                auto.blockSignals(False)

    def _fill_presets(self, select: Optional[str]) -> None:
        self.cb_preset.blockSignals(True)
        self.cb_preset.clear()
        self.cb_preset.addItem(self._("(none)"), None)
        for name in self.presets.names(self.cam.name):
            self.cb_preset.addItem(name, name)
        idx = self.cb_preset.findData(select) if select else 0
        self.cb_preset.setCurrentIndex(max(idx, 0))
        self.cb_preset.blockSignals(False)
        self.btn_delete.setEnabled(bool(select))

    # ── handlers ─────────────────────────────────────────────────────────

    def _on_slider(self, prop: str, value: int) -> None:
        try:
            self.cam.set(prop, value)
        except Exception as e:
            print(f"[camera] {prop}: {e}")
        self._rows[prop][1].setText(str(value))

    def _on_auto(self, prop: str, on: bool) -> None:
        slider = self._rows[prop][0]
        try:
            if on:
                self.cam.set(prop, auto=True)
            else:
                self.cam.set(prop, slider.value())
        except Exception as e:
            print(f"[camera] {prop}: {e}")
        self._refresh()

    def _on_preset(self, _idx: int) -> None:
        name = self.cb_preset.currentData()
        self.presets.set_active(self.cam.name, name)
        self.btn_delete.setEnabled(bool(name))
        if name:
            self.cam.apply(self.presets.get(self.cam.name, name) or {})
            self._refresh()

    def _on_save(self) -> None:
        current = self.cb_preset.currentData() or ""
        name, ok = QInputDialog.getText(self, self._("Save preset"), self._("Preset name:"), text=current)
        name = (name or "").strip()
        if not ok or not name:
            return
        self.presets.put(self.cam.name, name, self.cam.snapshot(PRESET_CONTROLS))
        self._fill_presets(name)

    def _on_delete(self) -> None:
        name = self.cb_preset.currentData()
        if not name:
            return
        answer = QMessageBox.question(self, self._("Delete preset"),
                                      self._("Delete preset \"{name}\"?").format(name=name))
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.presets.delete(self.cam.name, name)
        self._fill_presets(None)

    def _on_defaults(self) -> None:
        self.cam.reset_defaults()
        self._refresh()

    def _on_driver_dialog(self) -> None:
        try:
            self.cam.dialog(int(self.winId()))
        except Exception as e:
            print(f"[camera] driver dialog: {e}")
        self._refresh()
