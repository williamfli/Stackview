"""The "Convert to HyperStack" dialog (Image > Hyperstacks > Stack to Hyperstack...),
with named presets and "remember last used"."""
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox,
                               QWidget)

from . import hyperstack as hs
from . import presets as ps

NO_PRESET = ""


class SavePresetDialog(QDialog):
    def __init__(self, name, can_include_limits, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Save Hyperstack Preset")
        form = QFormLayout(self)
        self.name_edit = QLineEdit(name)
        form.addRow("Preset name:", self.name_edit)
        self.limits_box = QCheckBox("Include the current contrast limits")
        self.limits_box.setEnabled(can_include_limits)
        form.addRow(self.limits_box)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)


class HyperstackDialog(QDialog):
    """Fields mirror ImageJ's dialog (same labels, order strings and defaults), plus
    "auto" for slices or frames (the file's frame count divided by the other sizes).
    limits_for(c) gives the image's current per-channel limits for c channels, or None.
    on_error(title, message) reports validation errors; the dialog then stays open.

    After OK: result_dims = (c, z, t, order_index, mode); result_limits = the contrast
    limits of the preset that was chosen (or None); result_from_preset = True when the
    fields still hold a chosen preset (it then applies to the file's own frame order);
    saved = False if the remembered settings could not be written.

    proposal: a preset-shaped layout (the one detected when the movie opened) shown
    instead of the remembered last used one; it applies to the file's own frame order."""

    def __init__(self, settings, stack_size, dims, order=0, limits_for=None, on_error=None, parent=None,
                 proposal=None):
        super().__init__(parent)
        self.setWindowTitle("Convert to HyperStack")
        self.settings = settings
        self.stack_size = stack_size
        self.limits_for = limits_for or (lambda c: None)
        self.on_error = on_error or (lambda title, msg: None)
        self.result_dims = None
        self.result_limits = None
        self.result_from_preset = False
        self.saved = True
        self.loaded = None          # the preset the fields show, until the layout is edited
        self._loading = False

        form = QFormLayout(self)
        prow = QWidget()
        pl = QHBoxLayout(prow)
        pl.setContentsMargins(0, 0, 0, 0)
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(160)
        self.preset_combo.activated.connect(lambda i: self.select_preset(self.preset_combo.itemText(i)))
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(lambda: self.delete_preset(self.preset_combo.currentText()))
        pl.addWidget(self.preset_combo, 1)
        pl.addWidget(self.delete_button)
        form.addRow("Preset:", prow)

        self.order_combo = QComboBox()
        self.order_combo.addItems(hs.ORDERS)
        self.order_combo.setCurrentIndex(order)
        self.order_combo.currentIndexChanged.connect(self._edited)
        form.addRow("Order:", self.order_combo)
        self.spins, self.auto_boxes = {}, {}
        for key, label, value in (("c", "Channels (c):", dims[0]), ("z", "Slices (z):", dims[1]),
                                  ("t", "Frames (t):", dims[2])):
            s = QSpinBox()
            s.setRange(1, ps.MAX_DIM)
            s.setValue(value)
            s.valueChanged.connect(self._edited)
            self.spins[key] = s
            if key == "c":
                form.addRow(label, s)
                continue
            box = QCheckBox("auto")
            box.setToolTip("The file's frame count divided by the other sizes")
            box.toggled.connect(lambda on, k=key: self._auto_toggled(k, on))
            self.auto_boxes[key] = box
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.addWidget(s, 1)
            rl.addWidget(box)
            form.addRow(label, row)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(hs.MODES)
        self.mode_combo.setCurrentIndex(hs.COLOR - 1)  # ImageJ's default is always Color
        form.addRow("Display Mode:", self.mode_combo)
        self.info = QLabel()
        form.addRow(self.info)
        self.remember_box = QCheckBox("Remember last used")
        self.remember_box.setChecked(settings.remember_last)
        form.addRow(self.remember_box)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.save_button = buttons.addButton("Save Preset...", QDialogButtonBox.ActionRole)
        self.save_button.clicked.connect(lambda: self.save_preset())
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        self._fill_presets(NO_PRESET)
        if proposal is not None:
            self.load_preset(proposal)
        elif settings.remember_last and settings.last_used:
            self.load_preset(settings.last_used)
            self._fill_presets(ps.LAST_USED)
        self._update_info()

    # ---- presets ---------------------------------------------------------------------------
    def _fill_presets(self, current):
        names = [NO_PRESET] + ([ps.LAST_USED] if self.settings.last_used else []) + sorted(self.settings.presets)
        self.preset_combo.clear()
        self.preset_combo.addItems(names)
        self.preset_combo.setCurrentIndex(names.index(current) if current in names else 0)
        self.delete_button.setEnabled(self.preset_combo.currentText() in self.settings.presets)

    def select_preset(self, name):
        p = self.settings.get(name)
        if p is not None:
            self.load_preset(p)
        else:
            self.loaded = None
        self._fill_presets(name)

    def load_preset(self, p):
        self._loading = True
        try:
            self.order_combo.setCurrentIndex(hs.order_index(p["order"]))
            self.mode_combo.setCurrentIndex(hs.mode_index(p["mode"]) - 1)
            self.spins["c"].setValue(p["channels"])
            for key, field in (("z", "slices"), ("t", "frames")):
                self.auto_boxes[key].setChecked(p[field] == ps.AUTO)
                if p[field] != ps.AUTO:
                    self.spins[key].setValue(p[field])
        finally:
            self._loading = False
        self.loaded = p
        self._update_info()

    def _edited(self, *_):
        """A layout field changed: the fields no longer hold the chosen preset."""
        if not self._loading and self.loaded is not None:
            self.loaded = None
            self.preset_combo.setCurrentIndex(0)
            self.delete_button.setEnabled(False)
        self._update_info()

    def _auto_toggled(self, key, on):
        if on:  # only one of slices and frames can be auto
            other = self.auto_boxes["t" if key == "z" else "z"]
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        self._edited()

    def values(self):
        """The dialog's settings as a preset dict (without contrast limits)."""
        def size(key):
            return ps.AUTO if self.auto_boxes[key].isChecked() else self.spins[key].value()
        return {"channels": self.spins["c"].value(), "slices": size("z"), "frames": size("t"),
                "order": self.order_combo.currentText(), "mode": self.mode_combo.currentText()}

    def confirm_replace(self, name):
        answer = QMessageBox.question(self, "Save Preset", f"Replace the existing preset \"{name}\"?",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return answer == QMessageBox.Yes

    def save_preset(self, name=None, include_limits=None):
        """Save the current fields as a named preset; prompts when name is None."""
        values = self.values()
        limits = self.limits_for(values["channels"])
        if name is None:
            current = self.preset_combo.currentText()
            dlg = SavePresetDialog(current if current in self.settings.presets else "", limits is not None, self)
            if dlg.exec() != QDialog.Accepted:
                return False
            name, include_limits = dlg.name_edit.text().strip(), dlg.limits_box.isChecked()
        if not name or name == ps.LAST_USED:
            self.on_error("Save Preset", "Please enter a preset name (not \"Last used\").")
            return False
        self.settings.reload()               # another StackView window may have saved presets
        if name in self.settings.presets and not self.confirm_replace(name):
            return False
        if include_limits and limits is not None:
            values["limits"] = limits
        if not self.settings.set_preset(name, values):
            self.on_error("Save Preset", "\n".join(self.settings.problems[-1:]))
            return False
        self._fill_presets(name)
        self.loaded = self.settings.get(name)
        return True

    def confirm_delete(self, name):
        answer = QMessageBox.question(self, "Delete Preset", f"Delete the preset \"{name}\"?",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return answer == QMessageBox.Yes

    def delete_preset(self, name):
        """The Delete button: asks first, since a preset may hold carefully tuned limits."""
        if name not in self.settings.presets or not self.confirm_delete(name):
            return False
        if not self.settings.delete_preset(name):   # still stored, so it stays in the list
            self.on_error("Delete Preset", "\n".join(self.settings.problems[-1:]))
            self._fill_presets(name)
            return False
        self._fill_presets(NO_PRESET)
        self.loaded = None
        return True

    # ---- validation ------------------------------------------------------------------------
    def _update_info(self, *_):
        c = self.spins["c"].value()
        for key, other in (("z", "t"), ("t", "z")):
            box, spin = self.auto_boxes[key], self.spins[key]
            spin.setEnabled(not box.isChecked())
            known = c * self.spins[other].value()
            if box.isChecked() and self.stack_size % known == 0:
                spin.blockSignals(True)
                spin.setValue(self.stack_size // known)
                spin.blockSignals(False)
        product = c * self.spins["z"].value() * self.spins["t"].value()
        ok = product == self.stack_size
        self.info.setText(f"Stack size: {self.stack_size}    c × z × t = {product}")
        self.info.setStyleSheet("" if ok else "color: #c00000;")

    def accept(self):
        values = self.values()
        try:
            self.result_dims = ps.resolve(ps.normalize_preset(values), self.stack_size)
        except hs.HyperstackError as e:
            self.on_error(e.title, e.message)
            return
        self.result_from_preset = self.loaded is not None
        self.result_limits = self.loaded.get("limits") if self.loaded is not None else None
        self.saved = self.settings.set_last_used(self.remember_box.isChecked(), values)
        super().accept()
