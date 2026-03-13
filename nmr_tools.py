#!/usr/bin/env python3
"""
NMR Tools v2.0
==============
Combined NMR Overlay Generator and Peak Assignment Editor.

Features:
  - Overlay multiple 2D NMR spectra (.ft2 / NMRPipe format)
  - Auto-detection of nucleus types (1H, 13C, 15N, 31P, 19F)
  - Interactive peak assignment editing with drag-and-drop
  - Export to PNG, PDF, SVG, TIFF, EPS, JPEG

Author: Chris Chung
License: MIT
"""

import sys
import os
import json
import re
import numpy as np
import nmrglue as ng
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.patches as mpatches
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator
from PyQt5 import QtWidgets, QtGui, QtCore
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QFormLayout, QSplitter, QPushButton, QLabel, QLineEdit,
    QSpinBox, QDoubleSpinBox, QSlider, QComboBox, QCheckBox,
    QGroupBox, QFrame, QScrollArea, QSizePolicy, QFileDialog,
    QMessageBox, QDialog, QListWidget, QListWidgetItem, QButtonGroup,
    QStatusBar, QToolButton, QApplication, QShortcut,
)

# ─────────────────────────────────────────────────────────────
# Nucleus auto-detection
# ─────────────────────────────────────────────────────────────

NUCLEUS_PARAMS = {
    '1H':  dict(label='¹H Chemical Shift (ppm)',  major=1.0,  minor=0.5),
    '2H':  dict(label='²H Chemical Shift (ppm)',  major=1.0,  minor=0.5),
    '13C': dict(label='¹³C Chemical Shift (ppm)', major=20.0, minor=10.0),
    '15N': dict(label='¹⁵N Chemical Shift (ppm)', major=5.0,  minor=2.5),
    '19F': dict(label='¹⁹F Chemical Shift (ppm)', major=10.0, minor=5.0),
    '31P': dict(label='³¹P Chemical Shift (ppm)', major=2.0,  minor=1.0),
}


def _match_nucleus(s):
    s = s.strip()
    if not s:
        return None
    for key in NUCLEUS_PARAMS:
        if s.upper() == key.upper():
            return key
    for key in NUCLEUS_PARAMS:
        if key.lower() in s.lower():
            return key
    m = re.match(r'^([A-Za-z]+)(\d+)$', s)
    if m:
        swapped = m.group(2) + m.group(1).upper()
        if swapped in NUCLEUS_PARAMS:
            return swapped
    return None


def _guess_nucleus_from_ppm(ppm_array):
    mid = float(np.mean(ppm_array))
    rng = float(np.ptp(ppm_array))
    if -5 <= mid <= 15:
        return '1H'
    if 90 <= mid <= 160 and rng < 100:
        return '15N'
    if 0 <= mid <= 220:
        return '13C'
    if -200 <= mid <= -50:
        return '19F'
    if -30 <= mid <= 30 and rng < 60:
        return '31P'
    return None


def detect_spectrum_info(dic, data):
    """Auto-detect nucleus types and axis parameters from NMRPipe data."""
    try:
        uc_f2 = ng.pipe.make_uc(dic, data, dim=1)
        uc_f1 = ng.pipe.make_uc(dic, data, dim=0)
        f2_ppm = uc_f2.ppm_scale()
        f1_ppm = uc_f1.ppm_scale()
    except Exception:
        rows, cols = data.shape
        f2_ppm = np.linspace(10, 6, cols)
        f1_ppm = np.linspace(135, 100, rows)

    f2_nuc = None
    f1_nuc = None
    try:
        raw2 = str(dic.get('FDF2LABEL', '')).strip()
        raw1 = str(dic.get('FDF1LABEL', '')).strip()
        if raw2:
            f2_nuc = _match_nucleus(raw2)
        if raw1:
            f1_nuc = _match_nucleus(raw1)
    except Exception:
        pass

    if not f2_nuc:
        f2_nuc = _guess_nucleus_from_ppm(f2_ppm) or 'Unknown'
    if not f1_nuc:
        f1_nuc = _guess_nucleus_from_ppm(f1_ppm) or 'Unknown'

    f2_p = NUCLEUS_PARAMS.get(f2_nuc, dict(label=f'{f2_nuc} (ppm)', major=2.0, minor=1.0))
    f1_p = NUCLEUS_PARAMS.get(f1_nuc, dict(label=f'{f1_nuc} (ppm)', major=5.0, minor=2.5))

    x_lim = (float(np.max(f2_ppm)), float(np.min(f2_ppm)))
    y_lim = (float(np.max(f1_ppm)), float(np.min(f1_ppm)))

    return {
        'f2_nucleus': f2_nuc, 'f1_nucleus': f1_nuc,
        'f2_ppm': f2_ppm, 'f1_ppm': f1_ppm,
        'x_lim': x_lim, 'y_lim': y_lim,
        'x_label': f2_p['label'], 'y_label': f1_p['label'],
        'x_major': f2_p['major'], 'x_minor': f2_p['minor'],
        'y_major': f1_p['major'], 'y_minor': f1_p['minor'],
    }


# ─────────────────────────────────────────────────────────────
# Shared widgets
# ─────────────────────────────────────────────────────────────

class ExportDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Image Settings")
        self.setModal(True)
        self.resize(420, 220)
        layout = QFormLayout(self)

        self.format_combo = QComboBox()
        self.format_combo.addItems([
            "PNG (*.png)", "JPEG (*.jpg)", "PDF (*.pdf)",
            "SVG (*.svg)", "TIFF (*.tiff)", "EPS (*.eps)",
        ])
        layout.addRow("File Format:", self.format_combo)

        dpi_w = QWidget()
        dpi_l = QHBoxLayout(dpi_w)
        dpi_l.setContentsMargins(0, 0, 0, 0)
        self.dpi_slider = QSlider(Qt.Horizontal)
        self.dpi_slider.setRange(72, 1200)
        self.dpi_slider.setValue(300)
        self.dpi_slider.setTickPosition(QSlider.TicksBelow)
        self.dpi_slider.setTickInterval(200)
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 1200)
        self.dpi_spin.setValue(300)
        self.dpi_slider.valueChanged.connect(
            lambda v: (self.dpi_spin.blockSignals(True), self.dpi_spin.setValue(v), self.dpi_spin.blockSignals(False)))
        self.dpi_spin.valueChanged.connect(
            lambda v: (self.dpi_slider.blockSignals(True), self.dpi_slider.setValue(v), self.dpi_slider.blockSignals(False)))
        dpi_l.addWidget(self.dpi_slider, 2)
        dpi_l.addWidget(self.dpi_spin, 1)
        layout.addRow("Resolution (DPI):", dpi_w)

        self.transparent_cb = QCheckBox("Transparent Background")
        self.transparent_cb.setChecked(True)
        layout.addRow(self.transparent_cb)

        btn_l = QHBoxLayout()
        save_btn = QPushButton("Save Image...")
        cancel_btn = QPushButton("Cancel")
        save_btn.clicked.connect(self._save)
        cancel_btn.clicked.connect(self.reject)
        btn_l.addWidget(save_btn)
        btn_l.addWidget(cancel_btn)
        layout.addRow(btn_l)

    def _save(self):
        fmt = self.format_combo.currentText()
        if "PNG" in fmt:   filt, default = "PNG files (*.png)", "nmr_overlay.png"
        elif "JPEG" in fmt: filt, default = "JPEG files (*.jpg)", "nmr_overlay.jpg"
        elif "PDF" in fmt:  filt, default = "PDF files (*.pdf)", "nmr_overlay.pdf"
        elif "SVG" in fmt:  filt, default = "SVG files (*.svg)", "nmr_overlay.svg"
        elif "TIFF" in fmt: filt, default = "TIFF files (*.tiff)", "nmr_overlay.tiff"
        else:               filt, default = "EPS files (*.eps)", "nmr_overlay.eps"
        filename, _ = QFileDialog.getSaveFileName(self, "Save Image", default, filt)
        if filename:
            self.filename = filename
            self.dpi = self.dpi_slider.value()
            self.transparent = self.transparent_cb.isChecked()
            self.accept()


class CollapsibleBox(QWidget):
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        self.toggle_button = QToolButton()
        self.toggle_button.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(Qt.RightArrow)
        self.toggle_button.setText(title)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(False)
        self.toggle_button.clicked.connect(self._on_pressed)
        self.content_area = QWidget()
        self.content_area.setVisible(False)
        lay = QVBoxLayout(self)
        lay.setSpacing(0)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toggle_button)
        lay.addWidget(self.content_area)

    def _on_pressed(self):
        checked = self.toggle_button.isChecked()
        self.toggle_button.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self.content_area.setVisible(checked)

    def setContentLayout(self, layout):
        self.content_area.setLayout(layout)


class SpectrumControlWidget(QFrame):
    def __init__(self, spectrum, parent_tab):
        super().__init__()
        self.spectrum = spectrum
        self.parent_tab = parent_tab
        self.setFrameStyle(QFrame.Box)
        self.setLineWidth(1)
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        top_row = QHBoxLayout()

        name = QLabel(os.path.basename(self.spectrum['file']))
        name.setToolTip(self.spectrum['file'])
        name.setMaximumWidth(130)
        top_row.addWidget(name, 2)

        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(26, 26)
        self.color_btn.setStyleSheet(f"background-color: {self.spectrum['color'].name()}; border-radius: 3px;")
        self.color_btn.clicked.connect(self._pick_color)
        top_row.addWidget(self.color_btn)

        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("Legend label")
        self.label_edit.setText(self.spectrum.get('label', ''))
        self.label_edit.setMaximumWidth(100)
        self.label_edit.textChanged.connect(self._update_label)
        top_row.addWidget(self.label_edit, 1)

        self.flip_cb = QCheckBox("Flip")
        self.flip_cb.setChecked(self.spectrum['flip'])
        self.flip_cb.stateChanged.connect(self._flip_changed)
        top_row.addWidget(self.flip_cb)

        top_row.addWidget(QLabel("α:"))
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(int(self.spectrum.get('alpha', 1.0) * 100))
        self.alpha_slider.setMaximumWidth(70)
        self.alpha_slider.setToolTip("Opacity: 0=transparent, 100=opaque")
        self.alpha_slider.valueChanged.connect(self._alpha_changed)
        top_row.addWidget(self.alpha_slider)

        self.up_btn = QPushButton("↑")
        self.up_btn.setFixedWidth(26)
        self.up_btn.clicked.connect(self._move_up)
        top_row.addWidget(self.up_btn)

        self.down_btn = QPushButton("↓")
        self.down_btn.setFixedWidth(26)
        self.down_btn.clicked.connect(self._move_down)
        top_row.addWidget(self.down_btn)

        self.contour_toggle = QPushButton("Contour ▶")
        self.contour_toggle.setMaximumWidth(90)
        self.contour_toggle.setCheckable(True)
        self.contour_toggle.clicked.connect(self._toggle_contour)
        top_row.addWidget(self.contour_toggle)

        remove_btn = QPushButton("✕")
        remove_btn.setFixedWidth(26)
        remove_btn.setStyleSheet("color: red;")
        remove_btn.clicked.connect(self._remove)
        top_row.addWidget(remove_btn)

        main_layout.addLayout(top_row)

        self.contour_options = QWidget()
        cf = QFormLayout(self.contour_options)

        self.contour_start_spin = QDoubleSpinBox()
        self.contour_start_spin.setRange(1, 1e15)
        self.contour_start_spin.setDecimals(0)
        self.contour_start_spin.setValue(self.spectrum.get('contour_start', 10000000))
        self.contour_start_spin.setSingleStep(1000000)
        self.contour_start_spin.valueChanged.connect(self._contour_changed)
        cf.addRow("Start Level:", self.contour_start_spin)

        self.contour_num_spin = QSpinBox()
        self.contour_num_spin.setRange(1, 50)
        self.contour_num_spin.setValue(self.spectrum.get('contour_num', 20))
        self.contour_num_spin.valueChanged.connect(self._contour_changed)
        cf.addRow("Levels:", self.contour_num_spin)

        self.contour_factor_spin = QDoubleSpinBox()
        self.contour_factor_spin.setRange(1.1, 3.0)
        self.contour_factor_spin.setDecimals(2)
        self.contour_factor_spin.setSingleStep(0.1)
        self.contour_factor_spin.setValue(self.spectrum.get('contour_factor', 1.8))
        self.contour_factor_spin.valueChanged.connect(self._contour_changed)
        cf.addRow("Factor:", self.contour_factor_spin)

        self.use_global_cb = QCheckBox("Use Global Settings")
        self.use_global_cb.setChecked(self.spectrum.get('use_global', True))
        self.use_global_cb.stateChanged.connect(self._use_global_changed)
        cf.addRow("", self.use_global_cb)

        main_layout.addWidget(self.contour_options)
        self.contour_options.setVisible(False)
        self._update_enabled()

    def _update_label(self):
        self.spectrum['label'] = self.label_edit.text()
        self.parent_tab.update_plot()

    def _pick_color(self):
        color = QtWidgets.QColorDialog.getColor(self.spectrum['color'], self)
        if color.isValid():
            self.spectrum['color'] = color
            self.color_btn.setStyleSheet(f"background-color: {color.name()}; border-radius: 3px;")
            self.parent_tab.update_plot()

    def _flip_changed(self, state):
        self.spectrum['flip'] = (state == Qt.Checked)
        self.parent_tab.update_plot()

    def _alpha_changed(self, value):
        self.spectrum['alpha'] = value / 100.0
        self.parent_tab.update_plot()

    def _move_up(self):
        idx = self.parent_tab.spectra.index(self.spectrum)
        if idx > 0:
            self.parent_tab.spectra[idx], self.parent_tab.spectra[idx - 1] = \
                self.parent_tab.spectra[idx - 1], self.parent_tab.spectra[idx]
            self.parent_tab.refresh_spectra_controls()
            self.parent_tab.update_plot()

    def _move_down(self):
        idx = self.parent_tab.spectra.index(self.spectrum)
        if idx < len(self.parent_tab.spectra) - 1:
            self.parent_tab.spectra[idx], self.parent_tab.spectra[idx + 1] = \
                self.parent_tab.spectra[idx + 1], self.parent_tab.spectra[idx]
            self.parent_tab.refresh_spectra_controls()
            self.parent_tab.update_plot()

    def _toggle_contour(self):
        visible = self.contour_toggle.isChecked()
        self.contour_options.setVisible(visible)
        self.contour_toggle.setText("Contour ▼" if visible else "Contour ▶")

    def _contour_changed(self):
        self.spectrum['contour_start'] = self.contour_start_spin.value()
        self.spectrum['contour_num'] = self.contour_num_spin.value()
        self.spectrum['contour_factor'] = self.contour_factor_spin.value()
        self.parent_tab.update_plot()

    def _use_global_changed(self, state):
        self.spectrum['use_global'] = (state == Qt.Checked)
        self._update_enabled()
        self.parent_tab.update_plot()

    def _update_enabled(self):
        enabled = not self.spectrum.get('use_global', True)
        self.contour_start_spin.setEnabled(enabled)
        self.contour_num_spin.setEnabled(enabled)
        self.contour_factor_spin.setEnabled(enabled)

    def _remove(self):
        reply = QMessageBox.question(
            self, 'Remove Spectrum',
            f'Remove {os.path.basename(self.spectrum["file"])}?',
            QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.parent_tab.spectra.remove(self.spectrum)
            self.parent_tab.refresh_spectra_controls()
            self.parent_tab.update_plot()


# ─────────────────────────────────────────────────────────────
# Tab 1: Overlay Generator
# ─────────────────────────────────────────────────────────────

class OverlayTab(QWidget):
    def __init__(self, status_bar=None, parent=None):
        super().__init__(parent)
        self.status_bar = status_bar
        self.spectra = []
        self._axis_initialized = False

        self.x_lim_left = 10.0
        self.x_lim_right = 6.0
        self.y_lim_top = 135.0
        self.y_lim_bottom = 100.0
        self.major_tick_x = 1.0
        self.minor_tick_x = 0.5
        self.major_tick_y = 5.0
        self.minor_tick_y = 2.5
        self.axis_label_fontsize = 16
        self.axis_tick_thickness = 1.0
        self.axis_line_thickness = 1.0
        self.x_axis_title = '¹H Chemical Shift (ppm)'
        self.y_axis_title = '¹⁵N Chemical Shift (ppm)'
        self.major_tick_fontsize_x = 14
        self.minor_tick_fontsize_x = 10
        self.major_tick_fontsize_y = 14
        self.minor_tick_fontsize_y = 10

        self._setup_ui()

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)

        # ── Control panel ──
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setFixedWidth(430)
        ctrl_panel = QWidget()
        ctrl = QVBoxLayout(ctrl_panel)
        ctrl.setSpacing(6)

        # File buttons
        file_row = QHBoxLayout()
        self.load_btn = QPushButton("Load .ft2 Files")
        self.load_btn.clicked.connect(self.load_files)
        self.clear_btn = QPushButton("Clear All")
        self.clear_btn.clicked.connect(self.clear_spectra)
        file_row.addWidget(self.load_btn)
        file_row.addWidget(self.clear_btn)
        ctrl.addLayout(file_row)

        self.nuclei_label = QLabel("")
        self.nuclei_label.setAlignment(Qt.AlignCenter)
        self.nuclei_label.setStyleSheet("color: #336699; font-weight: bold; font-size: 12px;")
        ctrl.addWidget(self.nuclei_label)

        # Loaded spectra
        spectra_group = QGroupBox("Loaded Spectra")
        sg_lay = QVBoxLayout(spectra_group)
        self.spectra_scroll = QScrollArea()
        self.spectra_scroll.setWidgetResizable(True)
        self.spectra_scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.spectra_widget = QWidget()
        self.spectra_layout = QVBoxLayout(self.spectra_widget)
        self.spectra_scroll.setWidget(self.spectra_widget)
        sg_lay.addWidget(self.spectra_scroll)
        ctrl.addWidget(spectra_group, 1)

        # Global Contour
        contour_box = CollapsibleBox("Global Contour Parameters")
        cf = QFormLayout()

        self.contour_start_spin = QDoubleSpinBox()
        self.contour_start_spin.setRange(1, 1e15)
        self.contour_start_spin.setDecimals(0)
        self.contour_start_spin.setValue(10000000)
        self.contour_start_spin.setSingleStep(1000000)
        self.contour_start_spin.valueChanged.connect(self.update_plot)
        cf.addRow("Start Level:", self.contour_start_spin)

        self.contour_num_spin = QSpinBox()
        self.contour_num_spin.setRange(1, 50)
        self.contour_num_spin.setValue(20)
        self.contour_num_spin.valueChanged.connect(self.update_plot)
        cf.addRow("Number:", self.contour_num_spin)

        factor_w = QWidget()
        factor_l = QHBoxLayout(factor_w)
        factor_l.setContentsMargins(0, 0, 0, 0)
        self.contour_factor_slider = QSlider(Qt.Horizontal)
        self.contour_factor_slider.setRange(11, 30)
        self.contour_factor_slider.setValue(18)
        self.contour_factor_slider.setTickPosition(QSlider.TicksBelow)
        self.contour_factor_slider.setTickInterval(5)
        self.contour_factor_slider.valueChanged.connect(self._cf_from_slider)
        self.contour_factor_spin = QDoubleSpinBox()
        self.contour_factor_spin.setRange(1.1, 3.0)
        self.contour_factor_spin.setDecimals(2)
        self.contour_factor_spin.setSingleStep(0.1)
        self.contour_factor_spin.setValue(1.8)
        self.contour_factor_spin.valueChanged.connect(self._cf_from_spin)
        factor_l.addWidget(self.contour_factor_slider, 2)
        factor_l.addWidget(self.contour_factor_spin, 1)
        cf.addRow("Factor:", factor_w)
        contour_box.setContentLayout(cf)
        ctrl.addWidget(contour_box)

        # Legend
        legend_box = CollapsibleBox("Legend Options")
        lf = QFormLayout()
        self.legend_cb = QCheckBox("Show Legend")
        self.legend_cb.setChecked(False)
        self.legend_cb.stateChanged.connect(self.update_plot)
        lf.addRow(self.legend_cb)
        self.legend_loc = QComboBox()
        self.legend_loc.addItems(['best', 'upper right', 'upper left', 'lower left',
                                   'lower right', 'right', 'center left', 'center right',
                                   'lower center', 'upper center', 'center'])
        self.legend_loc.currentTextChanged.connect(self.update_plot)
        lf.addRow("Location:", self.legend_loc)
        self.legend_fontsize = QSpinBox()
        self.legend_fontsize.setRange(6, 30)
        self.legend_fontsize.setValue(12)
        self.legend_fontsize.valueChanged.connect(self.update_plot)
        lf.addRow("Font Size:", self.legend_fontsize)
        self.legend_frame_cb = QCheckBox("Show Frame")
        self.legend_frame_cb.setChecked(True)
        self.legend_frame_cb.stateChanged.connect(self.update_plot)
        lf.addRow(self.legend_frame_cb)
        legend_box.setContentLayout(lf)
        ctrl.addWidget(legend_box)

        # Axis Customization
        axis_box = CollapsibleBox("Axis Customization")
        axis_main = QVBoxLayout()

        titles_f = QFormLayout()
        self.x_title_edit = QLineEdit(self.x_axis_title)
        self.x_title_edit.textChanged.connect(self._set_x_title)
        titles_f.addRow("X-Axis Title:", self.x_title_edit)
        self.y_title_edit = QLineEdit(self.y_axis_title)
        self.y_title_edit.textChanged.connect(self._set_y_title)
        titles_f.addRow("Y-Axis Title:", self.y_title_edit)
        axis_main.addLayout(titles_f)

        # Axis range
        range_f = QFormLayout()
        xr_w = QWidget(); xr_l = QHBoxLayout(xr_w); xr_l.setContentsMargins(0, 0, 0, 0)
        self.xleft_spin = QDoubleSpinBox()
        self.xleft_spin.setRange(-100, 100); self.xleft_spin.setDecimals(1)
        self.xleft_spin.setSingleStep(0.5); self.xleft_spin.setValue(self.x_lim_left)
        self.xleft_spin.valueChanged.connect(self._set_xleft)
        self.xright_spin = QDoubleSpinBox()
        self.xright_spin.setRange(-100, 100); self.xright_spin.setDecimals(1)
        self.xright_spin.setSingleStep(0.5); self.xright_spin.setValue(self.x_lim_right)
        self.xright_spin.valueChanged.connect(self._set_xright)
        xr_l.addWidget(QLabel("Left:")); xr_l.addWidget(self.xleft_spin)
        xr_l.addWidget(QLabel("Right:")); xr_l.addWidget(self.xright_spin)
        range_f.addRow("X Range (ppm):", xr_w)

        yr_w = QWidget(); yr_l = QHBoxLayout(yr_w); yr_l.setContentsMargins(0, 0, 0, 0)
        self.ytop_spin = QDoubleSpinBox()
        self.ytop_spin.setRange(-2000, 2000); self.ytop_spin.setDecimals(1)
        self.ytop_spin.setSingleStep(5.0); self.ytop_spin.setValue(self.y_lim_top)
        self.ytop_spin.valueChanged.connect(self._set_ytop)
        self.ybottom_spin = QDoubleSpinBox()
        self.ybottom_spin.setRange(-2000, 2000); self.ybottom_spin.setDecimals(1)
        self.ybottom_spin.setSingleStep(5.0); self.ybottom_spin.setValue(self.y_lim_bottom)
        self.ybottom_spin.valueChanged.connect(self._set_ybottom)
        yr_l.addWidget(QLabel("Top:")); yr_l.addWidget(self.ytop_spin)
        yr_l.addWidget(QLabel("Bottom:")); yr_l.addWidget(self.ybottom_spin)
        range_f.addRow("Y Range (ppm):", yr_w)

        auto_fit_btn = QPushButton("Auto-fit Axes to Spectra")
        auto_fit_btn.clicked.connect(self.auto_fit_axes)
        range_f.addRow(auto_fit_btn)
        axis_main.addLayout(range_f)

        # Tick controls
        tick_row = QHBoxLayout()
        xg = QGroupBox("X-Axis Ticks"); xf = QFormLayout(xg)
        self.maj_x_spin = QDoubleSpinBox()
        self.maj_x_spin.setRange(0.05, 50); self.maj_x_spin.setDecimals(2)
        self.maj_x_spin.setSingleStep(0.5); self.maj_x_spin.setValue(self.major_tick_x)
        self.maj_x_spin.valueChanged.connect(self._set_maj_x)
        xf.addRow("Major:", self.maj_x_spin)
        self.min_x_spin = QDoubleSpinBox()
        self.min_x_spin.setRange(0.02, 25); self.min_x_spin.setDecimals(2)
        self.min_x_spin.setSingleStep(0.1); self.min_x_spin.setValue(self.minor_tick_x)
        self.min_x_spin.valueChanged.connect(self._set_min_x)
        xf.addRow("Minor:", self.min_x_spin)
        self.maj_font_x = QSpinBox(); self.maj_font_x.setRange(6, 30); self.maj_font_x.setValue(self.major_tick_fontsize_x)
        self.maj_font_x.valueChanged.connect(self._set_maj_font_x)
        xf.addRow("Major Font:", self.maj_font_x)
        self.min_font_x = QSpinBox(); self.min_font_x.setRange(6, 30); self.min_font_x.setValue(self.minor_tick_fontsize_x)
        self.min_font_x.valueChanged.connect(self._set_min_font_x)
        xf.addRow("Minor Font:", self.min_font_x)

        yg = QGroupBox("Y-Axis Ticks"); yf = QFormLayout(yg)
        self.maj_y_spin = QDoubleSpinBox()
        self.maj_y_spin.setRange(0.05, 200); self.maj_y_spin.setDecimals(1)
        self.maj_y_spin.setSingleStep(1.0); self.maj_y_spin.setValue(self.major_tick_y)
        self.maj_y_spin.valueChanged.connect(self._set_maj_y)
        yf.addRow("Major:", self.maj_y_spin)
        self.min_y_spin = QDoubleSpinBox()
        self.min_y_spin.setRange(0.02, 100); self.min_y_spin.setDecimals(2)
        self.min_y_spin.setSingleStep(0.5); self.min_y_spin.setValue(self.minor_tick_y)
        self.min_y_spin.valueChanged.connect(self._set_min_y)
        yf.addRow("Minor:", self.min_y_spin)
        self.maj_font_y = QSpinBox(); self.maj_font_y.setRange(6, 30); self.maj_font_y.setValue(self.major_tick_fontsize_y)
        self.maj_font_y.valueChanged.connect(self._set_maj_font_y)
        yf.addRow("Major Font:", self.maj_font_y)
        self.min_font_y = QSpinBox(); self.min_font_y.setRange(6, 30); self.min_font_y.setValue(self.minor_tick_fontsize_y)
        self.min_font_y.valueChanged.connect(self._set_min_font_y)
        yf.addRow("Minor Font:", self.min_font_y)

        tick_row.addWidget(xg); tick_row.addWidget(yg)
        axis_main.addLayout(tick_row)

        common_f = QFormLayout()
        self.label_fs_spin = QSpinBox(); self.label_fs_spin.setRange(8, 36); self.label_fs_spin.setValue(self.axis_label_fontsize)
        self.label_fs_spin.valueChanged.connect(self._set_label_fs)
        common_f.addRow("Axis Label Font Size:", self.label_fs_spin)
        self.tick_thick_spin = QDoubleSpinBox(); self.tick_thick_spin.setRange(0.1, 5); self.tick_thick_spin.setDecimals(1)
        self.tick_thick_spin.setSingleStep(0.1); self.tick_thick_spin.setValue(self.axis_tick_thickness)
        self.tick_thick_spin.valueChanged.connect(self._set_tick_thick)
        common_f.addRow("Tick Thickness:", self.tick_thick_spin)
        self.line_thick_spin = QDoubleSpinBox(); self.line_thick_spin.setRange(0.1, 5); self.line_thick_spin.setDecimals(1)
        self.line_thick_spin.setSingleStep(0.1); self.line_thick_spin.setValue(self.axis_line_thickness)
        self.line_thick_spin.valueChanged.connect(self._set_line_thick)
        common_f.addRow("Frame Thickness:", self.line_thick_spin)
        axis_main.addLayout(common_f)

        axis_box.setContentLayout(axis_main)
        ctrl.addWidget(axis_box)

        # Export / settings
        self.export_btn = QPushButton("Export Image...")
        self.export_btn.setStyleSheet("background-color: #d4edda;")
        self.export_btn.clicked.connect(self._open_export)
        ctrl.addWidget(self.export_btn)

        settings_row = QHBoxLayout()
        save_s = QPushButton("Save Settings")
        save_s.clicked.connect(self.save_settings)
        load_s = QPushButton("Load Settings")
        load_s.clicked.connect(self.load_settings)
        settings_row.addWidget(save_s); settings_row.addWidget(load_s)
        ctrl.addLayout(settings_row)

        ctrl_scroll.setWidget(ctrl_panel)

        # ── Plot canvas ──
        plot_w = QWidget()
        plot_l = QVBoxLayout(plot_w)
        plot_l.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(10, 10), facecolor='white')
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        plot_l.addWidget(self.canvas)

        main_layout.addWidget(ctrl_scroll)
        main_layout.addWidget(plot_w, 1)

    # Axis setter helpers
    def _set_x_title(self, t): self.x_axis_title = t; self.update_plot()
    def _set_y_title(self, t): self.y_axis_title = t; self.update_plot()
    def _set_xleft(self, v): self.x_lim_left = v; self.update_plot()
    def _set_xright(self, v): self.x_lim_right = v; self.update_plot()
    def _set_ytop(self, v): self.y_lim_top = v; self.update_plot()
    def _set_ybottom(self, v): self.y_lim_bottom = v; self.update_plot()
    def _set_maj_x(self, v): self.major_tick_x = v; self.update_plot()
    def _set_min_x(self, v): self.minor_tick_x = v; self.update_plot()
    def _set_maj_y(self, v): self.major_tick_y = v; self.update_plot()
    def _set_min_y(self, v): self.minor_tick_y = v; self.update_plot()
    def _set_maj_font_x(self, v): self.major_tick_fontsize_x = v; self.update_plot()
    def _set_min_font_x(self, v): self.minor_tick_fontsize_x = v; self.update_plot()
    def _set_maj_font_y(self, v): self.major_tick_fontsize_y = v; self.update_plot()
    def _set_min_font_y(self, v): self.minor_tick_fontsize_y = v; self.update_plot()
    def _set_label_fs(self, v): self.axis_label_fontsize = v; self.update_plot()
    def _set_tick_thick(self, v): self.axis_tick_thickness = v; self.update_plot()
    def _set_line_thick(self, v): self.axis_line_thickness = v; self.update_plot()

    def _cf_from_slider(self, value):
        f = value / 10.0
        self.contour_factor_spin.blockSignals(True)
        self.contour_factor_spin.setValue(f)
        self.contour_factor_spin.blockSignals(False)
        self.update_plot()

    def _cf_from_spin(self, value):
        self.contour_factor_slider.blockSignals(True)
        self.contour_factor_slider.setValue(int(value * 10))
        self.contour_factor_slider.blockSignals(False)
        self.update_plot()

    def _block_set(self, widget, value):
        widget.blockSignals(True)
        widget.setValue(value)
        widget.blockSignals(False)

    def _apply_auto_axis(self, info):
        x_left, x_right = info['x_lim']
        y_top, y_bottom = info['y_lim']
        self.x_lim_left = x_left; self.x_lim_right = x_right
        self.y_lim_top = y_top; self.y_lim_bottom = y_bottom
        self.major_tick_x = info['x_major']; self.minor_tick_x = info['x_minor']
        self.major_tick_y = info['y_major']; self.minor_tick_y = info['y_minor']
        self.x_axis_title = info['x_label']; self.y_axis_title = info['y_label']

        for w, v in [(self.xleft_spin, x_left), (self.xright_spin, x_right),
                     (self.ytop_spin, y_top), (self.ybottom_spin, y_bottom),
                     (self.maj_x_spin, info['x_major']), (self.min_x_spin, info['x_minor']),
                     (self.maj_y_spin, info['y_major']), (self.min_y_spin, info['y_minor'])]:
            self._block_set(w, v)

        self.x_title_edit.blockSignals(True)
        self.x_title_edit.setText(self.x_axis_title)
        self.x_title_edit.blockSignals(False)
        self.y_title_edit.blockSignals(True)
        self.y_title_edit.setText(self.y_axis_title)
        self.y_title_edit.blockSignals(False)

        f2, f1 = info['f2_nucleus'], info['f1_nucleus']
        self.nuclei_label.setText(f"Detected: {f2} (x-axis) / {f1} (y-axis)")
        if self.status_bar:
            self.status_bar.showMessage(f"Auto-detected: {f2} / {f1}", 5000)

    def auto_fit_axes(self):
        if not self.spectra:
            return
        self.x_lim_left = max(float(np.max(s['f2_ppm'])) for s in self.spectra)
        self.x_lim_right = min(float(np.min(s['f2_ppm'])) for s in self.spectra)
        self.y_lim_top = max(float(np.max(s['f1_ppm'])) for s in self.spectra)
        self.y_lim_bottom = min(float(np.min(s['f1_ppm'])) for s in self.spectra)
        for w, v in [(self.xleft_spin, self.x_lim_left), (self.xright_spin, self.x_lim_right),
                     (self.ytop_spin, self.y_lim_top), (self.ybottom_spin, self.y_lim_bottom)]:
            self._block_set(w, v)
        self.update_plot()

    def load_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select NMR Files", "",
            "NMRPipe Files (*.ft *.ft2 *.ft3);;All Files (*.*)")
        default_colors = ['blue', 'red', 'green', 'orange', 'purple',
                          'brown', 'deeppink', 'gray', 'cyan', 'olive']
        for fp in files:
            try:
                dic, data = ng.pipe.read(fp)
                info = detect_spectrum_info(dic, data)
                ci = len(self.spectra) % len(default_colors)
                spectrum = {
                    'file': fp, 'dic': dic, 'data': data,
                    'f2_ppm': info['f2_ppm'], 'f1_ppm': info['f1_ppm'], 'info': info,
                    'color': QColor(default_colors[ci]),
                    'flip': False, 'use_global': True,
                    'contour_start': float(np.max(np.abs(data))) * 0.05,
                    'contour_num': 20, 'contour_factor': 1.8,
                    'label': '', 'alpha': 1.0,
                }
                self.spectra.append(spectrum)
                if not self._axis_initialized:
                    self._apply_auto_axis(info)
                    self._axis_initialized = True
            except Exception as e:
                QMessageBox.warning(self, "Load Error",
                    f"Failed to read {os.path.basename(fp)}:\n{str(e)}")
        self.refresh_spectra_controls()
        self.update_plot()

    def refresh_spectra_controls(self):
        for i in reversed(range(self.spectra_layout.count())):
            item = self.spectra_layout.itemAt(i)
            if item and item.widget():
                item.widget().deleteLater()
        for spectrum in self.spectra:
            self.spectra_layout.addWidget(SpectrumControlWidget(spectrum, self))

    def clear_spectra(self):
        self.spectra.clear()
        self._axis_initialized = False
        self.nuclei_label.setText("")
        self.refresh_spectra_controls()
        self.update_plot()

    def update_plot(self):
        self.ax.clear()
        if not self.spectra:
            self.canvas.draw()
            return

        for spectrum in self.spectra:
            data = spectrum['data']
            if spectrum['flip']:
                data = -data
            if spectrum.get('use_global', True):
                start = self.contour_start_spin.value()
                num = self.contour_num_spin.value()
                factor = self.contour_factor_spin.value()
            else:
                start = spectrum['contour_start']
                num = spectrum['contour_num']
                factor = spectrum['contour_factor']
            levels = start * factor ** np.arange(num)
            try:
                self.ax.contour(spectrum['f2_ppm'], spectrum['f1_ppm'], data,
                                levels=levels, colors=spectrum['color'].name(),
                                alpha=spectrum.get('alpha', 1.0), linewidths=0.8)
            except Exception:
                pass

        self.ax.xaxis.set_major_locator(MultipleLocator(self.major_tick_x))
        self.ax.xaxis.set_minor_locator(MultipleLocator(self.minor_tick_x))
        self.ax.yaxis.set_major_locator(MultipleLocator(self.major_tick_y))
        self.ax.yaxis.set_minor_locator(MultipleLocator(self.minor_tick_y))
        self.ax.tick_params(axis='x', which='major', width=self.axis_tick_thickness,
                            labelsize=self.major_tick_fontsize_x, pad=7)
        self.ax.tick_params(axis='x', which='minor',
                            width=max(self.axis_tick_thickness / 2, 0.1),
                            labelsize=self.minor_tick_fontsize_x)
        self.ax.tick_params(axis='y', which='major', width=self.axis_tick_thickness,
                            labelsize=self.major_tick_fontsize_y, pad=5)
        self.ax.tick_params(axis='y', which='minor',
                            width=max(self.axis_tick_thickness / 2, 0.1),
                            labelsize=self.minor_tick_fontsize_y)
        for spine in self.ax.spines.values():
            spine.set_linewidth(self.axis_line_thickness)

        if self.legend_cb.isChecked():
            handles, labels = [], []
            for s in self.spectra:
                label = s.get('label', '').strip() or \
                        os.path.splitext(os.path.basename(s['file']))[0]
                patch = mpatches.Rectangle((0, 0), 1, 1,
                    facecolor=s['color'].name(), edgecolor='black',
                    linewidth=0.5, alpha=s.get('alpha', 1.0))
                handles.append(patch); labels.append(label)
            legend = self.ax.legend(handles=handles, labels=labels,
                loc=self.legend_loc.currentText(),
                fontsize=self.legend_fontsize.value(),
                frameon=self.legend_frame_cb.isChecked())
            legend.set_draggable(True)

        self.ax.set_xlim(self.x_lim_left, self.x_lim_right)
        self.ax.set_ylim(self.y_lim_top, self.y_lim_bottom)
        self.ax.set_xlabel(self.x_axis_title, fontsize=self.axis_label_fontsize)
        self.ax.set_ylabel(self.y_axis_title, fontsize=self.axis_label_fontsize)
        self.figure.tight_layout()
        self.canvas.draw()

    def _open_export(self):
        dlg = ExportDialog(self)
        if dlg.exec_() == QDialog.Accepted:
            self._save_image(dlg.filename, dlg.dpi, dlg.transparent)

    def _save_image(self, filename, dpi, transparent):
        ext = os.path.splitext(filename)[1].lower()
        fmt = {'.png': 'png', '.jpg': 'jpg', '.jpeg': 'jpg', '.pdf': 'pdf',
               '.svg': 'svg', '.tiff': 'tiff', '.tif': 'tiff', '.eps': 'eps'}.get(ext, 'png')
        if fmt in ('jpg', 'jpeg'):
            transparent = False
        kwargs = {'format': fmt, 'bbox_inches': 'tight', 'pad_inches': 0.1}
        if dpi and fmt != 'svg':
            kwargs['dpi'] = dpi
        if transparent and fmt in ('png', 'pdf', 'svg', 'eps'):
            kwargs['transparent'] = True
        elif fmt in ('jpg', 'jpeg'):
            kwargs['facecolor'] = 'white'
        try:
            self.figure.savefig(filename, **kwargs)
            QMessageBox.information(self, "Export Successful", f"Saved to:\n{filename}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to save:\n{str(e)}")

    def save_settings(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save Settings", "", "JSON files (*.json)")
        if not fn:
            return
        data = {
            'global_contour_start': self.contour_start_spin.value(),
            'global_contour_num': self.contour_num_spin.value(),
            'global_contour_factor': self.contour_factor_spin.value(),
            'legend_enabled': self.legend_cb.isChecked(),
            'legend_location': self.legend_loc.currentText(),
            'legend_fontsize': self.legend_fontsize.value(),
            'legend_frame': self.legend_frame_cb.isChecked(),
            'x_lim_left': self.x_lim_left, 'x_lim_right': self.x_lim_right,
            'y_lim_top': self.y_lim_top, 'y_lim_bottom': self.y_lim_bottom,
            'major_tick_x': self.major_tick_x, 'minor_tick_x': self.minor_tick_x,
            'major_tick_y': self.major_tick_y, 'minor_tick_y': self.minor_tick_y,
            'axis_label_fontsize': self.axis_label_fontsize,
            'axis_tick_thickness': self.axis_tick_thickness,
            'axis_line_thickness': self.axis_line_thickness,
            'x_axis_title': self.x_axis_title, 'y_axis_title': self.y_axis_title,
            'major_tick_fontsize_x': self.major_tick_fontsize_x,
            'minor_tick_fontsize_x': self.minor_tick_fontsize_x,
            'major_tick_fontsize_y': self.major_tick_fontsize_y,
            'minor_tick_fontsize_y': self.minor_tick_fontsize_y,
            'spectra': [{'file': s['file'], 'color': s['color'].name(),
                         'flip': s['flip'], 'use_global': s.get('use_global', True),
                         'contour_start': s['contour_start'], 'contour_num': s['contour_num'],
                         'contour_factor': s['contour_factor'], 'label': s.get('label', ''),
                         'alpha': s.get('alpha', 1.0)} for s in self.spectra],
        }
        with open(fn, 'w') as f:
            json.dump(data, f, indent=2)
        QMessageBox.information(self, "Saved", f"Settings saved to {fn}")

    def load_settings(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load Settings", "", "JSON files (*.json)")
        if not fn:
            return
        try:
            with open(fn, 'r') as f:
                s = json.load(f)
            self.contour_start_spin.setValue(s.get('global_contour_start', 10000000))
            self.contour_num_spin.setValue(s.get('global_contour_num', 20))
            self.contour_factor_spin.setValue(s.get('global_contour_factor', 1.8))
            self.legend_cb.setChecked(s.get('legend_enabled', False))
            self.legend_loc.setCurrentText(s.get('legend_location', 'best'))
            self.legend_fontsize.setValue(s.get('legend_fontsize', 12))
            self.legend_frame_cb.setChecked(s.get('legend_frame', True))
            pairs = [
                ('x_lim_left', self.xleft_spin, 10.0),
                ('x_lim_right', self.xright_spin, 6.0),
                ('y_lim_top', self.ytop_spin, 135.0),
                ('y_lim_bottom', self.ybottom_spin, 100.0),
                ('major_tick_x', self.maj_x_spin, 1.0),
                ('minor_tick_x', self.min_x_spin, 0.5),
                ('major_tick_y', self.maj_y_spin, 5.0),
                ('minor_tick_y', self.min_y_spin, 2.5),
                ('axis_label_fontsize', self.label_fs_spin, 16),
                ('axis_tick_thickness', self.tick_thick_spin, 1.0),
                ('axis_line_thickness', self.line_thick_spin, 1.0),
                ('major_tick_fontsize_x', self.maj_font_x, 14),
                ('minor_tick_fontsize_x', self.min_font_x, 10),
                ('major_tick_fontsize_y', self.maj_font_y, 14),
                ('minor_tick_fontsize_y', self.min_font_y, 10),
            ]
            for attr, widget, default in pairs:
                val = s.get(attr, default)
                setattr(self, attr, val)
                self._block_set(widget, val)
            self.x_axis_title = s.get('x_axis_title', self.x_axis_title)
            self.y_axis_title = s.get('y_axis_title', self.y_axis_title)
            self.x_title_edit.setText(self.x_axis_title)
            self.y_title_edit.setText(self.y_axis_title)
            self.spectra.clear()
            for sd in s.get('spectra', []):
                fp = sd['file']
                if not os.path.exists(fp):
                    QMessageBox.warning(self, "File Not Found", f"Cannot find:\n{fp}")
                    continue
                try:
                    dic, data = ng.pipe.read(fp)
                    info = detect_spectrum_info(dic, data)
                    self.spectra.append({
                        'file': fp, 'dic': dic, 'data': data,
                        'f2_ppm': info['f2_ppm'], 'f1_ppm': info['f1_ppm'], 'info': info,
                        'color': QColor(sd.get('color', 'blue')),
                        'flip': sd.get('flip', False), 'use_global': sd.get('use_global', True),
                        'contour_start': sd.get('contour_start', 10000000),
                        'contour_num': sd.get('contour_num', 20),
                        'contour_factor': sd.get('contour_factor', 1.8),
                        'label': sd.get('label', ''), 'alpha': sd.get('alpha', 1.0),
                    })
                except Exception as e:
                    QMessageBox.warning(self, "Load Error",
                        f"Failed to load {os.path.basename(fp)}:\n{str(e)}")
            self._axis_initialized = bool(self.spectra)
            self.refresh_spectra_controls()
            self.update_plot()
            QMessageBox.information(self, "Loaded", f"Settings loaded from {fn}")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed:\n{str(e)}")


# ─────────────────────────────────────────────────────────────
# Tab 2: Peak Assignment Editor
# ─────────────────────────────────────────────────────────────

class PeakEditorTab(QWidget):
    def __init__(self, status_bar=None, parent=None):
        super().__init__(parent)
        self.status_bar = status_bar
        self.dic = None
        self.data = None
        self.spec_info = None
        self.uc_f1 = None
        self.uc_f2 = None
        self.peaks = []
        self.current_idx = 0
        self.selected = set()
        self.mode = 'cursor'
        self._drag_peak_idx = None
        self._drag_bulk = False
        self._drag_start = None
        self._bulk_offsets = {}
        self._orig_xlim = None
        self._orig_ylim = None
        self._zoom_patch = None
        self._select_patch = None
        self.contour_start_factor = 0.05
        self.contour_factor = 1.3
        self.num_contours = 15
        self._setup_ui()

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)

        # ── Canvas panel ──
        canvas_panel = QWidget()
        canvas_layout = QVBoxLayout(canvas_panel)
        canvas_layout.setContentsMargins(0, 4, 0, 0)

        toolbar = QHBoxLayout()
        self.btn_cursor = QPushButton("Cursor")
        self.btn_cursor.setCheckable(True)
        self.btn_cursor.setChecked(True)
        self.btn_cursor.setToolTip("Click=select  Drag=move  Dbl-click=add peak")
        self.btn_zoom = QPushButton("Zoom")
        self.btn_zoom.setCheckable(True)
        self.btn_zoom.setToolTip("Drag to zoom  Right-click=reset view")
        self.btn_select = QPushButton("Select Area")
        self.btn_select.setCheckable(True)
        self.btn_select.setToolTip("Drag a rectangle to select multiple peaks")
        self.btn_reset = QPushButton("Reset View")
        self.btn_reset.clicked.connect(self._reset_view)

        mode_grp = QButtonGroup(self)
        mode_grp.setExclusive(True)
        for b in [self.btn_cursor, self.btn_zoom, self.btn_select]:
            mode_grp.addButton(b)
            b.setStyleSheet("QPushButton:checked { background-color: #a8d8a8; font-weight: bold; }")
            toolbar.addWidget(b)
        toolbar.addWidget(self.btn_reset)
        toolbar.addStretch()

        self.btn_cursor.clicked.connect(lambda: self._set_mode('cursor'))
        self.btn_zoom.clicked.connect(lambda: self._set_mode('zoom'))
        self.btn_select.clicked.connect(lambda: self._set_mode('select'))

        self.canvas_status = QLabel("Load a spectrum to begin")
        self.canvas_status.setStyleSheet("color: #336699; font-style: italic;")
        toolbar.addWidget(self.canvas_status)
        canvas_layout.addLayout(toolbar)

        self.figure = Figure(facecolor='white')
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        canvas_layout.addWidget(self.canvas)

        self.canvas.mpl_connect('button_press_event', self._on_press)
        self.canvas.mpl_connect('button_release_event', self._on_release)
        self.canvas.mpl_connect('motion_notify_event', self._on_move)

        # ── Control panel ──
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setFixedWidth(300)
        ctrl_w = QWidget()
        ctrl = QVBoxLayout(ctrl_w)
        ctrl.setSpacing(6)
        ctrl.setContentsMargins(6, 6, 6, 6)

        # Files
        file_grp = QGroupBox("Files")
        fl = QVBoxLayout(file_grp)
        self.btn_load_spec = QPushButton("Load Spectrum (.ft2)")
        self.btn_load_spec.clicked.connect(self._load_spectrum)
        self.lbl_spec = QLabel("No spectrum loaded")
        self.lbl_spec.setWordWrap(True)
        self.lbl_spec.setStyleSheet("color: #555; font-size: 10px;")
        self.btn_load_peaks = QPushButton("Load Peaklist (.list)")
        self.btn_load_peaks.clicked.connect(self._load_peaklist)
        self.lbl_peaks = QLabel("No peaklist loaded")
        self.lbl_peaks.setWordWrap(True)
        self.lbl_peaks.setStyleSheet("color: #555; font-size: 10px;")
        fl.addWidget(self.btn_load_spec); fl.addWidget(self.lbl_spec)
        fl.addWidget(self.btn_load_peaks); fl.addWidget(self.lbl_peaks)
        ctrl.addWidget(file_grp)

        # Contour
        ctr_grp = QGroupBox("Contour Settings")
        cf = QFormLayout(ctr_grp)
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0.001, 1.0); self.start_spin.setDecimals(3)
        self.start_spin.setSingleStep(0.01); self.start_spin.setValue(0.05)
        cf.addRow("Start (×max):", self.start_spin)
        self.cfactor_spin = QDoubleSpinBox()
        self.cfactor_spin.setRange(1.01, 3.0); self.cfactor_spin.setDecimals(2)
        self.cfactor_spin.setSingleStep(0.05); self.cfactor_spin.setValue(1.3)
        cf.addRow("Factor:", self.cfactor_spin)
        self.cnum_spin = QSpinBox()
        self.cnum_spin.setRange(1, 50); self.cnum_spin.setValue(15)
        cf.addRow("Levels:", self.cnum_spin)
        apply_ctr = QPushButton("Apply Contour")
        apply_ctr.clicked.connect(self._apply_contour)
        cf.addRow(apply_ctr)
        ctrl.addWidget(ctr_grp)

        # Peak list
        pk_grp = QGroupBox("Peaks")
        pk_l = QVBoxLayout(pk_grp)
        self.peak_filter = QLineEdit()
        self.peak_filter.setPlaceholderText("Filter by assignment...")
        self.peak_filter.textChanged.connect(self._refresh_list)
        pk_l.addWidget(self.peak_filter)
        self.peak_list = QListWidget()
        self.peak_list.setSelectionMode(QListWidget.SingleSelection)
        self.peak_list.currentRowChanged.connect(self._on_list_select)
        pk_l.addWidget(self.peak_list)
        ctrl.addWidget(pk_grp, 1)

        # Edit
        edit_grp = QGroupBox("Edit Peak")
        ef = QFormLayout(edit_grp)
        self.edit_assgn = QLineEdit(); self.edit_assgn.returnPressed.connect(self._apply_edit)
        ef.addRow("Assignment:", self.edit_assgn)
        self.edit_f1 = QLineEdit(); self.edit_f1.returnPressed.connect(self._apply_edit)
        ef.addRow("F1 (ppm):", self.edit_f1)
        self.edit_f2 = QLineEdit(); self.edit_f2.returnPressed.connect(self._apply_edit)
        ef.addRow("F2 (ppm):", self.edit_f2)
        apply_edit = QPushButton("Apply Changes")
        apply_edit.setStyleSheet("background-color: #d4edda;")
        apply_edit.clicked.connect(self._apply_edit)
        ef.addRow(apply_edit)
        ctrl.addWidget(edit_grp)

        # Info
        self.info_lbl = QLabel("—")
        self.info_lbl.setFrameStyle(QFrame.Panel | QFrame.Sunken)
        self.info_lbl.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.info_lbl.setWordWrap(True)
        self.info_lbl.setMinimumHeight(70)
        self.info_lbl.setStyleSheet("font-family: monospace; font-size: 10px; padding: 4px;")
        ctrl.addWidget(self.info_lbl)

        # Navigation
        nav_grp = QGroupBox("Navigation")
        nav_l = QHBoxLayout(nav_grp)
        self.btn_prev = QPushButton("◄ Prev"); self.btn_prev.clicked.connect(self._prev)
        self.btn_next = QPushButton("Next ►"); self.btn_next.clicked.connect(self._next)
        nav_l.addWidget(self.btn_prev); nav_l.addWidget(self.btn_next)
        ctrl.addWidget(nav_grp)

        # Actions
        act_grp = QGroupBox("Actions")
        act_l = QVBoxLayout(act_grp)
        self.btn_delete = QPushButton("Delete Peak")
        self.btn_delete.setStyleSheet("color: #cc0000;")
        self.btn_delete.clicked.connect(self._delete)
        self.btn_clear_sel = QPushButton("Clear Selection")
        self.btn_clear_sel.clicked.connect(self._clear_selection)
        self.btn_upd_heights = QPushButton("Update Heights")
        self.btn_upd_heights.clicked.connect(self._update_heights)
        act_l.addWidget(self.btn_delete)
        act_l.addWidget(self.btn_clear_sel)
        act_l.addWidget(self.btn_upd_heights)
        ctrl.addWidget(act_grp)

        # Export
        exp_grp = QGroupBox("Export")
        exp_f = QFormLayout(exp_grp)
        self.exp_list = QLineEdit("output.list")
        self.exp_csv = QLineEdit("output.csv")
        exp_f.addRow("List file:", self.exp_list)
        exp_f.addRow("CSV file:", self.exp_csv)
        exp_btns = QHBoxLayout()
        btn_el = QPushButton("Export .list"); btn_el.setStyleSheet("background-color: #d4edda;")
        btn_el.clicked.connect(self._export_list)
        btn_ec = QPushButton("Export CSV"); btn_ec.setStyleSheet("background-color: #d4edda;")
        btn_ec.clicked.connect(self._export_csv)
        exp_btns.addWidget(btn_el); exp_btns.addWidget(btn_ec)
        exp_f.addRow(exp_btns)
        ctrl.addWidget(exp_grp)
        ctrl.addStretch()

        ctrl_scroll.setWidget(ctrl_w)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(canvas_panel)
        splitter.addWidget(ctrl_scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        main_layout.addWidget(splitter)

        # Keyboard shortcuts
        QShortcut(QKeySequence(Qt.Key_Delete), self, self._delete)
        QShortcut(QKeySequence(Qt.Key_Left), self, self._prev)
        QShortcut(QKeySequence(Qt.Key_Right), self, self._next)
        QShortcut(QKeySequence(Qt.Key_Escape), self, self._clear_selection)

    # ── File loading ──

    def _load_spectrum(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, "Load NMR Spectrum", "",
            "NMRPipe Files (*.ft *.ft2 *.ft3);;All Files (*.*)")
        if not fp:
            return
        try:
            self.dic, self.data = ng.pipe.read(fp)
            self.spec_info = detect_spectrum_info(self.dic, self.data)
            try:
                self.uc_f2 = ng.pipe.make_uc(self.dic, self.data, dim=1)
                self.uc_f1 = ng.pipe.make_uc(self.dic, self.data, dim=0)
            except Exception:
                self.uc_f1 = self.uc_f2 = None
            self._orig_xlim = self.spec_info['x_lim']
            self._orig_ylim = self.spec_info['y_lim']
            self.lbl_spec.setText(os.path.basename(fp))
            f2n = self.spec_info['f2_nucleus']
            f1n = self.spec_info['f1_nucleus']
            self.canvas_status.setText(f"Detected: {f2n} (x) / {f1n} (y)")
            base = os.path.splitext(fp)[0]
            self.exp_list.setText(base + "_assigned.list")
            self.exp_csv.setText(base + "_assigned.csv")
            self._plot(preserve_zoom=False)
            if self.status_bar:
                self.status_bar.showMessage(
                    f"Loaded: {os.path.basename(fp)}  |  {f2n} / {f1n}", 5000)
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load spectrum:\n{str(e)}")

    def _load_peaklist(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, "Load Peaklist", "", "Sparky Lists (*.list);;All Files (*.*)")
        if not fp:
            return
        try:
            self.peaks = self._parse_peaklist(fp)
            self._clean_assignments()
            self._sort_peaks()
            self.current_idx = 0
            self.selected.clear()
            self.lbl_peaks.setText(f"{os.path.basename(fp)}  ({len(self.peaks)} peaks)")
            base = os.path.splitext(fp)[0]
            self.exp_list.setText(base + "_modified.list")
            self.exp_csv.setText(base + "_output.csv")
            self._refresh_list()
            self._update_edit_fields()
            self._update_info()
            self._plot(preserve_zoom=True)
            if self.status_bar:
                self.status_bar.showMessage(f"Loaded {len(self.peaks)} peaks", 3000)
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load peaklist:\n{str(e)}")

    def _parse_peaklist(self, filename):
        peaks = []
        with open(filename, 'r') as f:
            lines = f.readlines()
        header_found = separator_found = False
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if 'Assignment' in stripped and ('w1' in stripped or 'w2' in stripped or 'F1' in stripped):
                header_found = True
                continue
            if re.match(r'^-+$', stripped):
                separator_found = True
                continue
            if header_found and not separator_found:
                continue
            parts = stripped.split()
            if len(parts) >= 3:
                try:
                    assignment = parts[0]
                    f1 = float(parts[1])
                    f2 = float(parts[2])
                    height = None
                    if len(parts) > 3 and parts[3].upper() not in ('N/A', 'NA', 'NULL'):
                        try:
                            height = float(parts[3])
                        except ValueError:
                            pass
                    volume = None
                    if len(parts) > 4 and parts[4].upper() not in ('N/A', 'NA', 'NULL'):
                        try:
                            volume = float(parts[4])
                        except ValueError:
                            pass
                    peaks.append({'assignment': assignment, 'f1_ppm': f1,
                                  'f2_ppm': f2, 'height': height, 'volume': volume})
                except (ValueError, IndexError):
                    pass
        return peaks

    def _clean_assignments(self):
        for p in self.peaks:
            nums = re.findall(r'\d+', str(p['assignment']))
            if nums:
                p['assignment'] = nums[0]

    def _sort_peaks(self):
        def key(p):
            try:
                return (0, int(p['assignment']))
            except (ValueError, TypeError):
                return (1, str(p['assignment']).lower())
        self.peaks.sort(key=key)

    # ── Contour ──

    def _apply_contour(self):
        self.contour_start_factor = self.start_spin.value()
        self.contour_factor = self.cfactor_spin.value()
        self.num_contours = self.cnum_spin.value()
        self._plot(preserve_zoom=True)

    # ── Plotting ──

    def _plot(self, preserve_zoom=False):
        if self.data is None:
            return
        if preserve_zoom:
            xlim = self.ax.get_xlim()
            ylim = self.ax.get_ylim()
        self.ax.clear()

        f2_ppm = self.spec_info['f2_ppm']
        f1_ppm = self.spec_info['f1_ppm']

        start = float(np.max(self.data)) * self.contour_start_factor
        if start > 0:
            levels = start * self.contour_factor ** np.arange(self.num_contours)
            try:
                self.ax.contour(f2_ppm, f1_ppm, self.data,
                                levels=levels, colors='black', linewidths=0.5)
            except Exception:
                pass

        for i, peak in enumerate(self.peaks):
            if i in self.selected:
                c, m, sz = 'limegreen', 'o', 120
            elif i == self.current_idx:
                c, m, sz = 'red', 'o', 150
            else:
                c, m, sz = 'royalblue', 'x', 60
            self.ax.scatter(peak['f2_ppm'], peak['f1_ppm'],
                            c=c, marker=m, s=sz, alpha=0.8,
                            edgecolors='black' if m == 'o' else 'none', linewidths=1)
            if i == self.current_idx:
                self.ax.annotate(peak['assignment'],
                    (peak['f2_ppm'], peak['f1_ppm']),
                    xytext=(12, 12), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.4', fc='#ffffa0', alpha=0.9),
                    fontsize=10, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='red', lw=1.2))
            elif i in self.selected:
                self.ax.annotate(peak['assignment'],
                    (peak['f2_ppm'], peak['f1_ppm']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=9, color='darkgreen', fontweight='bold')
            else:
                self.ax.annotate(peak['assignment'],
                    (peak['f2_ppm'], peak['f1_ppm']),
                    xytext=(4, 4), textcoords='offset points',
                    fontsize=7, alpha=0.6)

        if preserve_zoom:
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
        elif self._orig_xlim:
            self.ax.set_xlim(self._orig_xlim)
            self.ax.set_ylim(self._orig_ylim)

        self.ax.set_xlabel(self.spec_info.get('x_label', 'F2 (ppm)'), fontsize=12)
        self.ax.set_ylabel(self.spec_info.get('y_label', 'F1 (ppm)'), fontsize=12)
        hints = {'cursor': 'Click=select  Drag=move  Dbl-click=add',
                 'zoom': 'Drag=zoom  Right-click=reset',
                 'select': 'Drag rectangle to select peaks'}
        self.ax.set_title(
            f"[{self.mode.upper()}]  {hints.get(self.mode, '')}  |  "
            f"Peaks: {len(self.peaks)}  Selected: {len(self.selected)}",
            fontsize=9, pad=6)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _reset_view(self):
        if self._orig_xlim:
            self.ax.set_xlim(self._orig_xlim)
            self.ax.set_ylim(self._orig_ylim)
            self.canvas.draw_idle()

    def _set_mode(self, mode):
        self.mode = mode
        if self.data is not None:
            self._plot(preserve_zoom=True)

    # ── Peak list ──

    def _refresh_list(self):
        self.peak_list.blockSignals(True)
        self.peak_list.clear()
        filt = self.peak_filter.text().lower()
        for i, peak in enumerate(self.peaks):
            if filt and filt not in peak['assignment'].lower():
                continue
            item = QListWidgetItem(
                f"{peak['assignment']:<8}  {peak['f1_ppm']:>8.3f}  {peak['f2_ppm']:>8.3f}")
            item.setData(Qt.UserRole, i)
            if i == self.current_idx:
                item.setBackground(QtGui.QColor('#ffcccc'))
            elif i in self.selected:
                item.setBackground(QtGui.QColor('#ccffcc'))
            self.peak_list.addItem(item)
        self.peak_list.blockSignals(False)

    def _on_list_select(self, row):
        item = self.peak_list.item(row)
        if item is None:
            return
        idx = item.data(Qt.UserRole)
        if idx is not None:
            self.current_idx = idx
            self._update_edit_fields()
            self._update_info()
            self._refresh_list()
            self._plot(preserve_zoom=True)

    def _update_edit_fields(self):
        if not self.peaks or self.current_idx >= len(self.peaks):
            self.edit_assgn.setText("")
            self.edit_f1.setText("")
            self.edit_f2.setText("")
            return
        p = self.peaks[self.current_idx]
        self.edit_assgn.setText(p['assignment'])
        self.edit_f1.setText(f"{p['f1_ppm']:.3f}")
        self.edit_f2.setText(f"{p['f2_ppm']:.3f}")

    def _update_info(self):
        if not self.peaks or self.current_idx >= len(self.peaks):
            self.info_lbl.setText("—")
            return
        p = self.peaks[self.current_idx]
        h = f"{p['height']:.2e}" if p.get('height') else "N/A"
        self.info_lbl.setText(
            f"Peak #{self.current_idx + 1} / {len(self.peaks)}\n"
            f"Assignment: {p['assignment']}\n"
            f"F1: {p['f1_ppm']:.3f} ppm\n"
            f"F2: {p['f2_ppm']:.3f} ppm\n"
            f"Height: {h}\n"
            f"Selected: {len(self.selected)}")

    # ── Editing ──

    def _apply_edit(self):
        if not self.peaks or self.current_idx >= len(self.peaks):
            return
        assgn = self.edit_assgn.text().strip()
        try:
            f1 = float(self.edit_f1.text())
            f2 = float(self.edit_f2.text())
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "F1 and F2 must be numbers.")
            return
        self.peaks[self.current_idx]['assignment'] = assgn
        self.peaks[self.current_idx]['f1_ppm'] = f1
        self.peaks[self.current_idx]['f2_ppm'] = f2
        self._sort_peaks()
        for i, p in enumerate(self.peaks):
            if p['assignment'] == assgn and abs(p['f1_ppm'] - f1) < 0.001:
                self.current_idx = i
                break
        self._refresh_list()
        self._update_edit_fields()
        self._update_info()
        self._plot(preserve_zoom=True)

    def _prev(self):
        if not self.peaks:
            return
        self.current_idx = (self.current_idx - 1) % len(self.peaks)
        self._update_edit_fields(); self._update_info()
        self._refresh_list(); self._plot(preserve_zoom=True)

    def _next(self):
        if not self.peaks:
            return
        self.current_idx = (self.current_idx + 1) % len(self.peaks)
        self._update_edit_fields(); self._update_info()
        self._refresh_list(); self._plot(preserve_zoom=True)

    def _delete(self):
        if not self.peaks:
            return
        self.selected.discard(self.current_idx)
        new_sel = {(i - 1 if i > self.current_idx else i)
                   for i in self.selected if i != self.current_idx}
        self.selected = new_sel
        del self.peaks[self.current_idx]
        if self.peaks:
            self.current_idx = min(self.current_idx, len(self.peaks) - 1)
        else:
            self.current_idx = 0
        self._refresh_list(); self._update_edit_fields()
        self._update_info(); self._plot(preserve_zoom=True)

    def _clear_selection(self):
        self.selected.clear()
        self._refresh_list(); self._update_info()
        self._plot(preserve_zoom=True)

    def _update_heights(self):
        if self.data is None or not self.peaks:
            return
        for peak in self.peaks:
            h = self._get_height(peak['f1_ppm'], peak['f2_ppm'])
            if h is not None:
                peak['height'] = h
        self._update_info()
        QMessageBox.information(self, "Done", f"Updated heights for {len(self.peaks)} peaks.")

    def _get_height(self, f1_ppm, f2_ppm, region=5):
        if self.uc_f1 is None:
            return None
        try:
            f1_pt = int(self.uc_f1(f1_ppm, "ppm"))
            f2_pt = int(self.uc_f2(f2_ppm, "ppm"))
            r = self.data[
                max(0, f1_pt - region):min(self.data.shape[0], f1_pt + region + 1),
                max(0, f2_pt - region):min(self.data.shape[1], f2_pt + region + 1)]
            return float(np.max(r)) if r.size > 0 else None
        except Exception:
            return None

    def _add_peak(self, f2_ppm, f1_ppm):
        existing = [int(p['assignment']) for p in self.peaks if p['assignment'].isdigit()]
        new_num = max(existing) + 1 if existing else 1
        h = self._get_height(f1_ppm, f2_ppm)
        self.peaks.append({'assignment': str(new_num), 'f1_ppm': f1_ppm,
                           'f2_ppm': f2_ppm, 'height': h, 'volume': None})
        self._sort_peaks()
        for i, p in enumerate(self.peaks):
            if p['assignment'] == str(new_num):
                self.current_idx = i
                break
        self._refresh_list(); self._update_edit_fields()
        self._update_info(); self._plot(preserve_zoom=True)

    # ── Mouse events ──

    def _on_press(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata

        if self.mode == 'cursor':
            if event.dblclick:
                self._add_peak(x, y)
                return
            if self.peaks:
                dists = [np.hypot(p['f2_ppm'] - x, p['f1_ppm'] - y) for p in self.peaks]
                nearest = int(np.argmin(dists))
                if dists[nearest] < 0.5:
                    if nearest in self.selected:
                        self._drag_bulk = True
                        self._drag_start = (x, y)
                        self._bulk_offsets = {
                            i: (self.peaks[i]['f2_ppm'] - x, self.peaks[i]['f1_ppm'] - y)
                            for i in self.selected}
                    else:
                        self.current_idx = nearest
                        self._drag_peak_idx = nearest
                        self._drag_start = (x, y)
                        self._update_edit_fields(); self._update_info()
                        self._refresh_list(); self._plot(preserve_zoom=True)

        elif self.mode == 'zoom':
            if event.button == 3:
                self._reset_view()
            else:
                self._drag_start = (x, y)

        elif self.mode == 'select':
            self._drag_start = (x, y)

    def _on_release(self, event):
        for attr in ('_zoom_patch', '_select_patch'):
            patch = getattr(self, attr)
            if patch:
                try:
                    patch.remove()
                except Exception:
                    pass
                setattr(self, attr, None)

        if event.inaxes == self.ax and event.xdata is not None:
            x, y = event.xdata, event.ydata
            if self.mode == 'zoom' and self._drag_start:
                x0, y0 = self._drag_start
                if abs(x - x0) > 0.05 and abs(y - y0) > 0.05:
                    self.ax.set_xlim(max(x0, x), min(x0, x))
                    self.ax.set_ylim(max(y0, y), min(y0, y))
                    self.canvas.draw_idle()
            elif self.mode == 'select' and self._drag_start:
                x0, y0 = self._drag_start
                xmn, xmx = sorted([x0, x])
                ymn, ymx = sorted([y0, y])
                for i, peak in enumerate(self.peaks):
                    if xmn <= peak['f2_ppm'] <= xmx and ymn <= peak['f1_ppm'] <= ymx:
                        self.selected.add(i)
                self._refresh_list(); self._update_info()
                self._plot(preserve_zoom=True)
        else:
            self.canvas.draw_idle()

        self._drag_peak_idx = None
        self._drag_bulk = False
        self._drag_start = None
        self._bulk_offsets = {}

    def _on_move(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata

        if self.mode == 'cursor':
            if self._drag_bulk:
                for i in self.selected:
                    ox, oy = self._bulk_offsets[i]
                    self.peaks[i]['f2_ppm'] = x + ox
                    self.peaks[i]['f1_ppm'] = y + oy
                if self.current_idx in self.selected:
                    self._update_edit_fields()
                self._update_info(); self._plot(preserve_zoom=True)
            elif self._drag_peak_idx is not None:
                self.peaks[self._drag_peak_idx]['f2_ppm'] = x
                self.peaks[self._drag_peak_idx]['f1_ppm'] = y
                self._update_edit_fields(); self._update_info()
                self._plot(preserve_zoom=True)

        elif self.mode in ('zoom', 'select') and self._drag_start:
            x0, y0 = self._drag_start
            for attr in ('_zoom_patch', '_select_patch'):
                patch = getattr(self, attr)
                if patch:
                    try:
                        patch.remove()
                    except Exception:
                        pass
                    setattr(self, attr, None)
            color = 'black' if self.mode == 'zoom' else 'blue'
            fc = 'none' if self.mode == 'zoom' else 'lightblue'
            patch = mpatches.Rectangle(
                (x0, y0), x - x0, y - y0,
                linewidth=1, edgecolor=color, facecolor=fc,
                linestyle='--', alpha=0.4)
            self.ax.add_patch(patch)
            if self.mode == 'zoom':
                self._zoom_patch = patch
            else:
                self._select_patch = patch
            self.canvas.draw_idle()

    # ── Export ──

    def _export_list(self):
        fp = self.exp_list.text().strip()
        if not fp.endswith('.list'):
            fp += '.list'
        try:
            with open(fp, 'w') as f:
                f.write(f"{'Assignment':<15} {'w1':>10} {'w2':>10} {'Height':>14} {'Volume':>14}\n")
                f.write("-" * 68 + "\n")
                for p in self.peaks:
                    h = f"{p['height']:.6e}" if p.get('height') else "N/A"
                    v = f"{p['volume']:.6e}" if p.get('volume') else "N/A"
                    f.write(f"{p['assignment']:<15} {p['f1_ppm']:>10.3f} "
                            f"{p['f2_ppm']:>10.3f} {h:>14} {v:>14}\n")
            QMessageBox.information(self, "Exported", f"Saved to:\n{fp}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    def _export_csv(self):
        fp = self.exp_csv.text().strip()
        if not fp.endswith('.csv'):
            fp += '.csv'
        try:
            with open(fp, 'w') as f:
                f.write("Assignment,F1_ppm,F2_ppm,Height,Volume\n")
                for p in self.peaks:
                    h = f"{p['height']:.6e}" if p.get('height') else ""
                    v = f"{p['volume']:.6e}" if p.get('volume') else ""
                    f.write(f"{p['assignment']},{p['f1_ppm']:.3f},{p['f2_ppm']:.3f},{h},{v}\n")
            QMessageBox.information(self, "Exported", f"Saved to:\n{fp}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))


# ─────────────────────────────────────────────────────────────
# Main window
# ─────────────────────────────────────────────────────────────

class NMRToolsApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NMR Tools v2.0")
        self.setMinimumSize(1200, 800)
        self.resize(1500, 950)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready — load spectra to begin")

        tabs = QTabWidget()
        self.overlay_tab = OverlayTab(status_bar=self.status_bar)
        self.peak_editor_tab = PeakEditorTab(status_bar=self.status_bar)
        tabs.addTab(self.overlay_tab, "  Overlay Generator  ")
        tabs.addTab(self.peak_editor_tab, "  Peak Assignment Editor  ")
        tabs.setTabPosition(QTabWidget.North)
        self.setCentralWidget(tabs)


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet("""
        QGroupBox {
            font-weight: bold;
            border: 1px solid #c0c0c0;
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 6px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 4px 0 4px;
            color: #333366;
        }
        QPushButton {
            padding: 4px 10px;
            border-radius: 4px;
            border: 1px solid #b0b0b0;
            background-color: #f5f5f5;
        }
        QPushButton:hover {
            background-color: #dde8f5;
            border-color: #7799cc;
        }
        QPushButton:pressed {
            background-color: #c8d8ec;
        }
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
            padding: 3px 5px;
            border: 1px solid #c0c0c0;
            border-radius: 3px;
            background-color: white;
        }
        QTabWidget::pane {
            border: 1px solid #c0c0c0;
        }
        QTabBar::tab {
            padding: 6px 16px;
            font-size: 13px;
        }
        QTabBar::tab:selected {
            font-weight: bold;
            color: #333366;
        }
        QListWidget {
            border: 1px solid #c0c0c0;
            border-radius: 3px;
            font-family: monospace;
            font-size: 11px;
        }
        QStatusBar {
            color: #444444;
            font-size: 11px;
        }
    """)
    window = NMRToolsApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
