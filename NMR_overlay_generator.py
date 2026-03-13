#!/usr/bin/env python

import sys
import os
import json
import nmrglue as ng
import numpy as np
import matplotlib.patches as mpatches
from PyQt5 import QtWidgets, QtGui, QtCore
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

class ExportDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Image Settings")
        self.setModal(True)
        self.resize(400, 250)
        layout = QtWidgets.QFormLayout(self)
        
        # File format selection
        self.format_combo = QtWidgets.QComboBox()
        formats = ["PNG (*.png)", "JPEG (*.jpg)", "PDF (*.pdf)", "SVG (*.svg)", "TIFF (*.tiff)", "EPS (*.eps)"]
        self.format_combo.addItems(formats)
        layout.addRow("File Format:", self.format_combo)
        
        # DPI slider and spinbox
        dpi_widget = QtWidgets.QWidget()
        dpi_layout = QtWidgets.QHBoxLayout(dpi_widget)
        self.dpi_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.dpi_slider.setRange(72, 1200)
        self.dpi_slider.setValue(300)
        self.dpi_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.dpi_slider.setTickInterval(100)
        self.dpi_slider.valueChanged.connect(self.update_dpi_spin)
        self.dpi_spin = QtWidgets.QSpinBox()
        self.dpi_spin.setRange(72, 1200)
        self.dpi_spin.setValue(300)
        self.dpi_spin.valueChanged.connect(self.update_dpi_slider)
        dpi_layout.addWidget(self.dpi_slider, 2)
        dpi_layout.addWidget(self.dpi_spin, 1)
        layout.addRow("Resolution (DPI):", dpi_widget)
        
        # Transparent background
        self.transparent_cb = QtWidgets.QCheckBox("Transparent Background")
        self.transparent_cb.setChecked(True)
        layout.addRow(self.transparent_cb)
        
        # Buttons
        button_layout = QtWidgets.QHBoxLayout()
        self.save_btn = QtWidgets.QPushButton("Save Image...")
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.save_btn.clicked.connect(self.save_image)
        self.cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(self.save_btn)
        button_layout.addWidget(self.cancel_btn)
        layout.addRow(button_layout)

    def update_dpi_spin(self, value):
        self.dpi_spin.blockSignals(True)
        self.dpi_spin.setValue(value)
        self.dpi_spin.blockSignals(False)

    def update_dpi_slider(self, value):
        self.dpi_slider.blockSignals(True)
        self.dpi_slider.setValue(value)
        self.dpi_slider.blockSignals(False)

    def save_image(self):
        format_text = self.format_combo.currentText()
        if "PNG" in format_text:
            filter_str = "PNG files (*.png)"
            default_name = "nmr_overlay.png"
        elif "JPEG" in format_text:
            filter_str = "JPEG files (*.jpg)"
            default_name = "nmr_overlay.jpg"
        elif "PDF" in format_text:
            filter_str = "PDF files (*.pdf)"
            default_name = "nmr_overlay.pdf"
        elif "SVG" in format_text:
            filter_str = "SVG files (*.svg)"
            default_name = "nmr_overlay.svg"
        elif "TIFF" in format_text:
            filter_str = "TIFF files (*.tiff)"
            default_name = "nmr_overlay.tiff"
        elif "EPS" in format_text:
            filter_str = "EPS files (*.eps)"
            default_name = "nmr_overlay.eps"
        else:
            filter_str = "All files (*.*)"
            default_name = "nmr_overlay.png"
        
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Image", default_name, filter_str)
        
        if filename:
            self.filename = filename
            self.dpi = self.dpi_slider.value()
            self.transparent = self.transparent_cb.isChecked()
            self.accept()


class SpectrumControlWidget(QtWidgets.QFrame):
    """Individual spectrum control with reorder buttons and expandable contour options."""
    def __init__(self, spectrum, parent_gui):
        super().__init__()
        self.spectrum = spectrum
        self.parent_gui = parent_gui
        self.setFrameStyle(QtWidgets.QFrame.Box)
        self.init_ui()

    def init_ui(self):
        main_layout = QtWidgets.QVBoxLayout(self)
        
        # Top row: file name, color, label, flip, transparency, move buttons, contour options, remove
        top_row = QtWidgets.QHBoxLayout()
        
        # File name label
        filename = os.path.basename(self.spectrum['file'])
        self.name_label = QtWidgets.QLabel(filename)
        self.name_label.setToolTip(self.spectrum['file'])
        self.name_label.setMaximumWidth(120)
        top_row.addWidget(self.name_label, 2)
        
        # Color picker button
        self.color_btn = QtWidgets.QPushButton()
        self.color_btn.setMaximumWidth(30)
        self.color_btn.setMaximumHeight(30)
        self.color_btn.setStyleSheet(f"background-color: {self.spectrum['color'].name()}")
        self.color_btn.clicked.connect(self.pick_color)
        top_row.addWidget(self.color_btn)
        
        # Legend label input
        self.label_edit = QtWidgets.QLineEdit()
        self.label_edit.setPlaceholderText("Legend label")
        self.label_edit.setText(self.spectrum.get('label', ''))
        self.label_edit.setMaximumWidth(100)
        self.label_edit.textChanged.connect(self.update_label)
        top_row.addWidget(self.label_edit, 1)
        
        # Flip checkbox
        self.flip_cb = QtWidgets.QCheckBox("Flip")
        self.flip_cb.setChecked(self.spectrum['flip'])
        self.flip_cb.stateChanged.connect(self.flip_changed)
        top_row.addWidget(self.flip_cb)
        
        # Transparency slider
        transparency_label = QtWidgets.QLabel("α:")
        transparency_label.setToolTip("Transparency (alpha)")
        transparency_label.setMaximumWidth(15)
        top_row.addWidget(transparency_label)
        
        self.transparency_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.transparency_slider.setRange(0, 100)
        self.transparency_slider.setValue(int(self.spectrum.get('alpha', 1.0) * 100))
        self.transparency_slider.setMaximumWidth(80)
        self.transparency_slider.setToolTip("Transparency: 0% (transparent) to 100% (opaque)")
        self.transparency_slider.valueChanged.connect(self.transparency_changed)
        top_row.addWidget(self.transparency_slider)
        
        # Move up button
        self.up_btn = QtWidgets.QPushButton("↑")
        self.up_btn.setMaximumWidth(30)
        self.up_btn.setToolTip("Move spectrum up in order")
        self.up_btn.clicked.connect(self.move_up)
        top_row.addWidget(self.up_btn)
        
        # Move down button
        self.down_btn = QtWidgets.QPushButton("↓")
        self.down_btn.setMaximumWidth(30)
        self.down_btn.setToolTip("Move spectrum down in order")
        self.down_btn.clicked.connect(self.move_down)
        top_row.addWidget(self.down_btn)
        
        # Contour Options toggle button
        self.contour_toggle_btn = QtWidgets.QPushButton("Contour Options ▶")
        self.contour_toggle_btn.setMaximumWidth(120)
        self.contour_toggle_btn.setCheckable(True)
        self.contour_toggle_btn.setChecked(False)
        self.contour_toggle_btn.clicked.connect(self.toggle_contour_options)
        top_row.addWidget(self.contour_toggle_btn)
        
        # Remove button
        self.remove_btn = QtWidgets.QPushButton("✕")
        self.remove_btn.setMaximumWidth(30)
        self.remove_btn.setStyleSheet("color: red")
        self.remove_btn.clicked.connect(self.remove_spectrum)
        top_row.addWidget(self.remove_btn)
        
        main_layout.addLayout(top_row)
        
        # Expandable contour options (hidden by default)
        self.contour_options = QtWidgets.QWidget()
        contour_layout = QtWidgets.QFormLayout(self.contour_options)
        
        # Individual contour start level
        self.contour_start_spin = QtWidgets.QDoubleSpinBox()
        self.contour_start_spin.setRange(1, 1e15)
        self.contour_start_spin.setDecimals(0)
        self.contour_start_spin.setValue(self.spectrum.get('contour_start', 10000000))
        self.contour_start_spin.setSingleStep(1000000)
        self.contour_start_spin.valueChanged.connect(self.contour_changed)
        contour_layout.addRow("Start Level:", self.contour_start_spin)
        
        # Individual contour number
        self.contour_num_spin = QtWidgets.QSpinBox()
        self.contour_num_spin.setRange(1, 50)
        self.contour_num_spin.setValue(self.spectrum.get('contour_num', 20))
        self.contour_num_spin.valueChanged.connect(self.contour_changed)
        contour_layout.addRow("Number:", self.contour_num_spin)
        
        # Individual contour factor
        self.contour_factor_spin = QtWidgets.QDoubleSpinBox()
        self.contour_factor_spin.setRange(1.1, 3.0)
        self.contour_factor_spin.setDecimals(2)
        self.contour_factor_spin.setSingleStep(0.1)
        self.contour_factor_spin.setValue(self.spectrum.get('contour_factor', 1.8))
        self.contour_factor_spin.valueChanged.connect(self.contour_changed)
        contour_layout.addRow("Factor:", self.contour_factor_spin)
        
        # Use global settings checkbox
        self.use_global_cb = QtWidgets.QCheckBox("Use Global Settings")
        self.use_global_cb.setChecked(self.spectrum.get('use_global', True))
        self.use_global_cb.stateChanged.connect(self.use_global_changed)
        contour_layout.addRow("", self.use_global_cb)
        
        main_layout.addWidget(self.contour_options)
        self.contour_options.setVisible(False)
        self.update_controls_enabled()

    def update_label(self):
        self.spectrum['label'] = self.label_edit.text()
        self.parent_gui.update_plot()

    def pick_color(self):
        color = QtWidgets.QColorDialog.getColor(self.spectrum['color'], self)
        if color.isValid():
            self.spectrum['color'] = color
            self.color_btn.setStyleSheet(f"background-color: {color.name()}")
            self.parent_gui.update_plot()

    def flip_changed(self, state):
        self.spectrum['flip'] = (state == QtCore.Qt.Checked)
        self.parent_gui.update_plot()
    
    def transparency_changed(self, value):
        self.spectrum['alpha'] = value / 100.0
        self.parent_gui.update_plot()

    def move_up(self):
        idx = self.parent_gui.spectra.index(self.spectrum)
        if idx > 0:
            self.parent_gui.spectra[idx], self.parent_gui.spectra[idx-1] = \
                self.parent_gui.spectra[idx-1], self.parent_gui.spectra[idx]
            self.parent_gui.refresh_spectra_controls()
            self.parent_gui.update_plot()

    def move_down(self):
        idx = self.parent_gui.spectra.index(self.spectrum)
        if idx < len(self.parent_gui.spectra) - 1:
            self.parent_gui.spectra[idx], self.parent_gui.spectra[idx+1] = \
                self.parent_gui.spectra[idx+1], self.parent_gui.spectra[idx]
            self.parent_gui.refresh_spectra_controls()
            self.parent_gui.update_plot()

    def toggle_contour_options(self):
        visible = self.contour_toggle_btn.isChecked()
        self.contour_options.setVisible(visible)
        self.contour_toggle_btn.setText("Contour Options ▼" if visible else "Contour Options ▶")

    def contour_changed(self):
        self.spectrum['contour_start'] = self.contour_start_spin.value()
        self.spectrum['contour_num'] = self.contour_num_spin.value()
        self.spectrum['contour_factor'] = self.contour_factor_spin.value()
        self.parent_gui.update_plot()

    def use_global_changed(self, state):
        self.spectrum['use_global'] = (state == QtCore.Qt.Checked)
        self.update_controls_enabled()
        self.parent_gui.update_plot()

    def update_controls_enabled(self):
        enabled = not self.spectrum.get('use_global', True)
        self.contour_start_spin.setEnabled(enabled)
        self.contour_num_spin.setEnabled(enabled)
        self.contour_factor_spin.setEnabled(enabled)

    def remove_spectrum(self):
        reply = QtWidgets.QMessageBox.question(
            self, 'Remove Spectrum',
            f'Remove {os.path.basename(self.spectrum["file"])}?',
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        if reply == QtWidgets.QMessageBox.Yes:
            self.parent_gui.spectra.remove(self.spectrum)
            self.parent_gui.refresh_spectra_controls()
            self.parent_gui.update_plot()


class CollapsibleBox(QtWidgets.QWidget):
    """A collapsible box widget that can expand/collapse its content."""
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        
        self.toggle_button = QtWidgets.QToolButton()
        self.toggle_button.setStyleSheet("QToolButton { border: none; }")
        self.toggle_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(QtCore.Qt.RightArrow)
        self.toggle_button.setText(title)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(False)
        self.toggle_button.clicked.connect(self.on_pressed)
        
        self.content_area = QtWidgets.QWidget()
        self.content_area.setVisible(False)
        
        lay = QtWidgets.QVBoxLayout(self)
        lay.setSpacing(0)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toggle_button)
        lay.addWidget(self.content_area)

    def on_pressed(self):
        checked = self.toggle_button.isChecked()
        self.toggle_button.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        self.content_area.setVisible(checked)

    def setContentLayout(self, layout):
        self.content_area.setLayout(layout)


class NMROverlayApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NMR Overlay Generator")
        self.setGeometry(100, 100, 1500, 1000)
        self.spectra = []
        
        # Initialize axis customization parameters
        self.major_tick_freq_x = 1.0
        self.minor_tick_freq_x = 0.5
        self.major_tick_freq_y = 5.0
        self.minor_tick_freq_y = 2.5
        self.axis_label_fontsize = 16
        self.axis_tick_thickness = 1.0
        self.axis_line_thickness = 1.0
        
        # New parameters for axis titles and tick font sizes
        self.x_axis_title = '¹H Chemical Shift (ppm)'
        self.y_axis_title = r'$^{15}\mathrm{N}$ Chemical Shift (ppm)'
        self.major_tick_fontsize_x = 14
        self.minor_tick_fontsize_x = 10
        self.major_tick_fontsize_y = 14
        self.minor_tick_fontsize_y = 10
        
        self.init_ui()

    def init_ui(self):
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QHBoxLayout(central_widget)
        
        # Control panel with scroll area
        control_scroll = QtWidgets.QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        control_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        
        control_panel = QtWidgets.QWidget()
        control_layout = QtWidgets.QVBoxLayout(control_panel)
        
        # File loading buttons
        self.load_button = QtWidgets.QPushButton("Load .ft2 Files")
        self.load_button.clicked.connect(self.load_files)
        control_layout.addWidget(self.load_button)
        
        self.clear_button = QtWidgets.QPushButton("Clear All Spectra")
        self.clear_button.clicked.connect(self.clear_spectra)
        control_layout.addWidget(self.clear_button)
        
        # Spectra list (scrollable) - takes remaining space
        spectra_group = QtWidgets.QGroupBox("Loaded Spectra")
        spectra_layout = QtWidgets.QVBoxLayout(spectra_group)
        self.spectra_scroll = QtWidgets.QScrollArea()
        self.spectra_scroll.setWidgetResizable(True)
        self.spectra_scroll.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.spectra_widget = QtWidgets.QWidget()
        self.spectra_layout = QtWidgets.QVBoxLayout(self.spectra_widget)
        self.spectra_scroll.setWidget(self.spectra_widget)
        spectra_layout.addWidget(self.spectra_scroll)
        control_layout.addWidget(spectra_group, 1)  # Stretch factor of 1
        
        # Global contour parameters (collapsible, collapsed by default)
        contour_collapsible = CollapsibleBox("Global Contour Parameters")
        contour_layout = QtWidgets.QFormLayout()
        
        self.contour_start_spin = QtWidgets.QDoubleSpinBox()
        self.contour_start_spin.setRange(1, 1e15)
        self.contour_start_spin.setDecimals(0)
        self.contour_start_spin.setValue(10000000)
        self.contour_start_spin.setSingleStep(1000000)
        self.contour_start_spin.valueChanged.connect(self.update_plot)
        contour_layout.addRow("Start Level:", self.contour_start_spin)
        
        self.contour_num_spin = QtWidgets.QSpinBox()
        self.contour_num_spin.setRange(1, 50)
        self.contour_num_spin.setValue(20)
        self.contour_num_spin.valueChanged.connect(self.update_plot)
        contour_layout.addRow("Number:", self.contour_num_spin)
        
        # Global contour factor with original slider
        factor_widget = QtWidgets.QWidget()
        factor_layout = QtWidgets.QHBoxLayout(factor_widget)
        self.contour_factor_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.contour_factor_slider.setRange(11, 30)  # 1.1 to 3.0
        self.contour_factor_slider.setValue(18)  # 1.8
        self.contour_factor_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.contour_factor_slider.setTickInterval(5)
        self.contour_factor_slider.valueChanged.connect(self.update_contour_factor)
        self.contour_factor_spin = QtWidgets.QDoubleSpinBox()
        self.contour_factor_spin.setRange(1.1, 3.0)
        self.contour_factor_spin.setDecimals(2)
        self.contour_factor_spin.setSingleStep(0.1)
        self.contour_factor_spin.setValue(1.8)
        self.contour_factor_spin.valueChanged.connect(self.update_contour_factor_from_spin)
        factor_layout.addWidget(self.contour_factor_slider, 2)
        factor_layout.addWidget(self.contour_factor_spin, 1)
        contour_layout.addRow("Factor:", factor_widget)
        
        contour_collapsible.setContentLayout(contour_layout)
        control_layout.addWidget(contour_collapsible)
        
        # Legend options (collapsible, collapsed by default)
        legend_collapsible = CollapsibleBox("Legend Options")
        legend_layout = QtWidgets.QFormLayout()
        
        self.legend_checkbox = QtWidgets.QCheckBox("Show Legend")
        self.legend_checkbox.setChecked(False)
        self.legend_checkbox.stateChanged.connect(self.update_plot)
        legend_layout.addRow(self.legend_checkbox)
        
        self.legend_location_combo = QtWidgets.QComboBox()
        legend_locations = ['best', 'upper right', 'upper left', 'lower left', 'lower right',
                          'right', 'center left', 'center right', 'lower center', 'upper center', 'center']
        self.legend_location_combo.addItems(legend_locations)
        self.legend_location_combo.setCurrentText('best')
        self.legend_location_combo.currentTextChanged.connect(self.update_plot)
        legend_layout.addRow("Location:", self.legend_location_combo)
        
        self.legend_fontsize_spin = QtWidgets.QSpinBox()
        self.legend_fontsize_spin.setRange(6, 30)
        self.legend_fontsize_spin.setValue(12)
        self.legend_fontsize_spin.valueChanged.connect(self.update_plot)
        legend_layout.addRow("Font Size:", self.legend_fontsize_spin)
        
        self.legend_frame_cb = QtWidgets.QCheckBox("Show Frame")
        self.legend_frame_cb.setChecked(True)
        self.legend_frame_cb.stateChanged.connect(self.update_plot)
        legend_layout.addRow(self.legend_frame_cb)
        
        legend_collapsible.setContentLayout(legend_layout)
        control_layout.addWidget(legend_collapsible)
        
        # Axis Customization (collapsible, collapsed by default)
        axis_collapsible = CollapsibleBox("Axis Customization")
        axis_main_layout = QtWidgets.QVBoxLayout()
        
        # Axis titles section
        titles_layout = QtWidgets.QFormLayout()
        
        self.x_axis_title_edit = QtWidgets.QLineEdit()
        self.x_axis_title_edit.setText(self.x_axis_title)
        self.x_axis_title_edit.textChanged.connect(self.set_x_axis_title)
        self.x_axis_title_edit.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        titles_layout.addRow("X-Axis Title:", self.x_axis_title_edit)
        
        self.y_axis_title_edit = QtWidgets.QLineEdit()
        self.y_axis_title_edit.setText(self.y_axis_title)
        self.y_axis_title_edit.textChanged.connect(self.set_y_axis_title)
        self.y_axis_title_edit.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        titles_layout.addRow("Y-Axis Title:", self.y_axis_title_edit)
        
        axis_main_layout.addLayout(titles_layout)
        
        # Create two-column layout for tick controls
        tick_layout = QtWidgets.QHBoxLayout()
        
        # Left column - X-axis controls
        x_axis_layout = QtWidgets.QFormLayout()
        x_axis_group = QtWidgets.QGroupBox("X-Axis")
        x_axis_group.setLayout(x_axis_layout)
        
        self.major_tick_x_spin = QtWidgets.QDoubleSpinBox()
        self.major_tick_x_spin.setRange(0.1, 10.0)
        self.major_tick_x_spin.setDecimals(1)
        self.major_tick_x_spin.setSingleStep(0.5)
        self.major_tick_x_spin.setValue(self.major_tick_freq_x)
        self.major_tick_x_spin.valueChanged.connect(self.set_major_tick_freq_x)
        x_axis_layout.addRow("Major Tick Interval:", self.major_tick_x_spin)
        
        self.minor_tick_x_spin = QtWidgets.QDoubleSpinBox()
        self.minor_tick_x_spin.setRange(0.1, 5.0)
        self.minor_tick_x_spin.setDecimals(1)
        self.minor_tick_x_spin.setSingleStep(0.1)
        self.minor_tick_x_spin.setValue(self.minor_tick_freq_x)
        self.minor_tick_x_spin.valueChanged.connect(self.set_minor_tick_freq_x)
        x_axis_layout.addRow("Minor Tick Interval:", self.minor_tick_x_spin)
        
        self.major_tick_fontsize_x_spin = QtWidgets.QSpinBox()
        self.major_tick_fontsize_x_spin.setRange(6, 30)
        self.major_tick_fontsize_x_spin.setValue(self.major_tick_fontsize_x)
        self.major_tick_fontsize_x_spin.valueChanged.connect(self.set_major_tick_fontsize_x)
        x_axis_layout.addRow("Major Tick Font Size:", self.major_tick_fontsize_x_spin)
        
        self.minor_tick_fontsize_x_spin = QtWidgets.QSpinBox()
        self.minor_tick_fontsize_x_spin.setRange(6, 30)
        self.minor_tick_fontsize_x_spin.setValue(self.minor_tick_fontsize_x)
        self.minor_tick_fontsize_x_spin.valueChanged.connect(self.set_minor_tick_fontsize_x)
        x_axis_layout.addRow("Minor Tick Font Size:", self.minor_tick_fontsize_x_spin)
        
        # Right column - Y-axis controls
        y_axis_layout = QtWidgets.QFormLayout()
        y_axis_group = QtWidgets.QGroupBox("Y-Axis")
        y_axis_group.setLayout(y_axis_layout)
        
        self.major_tick_y_spin = QtWidgets.QDoubleSpinBox()
        self.major_tick_y_spin.setRange(0.1, 50.0)
        self.major_tick_y_spin.setDecimals(1)
        self.major_tick_y_spin.setSingleStep(1.0)
        self.major_tick_y_spin.setValue(self.major_tick_freq_y)
        self.major_tick_y_spin.valueChanged.connect(self.set_major_tick_freq_y)
        y_axis_layout.addRow("Major Tick Interval:", self.major_tick_y_spin)
        
        self.minor_tick_y_spin = QtWidgets.QDoubleSpinBox()
        self.minor_tick_y_spin.setRange(0.1, 25.0)
        self.minor_tick_y_spin.setDecimals(1)
        self.minor_tick_y_spin.setSingleStep(0.5)
        self.minor_tick_y_spin.setValue(self.minor_tick_freq_y)
        self.minor_tick_y_spin.valueChanged.connect(self.set_minor_tick_freq_y)
        y_axis_layout.addRow("Minor Tick Interval:", self.minor_tick_y_spin)
        
        self.major_tick_fontsize_y_spin = QtWidgets.QSpinBox()
        self.major_tick_fontsize_y_spin.setRange(6, 30)
        self.major_tick_fontsize_y_spin.setValue(self.major_tick_fontsize_y)
        self.major_tick_fontsize_y_spin.valueChanged.connect(self.set_major_tick_fontsize_y)
        y_axis_layout.addRow("Major Tick Font Size:", self.major_tick_fontsize_y_spin)
        
        self.minor_tick_fontsize_y_spin = QtWidgets.QSpinBox()
        self.minor_tick_fontsize_y_spin.setRange(6, 30)
        self.minor_tick_fontsize_y_spin.setValue(self.minor_tick_fontsize_y)
        self.minor_tick_fontsize_y_spin.valueChanged.connect(self.set_minor_tick_fontsize_y)
        y_axis_layout.addRow("Minor Tick Font Size:", self.minor_tick_fontsize_y_spin)
        
        tick_layout.addWidget(x_axis_group)
        tick_layout.addWidget(y_axis_group)
        axis_main_layout.addLayout(tick_layout)
        
        # Common axis controls below in single column
        common_layout = QtWidgets.QFormLayout()
        
        self.axis_label_fontsize_spin = QtWidgets.QSpinBox()
        self.axis_label_fontsize_spin.setRange(8, 36)
        self.axis_label_fontsize_spin.setValue(self.axis_label_fontsize)
        self.axis_label_fontsize_spin.valueChanged.connect(self.set_axis_label_fontsize)
        common_layout.addRow("Axis Label Font Size:", self.axis_label_fontsize_spin)
        
        self.axis_tick_thickness_spin = QtWidgets.QDoubleSpinBox()
        self.axis_tick_thickness_spin.setRange(0.1, 5.0)
        self.axis_tick_thickness_spin.setDecimals(1)
        self.axis_tick_thickness_spin.setSingleStep(0.1)
        self.axis_tick_thickness_spin.setValue(self.axis_tick_thickness)
        self.axis_tick_thickness_spin.valueChanged.connect(self.set_axis_tick_thickness)
        common_layout.addRow("Tick Thickness:", self.axis_tick_thickness_spin)
        
        self.axis_line_thickness_spin = QtWidgets.QDoubleSpinBox()
        self.axis_line_thickness_spin.setRange(0.1, 5.0)
        self.axis_line_thickness_spin.setDecimals(1)
        self.axis_line_thickness_spin.setSingleStep(0.1)
        self.axis_line_thickness_spin.setValue(self.axis_line_thickness)
        self.axis_line_thickness_spin.valueChanged.connect(self.set_axis_line_thickness)
        common_layout.addRow("Frame Thickness:", self.axis_line_thickness_spin)
        
        axis_main_layout.addLayout(common_layout)
        axis_collapsible.setContentLayout(axis_main_layout)
        control_layout.addWidget(axis_collapsible)
        
        # Export button (opens export dialog)
        self.export_button = QtWidgets.QPushButton("Export Image...")
        self.export_button.clicked.connect(self.open_export_dialog)
        control_layout.addWidget(self.export_button)
        
        # Save/Load settings buttons
        settings_layout = QtWidgets.QHBoxLayout()
        self.save_settings_button = QtWidgets.QPushButton("Save Settings")
        self.save_settings_button.clicked.connect(self.save_settings)
        self.load_settings_button = QtWidgets.QPushButton("Load Settings")
        self.load_settings_button.clicked.connect(self.load_settings)
        settings_layout.addWidget(self.save_settings_button)
        settings_layout.addWidget(self.load_settings_button)
        control_layout.addLayout(settings_layout)
        
        control_scroll.setWidget(control_panel)
        
        # Right plot area - canvas with size grip for resizing
        plot_widget = QtWidgets.QWidget()
        plot_layout = QtWidgets.QVBoxLayout(plot_widget)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        
        self.figure = Figure(figsize=(10, 10))
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        
        plot_layout.addWidget(self.canvas)
        
        # Add size grip for resizing
        size_grip = QtWidgets.QSizeGrip(plot_widget)
        size_grip_layout = QtWidgets.QHBoxLayout()
        size_grip_layout.addStretch()
        size_grip_layout.addWidget(size_grip)
        plot_layout.addLayout(size_grip_layout)
        
        main_layout.addWidget(control_scroll, 1)
        main_layout.addWidget(plot_widget, 2)

    def open_export_dialog(self):
        dialog = ExportDialog(self)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            self.save_image_with_settings(dialog.filename, dialog.dpi, dialog.transparent)

    def save_image_with_settings(self, filename, dpi, transparent):
        ext = os.path.splitext(filename)[1].lower()
        format_map = {
            '.png': 'png', '.jpg': 'jpg', '.jpeg': 'jpg', '.pdf': 'pdf',
            '.svg': 'svg', '.tiff': 'tiff', '.tif': 'tiff', '.eps': 'eps'
        }
        
        format_type = format_map.get(ext, 'png')
        
        if format_type in ['jpg', 'jpeg']:
            transparent = False
        
        save_kwargs = {
            'format': format_type,
            'bbox_inches': 'tight',
            'pad_inches': 0.1
        }
        
        if dpi is not None and format_type != 'svg':
            save_kwargs['dpi'] = dpi
        
        if transparent and format_type in ['png', 'pdf', 'svg', 'eps']:
            save_kwargs['transparent'] = True
        elif format_type in ['jpg', 'jpeg']:
            save_kwargs['facecolor'] = 'white'
        
        try:
            self.figure.savefig(filename, **save_kwargs)
            details = f"Format: {format_type.upper()}\n"
            if dpi and format_type != 'svg':
                details += f"Resolution: {dpi} DPI\n"
            details += f"Transparent: {'Yes' if transparent and format_type not in ['jpg', 'jpeg'] else 'No'}"
            
            QtWidgets.QMessageBox.information(
                self, "Export Successful",
                f"Image exported successfully!\n\nFile: {filename}\n{details}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "Export Error", f"Failed to save image:\n{str(e)}")

    def set_x_axis_title(self, text):
        self.x_axis_title = text
        self.update_plot()

    def set_y_axis_title(self, text):
        self.y_axis_title = text
        self.update_plot()

    def set_major_tick_freq_x(self, value):
        self.major_tick_freq_x = value
        self.update_plot()

    def set_minor_tick_freq_x(self, value):
        self.minor_tick_freq_x = value
        self.update_plot()

    def set_major_tick_freq_y(self, value):
        self.major_tick_freq_y = value
        self.update_plot()

    def set_minor_tick_freq_y(self, value):
        self.minor_tick_freq_y = value
        self.update_plot()

    def set_axis_label_fontsize(self, value):
        self.axis_label_fontsize = value
        self.update_plot()

    def set_axis_tick_thickness(self, value):
        self.axis_tick_thickness = value
        self.update_plot()

    def set_axis_line_thickness(self, value):
        self.axis_line_thickness = value
        self.update_plot()

    def set_major_tick_fontsize_x(self, value):
        self.major_tick_fontsize_x = value
        self.update_plot()

    def set_minor_tick_fontsize_x(self, value):
        self.minor_tick_fontsize_x = value
        self.update_plot()

    def set_major_tick_fontsize_y(self, value):
        self.major_tick_fontsize_y = value
        self.update_plot()

    def set_minor_tick_fontsize_y(self, value):
        self.minor_tick_fontsize_y = value
        self.update_plot()

    def load_files(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Select .ft2 files", "", "NMR FT2 Files (*.ft2)")
        
        default_colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
        
        for file_path in files:
            try:
                dic, data = ng.pipe.read(file_path)
                color_index = len(self.spectra) % len(default_colors)
                spectrum = {
                    'file': file_path,
                    'dic': dic,
                    'data': data,
                    'color': QtGui.QColor(default_colors[color_index]),
                    'flip': False,
                    'use_global': True,
                    'contour_start': 10000000,
                    'contour_num': 20,
                    'contour_factor': 1.8,
                    'label': '',
                    'alpha': 1.0  # Default to fully opaque
                }
                self.spectra.append(spectrum)
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self, "Load Error", f"Failed to read {file_path}:\n{str(e)}")
        
        self.refresh_spectra_controls()
        self.update_plot()

    def refresh_spectra_controls(self):
        for i in reversed(range(self.spectra_layout.count())):
            item = self.spectra_layout.itemAt(i)
            if item and item.widget():
                item.widget().deleteLater()
        
        for spectrum in self.spectra:
            control_widget = SpectrumControlWidget(spectrum, self)
            self.spectra_layout.addWidget(control_widget)

    def clear_spectra(self):
        self.spectra.clear()
        self.refresh_spectra_controls()
        self.update_plot()

    def update_contour_factor(self, value):
        factor = value / 10.0
        self.contour_factor_spin.blockSignals(True)
        self.contour_factor_spin.setValue(factor)
        self.contour_factor_spin.blockSignals(False)
        self.update_plot()

    def update_contour_factor_from_spin(self, value):
        slider_value = int(value * 10)
        self.contour_factor_slider.blockSignals(True)
        self.contour_factor_slider.setValue(slider_value)
        self.contour_factor_slider.blockSignals(False)
        self.update_plot()

    def update_plot(self):
        self.ax.clear()
        
        if not self.spectra:
            self.canvas.draw()
            return
        
        extent = (10, 6, 135, 100)
        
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
            color = spectrum['color'].name()
            alpha = spectrum.get('alpha', 1.0)
            
            self.ax.contour(data, levels, colors=color, extent=extent, alpha=alpha)
        
        # Apply separate X and Y axis customizations
        self.ax.xaxis.set_major_locator(plt.MultipleLocator(self.major_tick_freq_x))
        self.ax.xaxis.set_minor_locator(plt.MultipleLocator(self.minor_tick_freq_x))
        self.ax.yaxis.set_major_locator(plt.MultipleLocator(self.major_tick_freq_y))
        self.ax.yaxis.set_minor_locator(plt.MultipleLocator(self.minor_tick_freq_y))
        
        # Set tick parameters with individual font sizes
        self.ax.tick_params(axis='x', which='major', width=self.axis_tick_thickness,
                          labelsize=self.major_tick_fontsize_x)
        self.ax.tick_params(axis='x', which='minor', width=max(self.axis_tick_thickness/2, 0.1),
                          labelsize=self.minor_tick_fontsize_x)
        self.ax.tick_params(axis='y', which='major', width=self.axis_tick_thickness,
                          labelsize=self.major_tick_fontsize_y)
        self.ax.tick_params(axis='y', which='minor', width=max(self.axis_tick_thickness/2, 0.1),
                          labelsize=self.minor_tick_fontsize_y)
        
        for spine in self.ax.spines.values():
            spine.set_linewidth(self.axis_line_thickness)
        
        if self.legend_checkbox.isChecked() and self.spectra:
            handles = []
            labels = []
            for spectrum in self.spectra:
                color = spectrum['color'].name()
                label = spectrum.get('label', '').strip() or os.path.splitext(os.path.basename(spectrum['file']))[0]
                alpha = spectrum.get('alpha', 1.0)
                patch = mpatches.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor='black', linewidth=0.5, alpha=alpha)
                handles.append(patch)
                labels.append(label)
            
            legend = self.ax.legend(
                handles=handles,
                labels=labels,
                loc=self.legend_location_combo.currentText(),
                fontsize=self.legend_fontsize_spin.value(),
                frameon=self.legend_frame_cb.isChecked(),
                handlelength=1.5,
                handletextpad=0.5,
                columnspacing=0.5
            )
            legend.set_draggable(True)
        
        self.ax.set_xlim(10, 6)
        self.ax.set_ylim(135, 100)
        self.ax.tick_params(axis='x', which='major', pad=7)
        self.ax.tick_params(axis='y', which='major', pad=5)
        
        # Set custom axis titles
        self.ax.set_xlabel(self.x_axis_title, fontsize=self.axis_label_fontsize, fontname='Helvetica')
        self.ax.set_ylabel(self.y_axis_title, fontsize=self.axis_label_fontsize, fontname='Helvetica')
        
        self.figure.tight_layout()
        self.canvas.draw()

    def save_settings(self):
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Settings", "", "JSON files (*.json)")
        
        if filename:
            settings = {
                'global_contour_start': self.contour_start_spin.value(),
                'global_contour_num': self.contour_num_spin.value(),
                'global_contour_factor': self.contour_factor_spin.value(),
                'legend_enabled': self.legend_checkbox.isChecked(),
                'legend_location': self.legend_location_combo.currentText(),
                'legend_fontsize': self.legend_fontsize_spin.value(),
                'legend_frame': self.legend_frame_cb.isChecked(),
                'major_tick_freq_x': self.major_tick_freq_x,
                'minor_tick_freq_x': self.minor_tick_freq_x,
                'major_tick_freq_y': self.major_tick_freq_y,
                'minor_tick_freq_y': self.minor_tick_freq_y,
                'axis_label_fontsize': self.axis_label_fontsize,
                'axis_tick_thickness': self.axis_tick_thickness,
                'axis_line_thickness': self.axis_line_thickness,
                'x_axis_title': self.x_axis_title,
                'y_axis_title': self.y_axis_title,
                'major_tick_fontsize_x': self.major_tick_fontsize_x,
                'minor_tick_fontsize_x': self.minor_tick_fontsize_x,
                'major_tick_fontsize_y': self.major_tick_fontsize_y,
                'minor_tick_fontsize_y': self.minor_tick_fontsize_y,
                'spectra': []
            }
            
            for spectrum in self.spectra:
                settings['spectra'].append({
                    'file': spectrum['file'],
                    'color': spectrum['color'].name(),
                    'flip': spectrum['flip'],
                    'use_global': spectrum.get('use_global', True),
                    'contour_start': spectrum['contour_start'],
                    'contour_num': spectrum['contour_num'],
                    'contour_factor': spectrum['contour_factor'],
                    'label': spectrum.get('label', ''),
                    'alpha': spectrum.get('alpha', 1.0)
                })
            
            with open(filename, 'w') as f:
                json.dump(settings, f, indent=2)
            
            QtWidgets.QMessageBox.information(self, "Saved", f"Settings saved as {filename}")

    def load_settings(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Settings", "", "JSON files (*.json)")
        
        if filename:
            try:
                with open(filename, 'r') as f:
                    settings = json.load(f)
                
                # Load global settings
                self.contour_start_spin.setValue(settings.get('global_contour_start', 10000000))
                self.contour_num_spin.setValue(settings.get('global_contour_num', 20))
                self.contour_factor_spin.setValue(settings.get('global_contour_factor', 1.8))
                
                # Load legend settings
                self.legend_checkbox.setChecked(settings.get('legend_enabled', False))
                self.legend_location_combo.setCurrentText(settings.get('legend_location', 'best'))
                self.legend_fontsize_spin.setValue(settings.get('legend_fontsize', 12))
                self.legend_frame_cb.setChecked(settings.get('legend_frame', True))
                
                # Load axis customization settings
                self.major_tick_freq_x = settings.get('major_tick_freq_x', 1.0)
                self.minor_tick_freq_x = settings.get('minor_tick_freq_x', 0.5)
                self.major_tick_freq_y = settings.get('major_tick_freq_y', 5.0)
                self.minor_tick_freq_y = settings.get('minor_tick_freq_y', 2.5)
                self.axis_label_fontsize = settings.get('axis_label_fontsize', 16)
                self.axis_tick_thickness = settings.get('axis_tick_thickness', 1.0)
                self.axis_line_thickness = settings.get('axis_line_thickness', 1.0)
                
                # Load axis titles and tick font sizes
                self.x_axis_title = settings.get('x_axis_title', '¹H Chemical Shift (ppm)')
                self.y_axis_title = settings.get('y_axis_title', r'$^{15}\mathrm{N}$ Chemical Shift (ppm)')
                self.major_tick_fontsize_x = settings.get('major_tick_fontsize_x', 14)
                self.minor_tick_fontsize_x = settings.get('minor_tick_fontsize_x', 10)
                self.major_tick_fontsize_y = settings.get('major_tick_fontsize_y', 14)
                self.minor_tick_fontsize_y = settings.get('minor_tick_fontsize_y', 10)
                
                # Update UI controls
                self.major_tick_x_spin.setValue(self.major_tick_freq_x)
                self.minor_tick_x_spin.setValue(self.minor_tick_freq_x)
                self.major_tick_y_spin.setValue(self.major_tick_freq_y)
                self.minor_tick_y_spin.setValue(self.minor_tick_freq_y)
                self.axis_label_fontsize_spin.setValue(self.axis_label_fontsize)
                self.axis_tick_thickness_spin.setValue(self.axis_tick_thickness)
                self.axis_line_thickness_spin.setValue(self.axis_line_thickness)
                self.x_axis_title_edit.setText(self.x_axis_title)
                self.y_axis_title_edit.setText(self.y_axis_title)
                self.major_tick_fontsize_x_spin.setValue(self.major_tick_fontsize_x)
                self.minor_tick_fontsize_x_spin.setValue(self.minor_tick_fontsize_x)
                self.major_tick_fontsize_y_spin.setValue(self.major_tick_fontsize_y)
                self.minor_tick_fontsize_y_spin.setValue(self.minor_tick_fontsize_y)
                
                # Clear and load spectra
                self.spectra.clear()
                for spec_data in settings.get('spectra', []):
                    file_path = spec_data['file']
                    if os.path.exists(file_path):
                        try:
                            dic, data = ng.pipe.read(file_path)
                            spectrum = {
                                'file': file_path,
                                'dic': dic,
                                'data': data,
                                'color': QtGui.QColor(spec_data.get('color', 'blue')),
                                'flip': spec_data.get('flip', False),
                                'use_global': spec_data.get('use_global', True),
                                'contour_start': spec_data.get('contour_start', 10000000),
                                'contour_num': spec_data.get('contour_num', 20),
                                'contour_factor': spec_data.get('contour_factor', 1.8),
                                'label': spec_data.get('label', ''),
                                'alpha': spec_data.get('alpha', 1.0)
                            }
                            self.spectra.append(spectrum)
                        except Exception as e:
                            QtWidgets.QMessageBox.warning(
                                self, "Load Error", f"Failed to load {file_path}:\n{str(e)}")
                    else:
                        QtWidgets.QMessageBox.warning(
                            self, "File Not Found", f"Cannot find file: {file_path}")
                
                self.refresh_spectra_controls()
                self.update_plot()
                
                QtWidgets.QMessageBox.information(self, "Loaded", f"Settings loaded from {filename}")
            except Exception as e:
                QtWidgets.QMessageBox.critical(
                    self, "Load Error", f"Failed to load settings:\n{str(e)}")


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = NMROverlayApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
