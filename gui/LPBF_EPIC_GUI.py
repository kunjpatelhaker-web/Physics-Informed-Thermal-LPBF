"""Professional desktop viewer for the seven-input LPBF model bundle.

Run from the repository root or the gui folder:
    python gui/LPBF_EPIC_GUI.py --device auto

Keep epic_model.py beside this file. Existing weights, scalers, coordinates and
hotspot inputs are used unchanged. The interface selects recorded conditions and
frames; both networks are evaluated at the exact observed pixel coordinates.
Dataset-partition metadata remains in the bundle and is not shown in the UI.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import sys
import traceback
import warnings

import numpy as np
import pandas as pd
import torch
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from epic_model import Predictor, Observations, CONDITIONS, field_inputs

TITLE = "Laser powder bed fusion Temperature field prediction"
ANN_COLOR = "#bd761b"
PINN_COLOR = "#087f8c"
TEXT = "#26364b"
MUTED = "#64748b"

STYLE = """
QWidget {font-family:'Segoe UI'; font-size:13px; color:#243449;}
QWidget#root {background:#f1f4f8;}
QFrame#header {background:#ffffff; border-bottom:1px solid #dfe5ed;}
QLabel#pageTitle {font-size:23px; font-weight:600; color:#182b43; background:transparent;}
QScrollArea#sidebarScroll {background:#17263b; border:none; border-radius:12px;}
QWidget#sidebar {background:#17263b;}
QWidget#sidebar QLabel {color:#d5deea; background:transparent;}
QWidget#sidebar QLabel#sectionLabel {color:#ffffff; font-size:15px; font-weight:600;}
QWidget#sidebar QLabel#controlValue {color:#88d9e0; font-size:16px; font-weight:600;}
QWidget#sidebar QLabel#smallText {color:#a0b2c9; font-size:11px;}
QWidget#sidebar QComboBox {background:#263a53; color:#f0f5fb; border:1px solid #40536b;
    border-radius:6px; padding:8px 10px; min-height:22px;}
QComboBox QAbstractItemView {background:#263a53; color:#f0f5fb; selection-background-color:#38617d;}
QSlider::groove:horizontal {height:5px; border-radius:2px; background:#ccdae7;}
QSlider::sub-page:horizontal {background:#108692; border-radius:2px;}
QSlider::handle:horizontal {background:#108692; width:15px; height:15px;
    margin:-5px 0; border-radius:7px;}
QWidget#sidebar QSlider::groove:horizontal {background:#40536b;}
QWidget#sidebar QSlider::sub-page:horizontal {background:#76c9d3;}
QWidget#sidebar QSlider::handle:horizontal {background:#9ce1e7;}
QWidget#sidebar QCheckBox {color:#d5deea; spacing:8px;}
QPushButton {background:#ffffff; color:#243449; border:1px solid #d3dce8;
    border-radius:6px; padding:8px 12px; font-weight:500;}
QPushButton:hover {background:#eef4f8; border-color:#a7b8ca;}
QPushButton:pressed {background:#e1ebf2;}
QWidget#sidebar QPushButton {background:#263a53; color:#edf4fb; border:1px solid #40536b;}
QWidget#sidebar QPushButton:hover {background:#334c69;}
QWidget#sidebar QPushButton#playButton {background:#167f8a; border-color:#167f8a; color:white;}
QWidget#sidebar QPushButton#playButton:hover {background:#1995a2;}
QFrame#card {background:white; border:1px solid #dfe5ee; border-radius:10px;}
QFrame#metricCard {background:white; border:1px solid #dfe5ee; border-radius:8px;}
QLabel#metricLabel {font-size:12px; color:#64748b; background:transparent;}
QLabel#metricValue {font-size:23px; font-weight:600; color:#22364c; background:transparent;}
QLabel#contextText {color:#64748b; font-size:12px; background:transparent;}
QCheckBox {spacing:8px; color:#4c6078;}
QToolTip {background:#22364c; color:white; border:none; padding:6px;}
QScrollBar:vertical {background:transparent; width:7px;}
QScrollBar::handle:vertical {background:#5b6f86; border-radius:3px; min-height:24px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
"""


def rasterize_pixels(coords, values):
    """Exact pixel values on a regular lattice; unobserved cells stay NaN.

    Repeated coordinates, if present, are averaged only for rendering. Error
    metrics and CSV exports retain every original observation.
    """
    coords = np.asarray(coords, dtype=float)
    steps = []
    for axis in (0, 1):
        unique = np.unique(np.round(coords[:, axis], 6))
        differences = np.diff(unique)
        steps.append(float(np.median(differences)) if len(differences)
                     else (.03398 if axis == 0 else .05195))
    dx, dy = steps
    xmin, ymin = coords.min(axis=0)
    ix = np.rint((coords[:, 0]-xmin)/dx).astype(int)
    iy = np.rint((coords[:, 1]-ymin)/dy).astype(int)
    if (np.any(np.abs(xmin+ix*dx-coords[:, 0]) > max(1e-5, dx*.01))
            or np.any(np.abs(ymin+iy*dy-coords[:, 1]) > max(1e-5, dy*.01))):
        raise ValueError("The observed coordinates are not a regular pixel lattice. Check coordinate preprocessing.")
    shape = (int(iy.max())+1, int(ix.max())+1)
    if shape[0]*shape[1] > 5_000_000:
        raise ValueError("Unexpected pixel lattice size; check coordinate units.")
    totals, counts = np.zeros(shape), np.zeros(shape)
    np.add.at(totals, (iy, ix), values)
    np.add.at(counts, (iy, ix), 1)
    image = np.full(shape, np.nan)
    np.divide(totals, counts, out=image, where=counts > 0)
    return image, QtCore.QRectF(xmin-dx/2, ymin-dy/2, shape[1]*dx, shape[0]*dy)


class App(QtWidgets.QMainWindow):
    def __init__(self, bundle, device="auto", nx=220, ny=140):
        super().__init__()
        self.bundle = Path(bundle)
        self.predictor = Predictor(self.bundle, device)
        self.obs = Observations(self.bundle)
        self.nx, self.ny = max(20, nx), max(20, ny)
        self.current = None
        self.probe = None
        self.updating = False
        self.warned_tracks = set()
        self.active_conditions = [c for c in CONDITIONS if self.obs.tracks(c)]
        if not self.active_conditions:
            raise ValueError("No recorded process conditions are available in this bundle.")
        spans = self.obs.points.groupby(["Experiment", "Frame_Key"])[["X_mm", "Y_mm"]].agg(["min", "max"])
        # Shared physical viewport size: changing a frame does not resize its
        # shape to fill the panel. The camera alone follows the observed region.
        self.common_span = [max(.1, float((spans[c]["max"]-spans[c]["min"]).max()))*1.12
                            for c in ("X_mm", "Y_mm")]
        levels = self.predictor.meta["temperature_range_C"]
        self.levels = (float(levels[0]), float(levels[1]))
        if self.levels[0] == self.levels[1]:
            self.levels = (self.levels[0]-.5, self.levels[1]+.5)
        self.setWindowTitle(TITLE)
        self.resize(1580, 940)
        self.setMinimumSize(1080, 700)
        self._build_ui()
        self._select_condition("P195_V800" if "P195_V800" in self.active_conditions else self.active_conditions[0])
        self.render_timer.stop()
        self.render()

    def _build_ui(self):
        pg.setConfigOptions(antialias=True, imageAxisOrder="row-major", background="white", foreground=TEXT)
        root = QtWidgets.QWidget(); root.setObjectName("root"); self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root); outer.setContentsMargins(0, 0, 0, 0); outer.setSpacing(0)
        header = QtWidgets.QFrame(); header.setObjectName("header")
        header_layout = QtWidgets.QHBoxLayout(header); header_layout.setContentsMargins(25, 19, 25, 19)
        self.title_label = QtWidgets.QLabel(TITLE); self.title_label.setObjectName("pageTitle")
        self.title_label.setWordWrap(True); header_layout.addWidget(self.title_label)
        outer.addWidget(header)
        body = QtWidgets.QHBoxLayout(); body.setContentsMargins(18, 18, 18, 18); body.setSpacing(18)
        outer.addLayout(body, 1)

        scroll = QtWidgets.QScrollArea(); scroll.setObjectName("sidebarScroll")
        scroll.setWidgetResizable(True); scroll.setFixedWidth(267)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar = QtWidgets.QWidget(); sidebar.setObjectName("sidebar"); scroll.setWidget(sidebar)
        controls = QtWidgets.QVBoxLayout(sidebar); controls.setContentsMargins(20, 23, 20, 20); controls.setSpacing(20)
        self._section(controls, "Process parameters")
        self.power_slider, self.power_label = self._parameter_slider(controls, "Laser power", 150, 195, 195, 45)
        self.speed_slider, self.speed_label = self._parameter_slider(controls, "Scan speed", 400, 1200, 800, 400)
        track_label = QtWidgets.QLabel("Scan line"); controls.addWidget(track_label)
        self.track_box = QtWidgets.QComboBox(); self.track_box.setMinimumHeight(37)
        controls.addWidget(self.track_box)
        self._divider(controls)
        self._section(controls, "Time")
        self.time_label = QtWidgets.QLabel("0.000 ms"); self.time_label.setObjectName("controlValue")
        controls.addWidget(self.time_label)
        self.time_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        controls.addWidget(self.time_slider)
        self.frame_label = QtWidgets.QLabel(); self.frame_label.setObjectName("smallText"); controls.addWidget(self.frame_label)
        playback = QtWidgets.QHBoxLayout(); playback.setSpacing(7)
        self.previous_button = QtWidgets.QPushButton(); self.previous_button.setFixedWidth(39)
        self.previous_button.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaSkipBackward))
        self.previous_button.setToolTip("Previous frame")
        self.play_button = QtWidgets.QPushButton("Play"); self.play_button.setObjectName("playButton")
        self.play_button.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        self.next_button = QtWidgets.QPushButton(); self.next_button.setFixedWidth(39)
        self.next_button.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaSkipForward))
        self.next_button.setToolTip("Next frame")
        for button in (self.previous_button, self.play_button, self.next_button):
            button.setMinimumHeight(37); playback.addWidget(button)
        controls.addLayout(playback)
        self._divider(controls)
        self._section(controls, "View")
        self.center_check = QtWidgets.QCheckBox("Center thermal region"); self.center_check.setChecked(True)
        self.profiles_check = QtWidgets.QCheckBox("Temperature profiles")
        self.profiles_check.setChecked(False)
        controls.addWidget(self.center_check); controls.addWidget(self.profiles_check)
        reset = QtWidgets.QPushButton("Reset view"); controls.addWidget(reset)
        controls.addStretch(1)
        export_data = QtWidgets.QPushButton("Export data"); export_figure = QtWidgets.QPushButton("Save figure")
        controls.addWidget(export_data); controls.addWidget(export_figure)
        body.addWidget(scroll)

        content = QtWidgets.QVBoxLayout(); content.setSpacing(14); body.addLayout(content, 1)
        metrics_row = QtWidgets.QHBoxLayout(); metrics_row.setSpacing(12)
        self.metric_values = {}
        for key, label, color in (("peak", "Measured peak", TEXT), ("ann", "ANN RMSE", ANN_COLOR), ("pinn", "PINN RMSE", PINN_COLOR)):
            card = QtWidgets.QFrame(); card.setObjectName("metricCard")
            card_layout = QtWidgets.QVBoxLayout(card); card_layout.setContentsMargins(17, 12, 17, 12); card_layout.setSpacing(5)
            heading = QtWidgets.QLabel(label); heading.setObjectName("metricLabel")
            value = QtWidgets.QLabel("—"); value.setObjectName("metricValue"); value.setStyleSheet(f"color:{color};")
            value.setToolTip("Current frame, evaluated at the exact measured pixel coordinates.")
            card_layout.addWidget(heading); card_layout.addWidget(value); metrics_row.addWidget(card, 1)
            self.metric_values[key] = value
        content.addLayout(metrics_row)

        self.map_card = QtWidgets.QFrame(); self.map_card.setObjectName("card")
        map_layout = QtWidgets.QVBoxLayout(self.map_card); map_layout.setContentsMargins(10, 13, 10, 8)
        self.map_canvas = pg.GraphicsLayoutWidget(); self.map_canvas.setBackground("white")
        self.map_canvas.setMinimumHeight(320); map_layout.addWidget(self.map_canvas)
        self.map_canvas.ci.layout.setContentsMargins(4, 4, 4, 4)
        self.map_canvas.ci.layout.setHorizontalSpacing(8)
        self.map_canvas.viewport().installEventFilter(self)
        content.addWidget(self.map_card, 4)
        self.maps, self.images, self.probe_markers = {}, {}, {}
        for col, (key, title, color) in enumerate((("Measured", "Measured temperature", TEXT), ("ANN", "ANN prediction", ANN_COLOR), ("PINN", "PINN prediction", PINN_COLOR))):
            plot = self.map_canvas.addPlot(row=0, col=col)
            plot.setTitle(title, color=color, size="13pt")
            self._style_plot(plot, "X", "Local Y", "mm", "mm")
            plot.setAspectLocked(True); plot.disableAutoRange()
            plot.setMenuEnabled(False); plot.hideButtons()
            image = pg.ImageItem(); plot.addItem(image)
            marker = pg.ScatterPlotItem(symbol="+", size=15, pen=pg.mkPen("#00869b", width=2))
            plot.addItem(marker, ignoreBounds=True)
            self.maps[key], self.images[key], self.probe_markers[key] = plot, image, marker
            plot.scene().sigMouseClicked.connect(lambda event, p=plot: self.map_clicked(event, p))
            self.map_canvas.ci.layout.setColumnStretchFactor(col, 1)
        cmap = pg.colormap.get("inferno", source="matplotlib")
        self.colorbar = pg.ColorBarItem(values=self.levels, colorMap=cmap, label="Temperature (°C)", interactive=False, width=16)
        self.colorbar.setImageItem(list(self.images.values()))
        self.map_canvas.addItem(self.colorbar, row=0, col=3)
        self.colorbar.axis.setPen(pg.mkPen("#a2aeba")); self.colorbar.axis.setTextPen(pg.mkPen(MUTED))

        self.profiles_card = QtWidgets.QFrame(); self.profiles_card.setObjectName("card")
        profiles_layout = QtWidgets.QVBoxLayout(self.profiles_card); profiles_layout.setContentsMargins(10, 10, 10, 8)
        self.profile_canvas = pg.GraphicsLayoutWidget(); self.profile_canvas.setBackground("white")
        self.profile_canvas.setMinimumHeight(220); profiles_layout.addWidget(self.profile_canvas)
        self.profile_plots, self.profile_curves = {}, {}
        for col, (key, title, xlabel, unit) in enumerate((("x", "X profile", "X", "mm"), ("y", "Y profile", "Local Y", "mm"), ("t", "Temperature history", "Time", "ms"))):
            plot = self.profile_canvas.addPlot(row=0, col=col, title=title)
            self._style_plot(plot, xlabel, "Temperature", unit, "°C")
            plot.showGrid(x=True, y=True, alpha=.12); plot.setMenuEnabled(False); plot.hideButtons()
            plot.addLegend(offset=(8, 8), labelTextColor=MUTED)
            self.profile_plots[key] = plot
            self.profile_curves[key] = {
                "ANN": plot.plot([], [], pen=pg.mkPen(ANN_COLOR, width=2), name="ANN"),
                "PINN": plot.plot([], [], pen=pg.mkPen(PINN_COLOR, width=2), name="PINN")}
            self.profile_canvas.ci.layout.setColumnStretchFactor(col, 1)
        self.time_marker = pg.InfiniteLine(angle=90, pen=pg.mkPen("#8b9aab", style=QtCore.Qt.PenStyle.DashLine))
        self.profile_plots["t"].addItem(self.time_marker, ignoreBounds=True)
        content.addWidget(self.profiles_card, 2); self.profiles_card.hide()
        self.context_label = QtWidgets.QLabel(); self.context_label.setObjectName("contextText")
        content.addWidget(self.context_label)
        root.setStyleSheet(STYLE)
        self.statusBar().hide()
        self.render_timer = QtCore.QTimer(self); self.render_timer.setSingleShot(True)
        self.render_timer.timeout.connect(self.render)
        self.animation = QtCore.QTimer(self); self.animation.setInterval(180); self.animation.timeout.connect(self.advance)
        self.power_slider.valueChanged.connect(lambda _: self.process_slider("power"))
        self.speed_slider.valueChanged.connect(lambda _: self.process_slider("speed"))
        self.track_box.currentIndexChanged.connect(self.track_changed)
        self.time_slider.valueChanged.connect(self.schedule)
        self.center_check.toggled.connect(self.schedule)
        self.profiles_check.toggled.connect(self.toggle_profiles)
        self.previous_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.play_button.clicked.connect(self.toggle_play)
        reset.clicked.connect(self.reset_view)
        export_data.clicked.connect(self.save_csv); export_figure.clicked.connect(self.save_figure)

    @staticmethod
    def _section(layout, text):
        label = QtWidgets.QLabel(text); label.setObjectName("sectionLabel"); layout.addWidget(label)

    @staticmethod
    def _divider(layout):
        line = QtWidgets.QFrame(); line.setFixedHeight(1); line.setStyleSheet("background:#35465c;")
        layout.addWidget(line)

    @staticmethod
    def _parameter_slider(layout, text, lo, hi, value, step):
        block = QtWidgets.QVBoxLayout(); block.setSpacing(9)
        row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel(text))
        label = QtWidgets.QLabel(); label.setObjectName("controlValue"); row.addWidget(label, alignment=QtCore.Qt.AlignmentFlag.AlignRight)
        block.addLayout(row)
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(lo, hi); slider.setSingleStep(step); slider.setPageStep(step); slider.setValue(value)
        block.addWidget(slider); layout.addLayout(block)
        return slider, label

    @staticmethod
    def _style_plot(plot, xlabel, ylabel, xunit, yunit):
        plot.setLabel("bottom", xlabel, units=xunit, color=MUTED)
        plot.setLabel("left", ylabel, units=yunit, color=MUTED)
        font = QtGui.QFont("Segoe UI", 9)
        for axis in (plot.getAxis("bottom"), plot.getAxis("left")):
            # Coordinates are already in mm/ms. Do not turn them into an
            # automatically prefixed unit such as "mmm" on narrow frames.
            axis.enableAutoSIPrefix(False)
            axis.setPen(pg.mkPen("#a9b5c3")); axis.setTextPen(pg.mkPen(MUTED))
            axis.setStyle(tickFont=font)
        plot.getAxis("left").setWidth(59)

    def eventFilter(self, watched, event):
        if watched is self.map_canvas.viewport() and event.type() == QtCore.QEvent.Type.Resize:
            QtCore.QTimer.singleShot(0, self.sync_map_layout)
        return super().eventFilter(watched, event)

    def sync_map_layout(self):
        # Equal stretch factors alone do not guarantee equal widths when chart
        # titles differ. Equal columns keep the spatial scale comparable.
        width = max(1, self.map_canvas.viewport().width())
        plot_width = max(100, (width-8-24-76)/3)
        for col in range(3):
            self.map_canvas.ci.layout.setColumnFixedWidth(col, plot_width)
        self.map_canvas.ci.layout.setColumnFixedWidth(3, 76)
        if self.current is not None:
            self.schedule()

    def _select_condition(self, condition):
        self.updating = True
        p, v = CONDITIONS[condition]
        self.power_slider.setValue(int(p)); self.speed_slider.setValue(int(v))
        self.power_label.setText(f"{p:g} W"); self.speed_label.setText(f"{v:g} mm/s")
        self.track_box.clear(); self.track_box.addItems(self.obs.tracks(condition))
        self.updating = False
        self.track_changed()

    def process_slider(self, changed):
        if self.updating:
            return
        p, v = self.power_slider.value(), self.speed_slider.value()
        if changed == "power":
            condition = min(self.active_conditions, key=lambda c: (abs(CONDITIONS[c][0]-p), abs(CONDITIONS[c][1]-v)))
        else:
            condition = min(self.active_conditions, key=lambda c: (abs(CONDITIONS[c][1]-v), abs(CONDITIONS[c][0]-p)))
        if (p, v) == getattr(self, "active_pair", None):
            return
        self.active_pair = CONDITIONS[condition]
        self._select_condition(condition)

    def track_changed(self, *args):
        if self.updating or not self.track_box.currentText():
            return
        self.pause()
        self.rows = self.obs.track(self.track_box.currentText())
        self.active_pair = (float(self.rows.Laser_Power_W.iloc[0]), float(self.rows.Scan_Speed_mm_s.iloc[0]))
        self.updating = True
        self.time_slider.setRange(0, len(self.rows)-1)
        self.time_slider.setValue((len(self.rows)-1)//2)
        self.probe = None
        self.updating = False
        self.schedule()

    @lru_cache(maxsize=24)
    def observed_frame(self, track, key):
        frame = self.obs.frame(track, key)
        if frame.empty:
            raise ValueError("No measured pixels are available for this frame.")
        return frame

    def schedule(self, *args):
        if not self.updating:
            self.render_timer.start(65)

    def render(self):
        try:
            self._render()
        except Exception as exc:
            self.pause()
            traceback.print_exc()
            QtWidgets.QMessageBox.critical(self, "Unable to display frame", str(exc))

    def _render(self):
        if not self.track_box.currentText():
            return
        name = self.track_box.currentText()
        row = self.rows.iloc[self.time_slider.value()]
        t, p, v = float(row.Relative_Time), float(row.Laser_Power_W), float(row.Scan_Speed_mm_s)
        hx, hy = float(row.hotspot_x), float(row.hotspot_y)
        frame = self.observed_frame(name, row.Frame_Key)
        coords = frame[["X_mm", "Y_mm"]].to_numpy(dtype=np.float64)
        measured = frame.Temperature.to_numpy(dtype=np.float64)
        inputs = field_inputs(coords, t, v, p, hx, hy)
        ann = self.predictor.predict(inputs, "ANN"); pinn = self.predictor.predict(inputs, "PINN")
        center = (coords.min(axis=0)+coords.max(axis=0))/2
        if self.center_check.isChecked():
            width, height = self.common_span
            bounds = (float(center[0]-width/2), float(center[0]+width/2),
                      float(center[1]-height/2), float(center[1]+height/2))
        else:
            xr, yr = self.predictor.meta["feature_ranges"]["X_mm"], self.predictor.meta["feature_ranges"]["Y_mm"]
            bounds = (xr[0], xr[1], yr[0], yr[1])
        xmin, xmax, ymin, ymax = bounds
        for key, values in (("Measured", measured), ("ANN", ann), ("PINN", pinn)):
            image, rect = rasterize_pixels(coords, values)
            self.images[key].setImage(image, autoLevels=False)
            self.images[key].setRect(rect)
            self.maps[key].setRange(xRange=(xmin, xmax), yRange=(ymin, ymax), padding=0, disableAutoRange=True)
        self.colorbar.setLevels(self.levels)
        self.metric_values["peak"].setText(f"{np.max(measured):,.1f} °C")
        self.metric_values["ann"].setText(f"{np.sqrt(np.mean((ann-measured)**2)):.2f} °C")
        self.metric_values["pinn"].setText(f"{np.sqrt(np.mean((pinn-measured)**2)):.2f} °C")
        self.time_label.setText(f"{t*1000:.3f} ms")
        self.frame_label.setText(f"Frame {self.time_slider.value()+1} of {len(self.rows)}")
        self.context_label.setText(f"{name}    ·    {p:g} W    ·    {v:g} mm/s    ·    {t*1000:.3f} ms")
        self.context_label.setToolTip("The maps compare measured temperature and both model predictions at the same pixel locations.")
        for marker in self.probe_markers.values():
            marker.setData(x=[] if self.probe is None else [self.probe[0]], y=[] if self.probe is None else [self.probe[1]])
        if self.profiles_check.isChecked():
            self._update_profiles(t, p, v, hx, hy, center, bounds)
        # Keep coordinate concerns visible to the researcher in the terminal,
        # without adding model-development diagnostics to the dashboard.
        xr, yr = self.predictor.meta["feature_ranges"]["X_mm"], self.predictor.meta["feature_ranges"]["Y_mm"]
        if name not in self.warned_tracks and not (xr[0] <= hx <= xr[1] and yr[0] <= hy <= yr[1]):
            warnings.warn(f"{name}: supplied hotspot is outside the spatial data domain. Check global/local coordinate registration. GUI centering does not change model inputs.", RuntimeWarning)
            self.warned_tracks.add(name)
        # Partition metadata is intentionally excluded from UI strings. The
        # observed/model values and exact inference inputs are retained in export.
        self.current = frame.copy()
        self.current["Measured_C"], self.current["ANN_C"], self.current["PINN_C"] = measured, ann, pinn

    def _update_profiles(self, t, p, v, hx, hy, center, bounds):
        px, py = self.probe if self.probe is not None else (float(center[0]), float(center[1]))
        xmin, xmax, ymin, ymax = bounds
        x, y = np.linspace(xmin, xmax, self.nx), np.linspace(ymin, ymax, self.ny)
        times = np.linspace(float(self.rows.Relative_Time.min()), float(self.rows.Relative_Time.max()), 120)
        centers = self.obs.hotspots(self.track_box.currentText(), times)
        queries = {
            "x": field_inputs(np.column_stack((x, np.full(len(x), py))), t, v, p, hx, hy),
            "y": field_inputs(np.column_stack((np.full(len(y), px), y)), t, v, p, hx, hy),
            "t": field_inputs(np.tile([px, py], (len(times), 1)), times, v, p, centers[:, 0], centers[:, 1])}
        for key, abscissa in (("x", x), ("y", y), ("t", times*1000)):
            for model in ("ANN", "PINN"):
                self.profile_curves[key][model].setData(abscissa, self.predictor.predict(queries[key], model))
        self.time_marker.setValue(t*1000)
        self.profile_canvas.setToolTip(f"Probe: X={px:.3f} mm, Y={py:.3f} mm. Curves are model predictions at a fixed spatial point.")

    def toggle_profiles(self, checked):
        self.profiles_card.setVisible(checked)
        self.schedule()

    def reset_view(self):
        self.probe = None
        self.center_check.setChecked(True)
        self.schedule()

    def map_clicked(self, event, plot):
        if event.button() != QtCore.Qt.MouseButton.LeftButton or not plot.vb.sceneBoundingRect().contains(event.scenePos()):
            return
        pos = plot.vb.mapSceneToView(event.scenePos())
        self.probe = (float(pos.x()), float(pos.y()))
        self.schedule()

    def pause(self):
        self.animation.stop(); self.play_button.setText("Play")
        self.play_button.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))

    def toggle_play(self):
        if self.animation.isActive():
            self.pause()
        else:
            self.animation.start(); self.play_button.setText("Pause")
            self.play_button.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPause))

    def step(self, amount):
        self.time_slider.setValue((self.time_slider.value()+amount) % (self.time_slider.maximum()+1))

    def advance(self):
        self.step(1)

    def save_csv(self):
        if self.current is None:
            return
        self.pause()
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export temperature data", str(self.bundle.parent/"temperature_field.csv"), "CSV (*.csv)")
        if filename:
            try:
                self.current.to_csv(filename, index=False)
            except Exception as exc:
                QtWidgets.QMessageBox.critical(self, "Export failed", str(exc))

    def save_figure(self):
        self.pause()
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save temperature figure", str(self.bundle.parent/"temperature_field.png"), "PNG (*.png)")
        if filename:
            try:
                from pyqtgraph.exporters import ImageExporter
                exporter = ImageExporter(self.map_canvas.scene())
                exporter.parameters()["width"] = 2400
                exporter.export(filename)
            except Exception as exc:
                QtWidgets.QMessageBox.critical(self, "Figure export failed", str(exc))

    def closeEvent(self, event):
        self.animation.stop(); self.render_timer.stop()
        self.observed_frame.cache_clear()
        super().closeEvent(event)


def _default_bundle_dir() -> Path:
    here = Path(__file__).resolve().parent
    local_bundle = here / "gui_bundle"
    if (local_bundle / "models.pt").is_file():
        return local_bundle
    return here / "outputs_epic" / "gui_bundle"


def main():
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("--bundle", type=Path, default=_default_bundle_dir())
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--nx", type=int, default=220, help="X-profile sampling count")
    parser.add_argument("--ny", type=int, default=140, help="Y-profile sampling count")
    args = parser.parse_args()
    if args.bundle.is_file():
        args.bundle = args.bundle.parent
    app = QtWidgets.QApplication(sys.argv[:1]); app.setStyle("Fusion")
    app.setFont(QtGui.QFont("Segoe UI", 10))
    if not (args.bundle/"models.pt").is_file():
        folder = QtWidgets.QFileDialog.getExistingDirectory(None, "Select model bundle")
        if not folder:
            return 0
        args.bundle = Path(folder)
    torch.set_num_threads(4)
    try:
        window = App(args.bundle, args.device, args.nx, args.ny)
    except Exception as exc:
        traceback.print_exc()
        QtWidgets.QMessageBox.critical(None, "Unable to open model bundle", str(exc))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
