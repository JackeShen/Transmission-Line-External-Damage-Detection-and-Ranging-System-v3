"""
输电线路防外破测距系统 — 主窗口 (按需检测模式)
"""
import os, json, csv
import cv2, numpy as np

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QStatusBar,
    QSplitter, QMessageBox, QPushButton, QFileDialog
)
from PyQt5.QtGui import QColor

from theme.styles import APP_STYLESHEET, COLORS
from widgets import StepPanel, ImageViewer
from core import RangingEngine
from workers import (
    DetectWorker, DepthWorker, RangingWorker,
    LoadYoloWorker, LoadDepthWorker, LoadDeepLabWorker
)


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("甘肃电网输电线外破检测测距系统 v2.0")
        self.setGeometry(100, 100, 1500, 900)
        self.setMinimumSize(1200, 750)
        self.setStyleSheet(APP_STYLESHEET)

        self.engine = RangingEngine()
        self._image_folder = ""
        self._image_list = []
        self._current_idx = -1
        self._source_info = ""
        self._cache = {}          # fname -> {detect_img, depth, report}

        self._init_ui()
        self._connect_signals()

    # ================================================================
    # UI
    # ================================================================
    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        # 顶栏
        top = QWidget()
        top.setFixedHeight(44)
        top.setStyleSheet(f"background: {COLORS['bg_secondary']}; border-bottom: 1px solid {COLORS['border_default']};")
        tb = QHBoxLayout(top); tb.setContentsMargins(16, 0, 16, 0)

        tb.addStretch()
        self._title_lbl = QLabel("⚡ 甘肃电网输电线外破检测测距系统")
        self._title_lbl.setAlignment(Qt.AlignCenter)
        self._title_lbl.setStyleSheet(f"color: {COLORS['text_bright']}; font-size: 17px; font-weight: bold; border: none;")
        tb.addWidget(self._title_lbl)
        tb.addStretch()

        nav = QWidget(); nav.setStyleSheet("border: none;")
        nl = QHBoxLayout(nav); nl.setContentsMargins(0, 0, 0, 0); nl.setSpacing(6)
        self._prev_btn = QPushButton("◀ 上一张"); self._prev_btn.setFixedWidth(80)
        self._prev_btn.clicked.connect(self._go_prev)
        nl.addWidget(self._prev_btn)
        self._nav_lbl = QLabel("0/0")
        self._nav_lbl.setStyleSheet(f"color: {COLORS['text_accent']}; font-size: 13px; font-weight: bold; border: none;")
        self._nav_lbl.setAlignment(Qt.AlignCenter); self._nav_lbl.setFixedWidth(60)
        nl.addWidget(self._nav_lbl)
        self._next_btn = QPushButton("下一张 ▶"); self._next_btn.setFixedWidth(80)
        self._next_btn.clicked.connect(self._go_next)
        nl.addWidget(self._next_btn)
        self._detect_btn = QPushButton("🔍 检测当前")
        self._detect_btn.setFixedWidth(90)
        self._detect_btn.clicked.connect(self._detect_current)
        self._detect_btn.setEnabled(False)
        nl.addWidget(self._detect_btn)
        tb.addWidget(nav)

        content = QWidget()
        cl = QVBoxLayout(content); cl.setContentsMargins(0, 0, 0, 0); cl.setSpacing(0)
        cl.addWidget(top)

        splitter = QSplitter(Qt.Horizontal); splitter.setHandleWidth(1)
        self.step_panel = StepPanel()
        splitter.addWidget(self.step_panel)

        # 右侧 2x2
        right = QWidget()
        right.setStyleSheet(f"background: {COLORS['bg_primary']};")
        rl = QVBoxLayout(right); rl.setContentsMargins(8, 8, 8, 8); rl.setSpacing(6)

        grid = QGridLayout(); grid.setSpacing(6)
        self.orig_v = ImageViewer("等待加载...")
        self.detect_v = ImageViewer("等待...")
        self.depth_v = ImageViewer("等待...")
        self.range_v = ImageViewer("等待...")
        grid.addWidget(self._box("📷 原始图像", self.orig_v), 0, 0)
        grid.addWidget(self._box("🎯 YOLO 检测", self.detect_v), 0, 1)
        grid.addWidget(self._box("🔮 深度估计", self.depth_v), 1, 0)
        grid.addWidget(self._box("📐 测距可视化", self.range_v), 1, 1)
        grid.setRowStretch(0, 1); grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1); grid.setColumnStretch(1, 1)
        rl.addLayout(grid, 1)

        # 底部数据表
        bottom = QWidget()
        bottom.setStyleSheet(f"background: {COLORS['bg_secondary']}; border-radius: 4px;")
        bl = QVBoxLayout(bottom); bl.setContentsMargins(8, 6, 8, 6); bl.setSpacing(4)
        th = QHBoxLayout()
        tl = QLabel("📊 距离测量数据")
        tl.setStyleSheet(f"color: {COLORS['text_accent']}; font-size: 13px; font-weight: bold; border: none;")
        th.addWidget(tl); th.addStretch()
        self._export_btn = QPushButton("💾 导出全部 CSV"); self._export_btn.setMaximumHeight(28)
        self._export_btn.clicked.connect(self._export_all)
        th.addWidget(self._export_btn)
        bl.addLayout(th)
        self.dist_tbl = QTableWidget()
        self.dist_tbl.setColumnCount(5)
        self.dist_tbl.setHorizontalHeaderLabels(["目标ID", "类别", "最短距离(m)", "最近导线", "状态"])
        self.dist_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.dist_tbl.setSelectionMode(QAbstractItemView.NoSelection)
        self.dist_tbl.setFocusPolicy(Qt.NoFocus)
        self.dist_tbl.setShowGrid(False); self.dist_tbl.setAlternatingRowColors(True)
        self.dist_tbl.verticalHeader().setVisible(False)
        self.dist_tbl.verticalHeader().setDefaultSectionSize(28); self.dist_tbl.setMaximumHeight(160)
        self.dist_tbl.setStyleSheet(f"""
            QTableWidget {{ background: {COLORS['table_bg']}; alternate-background-color: {COLORS['table_alt_bg']};
                color: {COLORS['text_primary']}; border: 1px solid {COLORS['border_default']}; font-size: 12px; border-radius: 3px; }}
            QHeaderView::section {{ background: {COLORS['table_header_bg']}; color: {COLORS['text_accent']};
                font-weight: bold; padding: 4px 8px; font-size: 12px; border: none; border-bottom: 2px solid {COLORS['border_focus']}; }}
        """)
        bl.addWidget(self.dist_tbl)
        rl.addWidget(bottom)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0); splitter.setStretchFactor(1, 1)
        cl.addWidget(splitter, 1)

        sb = QStatusBar()
        sb.setStyleSheet(f"QStatusBar {{ background: {COLORS['border_focus']}; border: none; padding: 2px; }} QStatusBar QLabel {{ color: white; font-size: 11px; }}")
        self._status_lbl = QLabel("就绪"); sb.addWidget(self._status_lbl)
        self.setStatusBar(sb)

        ml = QVBoxLayout(central); ml.setContentsMargins(0, 0, 0, 0); ml.setSpacing(0)
        ml.addWidget(content)

    def _box(self, title: str, viewer: ImageViewer) -> QWidget:
        box = QWidget()
        box.setStyleSheet(f"QWidget {{ background: {COLORS['bg_secondary']}; border: 1px solid {COLORS['border_default']}; border-radius: 4px; }}")
        l = QVBoxLayout(box); l.setContentsMargins(0, 0, 0, 0); l.setSpacing(0)
        bar = QWidget(); bar.setFixedHeight(28)
        bar.setStyleSheet(f"QWidget {{ background: {COLORS['bg_tertiary']}; border: none; border-radius: 4px 4px 0 0; border-bottom: 1px solid {COLORS['border_default']}; }}")
        bl = QHBoxLayout(bar); bl.setContentsMargins(10, 0, 10, 0)
        lb = QLabel(title); lb.setStyleSheet(f"color: {COLORS['text_accent']}; font-size: 12px; font-weight: 600; border: none;")
        bl.addWidget(lb); bl.addStretch(); l.addWidget(bar); l.addWidget(viewer)
        return box

    # ================================================================
    # 信号
    # ================================================================
    def _connect_signals(self):
        sp = self.step_panel
        sp.folder_loaded.connect(self._on_folder)
        sp.yolo_model_loaded.connect(self._on_yolo)
        sp.depth_model_loaded.connect(self._on_depth)
        sp.deeplab_model_loaded.connect(self._on_deeplab)
        sp.start_batch.connect(self._detect_current)
        sp.nav_image.connect(self._show_idx)

    # ================================================================
    # 文件夹
    # ================================================================
    def _on_folder(self, folder: str, files: list):
        self._image_folder = folder
        self._image_list = files
        self._cache = {}
        self._current_idx = 0
        self._show_idx(0)
        self._check_ready()
        self.status(f"{folder} — {len(files)} 张")

    # ================================================================
    # 模型
    # ================================================================
    def _on_yolo(self, path: str):
        self._yolo_w = LoadYoloWorker(self.engine, path)
        self._yolo_w.finished.connect(self._on_yolo_ok)
        self._yolo_w.error.connect(lambda m: QMessageBox.critical(self, "YOLO", m))
        self._yolo_w.start()

    def _on_yolo_ok(self, ok, n, path):
        self.step_panel.step2_ok(n, os.path.basename(path))
        self._check_ready()
        QMessageBox.information(self, "YOLO", f"加载成功!\n{os.path.basename(path)}\n{n} 类")

    def _on_depth(self, path, encoder):
        md = self.step_panel.max_depth_val
        self._depth_w = LoadDepthWorker(self.engine, path, encoder, md)
        self._depth_w.finished.connect(lambda e, d: self._depth_ok(e, d))
        self._depth_w.error.connect(lambda m: QMessageBox.critical(self, "Depth", m))
        self._depth_w.start()

    def _depth_ok(self, encoder, device):
        self.step_panel.step2_depth_ok(encoder, device)
        self._check_ready()
        QMessageBox.information(self, "Depth-Anything-V2", f"加载成功!\nEncoder: {encoder}\n设备: {device}")

    def _on_deeplab(self, path):
        self._dl_w = LoadDeepLabWorker(self.engine, path)
        self._dl_w.finished.connect(self._dl_ok)
        self._dl_w.error.connect(lambda m: QMessageBox.critical(self, "DeepLab", m))
        self._dl_w.start()

    def _dl_ok(self):
        self.step_panel.step3_ok()
        self._check_ready()
        QMessageBox.information(self, "DeepLab", "DeepLab 分割模型加载成功!")

    def _check_ready(self):
        ok = bool(self._image_list) and self.engine.yolo_loaded and self.engine.depth_loaded and self.engine.deeplab_loaded
        self.step_panel.update_ready_state(ok)
        self._detect_btn.setEnabled(ok)

    # ================================================================
    # 导航 + 按需检测
    # ================================================================
    def _go_prev(self):
        if self._current_idx > 0:
            self._show_idx(self._current_idx - 1)

    def _go_next(self):
        if self._current_idx < len(self._image_list) - 1:
            self._show_idx(self._current_idx + 1)

    def _detect_current(self):
        """检测当前显示的图片"""
        if not self._image_list or self._current_idx < 0:
            return
        fname = self._image_list[self._current_idx]
        # 已经检测过就跳过
        if fname in self._cache:
            self.status(f"{fname} 已检测过")
            return
        self._run_pipeline(fname)

    def _show_idx(self, idx: int):
        if not self._image_list or idx < 0 or idx >= len(self._image_list):
            return
        self._current_idx = idx
        fname = self._image_list[idx]
        img = os.path.join(self._image_folder, fname)
        self.orig_v.show_file(img)
        self._nav_lbl.setText(f"{idx+1}/{len(self._image_list)}")

        if fname in self._cache:
            # 恢复缓存结果
            c = self._cache[fname]
            if c.get('detect_img') is not None:
                self.detect_v.show_cv(c['detect_img'])
            if c.get('depth') is not None:
                self.depth_v.show_depth_color(c['depth'])
            base = os.path.splitext(fname)[0]
            ov = os.path.join(os.path.dirname(self._image_folder), "output", base, "2d_overlay.png")
            if os.path.exists(ov):
                self.range_v.show_file(ov)
            self._fill_table(c.get('report'))
        else:
            self.detect_v.clear(); self.detect_v.setText("等待检测")
            self.depth_v.clear(); self.depth_v.setText("等待检测")
            self.range_v.clear(); self.range_v.setText("等待检测")
            self.dist_tbl.setRowCount(0)

    # ================================================================
    # 单张管线
    # ================================================================
    def _run_pipeline(self, fname: str):
        img_path = os.path.join(self._image_folder, fname)
        base = os.path.splitext(fname)[0]
        out_dir = os.path.join(os.path.dirname(self._image_folder), "output", base)
        os.makedirs(out_dir, exist_ok=True)

        self._source_info = self.step_panel.source_info
        self.status(f"检测: {fname}")

        # 相机内参
        sp = self.step_panel
        self.engine.set_camera_intrinsics(
            fx=self._cam_val('fx'), fy=self._cam_val('fy'),
            cx=self._cam_val('cx'), cy=self._cam_val('cy'))

        self.engine.set_image(img_path)

        # 1) DeepLab → JSON
        try:
            jp = os.path.join(out_dir, "power_line_seg.json")
            self.engine.run_deeplab_to_json(img_path, jp)
            self.engine.set_power_line_json(jp)
        except Exception as e:
            QMessageBox.critical(self, "DeepLab 分割失败", str(e))
            return

        # 2) YOLO + Depth + Ranging
        config = {'output_dir': out_dir}
        self._batch_w = RangingWorker(self.engine, config,
                                      deep_lab_mode=False, image_path=img_path)
        self._batch_w.finished.connect(lambda a, r: self._pipe_done(fname, r))
        self._batch_w.error.connect(lambda m: QMessageBox.critical(self, "检测失败", m))
        self._batch_w.start()

    def _pipe_done(self, fname: str, results: dict):
        # 保存检测图 + 深度到缓存
        detect_img = None
        depth = None
        if self.engine._detect_image is not None:
            detect_img = self.engine._detect_image.copy()
        if self.engine._depth_map is not None:
            depth = self.engine._depth_map.copy()

        report = results.get('report') if results else None
        self._cache[fname] = {'detect_img': detect_img, 'depth': depth, 'report': report}

        # 更新 UI
        if fname == self._image_list[self._current_idx]:
            if detect_img is not None:
                self.detect_v.show_cv(detect_img)
            if depth is not None:
                self.depth_v.show_depth_color(depth)
            base = os.path.splitext(fname)[0]
            ov = os.path.join(os.path.dirname(self._image_folder), "output", base, "2d_overlay.png")
            if os.path.exists(ov):
                self.range_v.show_file(ov)
            self._fill_table(report)

        self.status(f"✓ {fname}")
        self._save_summary()

    def _cam_val(self, k):
        try: return float(getattr(self.step_panel, f"cam_{k}_edit").text().strip() or 0)
        except: return None

    # ================================================================
    # 表格 + 导出
    # ================================================================
    def _fill_table(self, report):
        res = report.results if report else []
        self.dist_tbl.setRowCount(len(res))
        for i, r in enumerate(res):
            self.dist_tbl.setItem(i, 0, QTableWidgetItem(r.object_id))
            self.dist_tbl.setItem(i, 1, QTableWidgetItem(str(r.class_id)))
            di = QTableWidgetItem(f"{r.distance:.2f}")
            di.setForeground(QColor(255,100,100) if r.distance<5 else QColor(78,201,176))
            self.dist_tbl.setItem(i, 2, di)
            self.dist_tbl.setItem(i, 3, QTableWidgetItem(r.closest_wire_id))
            si = QTableWidgetItem(r.safety_level)
            c = QColor(255,100,100) if r.safety_level=='DANGER' else QColor(220,220,100) if r.safety_level=='WARNING' else QColor(106,153,85)
            si.setForeground(c); self.dist_tbl.setItem(i, 4, si)

    def _save_summary(self):
        d = os.path.join(os.path.dirname(self._image_folder), "output")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "source_info.txt"), 'w', encoding='utf-8') as f:
            f.write(self._source_info or "未填写")
        csv_p = os.path.join(d, "summary.csv")
        with open(csv_p, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(["图片", "检测目标数", "危险数(<5m)", "最小距离(m)", "信息来源"])
            for fn in self._image_list:
                c = self._cache.get(fn, {})
                r = c.get('report')
                if r:
                    res = r.results
                    danger = sum(1 for x in res if x.safety_level=='DANGER')
                    md = min((x.distance for x in res), default=0)
                    w.writerow([fn, len(res), danger, f"{md:.2f}", self._source_info])
                else:
                    w.writerow([fn, "未检测", "", "", self._source_info])

    def _export_all(self):
        p, _ = QFileDialog.getSaveFileName(self, "导出", "", "CSV (*.csv)")
        if not p: return
        with open(p, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(["图片", "目标ID", "类别", "距离(m)", "最近导线", "状态", "信息来源"])
            for fn in self._image_list:
                c = self._cache.get(fn, {})
                r = c.get('report')
                if r:
                    for x in r.results:
                        w.writerow([fn, x.object_id, x.class_id, f"{x.distance:.2f}",
                                    x.closest_wire_id, x.safety_level, self._source_info])
        self.status(f"导出: {p}")

    def status(self, m): self._status_lbl.setText(m)
