"""
步骤化操作面板 — 批量文件夹检测模式
"""
import os
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QFileDialog, QLineEdit, QCheckBox, QProgressBar,
    QFrame, QScrollArea, QSizePolicy, QComboBox
)

from theme.styles import COLORS


class _StepCard(QFrame):
    """单个步骤卡片"""

    STATUS_PENDING = 'pending'
    STATUS_ACTIVE = 'active'
    STATUS_DONE = 'done'
    STATUS_ERROR = 'error'

    def __init__(self, number: int, title: str):
        super().__init__()
        self.number = number
        self.title = title
        self._status = self.STATUS_PENDING
        self._detail = ""
        self._init_ui()

    def _init_ui(self):
        self.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(14, 12, 14, 12)

        header = QHBoxLayout()
        self.status_dot = QLabel("○")
        self.status_dot.setFixedWidth(24)
        self.status_dot.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 18px; font-weight: bold;")
        header.addWidget(self.status_dot)

        self.title_label = QLabel(f"步骤{self.number}: {self.title}")
        self.title_label.setStyleSheet(f"color: {COLORS['text_primary']}; font-size: 13px; font-weight: 500;")
        header.addWidget(self.title_label, 1)
        layout.addLayout(header)

        self.detail_label = QLabel("")
        self.detail_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px; padding-left: 30px;")
        self.detail_label.setWordWrap(True)
        self.detail_label.setVisible(False)
        layout.addWidget(self.detail_label)
        self._refresh_style()

    def set_status(self, status: str, detail: str = ""):
        self._status = status
        self._detail = detail
        if detail:
            self.detail_label.setText(detail)
            self.detail_label.setVisible(True)
        self._refresh_style()

    def _refresh_style(self):
        colors = {
            self.STATUS_PENDING: (COLORS['text_secondary'], COLORS['bg_secondary'], COLORS['border_default']),
            self.STATUS_ACTIVE:   (COLORS['border_focus'], COLORS['bg_secondary'], COLORS['border_focus']),
            self.STATUS_DONE:     (COLORS['text_accent'], COLORS['bg_secondary'], COLORS['text_accent']),
            self.STATUS_ERROR:    (COLORS['accent_red'], COLORS['bg_secondary'], COLORS['accent_red']),
        }
        dot_map = {
            self.STATUS_PENDING: "○", self.STATUS_ACTIVE: "◉",
            self.STATUS_DONE: "●",   self.STATUS_ERROR: "✕",
        }
        dot_color, bg, border = colors.get(self._status, colors[self.STATUS_PENDING])
        self.status_dot.setText(dot_map.get(self._status, "○"))
        self.status_dot.setStyleSheet(f"color: {dot_color}; font-size: 18px; font-weight: bold;")
        self.setStyleSheet(f"""
            _StepCard {{ background: {bg}; border: 1px solid {border}; border-radius: 6px; }}
        """)


class StepPanel(QWidget):
    """左侧步骤化操作面板 — 批量文件夹模式"""

    folder_loaded = pyqtSignal(str, list)        # 文件夹路径, 图片名列表
    yolo_model_loaded = pyqtSignal(str)           # 模型路径
    depth_model_loaded = pyqtSignal(str, str)     # 模型路径, encoder
    deeplab_model_loaded = pyqtSignal(str)        # 模型路径
    start_batch = pyqtSignal(dict)                # config dict
    nav_image = pyqtSignal(int)                   # 切换到第 index 张

    def __init__(self):
        super().__init__()
        self._init_ui()

    def _init_ui(self):
        self.setObjectName("StepPanel")
        self.setFixedWidth(340)
        self.setStyleSheet(f"#StepPanel {{ background: {COLORS['bg_secondary']}; }}")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background: {COLORS['bg_secondary']}; border: none; }}")

        inner = QWidget()
        inner.setStyleSheet(f"background: {COLORS['bg_secondary']};")
        layout = QVBoxLayout(inner)
        layout.setSpacing(14)
        layout.setContentsMargins(16, 16, 16, 16)

        title = QLabel("⚡ 批量检测工作流")
        title.setStyleSheet(f"color: {COLORS['text_bright']}; font-size: 18px; font-weight: bold;")
        layout.addWidget(title)
        d = QFrame(); d.setFrameShape(QFrame.HLine); d.setStyleSheet(f"color: {COLORS['border_default']};")
        layout.addWidget(d)

        # ====== 信息来源 ======
        info_group = QGroupBox("📋 信息来源")
        il = QVBoxLayout(info_group)
        il.setSpacing(6)
        il.setContentsMargins(10, 16, 10, 10)
        self.source_info_edit = QLineEdit()
        self.source_info_edit.setPlaceholderText("例: 甘肃电网2024年7月巡检")
        self.source_info_edit.setMinimumHeight(32)
        il.addWidget(self.source_info_edit)
        layout.addWidget(info_group)

        # ====== 步骤 ======
        steps_group = QGroupBox("🔧 操作步骤")
        sl = QVBoxLayout(steps_group)
        sl.setSpacing(10)
        sl.setContentsMargins(10, 16, 10, 10)

        # 步骤1: 加载图片文件夹
        self.step1 = _StepCard(1, "加载图片文件夹")
        sl.addWidget(self.step1)
        self._load_folder_btn = QPushButton("📁 选择图片文件夹")
        self._load_folder_btn.clicked.connect(self._load_folder)
        sl.addWidget(self._load_folder_btn)
        self._folder_info = QLabel("")
        self._folder_info.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")
        sl.addWidget(self._folder_info)

        # 步骤2: YOLO + Depth + DeepLab 三个模型
        self.step2 = _StepCard(2, "加载检测模型")
        sl.addWidget(self.step2)

        # YOLO
        self._load_yolo_btn = QPushButton("🎯 加载YOLO模型")
        self._load_yolo_btn.clicked.connect(self._load_yolo)
        sl.addWidget(self._load_yolo_btn)

        # Depth
        enc_row = QHBoxLayout()
        enc_row.addWidget(QLabel("Encoder:"))
        self.encoder_combo = QComboBox()
        self.encoder_combo.addItems(['vitb', 'vitl', 'vits', 'vitg'])
        self.encoder_combo.setCurrentText('vitb')
        enc_row.addWidget(self.encoder_combo)
        sl.addLayout(enc_row)
        self._load_depth_btn = QPushButton("🔮 加载Depth-Anything-V2")
        self._load_depth_btn.clicked.connect(self._load_depth)
        sl.addWidget(self._load_depth_btn)

        # DeepLab (固定模式)
        self.step3 = _StepCard(3, "加载DeepLab分割模型")
        sl.addWidget(self.step3)
        self._load_deeplab_btn = QPushButton("🔬 加载DeepLab模型")
        self._load_deeplab_btn.clicked.connect(self._load_deeplab_model)
        sl.addWidget(self._load_deeplab_btn)

        layout.addWidget(steps_group)

        # ====== 参数 ======
        param_group = QGroupBox("⚙️ 相机内参")
        pml = QVBoxLayout(param_group)
        pml.setSpacing(10)
        pml.setContentsMargins(10, 16, 10, 10)

        hint = QLabel("米制深度 (无需标定)")
        hint.setStyleSheet(f"color: {COLORS['text_accent']}; font-size: 11px; padding: 4px;")
        pml.addWidget(hint)

        md_row = QHBoxLayout()
        md_row.addWidget(QLabel("max_depth(m):"))
        self.max_depth_edit = QLineEdit("80")
        md_row.addWidget(self.max_depth_edit)
        pml.addLayout(md_row)

        cam_grid = QVBoxLayout(); cam_grid.setSpacing(6)
        defaults = [("fx", "3714.81"), ("fy", "3714.81"), ("cx", "2640.0"), ("cy", "1978.0")]
        for name, dv in defaults:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{name}:"))
            edit = QLineEdit(); edit.setPlaceholderText(dv); edit.setText(dv)
            row.addWidget(edit)
            setattr(self, f"cam_{name}_edit", edit)
            cam_grid.addLayout(row)
        pml.addLayout(cam_grid)
        layout.addWidget(param_group)

        # ====== 按钮 ======
        self.start_btn = QPushButton("🔍 检测当前图片")
        self.start_btn.setProperty("cssClass", "primaryBtn")
        self.start_btn.setMinimumHeight(50)
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._start)
        layout.addWidget(self.start_btn)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setTextVisible(True)
        layout.addWidget(self.progress)

        layout.addStretch()
        scroll.setWidget(inner)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    # ==================== 操作 ====================

    def _load_folder(self):
        d = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if not d:
            return
        exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        files = sorted([f for f in os.listdir(d) if f.lower().endswith(exts)])
        if not files:
            self._folder_info.setText("⚠️ 文件夹里没有图片!")
            return
        self._image_folder = d
        self._image_list = files
        self.step1.set_status(_StepCard.STATUS_DONE, f"{d}\n共 {len(files)} 张图片")
        self._folder_info.setText(f"✓ {len(files)} 张图片")
        self._folder_info.setStyleSheet(f"color: {COLORS['text_accent']}; font-size: 12px; font-weight: bold;")
        self.folder_loaded.emit(d, files)

    def _load_yolo(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择YOLO模型", "", "模型 (*.pt *.onnx);;所有 (*.*)")
        if path:
            self.step2.set_status(_StepCard.STATUS_ACTIVE, "YOLO 加载中...")
            self.yolo_model_loaded.emit(path)

    def _load_depth(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择Depth-Anything-V2权重", "", "模型 (*.pth *.pt);;所有 (*.*)")
        if path:
            self.step2.set_status(_StepCard.STATUS_ACTIVE, "Depth 加载中...")
            encoder = self.encoder_combo.currentText()
            self.depth_model_loaded.emit(path, encoder)

    def _load_deeplab_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择DeepLab权重", "", "模型 (*.pth *.pt);;所有 (*.*)")
        if path:
            self.step3.set_status(_StepCard.STATUS_ACTIVE, "加载中...")
            self.deeplab_model_loaded.emit(path)

    def _start(self):
        config = {}
        for k in ['fx', 'fy', 'cx', 'cy']:
            v = getattr(self, f"cam_{k}_edit").text().strip()
            if v:
                try: config[k] = float(v)
                except ValueError: pass
        config['source_info'] = self.source_info_edit.text().strip()
        self.start_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.start_batch.emit(config)

    # ==================== 外部调用 ====================

    def step2_ok(self, class_count: int, model_name: str):
        current = self.step2._detail or ""
        self.step2.set_status(_StepCard.STATUS_ACTIVE if "Depth" not in current else _StepCard.STATUS_DONE,
                              f"YOLO: {model_name} ({class_count}类)" + (" | Depth: ✓" if "Depth" in current else ""))

    def step2_error(self, msg: str):
        self.step2.set_status(_StepCard.STATUS_ERROR, msg)

    def step2_depth_ok(self, encoder: str, device: str):
        current = self.step2._detail or ""
        has_yolo = "YOLO:" in current
        detail = (current.split("|")[0] if has_yolo else "") + f" | Depth: {encoder} ({device})"
        self.step2.set_status(_StepCard.STATUS_DONE if has_yolo else _StepCard.STATUS_ACTIVE, detail.strip(" |"))

    def step3_ok(self):
        self.step3.set_status(_StepCard.STATUS_DONE, "DeepLab ✓")

    def step3_error(self, msg: str):
        self.step3.set_status(_StepCard.STATUS_ERROR, msg)

    def set_progress(self, text: str, value: int = None, maximum: int = None):
        if maximum is not None: self.progress.setRange(0, maximum)
        if value is not None: self.progress.setValue(value)
        self.progress.setFormat(f"  {text}")

    def on_batch_done(self):
        self.progress.setVisible(False)
        self.start_btn.setEnabled(True)

    def on_batch_error(self):
        self.progress.setVisible(False)
        self.start_btn.setEnabled(True)

    def update_ready_state(self, all_ready: bool):
        self.start_btn.setEnabled(all_ready)

    @property
    def source_info(self) -> str:
        return self.source_info_edit.text().strip()

    @property
    def image_folder(self) -> str:
        return getattr(self, '_image_folder', '')

    @property
    def image_list(self) -> list:
        return getattr(self, '_image_list', [])

    @property
    def max_depth_val(self) -> float:
        try: return float(self.max_depth_edit.text().strip() or 80)
        except: return 80.0
