import sys
import numpy as np
from pathlib import Path
from typing import Dict, Optional

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton, QDoubleSpinBox, QSpinBox,
    QGroupBox, QTextEdit, QSplitter, QProgressBar,
    QMessageBox, QFormLayout, QFileDialog
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import matplotlib.cm as cm
import networkx as nx

sys.path.insert(0, str(Path(__file__).parent))

from qlcd import QLCD
from qlcd2 import QLCD2
from graph_loader import load_mtx_graph, load_ground_truth
from metrics import calculate_nmi, get_num_communities


DATASETS = {
    'karate': {
        'graph': '../data/graphs/karate.mtx',
        'ground_truth': '../data/ground_truth/karate-ground-truth.csv',
        'name': "Zachary's Karate Club",
        'kappa': 4000,
        'alpha': 0.1,
        'expected_nmi': 0.6301,
        'expected_modularity': 0.3947,
    },
    'dolphins': {
        'graph': '../data/graphs/soc-dolphins.mtx',
        'ground_truth': '../data/ground_truth/dolphins-ground-truth.csv',
        'name': "Dolphin's Network",
        'kappa': 6000,
        'alpha': 0.1,
        'expected_nmi': 0.5656,
        'expected_modularity': 0.5125,
    },
    'football': {
        'graph': '../data/graphs/football.mtx',
        'ground_truth': '../data/ground_truth/football-ground-truth-good.csv',
        'name': "American College Football",
        'kappa': 8000,
        'alpha': 0.1,
        'expected_nmi': 0.8345,
        'expected_modularity': 0.5613,
    },
    'email': {
        'graph': '../data/graphs/email_from_1.mtx',
        'ground_truth': '../data/ground_truth/mail-ground-truth.csv',
        'name': "email-EU-core",
        'kappa': 4000,
        'alpha': 0.3,
        'expected_nmi': 0.3453,
        'expected_modularity': 0.1436,
    },
}


class AlgorithmWorker(QThread):
    """Runs QLCD/QLCD2 in a background thread so the UI stays responsive."""

    finished = pyqtSignal(dict, dict)   # communities, stats
    progress = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, adj_matrix, ground_truth, variant, alpha, kappa, seed):
        super().__init__()
        self.adj_matrix = adj_matrix
        self.ground_truth = ground_truth
        self.variant = variant
        self.alpha = alpha
        self.kappa = kappa
        self.seed = seed

    def run(self):
        import time
        try:
            label = 'QLCD' if self.variant == 'qlcd' else 'QLCD2'
            self.progress.emit(f'Running {label}  (κ={self.kappa}, α={self.alpha})…')

            start = time.time()

            if self.variant == 'qlcd':
                detector = QLCD(
                    adjacency_matrix=self.adj_matrix,
                    learning_rate=self.alpha,
                    epsilon_start=1.0,
                    epsilon_end=1e-5,
                    num_episodes=self.kappa,
                    random_seed=self.seed,
                )
            else:
                detector = QLCD2(
                    adjacency_matrix=self.adj_matrix,
                    learning_rate=self.alpha,
                    epsilon_start=1.0,
                    epsilon_end=1e-5,
                    num_episodes=self.kappa,
                    random_seed=self.seed,
                )

            communities, modularity = detector.detect_communities(print_progress=False)
            elapsed = time.time() - start

            nmi = calculate_nmi(communities, self.ground_truth) if self.ground_truth else None

            stats = {
                'modularity': modularity,
                'nmi': nmi,
                'num_communities': get_num_communities(communities),
                'time': elapsed,
            }
            self.finished.emit(communities, stats)

        except Exception as exc:
            self.error.emit(str(exc))


class GraphCanvas(FigureCanvasQTAgg):
    """Matplotlib canvas that draws a NetworkX graph with optional community coloring."""

    BG = '#1e1e2e'
    EDGE_COLOR = '#a6adc8'
    DEFAULT_NODE = '#89b4fa'
    TEXT_COLOR = '#cdd6f4'

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 6), facecolor=self.BG)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self._graph: Optional[nx.Graph] = None
        self._pos = None
        self._node_collection = None
        self._edge_collection = None
        self._node_list = []
        self._label_texts = {}
        self._base_node_size = 300
        self._base_font_size = 7
        self._base_xlim = None
        self._toolbar = None
        self._dragging_node = None
        self.mpl_connect('button_press_event', self._on_mouse_press)
        self.mpl_connect('motion_notify_event', self._on_mouse_move)
        self.mpl_connect('button_release_event', self._on_mouse_release)
        self._draw_placeholder()

    # ------------------------------------------------------------------
    def _draw_placeholder(self):
        self.ax.clear()
        self.ax.set_facecolor(self.BG)
        self.ax.text(
            0.5, 0.5, 'Load a graph to visualize',
            ha='center', va='center', transform=self.ax.transAxes,
            color=self.TEXT_COLOR, fontsize=14,
        )
        self.ax.axis('off')
        self.draw()

    # ------------------------------------------------------------------
    def load_graph(self, adj_matrix: np.ndarray):
        G = nx.from_numpy_array(adj_matrix)
        G.remove_edges_from(nx.selfloop_edges(G))
        self._graph = G
        n = G.number_of_nodes()
        k = 1.5 / np.sqrt(n) if n > 1 else 1.0
        self._pos = nx.spring_layout(G, seed=42, k=k)
        self._render(communities=None)

    # ------------------------------------------------------------------
    def show_communities(self, communities: Dict[int, int]):
        self._render(communities=communities)

    # ------------------------------------------------------------------
    def _render(self, communities: Optional[Dict[int, int]]):
        if self._graph is None:
            return

        G = self._graph
        n = G.number_of_nodes()

        self.ax.clear()
        self.ax.set_facecolor(self.BG)
        self.fig.patch.set_facecolor(self.BG)

        # Node colors
        if communities is None:
            node_colors = [self.DEFAULT_NODE] * n
            title = f'{n} nodes · {G.number_of_edges()} edges'
        else:
            comm_ids = sorted(set(communities.values()))
            num_comm = len(comm_ids)
            cmap = cm.get_cmap('tab20' if num_comm <= 20 else 'hsv', max(num_comm, 1))
            color_map = {c: cmap(i) for i, c in enumerate(comm_ids)}
            node_colors = [color_map.get(communities.get(v, 0), self.DEFAULT_NODE) for v in G.nodes()]
            title = f'{num_comm} communities detected'

        node_size = max(100, min(500, 16000 // n))
        show_labels = n < 100

        self._edge_collection = nx.draw_networkx_edges(
            G, pos=self._pos, ax=self.ax,
            edge_color=self.EDGE_COLOR,
            width=0.8, alpha=0.9,
        )
        self._node_list = list(G.nodes())
        self._node_collection = nx.draw_networkx_nodes(
            G, pos=self._pos, ax=self.ax,
            node_color=node_colors,
            node_size=node_size,
        )
        self._label_texts = {}
        if show_labels:
            self._label_texts = nx.draw_networkx_labels(
                G, pos=self._pos, ax=self.ax,
                font_size=7, font_color='black',
            )

        self._base_node_size = node_size
        self._base_font_size = 7

        try:
            self.ax.callbacks.disconnect(self._zoom_cid)
        except AttributeError:
            pass

        self.ax.set_title(title, color=self.TEXT_COLOR, fontsize=11, pad=10)
        self.ax.axis('off')
        self.fig.tight_layout()
        self.draw()

        self._base_xlim = self.ax.get_xlim()
        self._zoom_cid = self.ax.callbacks.connect('xlim_changed', self._on_zoom)

    # ------------------------------------------------------------------
    def _on_zoom(self, ax):
        if self._node_collection is None or self._base_xlim is None:
            return
        base_width = self._base_xlim[1] - self._base_xlim[0]
        cur_width = ax.get_xlim()[1] - ax.get_xlim()[0]
        if cur_width == 0:
            return
        zoom = base_width / cur_width
        new_size = min(self._base_node_size * (zoom ** 2), 1000)
        self._node_collection.set_sizes([new_size] * len(self._node_collection.get_offsets()))
        max_font_size = self._base_font_size * (1000 / self._base_node_size) ** 0.5
        new_font_size = min(self._base_font_size * zoom, max_font_size)
        for text in self._label_texts.values():
            text.set_fontsize(new_font_size)
        self.draw_idle()

    # ------------------------------------------------------------------
    def _nearest_node(self, x, y):
        """Return (node, dist_in_data_coords) closest to (x, y)."""
        nearest, min_dist = None, float('inf')
        for node, (nx_, ny_) in self._pos.items():
            d = ((x - nx_) ** 2 + (y - ny_) ** 2) ** 0.5
            if d < min_dist:
                min_dist, nearest = d, node
        return nearest, min_dist

    def _pixel_to_data_radius(self, px=15):
        """Convert a pixel radius to data-space radius for hit-testing."""
        disp = self.ax.transData.inverted()
        x0 = disp.transform((0, 0))[0]
        x1 = disp.transform((px, 0))[0]
        return abs(x1 - x0)

    def _on_mouse_press(self, event):
        if event.button != 1 or self._pos is None:
            return
        if self._toolbar and self._toolbar.mode:
            return
        if event.inaxes != self.ax or event.xdata is None:
            return
        node, dist = self._nearest_node(event.xdata, event.ydata)
        if dist <= self._pixel_to_data_radius(25):
            self._dragging_node = node
            # dezactivam toolbar pe durata drag-ului
            if self._toolbar:
                self._toolbar.set_message('')
                self._saved_toolbar_mode = self._toolbar.mode
                self._toolbar.mode = ''

    def _on_mouse_move(self, event):
        if self._dragging_node is None:
            return
        # daca mouse-ul e in axa folosim coordonatele directe,
        # altfel convertim din display coords
        if event.xdata is not None and event.ydata is not None:
            x, y = event.xdata, event.ydata
        elif event.x is not None and event.y is not None:
            try:
                x, y = self.ax.transData.inverted().transform((event.x, event.y))
            except Exception:
                return
        else:
            return

        node = self._dragging_node
        self._pos[node] = (x, y)

        offsets = self._node_collection.get_offsets().copy()
        idx = self._node_list.index(node)
        offsets[idx] = [x, y]
        self._node_collection.set_offsets(offsets)

        if self._edge_collection is not None:
            G = self._graph
            segments = [[self._pos[u], self._pos[v]] for u, v in G.edges()]
            self._edge_collection.set_segments(segments)

        if node in self._label_texts:
            self._label_texts[node].set_position((x, y))

        self.draw_idle()

    def _on_mouse_release(self, _event):
        if self._dragging_node is not None:
            # restauram modul toolbar
            if self._toolbar:
                saved = getattr(self, '_saved_toolbar_mode', '')
                self._toolbar.mode = saved
        self._dragging_node = None


# ======================================================================
class MainWindow(QMainWindow):

    
    UPLOADED_KEY = '__uploaded__'

    def __init__(self):
        super().__init__()
        self.setWindowTitle('QLCD — Community Detection')
        self.setMinimumSize(1200, 720)

        self._adj_matrix: Optional[np.ndarray] = None
        self._ground_truth: Optional[Dict[int, int]] = None
        self._worker: Optional[AlgorithmWorker] = None
        self._uploaded_cfg: Optional[Dict] = None

        self._build_ui()
        self._apply_styles()
        self._on_dataset_changed(0)   # populate default params

    # ------------------------------------------------------------------
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        # ── Sidebar ──────────────────────────────────────────────────
        sidebar = QWidget()
        sidebar.setFixedWidth(290)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(8)

        # Dataset
        ds_group = QGroupBox('Dataset')
        ds_form = QFormLayout(ds_group)
        ds_form.setSpacing(6)

        self.upload_btn = QPushButton('Upload dataset')
        self.upload_btn.clicked.connect(self._upload_dataset)
        ds_form.addRow(self.upload_btn)

        self.dataset_combo = QComboBox()
        for key, cfg in DATASETS.items():
            self.dataset_combo.addItem(cfg['name'], key)
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)
        ds_form.addRow('Data:', self.dataset_combo)

        self.graph_info = QLabel('Not loaded')
        self.graph_info.setWordWrap(True)
        ds_form.addRow('Info:', self.graph_info)

        self.load_btn = QPushButton('Load Graph')
        self.load_btn.clicked.connect(self._load_graph)
        ds_form.addRow(self.load_btn)

        sb.addWidget(ds_group)

        # Algorithm parameters
        algo_group = QGroupBox('Algorithm')
        algo_form = QFormLayout(algo_group)
        algo_form.setSpacing(6)

        self.algo_combo = QComboBox()
        self.algo_combo.addItem('QLCD  (best modularity)', 'qlcd')
        self.algo_combo.addItem('QLCD2 (last episode)', 'qlcd2')
        algo_form.addRow('Variant:', self.algo_combo)

        self.alpha_spin = QDoubleSpinBox()
        self.alpha_spin.setRange(0.001, 1.0)
        self.alpha_spin.setSingleStep(0.05)
        self.alpha_spin.setDecimals(3)
        algo_form.addRow('Learning rate (α):', self.alpha_spin)

        self.kappa_spin = QSpinBox()
        self.kappa_spin.setRange(100, 100_000)
        self.kappa_spin.setSingleStep(500)
        algo_form.addRow('Episodes (κ):', self.kappa_spin)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9999)
        self.seed_spin.setValue(42)
        algo_form.addRow('Random seed:', self.seed_spin)

        sb.addWidget(algo_group)

        # Run button + progress
        self.run_btn = QPushButton('Run Detection')
        self.run_btn.setObjectName('run_btn')
        self.run_btn.setMinimumHeight(38)
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._run_detection)
        sb.addWidget(self.run_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat('Idle')
        self.progress_bar.setTextVisible(True)
        sb.addWidget(self.progress_bar)

        # Results
        res_group = QGroupBox('Results')
        res_layout = QVBoxLayout(res_group)
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setFont(QFont('Courier New', 9))
        self.results_text.setMinimumHeight(170)
        res_layout.addWidget(self.results_text)
        sb.addWidget(res_group)

        sb.addStretch()

        # ── Canvas area ───────────────────────────────────────────────
        canvas_widget = QWidget()
        canvas_layout = QVBoxLayout(canvas_widget)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(2)

        self.canvas = GraphCanvas()
        REMOVE = {'Subplots', 'Customize'}
        NavigationToolbar2QT.toolitems = [
            t for t in NavigationToolbar2QT.toolitems if t[0] not in REMOVE
        ]
        toolbar = NavigationToolbar2QT(self.canvas, canvas_widget)
        self.canvas._toolbar = toolbar

        canvas_layout.addWidget(toolbar)
        canvas_layout.addWidget(self.canvas)

        # ── Splitter ──────────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(sidebar)
        splitter.addWidget(canvas_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        root_layout.addWidget(splitter)

    # ------------------------------------------------------------------
    def _apply_styles(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #1e1e2e;
                color: #cdd6f4;
            }
            QGroupBox {
                border: 1px solid #45475a;
                border-radius: 6px;
                margin-top: 14px;
                padding-top: 6px;
                font-weight: bold;
                color: #89b4fa;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            QPushButton {
                background-color: #ffffff;
                border: 1px solid #45475a;
                border-radius: 4px;
                padding: 6px 12px;
                color: #1e1e2e;
                font-weight: bold;
            }
            QPushButton:hover   { background-color: #e0e0e0; }
            QPushButton:pressed { background-color: #89b4fa; }
            QPushButton:disabled { background-color: #181825; color: #585b70; }

            QPushButton#run_btn {
                background-color: #ffffff;
                color: #1e1e2e;
                font-weight: bold;
            }
            QPushButton#run_btn:hover    { background-color: #e0e0e0; }
            QPushButton#run_btn:disabled { background-color: #181825; color: #585b70; }

            QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #313244;
                border: 1px solid #45475a;
                border-radius: 4px;
                padding: 4px;
                color: #cdd6f4;
            }
            QComboBox::drop-down { border: none; }

            QTextEdit {
                background-color: #181825;
                border: 1px solid #45475a;
                border-radius: 4px;
                color: #a6e3a1;
            }
            QProgressBar {
                background-color: #ffffff;
                border: 1px solid #45475a;
                border-radius: 4px;
                text-align: center;
                color: #1e1e2e;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #89b4fa;
                border-radius: 4px;
            }
            QLabel { color: #cdd6f4; }
            QSplitter::handle { background-color: #45475a; width: 2px; }
            QToolBar { background-color: #1e1e2e; border: none; }
            QToolButton {
                background-color: #ffffff;
                border: 1px solid #45475a;
                border-radius: 4px;
                padding: 3px;
                color: #1e1e2e;
            }
            QToolButton:hover   { background-color: #e0e0e0; }
            QToolButton:pressed { background-color: #89b4fa; }
            QToolButton:checked { background-color: #b4befe; }
        """)

    # ------------------------------------------------------------------
    def _upload_dataset(self):
        
        start_dir = (Path(__file__).parent / '..' / 'data' / 'graphs').resolve()
        start = str(start_dir) if start_dir.exists() else ''

        graph_file, _ = QFileDialog.getOpenFileName(
            self, 'Select graph file', start,
            'Graph files (*.mtx);;All files (*)'
        )
        if not graph_file:
            return

        gt_file = ''
        reply = QMessageBox.question(
            self, 'Ground truth',
            'Do you have a ground-truth file for this dataset?\n'
            '(needed to compute NMI)',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            gt_file, _ = QFileDialog.getOpenFileName(
                self, 'Select ground-truth file', str(Path(graph_file).parent),
                'CSV files (*.csv);;All files (*)'
            )

        name = Path(graph_file).stem
        self._uploaded_cfg = {
            'graph': graph_file,
            'ground_truth': gt_file,
            'name': name,
        }

        
        label = f'{name}  (uploaded)'
        idx = self.dataset_combo.findData(self.UPLOADED_KEY)
        if idx == -1:
            self.dataset_combo.addItem(label, self.UPLOADED_KEY)
            idx = self.dataset_combo.findData(self.UPLOADED_KEY)
        else:
            self.dataset_combo.setItemText(idx, label)

        self.dataset_combo.setCurrentIndex(idx)
        self._on_dataset_changed(idx)  

    # ------------------------------------------------------------------
    def _current_cfg(self) -> Dict:
        
        key = self.dataset_combo.currentData()
        if key == self.UPLOADED_KEY and self._uploaded_cfg:
            return self._uploaded_cfg
        return DATASETS.get(key, {})

    @staticmethod
    def _resolve(path_str: str) -> Path:
        
        p = Path(path_str)
        return p if p.is_absolute() else (Path(__file__).parent / p)

    # ------------------------------------------------------------------
    def _on_dataset_changed(self, _index):
        key = self.dataset_combo.currentData()
        if key in DATASETS:
            cfg = DATASETS[key]
            self.alpha_spin.setValue(cfg['alpha'])
            self.kappa_spin.setValue(cfg['kappa'])
        self._adj_matrix = None
        self._ground_truth = None
        self.graph_info.setText('Not loaded')
        self.run_btn.setEnabled(False)
        self.results_text.clear()
        self.progress_bar.setFormat('Idle')
        self.progress_bar.setValue(0)

    # ------------------------------------------------------------------
    def _load_graph(self):
        cfg = self._current_cfg()
        if not cfg:
            return

        graph_path = self._resolve(cfg['graph'])
        gt_raw = cfg.get('ground_truth')
        gt_path = self._resolve(gt_raw) if gt_raw else None

        if not graph_path.exists():
            QMessageBox.warning(self, 'File not found', f'Graph file not found:\n{graph_path}')
            return

        try:
            self.graph_info.setText('Loading…')
            QApplication.processEvents()

            adj, num_nodes = load_mtx_graph(str(graph_path))
            num_edges = int(np.sum(adj) / 2)
            self._adj_matrix = adj

            self._ground_truth = None
            if gt_path and gt_path.exists():
                self._ground_truth = load_ground_truth(str(gt_path))
                num_true = len(set(self._ground_truth.values()))
                gt_line = f'\n{num_true} true communities'
            else:
                gt_line = ''

            self.graph_info.setText(f'{num_nodes} nodes\n{num_edges} edges{gt_line}')

            self.canvas.load_graph(self._adj_matrix)
            self.run_btn.setEnabled(True)
            self.results_text.clear()
            self.progress_bar.setFormat('Graph loaded')
            self.progress_bar.setValue(1)

        except Exception as exc:
            QMessageBox.critical(self, 'Error loading graph', str(exc))
            self.graph_info.setText('Error loading')

    # ------------------------------------------------------------------
    def _run_detection(self):
        if self._adj_matrix is None:
            return

        self.run_btn.setEnabled(False)
        self.load_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)   # indeterminate spinner
        self.progress_bar.setFormat('Running…')
        self.results_text.clear()

        self._worker = AlgorithmWorker(
            adj_matrix=self._adj_matrix,
            ground_truth=self._ground_truth,
            variant=self.algo_combo.currentData(),
            alpha=self.alpha_spin.value(),
            kappa=self.kappa_spin.value(),
            seed=self.seed_spin.value(),
        )
        self._worker.finished.connect(self._on_finished)
        self._worker.progress.connect(self._on_progress)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    # ------------------------------------------------------------------
    def _on_progress(self, msg: str):
        self.progress_bar.setFormat(msg)

    def _on_finished(self, communities: dict, stats: dict):
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(1)
        self.progress_bar.setFormat('Done')
        self.run_btn.setEnabled(True)
        self.load_btn.setEnabled(True)

        lines = [
            f"Modularity  : {stats['modularity']:.4f}",
        ]
        if stats['nmi'] is not None:
            lines.append(f"NMI         : {stats['nmi']:.4f}")
        lines.append(f"Time        : {stats['time']:.2f}s")

        key = self.dataset_combo.currentData()
        cfg = DATASETS.get(key, {})
        if 'expected_nmi' in cfg:
            lines += [
                '',
                f"─── Paper reference ───",
                f"Expected NMI : {cfg['expected_nmi']:.4f}",
                f"Expected Mod : {cfg['expected_modularity']:.4f}",
            ]

        self.results_text.setPlainText('\n'.join(lines))
        self.canvas.show_communities(communities)

    def _on_error(self, msg: str):
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat('Error')
        self.run_btn.setEnabled(True)
        self.load_btn.setEnabled(True)
        QMessageBox.critical(self, 'Algorithm error', msg)


# ======================================================================
def main():
    app = QApplication(sys.argv)
    app.setApplicationName('QLCD Community Detection')
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
