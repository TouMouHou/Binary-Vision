import importlib
import os
import threading
import time
import tracemalloc
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from PIL import Image

from union_find import union_find
from DFS import RecursiveDFS
from Helper import (
    find_white_regions,
    regions_to_labeled_matrix,
)

COMPLEXITY = {
    "Iterative DFS": ("O(H * W)", "O(H * W)"),
    "Recursive DFS": ("O(H * W)", "O(H * W)"),
    "Union-Find": ("O(H * W * α(N))", "O(H * W)"),
}

ACTION_4_NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
ACTION_8_NEIGHBORS = ACTION_4_NEIGHBORS + [(1, 1), (1, -1), (-1, 1), (-1, -1)]

GRAPH_SCALES = (0.2, 0.4, 0.6, 0.8, 1.0)
ALGO_COLORS = {
    "Iterative DFS": "#1f77b4",
    "Recursive DFS": "#d62728",
    "Union-Find": "#2ca02c",
}


def load_union_find_runner():
    
    for mod_name in ("UnionFind", "union_find", "CCL_UnionFind", "ccl_union_find"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for fn_name in (
            "union_find_ccl",
            "ccl_union_find",
            "label_components_union_find",
            "find_white_regions_uf",
            "union_find",
        ):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                return fn
    return None

UNION_FIND_FN = load_union_find_runner()


def to_binary(pil_img: Image.Image, threshold: int) -> np.ndarray:
    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    return np.where(gray >= threshold, 255, 0).astype(np.uint8)


def run_algo(name: str, binary_img: np.ndarray, neighbors):
    if name == "Iterative DFS":
        regions = find_white_regions(binary_img, neighbors)
        return regions_to_labeled_matrix(regions, binary_img.shape)

    if name == "Recursive DFS":
        regions = find_white_regions(binary_img, neighbors, dfs_func=RecursiveDFS)
        return regions_to_labeled_matrix(regions, binary_img.shape)

    if name in ("Union-Find", "union_find"):
        if UNION_FIND_FN is None:
            raise ImportError("union_find.py not found next to UIalgo.py")
        connectivity = 4 if len(neighbors) == 4 else 8
        result = UNION_FIND_FN(binary_img, connectivity)
        labeled, count = result
        return np.asarray(labeled, dtype=np.int32), int(count)

    raise ValueError(f"unknown algorithm: {name}")


def colorize(labeled: np.ndarray, count: int) -> np.ndarray:
    if count <= 0:
        return np.zeros((*labeled.shape, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)
    palette = rng.integers(50, 256, size=(count + 1, 3), dtype=np.uint8)
    palette[0] = [0, 0, 0]
    return palette[np.clip(labeled, 0, count)]


def measure(name: str, binary_img: np.ndarray, neighbors):
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        labeled, count = run_algo(name, binary_img.copy(), neighbors)
        ms = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return str(count), f"{ms:.2f} ms", f"{peak / 1024:.1f} KB", labeled, count
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return type(exc).__name__, f"{ms:.2f} ms", f"{peak / 1024:.1f} KB", None, 0


def scaled_binary(pil_img: Image.Image, threshold: int, scale: float) -> np.ndarray:
    if scale != 1.0:
        w, h = pil_img.size
        pil_img = pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.NEAREST)
    return to_binary(pil_img, threshold)


def benchmark(pil_img, threshold, neighbors, progress=None):
    """Run every algorithm on several sizes of the image.

    Time and memory are measured in separate runs, because tracemalloc slows
    the code down and would distort the timings.
    Returns (data, failed):
      data[name]   = {"pixels": [...], "time": [ms...], "memory": [KB...]}
      failed[name] = (pixels where it stopped, reason)
    """
    data = {name: {"pixels": [], "time": [], "memory": []} for name in COMPLEXITY}
    failed = {}
    steps = len(GRAPH_SCALES)

    for i, scale in enumerate(GRAPH_SCALES):
        binary = scaled_binary(pil_img, threshold, scale)
        n_pixels = int(binary.size)

        for name in COMPLEXITY:
            if name in failed:
                continue
            try:
                
                best = None
                for _ in range(3):
                    t0 = time.perf_counter()
                    run_algo(name, binary.copy(), neighbors)
                    ms = (time.perf_counter() - t0) * 1000.0
                    best = ms if best is None else min(best, ms)
                    if best > 200:
                        break
                
                tracemalloc.start()
                try:
                    run_algo(name, binary.copy(), neighbors)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()

                data[name]["pixels"].append(n_pixels)
                data[name]["time"].append(best)
                data[name]["memory"].append(peak / 1024.0)
            except RecursionError:
                failed[name] = (n_pixels, "RecursionError (region too deep for recursion)")
            except Exception as exc:
                failed[name] = (n_pixels, type(exc).__name__)

        if progress:
            progress((i + 1) / steps)

    return data, failed


class GraphWindow:
    """Panel (inside the main window) showing time / memory growth of all algorithms."""

    def __init__(self, parent):
        self.win = ttk.Frame(parent)

        self.status = ttk.Label(self.win, text="Computing...", padding=6)
        self.status.pack(fill=tk.X)
        self.bar = ttk.Progressbar(self.win, maximum=1.0)
        self.bar.pack(fill=tk.X, padx=8)

        self.fig = Figure(figsize=(10.5, 4.8), dpi=100)
        self.ax_t = self.fig.add_subplot(1, 2, 1)
        self.ax_m = self.fig.add_subplot(1, 2, 2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.win)
        tb_frame = ttk.Frame(self.win)
        tb_frame.pack(side=tk.BOTTOM, fill=tk.X)
        NavigationToolbar2Tk(self.canvas, tb_frame)
        self.note = ttk.Label(self.win, text="", foreground="#b00020", padding=(8, 0))
        self.note.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        self._progress = 0.0
        self._result = None
        self.key = None

    def alive(self) -> bool:
        return bool(self.win.winfo_exists())

    def start(self, pil_img, threshold, neighbors, key):
        self.key = key
        self._result = None
        self._progress = 0.0
        self.bar["value"] = 0
        self.bar.pack(fill=tk.X, padx=8, before=self.canvas.get_tk_widget())
        self.status.config(text="Computing... (running every algorithm on several image sizes)")

        def work():
            res = benchmark(pil_img, threshold, neighbors,
                            progress=lambda p: setattr(self, "_progress", p))
            self._result = res

        threading.Thread(target=work, daemon=True).start()
        self.win.after(100, self._poll)

    def _poll(self):
        if not self.alive():
            return
        self.bar["value"] = self._progress
        if self._result is None:
            self.win.after(100, self._poll)
            return
        self.bar.pack_forget()
        self._draw(*self._result)

    def _draw(self, data, failed):
        self.status.config(
            text="Theoretical time: O(H x W) for all three (Union-Find: O(H x W x alpha(N))).  "
                 "Measured curves should grow roughly linearly with the number of pixels."
        )
        for ax, field, title, ylabel in (
            (self.ax_t, "time", "Execution time vs image size", "Time (ms)"),
            (self.ax_m, "memory", "Peak memory vs image size", "Memory (KB)"),
        ):
            ax.clear()
            ref_done = False
            for name, d in data.items():
                if not d["pixels"]:
                    continue
                ax.plot(d["pixels"], d[field], marker="o", linewidth=2,
                        color=ALGO_COLORS.get(name), label=name)
                if not ref_done:
                    x = np.array(d["pixels"], dtype=float)
                    y_last = d[field][-1]
                    ax.plot(x, y_last * x / x[-1], "--", color="gray", linewidth=1,
                            label="O(H x W) reference")
                    ref_done = True
            for name, (n_px, _reason) in failed.items():
                ax.axvline(n_px, color=ALGO_COLORS.get(name), linestyle=":", alpha=0.7)
            ax.set_title(title)
            ax.set_xlabel("Image size (pixels = H x W)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        if failed:
            self.note.config(text="  |  ".join(
                f"{n}: stopped at {px:,} px - {why}" for n, (px, why) in failed.items()))
        else:
            self.note.config(text="")
        self.fig.tight_layout()
        self.canvas.draw_idle()


class CCLUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("CCL UI")
        self.root.geometry("1150x740")

        self.pil_img = None
        self.binary_img = None
        self.results = {}

        toolbar = ttk.Frame(root, padding=8)
        toolbar.pack(fill=tk.X)

        ttk.Button(toolbar, text="Choose Picture", command=self.pick_image).pack(side=tk.LEFT, padx=(0, 8))

        self.conn_var = tk.StringVar(value="4-Connectivity")
        ttk.Combobox(
            toolbar,
            textvariable=self.conn_var,
            values=["4-Connectivity", "8-Connectivity"],
            state="readonly",
            width=15,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(toolbar, text="Threshold:").pack(side=tk.LEFT)
        self.thresh_var = tk.IntVar(value=128)
        ttk.Scale(
            toolbar,
            from_=1,
            to=254,
            orient=tk.HORIZONTAL,
            variable=self.thresh_var,
            command=lambda _: self._on_thresh_change(),
            length=110,
        ).pack(side=tk.LEFT, padx=(4, 4))
        self.thresh_lbl = ttk.Label(toolbar, text="128", width=4)
        self.thresh_lbl.pack(side=tk.LEFT, padx=(0, 8))

        self.run_btn = ttk.Button(toolbar, text="Run", command=self.run_all, state=tk.DISABLED)
        self.run_btn.pack(side=tk.LEFT)

        self.graph_btn = ttk.Button(toolbar, text="GRAPH", command=self.show_graph)
        self.graph_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.graph_win = None

        self.file_lbl = ttk.Label(toolbar, text="")
        self.file_lbl.pack(side=tk.LEFT, padx=10)

        self.main_view = ttk.Frame(root)
        self.main_view.pack(fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(10, 4.2), dpi=100)
        self.ax1 = self.fig.add_subplot(1, 2, 1)
        self.ax2 = self.fig.add_subplot(1, 2, 2)
        self.ax1.axis("off")
        self.ax2.axis("off")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.main_view)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8)

        cols = ("algo", "components", "time", "memory", "time_c", "space_c")
        self.table = ttk.Treeview(self.main_view, columns=cols, show="headings", height=4)
        headers = {
            "algo": "Algorithm",
            "components": "Components",
            "time": "Execution Time",
            "memory": "Peak Memory",
            "time_c": "Time Complexity",
            "space_c": "Space Complexity",
        }
        for c in cols:
            self.table.heading(c, text=headers[c])
            self.table.column(c, width=165, anchor=tk.W)
        self.table.pack(fill=tk.X, padx=8, pady=8)
        self.table.bind("<<TreeviewSelect>>", self._on_select)

        self._reset_table()

    def _reset_table(self):
        self.table.delete(*self.table.get_children())
        for name, (tc, sc) in COMPLEXITY.items():
            self.table.insert("", tk.END, iid=name, values=(name, "-", "-", "-", tc, sc))

    def _on_thresh_change(self):
        self.thresh_lbl.config(text=str(int(self.thresh_var.get())))
        if self.pil_img is not None:
            self.binary_img = to_binary(self.pil_img, int(self.thresh_var.get()))
            self._render(None, 0)

    def pick_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self.pil_img = Image.open(path)
            self.binary_img = to_binary(self.pil_img, int(self.thresh_var.get()))
            h, w = self.binary_img.shape
            self.file_lbl.config(text=f"{os.path.basename(path)} ({w}x{h})")
            self.run_btn.config(state=tk.NORMAL)
            self._render(None, 0)
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _render(self, labeled, count):
        self.ax1.clear()
        self.ax2.clear()
        self.ax1.axis("off")
        self.ax2.axis("off")

        if self.pil_img is not None:
            self.ax1.imshow(np.asarray(self.pil_img))
            self.ax1.set_title("Input")

        if labeled is not None:
            self.ax2.imshow(colorize(labeled, count))
            self.ax2.set_title(f"Components: {count}")
        elif self.binary_img is not None:
            self.ax2.imshow(self.binary_img, cmap="gray", vmin=0, vmax=255)
            self.ax2.set_title("Binary")

        self.canvas.draw_idle()

    def show_graph(self):
        """GRAPH button: show the complexity graph in this same window (toggle)."""
        if self.graph_win is not None and self.graph_win.win.winfo_ismapped():
            self.graph_win.win.pack_forget()
            self.main_view.pack(fill=tk.BOTH, expand=True)
            self.graph_btn.config(text="GRAPH")
            return

        if self.pil_img is None:
            messagebox.showinfo("GRAPH", "Choose a picture first.")
            return

        threshold = int(self.thresh_var.get())
        neighbors = ACTION_4_NEIGHBORS if self.conn_var.get() == "4-Connectivity" else ACTION_8_NEIGHBORS
        key = (id(self.pil_img), threshold, len(neighbors))

        if self.graph_win is None:
            self.graph_win = GraphWindow(self.root)

        self.main_view.pack_forget()
        self.graph_win.win.pack(fill=tk.BOTH, expand=True)
        self.graph_btn.config(text="BACK")

        if self.graph_win.key != key:
            self.graph_win.start(self.pil_img, threshold, neighbors, key)

    def run_all(self):
        if self.pil_img is None:
            return
        self.binary_img = to_binary(self.pil_img, int(self.thresh_var.get()))
        neighbors = ACTION_4_NEIGHBORS if self.conn_var.get() == "4-Connectivity" else ACTION_8_NEIGHBORS

        self.results.clear()
        self.table.delete(*self.table.get_children())

        shown = False
        for name in COMPLEXITY:
            comp_str, t_str, m_str, labeled, count = measure(name, self.binary_img, neighbors)
            self.results[name] = (labeled, count)
            tc, sc = COMPLEXITY[name]
            self.table.insert("", tk.END, iid=name, values=(name, comp_str, t_str, m_str, tc, sc))
            if labeled is not None and not shown:
                self._render(labeled, count)
                self.table.selection_set(name)
                shown = True

    def _on_select(self, _event):
        sel = self.table.selection()
        if not sel:
            return
        labeled, count = self.results.get(sel[0], (None, 0))
        if labeled is not None:
            self._render(labeled, count)
