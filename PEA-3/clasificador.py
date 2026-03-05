"""
Clasificador en Tiempo Real — Modelo PEA-3
Teachable Machine (Keras) + Cámara Web
Requiere: pip install tensorflow pillow numpy opencv-python
"""

import tkinter as tk
from tkinter import filedialog
import threading
import os
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

# ─── Rutas del modelo ────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "keras", "keras_Model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "keras", "labels.txt")

# ─── Colores ─────────────────────────────────────────────────────────
BG      = "#0a0a0f"
SURFACE = "#12121a"
BORDER  = "#1e1e2e"
ACCENT  = "#00ffcc"
ACCENT2 = "#7c3aed"
TEXT    = "#e8e8f0"
MUTED   = "#5a5a7a"
WHITE   = "#ffffff"
RED     = "#ff4466"

class ClasificadorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Clasificador PEA-3 — Tiempo Real")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        self.root.geometry("820x620")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.model       = None
        self.class_names = []
        self.cap         = None
        self.running     = False
        self.mode        = "camera"
        self.current_image_path = None
        self._after_id   = None

        self._build_ui()
        self._load_model_async()

    # ════════════════════════════════════════════════════════════════
    #  UI
    # ════════════════════════════════════════════════════════════════
    def _build_ui(self):
        hdr = tk.Frame(self.root, bg=BG)
        hdr.pack(fill="x", padx=28, pady=(22, 4))
        tk.Label(hdr, text="// Teachable Machine · PEA-3",
                 bg=BG, fg=ACCENT, font=("Courier", 10)).pack(anchor="w")
        tk.Label(hdr, text="Clasificador en Tiempo Real",
                 bg=BG, fg=WHITE, font=("Helvetica", 22, "bold")).pack(anchor="w")
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x", padx=28, pady=10)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=28)

        # ── LEFT: video ──────────────────────────────────────────────
        left = tk.Frame(body, bg=SURFACE, highlightthickness=1,
                        highlightbackground=BORDER)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        bar = tk.Frame(left, bg=SURFACE)
        bar.pack(fill="x", padx=10, pady=7)
        for c in [RED, "#f59e0b", ACCENT]:
            tk.Label(bar, text="●", bg=SURFACE, fg=c,
                     font=("Helvetica", 8)).pack(side="left", padx=2)
        self.panel_title = tk.Label(bar, text="CÁMARA EN VIVO", bg=SURFACE,
                                    fg=MUTED, font=("Courier", 9))
        self.panel_title.pack(side="left", padx=6)
        tk.Frame(left, bg=BORDER, height=1).pack(fill="x")

        self.canvas = tk.Canvas(left, width=480, height=360,
                                bg="#07070d", bd=0, highlightthickness=0)
        self.canvas.pack()
        self._placeholder = self.canvas.create_text(
            240, 180, text="Sin señal", fill=MUTED, font=("Courier", 12))

        btn_row = tk.Frame(left, bg=SURFACE)
        btn_row.pack(fill="x", padx=10, pady=8)

        self.btn_cam = tk.Button(
            btn_row, text="📷  Iniciar cámara",
            bg=ACCENT2, fg=WHITE, font=("Courier", 9, "bold"),
            bd=0, relief="flat", cursor="hand2", padx=8, pady=6,
            activebackground="#9d4edd", activeforeground=WHITE,
            command=self._toggle_camera)
        self.btn_cam.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.btn_img = tk.Button(
            btn_row, text="🖼  Imagen",
            bg=SURFACE, fg=ACCENT, font=("Courier", 9, "bold"),
            bd=0, relief="flat", cursor="hand2", padx=8, pady=6,
            highlightthickness=1, highlightbackground=ACCENT,
            activebackground=ACCENT, activeforeground=BG,
            command=self._select_image)
        self.btn_img.pack(side="left", fill="x", expand=True)

        # ── RIGHT: results ───────────────────────────────────────────
        right = tk.Frame(body, bg=SURFACE, highlightthickness=1,
                         highlightbackground=BORDER, width=240)
        right.pack(side="right", fill="both")
        right.pack_propagate(False)

        bar2 = tk.Frame(right, bg=SURFACE)
        bar2.pack(fill="x", padx=10, pady=7)
        for c in [RED, "#f59e0b", ACCENT]:
            tk.Label(bar2, text="●", bg=SURFACE, fg=c,
                     font=("Helvetica", 8)).pack(side="left", padx=2)
        tk.Label(bar2, text="PREDICCIÓN", bg=SURFACE, fg=MUTED,
                 font=("Courier", 9)).pack(side="left", padx=6)
        tk.Frame(right, bg=BORDER, height=1).pack(fill="x")

        top_box = tk.Frame(right, bg="#0d1a15",
                           highlightthickness=1, highlightbackground="#1a3d2e")
        top_box.pack(fill="x", padx=10, pady=(12, 6))
        tk.Label(top_box, text="// CLASE DETECTADA", bg="#0d1a15",
                 fg=ACCENT, font=("Courier", 8)).pack(anchor="w", padx=10, pady=(8, 2))
        self.top_class_var = tk.StringVar(value="—")
        tk.Label(top_box, textvariable=self.top_class_var,
                 bg="#0d1a15", fg=WHITE, font=("Helvetica", 14, "bold"),
                 wraplength=200, justify="left").pack(anchor="w", padx=10, pady=(0, 8))

        conf_row = tk.Frame(right, bg=SURFACE)
        conf_row.pack(fill="x", padx=10, pady=(0, 10))
        tk.Label(conf_row, text="Confianza:", bg=SURFACE, fg=MUTED,
                 font=("Courier", 9)).pack(side="left")
        self.conf_var = tk.StringVar(value="—")
        tk.Label(conf_row, textvariable=self.conf_var, bg=SURFACE,
                 fg=ACCENT, font=("Courier", 9, "bold")).pack(side="left", padx=6)

        tk.Frame(right, bg=BORDER, height=1).pack(fill="x", padx=10)

        self.bars_frame = tk.Frame(right, bg=SURFACE)
        self.bars_frame.pack(fill="both", expand=True, padx=10, pady=8)
        self.bar_widgets = []

        fps_row = tk.Frame(right, bg=SURFACE)
        fps_row.pack(fill="x", padx=10, pady=(0, 8))
        tk.Label(fps_row, text="FPS:", bg=SURFACE, fg=MUTED,
                 font=("Courier", 8)).pack(side="left")
        self.fps_var = tk.StringVar(value="—")
        tk.Label(fps_row, textvariable=self.fps_var, bg=SURFACE,
                 fg=ACCENT2, font=("Courier", 8, "bold")).pack(side="left", padx=4)

        # Status bar
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x", padx=28, pady=(8, 0))
        sb = tk.Frame(self.root, bg=BG)
        sb.pack(fill="x", padx=28, pady=5)
        self.status_dot = tk.Label(sb, text="●", bg=BG, fg=MUTED,
                                   font=("Helvetica", 9))
        self.status_dot.pack(side="left")
        self.status_var = tk.StringVar(value="Cargando modelo…")
        tk.Label(sb, textvariable=self.status_var, bg=BG, fg=MUTED,
                 font=("Courier", 9)).pack(side="left", padx=5)

    # ════════════════════════════════════════════════════════════════
    #  Barras
    # ════════════════════════════════════════════════════════════════
    def _build_bars(self, n):
        for w in self.bar_widgets:
            w[0].master.destroy()
        self.bar_widgets.clear()
        for _ in range(n):
            row = tk.Frame(self.bars_frame, bg=SURFACE)
            row.pack(fill="x", pady=3)
            lbl_var = tk.StringVar(value="—")
            pct_var = tk.StringVar(value="0%")
            top_row = tk.Frame(row, bg=SURFACE)
            top_row.pack(fill="x")
            tk.Label(top_row, textvariable=lbl_var, bg=SURFACE, fg=TEXT,
                     font=("Helvetica", 9, "bold"), anchor="w").pack(side="left")
            tk.Label(top_row, textvariable=pct_var, bg=SURFACE, fg=ACCENT,
                     font=("Courier", 8, "bold")).pack(side="right")
            track = tk.Canvas(row, bg=BORDER, height=4,
                              bd=0, highlightthickness=0)
            track.pack(fill="x", pady=(2, 0))
            fill_id = track.create_rectangle(0, 0, 0, 4, fill=ACCENT2, width=0)
            self.bar_widgets.append((lbl_var, pct_var, track, fill_id))

    def _update_bars(self, prediction, top_idx):
        for i, (lbl_var, pct_var, track, fill_id) in enumerate(self.bar_widgets):
            name = self.class_names[i].strip()[2:]
            prob = float(prediction[0][i])
            lbl_var.set(name)
            pct_var.set(f"{prob*100:.1f}%")
            track.update_idletasks()
            w = track.winfo_width()
            track.coords(fill_id, 0, 0, int(w * prob), 4)
            track.itemconfig(fill_id, fill=(ACCENT if i == top_idx else ACCENT2))

    # ════════════════════════════════════════════════════════════════
    #  Modelo
    # ════════════════════════════════════════════════════════════════
    def _load_model_async(self):
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        try:
            from keras.models import load_model
            self._set_status("Cargando modelo TensorFlow…", ACCENT)
            self.model = load_model(MODEL_PATH, compile=False)
            self.class_names = open(LABELS_PATH, "r").readlines()
            n = len(self.class_names)
            self.root.after(0, lambda: self._build_bars(n))
            self._set_status(f"Modelo listo · {n} clases · Presiona Iniciar cámara", ACCENT)
        except Exception as e:
            self._set_status(f"Error al cargar modelo: {e}", RED)

    # ════════════════════════════════════════════════════════════════
    #  Cámara
    # ════════════════════════════════════════════════════════════════
    def _toggle_camera(self):
        if self.running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        self._set_status("Iniciando camara...", ACCENT)
        self.btn_cam.config(state="disabled")
        threading.Thread(target=self._init_camera, daemon=True).start()

    def _init_camera(self):
        import time
        backends = [cv2.CAP_DSHOW, None]
        for backend in backends:
            cap = cv2.VideoCapture(0, backend) if backend is not None else cv2.VideoCapture(0)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # Warmup: descartar frames negros iniciales
            for _ in range(30):
                ret, frame = cap.read()
                if ret and frame is not None and frame.sum() > 0:
                    self.cap = cap
                    self.root.after(0, self._camera_ready)
                    return
                time.sleep(0.05)
            cap.release()
        self.root.after(0, lambda: self._set_status("No se pudo acceder a la camara. Esta en uso?", RED))
        self.root.after(0, lambda: self.btn_cam.config(state="normal"))

    def _camera_ready(self):
        import time
        self.running = True
        self.mode = "camera"
        self.btn_cam.config(text="Detener camara", bg=RED, state="normal")
        self.panel_title.config(text="CAMARA EN VIVO")
        self.canvas.delete("all")
        self._set_status("Camara activa - clasificando en tiempo real...", ACCENT)
        self._fps_counter = 0
        self._fps_time = time.time()
        self._camera_loop()

    def _stop_camera(self):
        self.running = False
        if self._after_id:
            self.root.after_cancel(self._after_id)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_cam.config(text="📷  Iniciar cámara", bg=ACCENT2)
        self.canvas.delete("all")
        self._placeholder = self.canvas.create_text(
            240, 180, text="Sin señal", fill=MUTED, font=("Courier", 12))
        self._set_status("Cámara detenida.", MUTED)
        self.fps_var.set("—")

    def _camera_loop(self):
        if not self.running:
            return
        ret, frame = self.cap.read()
        if not ret:
            self._after_id = self.root.after(30, self._camera_loop)
            return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        # Llenar canvas completamente sin bordes negros
        pil_display = ImageOps.fit(pil_img, (480, 360), Image.LANCZOS)

        photo = ImageTk.PhotoImage(pil_display)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=photo, anchor="nw")
        self.canvas._photo = photo

        if self.model:
            inp  = ImageOps.fit(pil_img, (224, 224), Image.LANCZOS)
            arr  = (np.asarray(inp).astype(np.float32) / 127.5) - 1
            data = np.expand_dims(arr, axis=0)
            pred = self.model.predict(data, verbose=0)
            top  = int(np.argmax(pred))
            label = self.class_names[top].strip()[2:]
            conf  = f"{pred[0][top]*100:.1f}%"

            self.top_class_var.set(label)
            self.conf_var.set(conf)
            self._update_bars(pred, top)

            # Overlay
            self.canvas.create_rectangle(8, 8, 14 + len(label)*8 + 70, 32,
                                         fill="#000000bb", outline="")
            self.canvas.create_text(14, 20, anchor="w",
                                    text=f"▶ {label}  {conf}",
                                    fill=ACCENT, font=("Courier", 10, "bold"))

        # FPS
        import time
        self._fps_counter += 1
        now = time.time()
        if now - self._fps_time >= 1.0:
            self.fps_var.set(str(self._fps_counter))
            self._fps_counter = 0
            self._fps_time = now

        self._after_id = self.root.after(30, self._camera_loop)

    # ════════════════════════════════════════════════════════════════
    #  Imagen estática
    # ════════════════════════════════════════════════════════════════
    def _select_image(self):
        if self.running:
            self._stop_camera()
        path = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos", "*.*")])
        if not path:
            return
        self.mode = "image"
        self.panel_title.config(text="IMAGEN ESTÁTICA")
        pil_img = Image.open(path).convert("RGB")

        preview = pil_img.copy()
        preview.thumbnail((480, 360), Image.LANCZOS)
        photo = ImageTk.PhotoImage(preview)
        self.canvas.delete("all")
        self.canvas.create_image(240, 180, image=photo, anchor="center")
        self.canvas._photo = photo

        if self.model:
            inp  = ImageOps.fit(pil_img, (224, 224), Image.LANCZOS)
            arr  = (np.asarray(inp).astype(np.float32) / 127.5) - 1
            data = np.expand_dims(arr, axis=0)
            pred = self.model.predict(data, verbose=0)
            top  = int(np.argmax(pred))
            label = self.class_names[top].strip()[2:]
            conf  = f"{pred[0][top]*100:.1f}%"
            self.top_class_var.set(label)
            self.conf_var.set(conf)
            self._update_bars(pred, top)
            self.canvas.create_rectangle(8, 8, 14 + len(label)*8 + 70, 32,
                                         fill="#000000bb", outline="")
            self.canvas.create_text(14, 20, anchor="w",
                                    text=f"▶ {label}  {conf}",
                                    fill=ACCENT, font=("Courier", 10, "bold"))
            self._set_status(f"Resultado: {label} ({conf})", ACCENT)

    # ════════════════════════════════════════════════════════════════
    #  Util
    # ════════════════════════════════════════════════════════════════
    def _set_status(self, msg, color=MUTED):
        def _do():
            self.status_var.set(msg)
            self.status_dot.config(fg=color)
        self.root.after(0, _do)

    def _on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ClasificadorApp(root)
    root.mainloop()