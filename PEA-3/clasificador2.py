"""
Clasificador Tiempo Real — PEA-3
Teachable Machine + OpenCV + Tkinter UI
"""

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk
import tkinter as tk
import threading
import time
import os

# ─── Rutas ───────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
MODEL  = os.path.join(BASE, "keras", "keras_Model.h5")
LABELS = os.path.join(BASE, "keras", "labels.txt")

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
YELLOW  = "#f59e0b"

# ─── Cargar modelo ───────────────────────────────────────────────────
print("Cargando modelo...")
np.set_printoptions(suppress=True)
from keras.models import load_model
model      = load_model(MODEL, compile=False)
class_names = open(LABELS, "r").readlines()
n_classes   = len(class_names)
print(f"Listo — {n_classes} clases: {[c.strip()[2:] for c in class_names]}")

# ═════════════════════════════════════════════════════════════════════
#  UI Tkinter
# ═════════════════════════════════════════════════════════════════════
root = tk.Tk()
root.title("Clasificador PEA-3")
root.configure(bg=BG)
root.resizable(False, False)

# ── Header ────────────────────────────────────────────────────────────
hdr = tk.Frame(root, bg=BG)
hdr.pack(fill="x", padx=24, pady=(18, 4))

tk.Label(hdr, text="// Teachable Machine · PEA-3",
         bg=BG, fg=ACCENT, font=("Courier", 10)).pack(anchor="w")
tk.Label(hdr, text="Clasificador en Tiempo Real",
         bg=BG, fg=WHITE, font=("Helvetica", 22, "bold")).pack(anchor="w")
tk.Label(hdr, text="Modelo Keras — Visión por computadora",
         bg=BG, fg=MUTED, font=("Courier", 9)).pack(anchor="w", pady=(2,0))

tk.Frame(root, bg=BORDER, height=1).pack(fill="x", padx=24, pady=10)

# ── Body ──────────────────────────────────────────────────────────────
body = tk.Frame(root, bg=BG)
body.pack(fill="both", expand=True, padx=24)

# ── LEFT: canvas video ────────────────────────────────────────────────
left = tk.Frame(body, bg=SURFACE, highlightthickness=1,
                highlightbackground=BORDER)
left.pack(side="left", fill="both", expand=True, padx=(0, 12))

cam_bar = tk.Frame(left, bg=SURFACE)
cam_bar.pack(fill="x", padx=10, pady=7)
for c in [RED, YELLOW, ACCENT]:
    tk.Label(cam_bar, text="●", bg=SURFACE, fg=c,
             font=("Helvetica", 8)).pack(side="left", padx=2)
panel_title = tk.Label(cam_bar, text="CÁMARA EN VIVO",
                       bg=SURFACE, fg=MUTED, font=("Courier", 9))
panel_title.pack(side="left", padx=6)

# dot vivo
live_dot = tk.Label(cam_bar, text="●", bg=SURFACE, fg=MUTED,
                    font=("Helvetica", 8))
live_dot.pack(side="right", padx=4)
tk.Label(cam_bar, text="EN VIVO", bg=SURFACE, fg=MUTED,
         font=("Courier", 8)).pack(side="right")

tk.Frame(left, bg=BORDER, height=1).pack(fill="x")

VIDEO_W, VIDEO_H = 540, 405
canvas = tk.Canvas(left, width=VIDEO_W, height=VIDEO_H,
                   bg="#07070d", bd=0, highlightthickness=0)
canvas.pack()
canvas.create_text(VIDEO_W//2, VIDEO_H//2, text="Iniciando cámara...",
                   fill=MUTED, font=("Courier", 12))

# footer cam
cam_foot = tk.Frame(left, bg=SURFACE)
cam_foot.pack(fill="x", padx=10, pady=6)
fps_var = tk.StringVar(value="— FPS")
tk.Label(cam_foot, textvariable=fps_var, bg=SURFACE,
         fg=MUTED, font=("Courier", 8)).pack(side="left")

# ── RIGHT: predicciones ───────────────────────────────────────────────
right = tk.Frame(body, bg=SURFACE, highlightthickness=1,
                 highlightbackground=BORDER, width=260)
right.pack(side="right", fill="both")
right.pack_propagate(False)

pred_bar = tk.Frame(right, bg=SURFACE)
pred_bar.pack(fill="x", padx=10, pady=7)
for c in [RED, YELLOW, ACCENT]:
    tk.Label(pred_bar, text="●", bg=SURFACE, fg=c,
             font=("Helvetica", 8)).pack(side="left", padx=2)
tk.Label(pred_bar, text="PREDICCIÓN", bg=SURFACE, fg=MUTED,
         font=("Courier", 9)).pack(side="left", padx=6)
tk.Frame(right, bg=BORDER, height=1).pack(fill="x")

# Top clase
top_box = tk.Frame(right, bg="#0d1a15",
                   highlightthickness=1, highlightbackground="#1a3d2e")
top_box.pack(fill="x", padx=10, pady=(12, 4))
tk.Label(top_box, text="// CLASE DETECTADA", bg="#0d1a15",
         fg=ACCENT, font=("Courier", 8)).pack(anchor="w", padx=10, pady=(8,2))
top_class_var = tk.StringVar(value="—")
tk.Label(top_box, textvariable=top_class_var, bg="#0d1a15",
         fg=WHITE, font=("Helvetica", 15, "bold"),
         wraplength=220, justify="left").pack(anchor="w", padx=10, pady=(0,8))

# Confianza
conf_row = tk.Frame(right, bg=SURFACE)
conf_row.pack(fill="x", padx=10, pady=(0, 8))
tk.Label(conf_row, text="Confianza:", bg=SURFACE, fg=MUTED,
         font=("Courier", 9)).pack(side="left")
conf_var = tk.StringVar(value="—")
tk.Label(conf_row, textvariable=conf_var, bg=SURFACE,
         fg=ACCENT, font=("Courier", 9, "bold")).pack(side="left", padx=6)

tk.Frame(right, bg=BORDER, height=1).pack(fill="x", padx=10)

# Barras
bars_frame = tk.Frame(right, bg=SURFACE)
bars_frame.pack(fill="both", expand=True, padx=10, pady=8)

bar_widgets = []  # (lbl_var, pct_var, track_canvas, fill_id)
for i in range(n_classes):
    row = tk.Frame(bars_frame, bg=SURFACE)
    row.pack(fill="x", pady=4)
    name = class_names[i].strip()[2:]

    top_row = tk.Frame(row, bg=SURFACE)
    top_row.pack(fill="x")
    lbl_var = tk.StringVar(value=name)
    pct_var = tk.StringVar(value="0%")
    tk.Label(top_row, textvariable=lbl_var, bg=SURFACE, fg=TEXT,
             font=("Helvetica", 10, "bold"), anchor="w").pack(side="left")
    tk.Label(top_row, textvariable=pct_var, bg=SURFACE, fg=ACCENT,
             font=("Courier", 9, "bold")).pack(side="right")

    track = tk.Canvas(row, bg=BORDER, height=5, bd=0, highlightthickness=0)
    track.pack(fill="x", pady=(3, 0))
    fill_id = track.create_rectangle(0, 0, 0, 5, fill=ACCENT2, width=0)
    bar_widgets.append((lbl_var, pct_var, track, fill_id))

# Status bar
tk.Frame(root, bg=BORDER, height=1).pack(fill="x", padx=24, pady=(8, 0))
sb = tk.Frame(root, bg=BG)
sb.pack(fill="x", padx=24, pady=5)
status_dot = tk.Label(sb, text="●", bg=BG, fg=MUTED, font=("Helvetica", 9))
status_dot.pack(side="left")
status_var = tk.StringVar(value="Iniciando...")
tk.Label(sb, textvariable=status_var, bg=BG, fg=MUTED,
         font=("Courier", 9)).pack(side="left", padx=5)

# ═════════════════════════════════════════════════════════════════════
#  Lógica cámara + clasificación  ← NO SE TOCA, igual al original
# ═════════════════════════════════════════════════════════════════════
running     = True
label       = "—"
confidence  = 0.0
all_preds   = [0.0] * n_classes
fps_counter = 0
fps_time    = time.time()
data        = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
frame_skip  = 0

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# dot pulsante
_dot_state = [True]
def _pulse_dot():
    if not running:
        return
    _dot_state[0] = not _dot_state[0]
    live_dot.config(fg=ACCENT if _dot_state[0] else MUTED)
    root.after(700, _pulse_dot)
_pulse_dot()

def update_ui(lbl, conf, preds):
    top_class_var.set(lbl)
    conf_var.set(f"{conf*100:.1f}%")
    status_var.set(f"Detectando: {lbl}  ({conf*100:.1f}%)")
    status_dot.config(fg=ACCENT)
    for i, (lbl_var, pct_var, track, fill_id) in enumerate(bar_widgets):
        prob = float(preds[i]) if i < len(preds) else 0.0
        is_top = (class_names[i].strip()[2:] == lbl)
        pct_var.set(f"{prob*100:.1f}%")
        track.update_idletasks()
        w = track.winfo_width()
        track.coords(fill_id, 0, 0, int(w * prob), 5)
        track.itemconfig(fill_id, fill=(ACCENT if is_top else ACCENT2))

def camera_loop():
    global label, confidence, all_preds, fps_counter, fps_time, frame_skip
    while running:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)

        # ── Clasificar cada 2 frames ── (igual al original)
        frame_skip += 1
        if frame_skip >= 2:
            frame_skip = 0
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil  = Image.fromarray(rgb)
            pil  = ImageOps.fit(pil, (224, 224), Image.Resampling.LANCZOS)
            arr  = (np.asarray(pil).astype(np.float32) / 127.5) - 1
            data[0] = arr
            prediction = model.predict(data, verbose=0)
            idx        = int(np.argmax(prediction))
            label      = class_names[idx].strip()[2:]
            confidence = float(prediction[0][idx])
            all_preds  = prediction[0].tolist()
            root.after(0, lambda l=label, c=confidence, p=list(all_preds):
                       update_ui(l, c, p))

        # ── Mostrar en canvas tkinter ──
        rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_display = Image.fromarray(rgb_display)
        pil_display = ImageOps.fit(pil_display, (VIDEO_W, VIDEO_H), Image.LANCZOS)
        photo = ImageTk.PhotoImage(pil_display)

        def _show(ph=photo):
            canvas.delete("all")
            canvas.create_image(0, 0, image=ph, anchor="nw")
            canvas._photo = ph

        root.after(0, _show)

        # FPS
        fps_counter += 1
        now = time.time()
        if now - fps_time >= 1.0:
            root.after(0, lambda f=fps_counter: fps_var.set(f"{f} FPS"))
            fps_counter = 0
            fps_time = now

        time.sleep(0.01)

# Arrancar hilo de cámara
t = threading.Thread(target=camera_loop, daemon=True)
t.start()
status_var.set("Cámara activa — clasificando en tiempo real")

def on_close():
    global running
    running = False
    cap.release()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()