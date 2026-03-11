import cv2
import clip
import torch
import numpy as np
from PIL import Image
import time
from collections import deque

# Configuración
print(">> Cargando Red Neuronal CLIP...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

# Cache de features de texto (para no recalcular cada frame)
objetos_scanner = {
    "CELULAR": (
        "a person holding a mobile phone or smartphone, rectangular electronic device in hand, hand gripping a phone", 
        "bare hands without any device, fingers visible but not holding anything, empty open hands"
    ),
    "PULSERAS": (
        "a person wearing a bracelet, wristband, or jewelry around the wrist, accessory on the arm", 
        "bare wrists, no jewelry on arms, no bracelets, skin visible without accessories"
    ),
    "PERSONA": ("a person or human being clearly visible in the frame", "no people, empty scene, background only"),
    "VENTILADORES": ("an electric fan, floor fan, or cooling fan with visible blades", "no fan, no ventilation device")
}

# Pre-codificar textos (solo una vez)
text_features_cache = {}
with torch.no_grad():
    for nombre, textos in objetos_scanner.items():
        text_tokens = clip.tokenize(textos).to(device)
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        text_features_cache[nombre] = text_features

# Configuración de cámara
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Resolución más baja
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

# Variables para control de frames
frame_count = 0
PROCESS_EVERY_N_FRAMES = 5  # Procesar 1 de cada 5 frames
resultados = {nombre: 0.0 for nombre in objetos_scanner.keys()}

# FPS counter
fps_counter = deque(maxlen=30)
last_time = time.time()

cv2.namedWindow('X-RAY LIVE SCANNER PRO', cv2.WND_PROP_FULLSCREEN)

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    current_time = time.time()
    fps = 1.0 / (current_time - last_time)
    fps_counter.append(fps)
    last_time = current_time
    
    # Procesar IA solo cada N frames
    if frame_count % PROCESS_EVERY_N_FRAMES == 0:
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        image_input = preprocess(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            for nombre, text_features in text_features_cache.items():
                logits = (image_features @ text_features.T) * 100
                prob_raw = logits.softmax(dim=-1)[0][0].item() * 100
                resultados[nombre] = prob_raw if prob_raw > 60 else 0.0

    # HUD mejorado con FPS
    h, w, _ = frame.shape
    sidebar_w = 350
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (sidebar_w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Mostrar FPS actual
    avg_fps = sum(fps_counter) / len(fps_counter)
    cv2.putText(frame, f"FPS: {avg_fps:.1f} | INFERENCE: 1/{PROCESS_EVERY_N_FRAMES}", 
                (20, 30), cv2.FONT_HERSHEY_TRIPLEX, 0.5, (0, 255, 255), 1)

    y_pos = 80
    for nombre, confianza in resultados.items():
        # Resto del código de visualización igual...
        if confianza > 80:
            color_bar = (0, 255, 0)
            status_text = "DETECTED"
        elif confianza > 0:
            color_bar = (0, 255, 255)
            status_text = "SCANNING"
        else:
            color_bar = (50, 50, 50)
            status_text = "NOT FOUND"

        cv2.putText(frame, f"{nombre}", (25, y_pos), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        bar_x1, bar_y1 = 25, y_pos + 10
        bar_w_max = 250
        bar_h = 15
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w_max, bar_y1 + bar_h), (50, 50, 50), -1)
        
        bar_w_current = int((confianza / 100) * bar_w_max)
        if bar_w_current > 0:
            cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w_current, bar_y1 + bar_h), color_bar, -1)

        cv2.putText(frame, f"{confianza:.1f}%", (bar_x1 + bar_w_max + 10, bar_y1 + 12), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_bar, 1)
        cv2.putText(frame, status_text, (25, y_pos + 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color_bar, 1)

        y_pos += 80

    # Elementos decorativos...
    length = 40
    cv2.line(frame, (w-length, 20), (w-20, 20), (0, 255, 255), 2)
    cv2.line(frame, (w-20, 20), (w-20, length), (0, 255, 255), 2)
    cv2.line(frame, (w-length, h-20), (w-20, h-20), (0, 255, 255), 2)
    cv2.line(frame, (w-20, h-20), (w-20, h-length), (0, 255, 255), 2)

    timestamp = time.strftime("%H:%M:%S")
    cv2.putText(frame, f"REL-TIME: {timestamp}", (w - 180, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    cv2.imshow('X-RAY LIVE SCANNER PRO', frame)
    frame_count += 1
    
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()