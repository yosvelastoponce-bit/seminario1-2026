import cv2
import clip
import torch
import numpy as np
from PIL import Image
import time

# -----------------------------
# 1. CONFIGURACIÓN DEL MOTOR IA
# -----------------------------
print(">> Cargando Red Neuronal CLIP...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

# -----------------------------
# 2. DICCIONARIO ORIGINAL
# -----------------------------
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

# -----------------------------
# 3. CONFIGURACIÓN DE CÁMARA (PANTALLA COMPLETA)
# -----------------------------
cap = cv2.VideoCapture(0)

# Intentar setear resolución alta
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow('X-RAY LIVE SCANNER PRO', cv2.WND_PROP_FULLSCREEN)
# cv2.setWindowProperty('X-RAY LIVE SCANNER PRO', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1) # Espejo
    h_frame, w_frame, _ = frame.shape
    
    # IA Procesamiento
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    image_input = preprocess(pil_img).unsqueeze(0).to(device)

    resultados = {}
    with torch.no_grad():
        image_features = model.encode_image(image_input)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        for nombre, textos in objetos_scanner.items():
            text_tokens = clip.tokenize(textos).to(device)
            text_features = model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            
            logits = (image_features @ text_features.T) * 100
            prob_raw = logits.softmax(dim=-1)[0][0].item() * 100
            # Filtro para que el mono no detecte nada (0.0%)
            resultados[nombre] = prob_raw if prob_raw > 60 else 0.0

    # -----------------------------
    # 5. HUD MODERNO Y FUTURISTA
    # -----------------------------
    h, w, _ = frame.shape
    
    # 1. Panel lateral translúcido estilo "Cyberpunk"
    sidebar_w = 350
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (sidebar_w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # 2. Líneas decorativas (bordes de escáner)
    cv2.line(frame, (sidebar_w, 0), (sidebar_w, h), (0, 255, 255), 1) # Línea divisoria vertical
    cv2.putText(frame, "SYSTEM SCANNER ACTIVE", (20, 30), 
                cv2.FONT_HERSHEY_TRIPLEX, 0.6, (0, 255, 255), 1)

    y_pos = 80
    for nombre, confianza in resultados.items():
        # Definir colores según confianza
        if confianza > 80:
            color_bar = (0, 255, 0)    # Verde (Detectado)
            status_text = "DETECTED"
        elif confianza > 0:
            color_bar = (0, 255, 255)  # Amarillo (Buscando)
            status_text = "SCANNING"
        else:
            color_bar = (50, 50, 50)   # Gris (Inactivo)
            status_text = "NOT FOUND"

        # Nombre del Objeto
        cv2.putText(frame, f"{nombre}", (25, y_pos), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Barra de progreso moderna (Fondo y Relleno)
        bar_x1, bar_y1 = 25, y_pos + 10
        bar_w_max = 250
        bar_h = 15
        
        # Fondo de la barra
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w_max, bar_y1 + bar_h), (50, 50, 50), -1)
        
        # Relleno de la barra (animado por la confianza)
        bar_w_current = int((confianza / 100) * bar_w_max)
        if bar_w_current > 0:
            cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w_current, bar_y1 + bar_h), color_bar, -1)
            # Brillo en la punta de la barra
            cv2.rectangle(frame, (bar_x1 + bar_w_current - 2, bar_y1), (bar_x1 + bar_w_current, bar_y1 + bar_h), (255, 255, 255), -1)

        # Texto de Porcentaje y Status
        cv2.putText(frame, f"{confianza:.1f}%", (bar_x1 + bar_w_max + 10, bar_y1 + 12), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_bar, 1)
        cv2.putText(frame, status_text, (25, y_pos + 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color_bar, 1)

        y_pos += 80 # Espaciado entre bloques

    # 3. Elementos decorativos en las esquinas (Crosshairs)
    length = 40
    # Esquina Superior Derecha
    cv2.line(frame, (w-length, 20), (w-20, 20), (0, 255, 255), 2)
    cv2.line(frame, (w-20, 20), (w-20, length), (0, 255, 255), 2)
    # Esquina Inferior Derecha
    cv2.line(frame, (w-length, h-20), (w-20, h-20), (0, 255, 255), 2)
    cv2.line(frame, (w-20, h-20), (w-20, h-length), (0, 255, 255), 2)

    # Marca de tiempo estilo militar
    timestamp = time.strftime("%H:%M:%S")
    cv2.putText(frame, f"REL-TIME: {timestamp}", (w - 180, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    cv2.imshow('X-RAY LIVE SCANNER PRO', frame)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()