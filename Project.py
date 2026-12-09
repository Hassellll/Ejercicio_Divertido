
import cv2
import time
import mediapipe as mp
import pyautogui

# ==============================
# CONFIGURACIÓN
# ==============================

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

UMBRAL_SALTO = 0.05
UMBRAL_AGACHE = 0.05

ZONA_IZQ = 0.43
ZONA_DER = 0.57

ESPERA = 0.25
TIEMPO_CALIBRACION = 3

# ==============================
# MEDIAPIPE
# ==============================

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
    model_complexity=1
)

cap = cv2.VideoCapture(0)

# ==============================
# VARIABLES
# ==============================

carril = 1
estado_v = "normal"
ultimo_v = 0

base_y = None
muestras = []

inicio = time.time()

# Suavizado
historial_x = []
historial_y = []

# ==============================
# CALIBRACIÓN
# ==============================

def calibrar():
    global base_y, muestras, inicio
    global carril, estado_v, ultimo_v
    global historial_x, historial_y

    base_y = None
    muestras = []

    inicio = time.time()

    carril = 1
    estado_v = "normal"
    ultimo_v = 0

    historial_x = []
    historial_y = []


# ==============================
# BUCLE PRINCIPAL
# ==============================

try:

    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara.")

    while True:

        ok, frame = cap.read()

        if not ok:
            print("No se pudo recibir imagen de la cámara.")
            break

        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        res = pose.process(rgb)

        if res.pose_landmarks:

            lm = res.pose_landmarks.landmark

            # Hombros
            hombro_i = lm[11]
            hombro_d = lm[12]

            # Centro de los hombros
            x = (hombro_i.x + hombro_d.x) / 2
            y = (hombro_i.y + hombro_d.y) / 2

            # ==============================
            # SUAVIZADO DE MOVIMIENTOS
            # ==============================

            historial_x.append(x)
            historial_y.append(y)

            if len(historial_x) > 5:
                historial_x.pop(0)
                historial_y.pop(0)

            x = sum(historial_x) / len(historial_x)
            y = sum(historial_y) / len(historial_y)

            # Dibujar esqueleto
            mp_draw.draw_landmarks(
                frame,
                res.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            # ==============================
            # CALIBRACIÓN INICIAL
            # ==============================

            if base_y is None:

                muestras.append(y)

                restante = TIEMPO_CALIBRACION - (
                    time.time() - inicio
                )

                cv2.putText(
                    frame,
                    f"Calibrando... {max(0, restante):.1f}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    3
                )

                if restante <= 0 and muestras:
                    base_y = sum(muestras) / len(muestras)

            else:

                # ==============================
                # MOVIMIENTO IZQUIERDA / DERECHA
                # ==============================

                nuevo = (
                    0 if x < ZONA_IZQ
                    else 2 if x > ZONA_DER
                    else 1
                )

                if nuevo != carril:

                    tecla = "right" if nuevo > carril else "left"

                    for _ in range(abs(nuevo - carril)):
                        pyautogui.press(tecla)

                    carril = nuevo

                # ==============================
                # SALTAR / AGACHARSE
                # ==============================

                ahora = time.time()

                if y < base_y - UMBRAL_SALTO:
                    nuevo_v = "salto"

                elif y > base_y + UMBRAL_AGACHE:
                    nuevo_v = "agache"

                else:
                    nuevo_v = "normal"

                if nuevo_v != estado_v:

                    if ahora - ultimo_v >= ESPERA:

                        if nuevo_v == "salto":
                            pyautogui.press("up")
                            ultimo_v = ahora

                        elif nuevo_v == "agache":
                            pyautogui.press("down")
                            ultimo_v = ahora

                        estado_v = nuevo_v

                # ==============================
                # INTERFAZ VISUAL
                # ==============================

                cv2.line(
                    frame,
                    (int(ZONA_IZQ * w), 0),
                    (int(ZONA_IZQ * w), h),
                    (255, 255, 0),
                    2
                )

                cv2.line(
                    frame,
                    (int(ZONA_DER * w), 0),
                    (int(ZONA_DER * w), h),
                    (255, 255, 0),
                    2
                )

                cv2.line(
                    frame,
                    (0, int(base_y * h)),
                    (w, int(base_y * h)),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Carril: {carril} | {estado_v}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "C = Calibrar | Q = Salir",
                    (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

        else:

            cv2.putText(
                frame,
                "No se detecta el cuerpo",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # Mostrar cámara
        cv2.imshow(
            "Subway Surfers - Control Corporal",
            frame
        )

        # ==============================
        # TECLAS
        # ==============================

        k = cv2.waitKey(1) & 0xFF

        if k == ord("q"):
            break

        elif k == ord("c"):
            calibrar()

finally:

    cap.release()
    pose.close()
    cv2.destroyAllWindows()
