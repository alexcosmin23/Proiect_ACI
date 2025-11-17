import cv2
import time
from mtcnn import MTCNN
import numpy as np

# Initializează camera și detectorul de fețe
cap = cv2.VideoCapture(0)
cv2.namedWindow("MTCNN", cv2.WINDOW_NORMAL)
cv2.resizeWindow("MTCNN", 1280, 720)

detector = MTCNN()

prev_time = 0
nr_fps = 0
fps_total = 0
fps_avr = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # --- FPS measurement ---
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    nr_fps += 1
    fps_total += fps
    fps_avr = fps_total / nr_fps

    # Conversie imagine la RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    start = time.time()
    # Detectarea fețelor
    faces = detector.detect_faces(rgb_frame)
    end = time.time()
    print(f"Timp detecție: {end - start:.4f} secunde")
    
    # Procesarea fiecărei fețe
    for face in faces:
        x, y, w, h = face['box']
        face_img = frame[y:y+h, x:x+w] # Extrage fața
        face_img = cv2.resize(face_img, (48, 48)) # Redimensionare
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) # Grayscale
        face_img = face_img / 255.0 # Normalizare
        
        # Desenarea dreptunghiurilor pe imagine
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Afișare FPS pe imagine
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Medie: {fps_avr:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    # Afișare imagine cu detecția fețelor
    cv2.imshow("MTCNN", frame)
    
    # Ieșire la apăsarea tastei 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()