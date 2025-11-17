import cv2
import time
import numpy as np

# Încarcă Haar Cascade pentru față
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Initializează camera
cap = cv2.VideoCapture(0)
cv2.namedWindow("Haar Cascade", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Haar Cascade", 1280, 720)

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

    # Conversie imagine la grayscale (necesar pentru Haar)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Măsurarea timpului de detecție
    start = time.time()
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    end = time.time()
    print(f"Timp detecție: {end - start:.4f} secunde")

    # Procesarea fiecărei fețe
    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]  # Extrage fața
        face_img = cv2.resize(face_img, (48, 48))
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        face_img = face_img / 255.0

        # Desenează dreptunghi pe față
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Afișare FPS pe imagine
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Medie: {fps_avr:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Afișare imagine
    cv2.imshow("Haar Cascade", frame)

    # Ieșire cu 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
