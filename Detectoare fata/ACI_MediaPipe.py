import cv2
import time
import mediapipe as mp

mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cv2.namedWindow("MediaPipe Face Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("MediaPipe Face Detection", 1280, 720)

prev_time = 0
nr_fps = 0
fps_total = 0
fps_avr = 0

with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time
        nr_fps += 1
        fps_total += fps
        fps_avr = fps_total / nr_fps

        # Convertim la RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Timp detectie
        start = time.time()
        results = face_detector.process(rgb_frame)
        end = time.time()
        print(f"Timp detecție: {end - start:.4f} secunde")

        h, w, _ = frame.shape

        # Procesăm fețele detectate
        if results.detections:
            for det in results.detections:
                box = det.location_data.relative_bounding_box
                x = int(box.xmin * w)
                y = int(box.ymin * h)
                w_box = int(box.width * w)
                h_box = int(box.height * h)

                # Extrage fața pentru emotion recognition
                face_img = frame[y:y+h_box, x:x+w_box]
                try:
                    face_img = cv2.resize(face_img, (48, 48))
                    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                    face_img = face_img / 255.0
                except:
                    continue

                # Desenează bounding box
                cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)

        # Afișează FPS
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, f"Medie: {fps_avr:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("MediaPipe Face Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
