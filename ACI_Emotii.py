import cv2
import time
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

def upper_face_crop(x):
    return x[:, :24, :, :]
def lower_face_crop(x):
    return x[:, 24:, :, :]

model_fusion = tf.keras.models.load_model(
    "model_fuziune_emotie.h5",
    compile=False,
    custom_objects={
        "upper_face_crop": upper_face_crop,
        "lower_face_crop": lower_face_crop
        }
)

model_simple = load_model("model_emotie.h5")
emotion_labels = ['Furie', 'Dezgust', 'Frica', 'Fericire', 'Neutru', 'Tristete', 'Uimire']

model = model_simple
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cv2.namedWindow("Detectare Emotie", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Detectare Emotie", 1280, 720)

prev_time = 0
nr_fps = 0
fps_total = 0

with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time()
        if prev_time != 0:
            fps = 1 / (current_time - prev_time)
            nr_fps += 1
            fps_total += fps
            fps_avr = fps_total / nr_fps
        else:
            fps = 0
            fps_avr = 0
        prev_time = current_time

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


        results = face_detector.process(rgb_frame)

        h, w, _ = frame.shape

        if results.detections:
            for det in results.detections:
                box = det.location_data.relative_bounding_box

                x = max(0, int(box.xmin * w))
                y = max(0, int(box.ymin * h))
                w_box = min(w - x, int(box.width * w))
                h_box = min(h - y, int(box.height * h))

                face_img = frame[y:y+h_box, x:x+w_box]

                try:
                    face_img = cv2.resize(face_img, (48, 48))
                    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                    face_img = face_img / 255.0
                    face_img = np.reshape(face_img, (1, 48, 48, 1))
                except:
                    continue

                preds = model.predict(face_img, verbose=0)
                emotion = emotion_labels[np.argmax(preds)]

                cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                cv2.putText(frame, emotion, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, f"Medie: {fps_avr:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Detectare Emotie", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
