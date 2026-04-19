import cv2
import numpy as np
from tensorflow.python.keras.models import load_model


model = load_model("gender_model.h5")


labels = ["Male", "Female"]


face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")


video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))
        face = face / 255.0
        face = np.reshape(face, (1, 64, 64, 3))

        prediction = model.predict(face)
        gender = labels[np.argmax(prediction)]

        
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, gender, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Gender Detection", frame)

    if cv2.waitKey(1) == 27:
        break

video.release()
cv2.destroyAllWindows()