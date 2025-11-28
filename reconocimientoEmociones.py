import cv2
import time
import math
from fer import FER

def emotionImage(emotion):
    if emotion == 'happy':
        return cv2.imread(r'C:\Users\jorge\Desktop\prueba\emojis\felicidad.jpeg')
    if emotion == 'angry':
        return cv2.imread(r'C:\Users\jorge\Desktop\prueba\emojis\enojo.jpeg')
    if emotion == 'surprise':
        return cv2.imread(r'C:\Users\jorge\Desktop\prueba\emojis\sorpresa.jpeg')
    if emotion == 'sad':
        return cv2.imread(r'C:\Users\jorge\Desktop\prueba\emojis\tristeza.jpeg')
    return None

detector = FER(mtcnn=False)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

t0 = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    emociones = detector.detect_emotions(frame)

    for e in emociones:
        (x, y, w, h) = e["box"]

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        emocion_max = max(e["emotions"], key=e["emotions"].get)
        emoji = emotionImage(emocion_max)

        if emoji is not None:
            emoji = cv2.resize(emoji, (w, int(h * 0.87)))
            eh, ew, _ = emoji.shape

            tiempo = time.time() - t0
            offset = int(10 * math.sin(tiempo * 3))

            y1 = max(0, (y - eh - 20) + offset)
            y2 = y1 + eh
            x1 = x
            x2 = x + ew

            if x2 > frame.shape[1]:
                x1 = frame.shape[1] - ew
                x2 = frame.shape[1]

            frame[y1:y2, x1:x2] = emoji

        cv2.putText(frame, emocion_max, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Emoji flotante", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
