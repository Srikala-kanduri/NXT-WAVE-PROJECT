import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load trained model
model = load_model("asl_model.h5")

# Class labels (same order as training)
classes = ['A','B','C','D','E','F','G','H','I','J','K','L',
           'M','N','O','P','Q','R','S','T','U','V','W','X',
           'Y','Z','del','nothing','space']

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)

    # ROI for prediction
    x, y, w, h = 100, 100, 300, 300
    roi = frame[y:y+h, x:x+w]

    # Preprocess
    roi_resized = cv2.resize(roi, (64, 64))
    roi_array = img_to_array(roi_resized)
    roi_array = roi_array.astype('float') / 255.0
    roi_array = np.expand_dims(roi_array, axis=0)

    # Predict
    pred = model.predict(roi_array, verbose=0)
    label = classes[np.argmax(pred)]

    # Draw
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
    cv2.putText(frame, f"Prediction: {label}", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # Show
    cv2.imshow("ASL Recognition", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
