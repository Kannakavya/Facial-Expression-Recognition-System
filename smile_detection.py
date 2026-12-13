
import cv2

# Load Haar Cascade models
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_smile.xml"
)

# Check models
if face_cascade.empty() or smile_cascade.empty():
    print("Error: Haar Cascade model not loaded")
    exit()

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Camera not available")
    exit()

print("Smile Detection Started")
print("Press Q to exit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:

        # Draw face rectangle
        cv2.rectangle(
            frame, (x, y), (x+w, y+h), (255, 0, 0), 2
        )

        # Select lower half of face
        lower_y = y + h // 2
        lower_face = gray[lower_y:y+h, x:x+w]

        # Detect smile
        smiles = smile_cascade.detectMultiScale(
            lower_face,
            scaleFactor=1.3,
            minNeighbors=10,
            minSize=(20, 15)
        )

        if len(smiles) > 0:
            status = "Smile Detected!"
            color = (0, 255, 0)
        else:
            status = "No Smile"
            color = (0, 0, 255)

        # Display status
        cv2.putText(
            frame,
            status,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        # Draw smile rectangle
        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(
                frame,
                (x+sx, lower_y+sy),
                (x+sx+sw, lower_y+sy+sh),
                (0, 255, 0),
                2
            )

    cv2.imshow("AI Smile Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Smile Detection Stopped")
