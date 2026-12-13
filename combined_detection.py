
import cv2

# Load detection models
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_smile.xml"
)

# Check models
if face_cascade.empty() or eye_cascade.empty() or smile_cascade.empty():
    print("Error loading detection models")
    exit()

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

print("Combined Face Action Detection Started")
print("Press Q to exit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame error")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    height, width = frame.shape[:2]

    faces = face_cascade.detectMultiScale(
        gray, 1.2, 5, minSize=(80, 80)
    )

    # Default values
    face_status = "Not Detected"
    eye_status = "Unknown"
    smile_status = "No Smile"
    head_status = "Unknown"

    for (x, y, w, h) in faces:

        face_status = "Detected"

        # Face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (255, 0, 0),
            2
        )

        # Face position
        center_x = x + w // 2
        center_y = y + h // 2

        dx = center_x - width // 2
        dy = center_y - height // 2

        if abs(dx) < 60 and abs(dy) < 50:
            head_status = "Center"
        elif abs(dx) > abs(dy):
            head_status = "Right" if dx > 0 else "Left"
        else:
            head_status = "Down" if dy > 0 else "Up"

        # Detect eyes
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        upper_face = roi_gray[:h//2, :]

        eyes = eye_cascade.detectMultiScale(
            upper_face, 1.1, 5, minSize=(15, 15)
        )

        if len(eyes) >= 2:
            eye_status = "Eyes Open"
        elif len(eyes) == 1:
            eye_status = "Possible Blink"
        else:
            eye_status = "Eyes Closed / Not Detected"

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(
                roi_color,
                (ex, ey),
                (ex+ew, ey+eh),
                (0, 255, 0),
                2
            )

        # Smile detection in lower face
        lower_y = h // 2
        lower_face = roi_gray[lower_y:, :]

        smiles = smile_cascade.detectMultiScale(
            lower_face,
            1.3,
            10,
            minSize=(20, 15)
        )

        if len(smiles) > 0:
            smile_status = "Smile Detected"

            for (sx, sy, sw, sh) in smiles:
                cv2.rectangle(
                    roi_color,
                    (sx, sy + lower_y),
                    (sx+sw, sy+sh + lower_y),
                    (0, 255, 255),
                    2
                )

        break

    # Display information
    information = [
        "Face: " + face_status,
        "Eyes: " + eye_status,
        "Smile: " + smile_status,
        "Head: " + head_status
    ]

    for i, text in enumerate(information):
        cv2.putText(
            frame,
            text,
            (15, 30 + i*30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

    cv2.imshow("AI Face Action Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Application Closed")
