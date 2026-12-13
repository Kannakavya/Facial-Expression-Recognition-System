
import cv2

# Load face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

print("Head Movement Detection Started")
print("Press Q to exit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )

    status = "Face Not Detected"

    for (x, y, w, h) in faces:

        # Calculate face center
        center_x = x + w // 2
        center_y = y + h // 2

        # Draw face rectangle and center
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (255, 0, 0),
            2
        )

        cv2.circle(
            frame,
            (center_x, center_y),
            5,
            (0, 255, 0),
            -1
        )

        # Determine movement direction
        dx = center_x - width // 2
        dy = center_y - height // 2

        if abs(dx) < 60 and abs(dy) < 50:
            status = "Center"
        elif abs(dx) > abs(dy):
            status = "Right" if dx > 0 else "Left"
        else:
            status = "Down" if dy > 0 else "Up"

        break

    cv2.putText(
        frame,
        "Head Position: " + status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("AI Head Movement Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Head Movement Detection Stopped")
