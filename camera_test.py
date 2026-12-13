
import cv2

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Camera is not opening.")
else:
    print("Camera opened successfully!")

    while True:
        success, frame = camera.read()

        if not success:
            print("ERROR: Cannot read camera frame.")
            break

        cv2.imshow("Camera Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
