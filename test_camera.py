import cv2

# Camera open karo (0 = default camera, agar na chale to 1 ya 2 try karo)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera not detected")
        break

    # Window me camera feed dikhana
    cv2.imshow("Camera Test", frame)

    # ESC key press karne par exit ho jaye
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
