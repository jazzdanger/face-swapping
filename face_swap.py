import cv2
import numpy as np

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def capture_face_image(prompt="Press Enter to capture..."):
    cap = cv2.VideoCapture(0)
    print(prompt)

    face_img = None
    face_coords = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break


        display = frame.copy()
        cv2.putText(display, "Press Enter", (30, 50), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 1
            , cv2.LINE_AA)
        
        cv2.putText(display, "To Capture", (30, 70), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 1, cv2.LINE_AA)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,  # slightly finer scale
            minNeighbors=4,    # more lenient
            minSize=(100, 100) # ignore small detections
        )

        
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("Capture Face", display)
        key = cv2.waitKey(10)

        if key == 13 and len(faces) > 0:  # Enter key
            face_img = frame.copy()
            face_coords = faces[0]
            break

    cap.release()
    cv2.destroyAllWindows()
    return face_img, face_coords

# Step 1: Capture image 1
img1, coords1 = capture_face_image("Show face 1 clearly and press ENTER")

# Step 2: Capture image 2
img2, coords2 = capture_face_image("Now show face 2 clearly and press ENTER")

if coords1 is None or coords2 is None:
    print("Error: Face not detected in one of the captures. Try again.")
    exit()

# Step 3: Crop faces
(x1, y1, w1, h1) = coords1
(x2, y2, w2, h2) = coords2

face1 = img1[y1:y1 + h1, x1:x1 + w1]
face2 = img2[y2:y2 + h2, x2:x2 + w2]

# Step 4: Resize faces
face1_resized = cv2.resize(face1, (w2, h2))
face2_resized = cv2.resize(face2, (w1, h1))

# Step 5: Place swapped faces
swap_img1 = img1.copy()
swap_img2 = img2.copy()
swap_img1[y1:y1 + h1, x1:x1 + w1] = face2_resized
swap_img2[y2:y2 + h2, x2:x2 + w2] = face1_resized

# Step 6: Display result
combined = np.hstack((swap_img1, swap_img2))
cv2.imshow("Swapped Faces", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()
