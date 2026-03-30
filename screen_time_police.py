import cv2
from ultralytics import YOLO
import time
import math

# ============================
# LOAD MODEL
# ============================
model = YOLO("yolov8n.pt")

# ============================
# START CAMERA
# ============================
cap = cv2.VideoCapture(0)

# ============================
# VARIABLES
# ============================
using_phone = False
usage_count = 0
total_usage_time = 0
start_time = None
THRESHOLD = 200


# ============================
# FUNCTIONS
# ============================
def calculate_distance(box1, box2):
    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    center1 = ((x1 + x2) // 2, (y1 + y2) // 2)
    center2 = ((a1 + a2) // 2, (b1 + b2) // 2)

    return math.hypot(center1[0] - center2[0],
                      center1[1] - center2[1])


# ============================
# MAIN LOOP
# ============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    person_box = None
    phone_box = None

    # DETECTION
    for box in results.boxes:
        cls = int(box.cls[0])
        label = model.names[cls]
        conf = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label == "person":
            person_box = (x1, y1, x2, y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        elif label == "cell phone":
            phone_box = (x1, y1, x2, y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Phone {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # ============================
    # LOGIC
    # ============================
    if person_box and phone_box:
        dist = calculate_distance(person_box, phone_box)

        cv2.putText(frame, f"Distance: {int(dist)}", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if dist < THRESHOLD:
            if not using_phone:
                using_phone = True
                usage_count += 1
                start_time = time.time()
        else:
            if using_phone:
                total_usage_time += time.time() - start_time
                using_phone = False
    else:
        if using_phone:
            total_usage_time += time.time() - start_time
            using_phone = False

    # ============================
    # DISPLAY
    # ============================
    status = "USING PHONE" if using_phone else "NOT USING"

    cv2.putText(frame, f"Status: {status}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 255) if using_phone else (0, 255, 0), 2)

    cv2.putText(frame, f"Count: {usage_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.putText(frame, f"Time: {int(total_usage_time)} sec", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Screen Time Police", frame)

    # EXIT KEY
    if cv2.waitKey(1) & 0xFF == 27:
        break


# ============================
# CLEANUP
# ============================
cap.release()
cv2.destroyAllWindows()

print("\nFINAL RESULT")
print("Usage Count:", usage_count)
print("Total Time:", int(total_usage_time), "seconds")