import cv2
import mediapipe as mp

# เปิดกล้อง
cap = cv2.VideoCapture(0)

# MediaPipe Hands
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ตัววาดเส้น
mp_draw = mp.solutions.drawing_utils

while True:

    success, img = cap.read()

    if not success:
        break

    # กลับภาพ
    img = cv2.flip(img, 1)

    # BGR -> RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ตรวจจับมือ
    results = hands.process(rgb)

    greeting = ""

    # ถ้ามีมือ
    if results.multi_hand_landmarks:

        for hand_no, hand_landmarks in enumerate(results.multi_hand_landmarks):

            # วาดเส้น + จุด
            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, c = img.shape

            # landmark 0 = ข้อมือ
            wrist = hand_landmarks.landmark[0]

            cx = int(wrist.x * w)
            cy = int(wrist.y * h)

            # แสดง Left / Right
            if results.multi_handedness:

                label = results.multi_handedness[hand_no].classification[0].label

                cv2.putText(
                    img,
                    label,
                    (cx, cy - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            # แสดง landmark number
            for id, lm in enumerate(hand_landmarks.landmark):

                x = int(lm.x * w)
                y = int(lm.y * h)

                cv2.putText(
                    img,
                    str(id),
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 0, 0),
                    1
                )

            # ===== ตรวจจับ HELLO (ASL แบบง่าย) =====

            # landmark 8 = ปลายนิ้วชี้
            index_tip = hand_landmarks.landmark[8]

            ix = int(index_tip.x * w)
            iy = int(index_tip.y * h)

            # landmark 12 = ปลายนิ้วกลาง
            finger_tip = hand_landmarks.landmark[12]

            # landmark 10 = ข้อนิ้วกลาง
            middle_joint = hand_landmarks.landmark[10]

            # ถ้ามืออยู่ด้านบนใกล้หน้า
            if iy < 200:

                # เช็คว่ามือเปิด
                if finger_tip.y < middle_joint.y:

                    greeting = "HELLO"

    # แสดงข้อความ
    cv2.putText(
        img,
        greeting,
        (50, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0, 255, 255),
        4
    )

    # แสดงหน้าจอ
    cv2.imshow("Hand Tracking", img)

    # กด q เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()