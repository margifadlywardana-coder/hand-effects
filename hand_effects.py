
import cv2
import mediapipe as mp
import random

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
particles = []

with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                h, w, _ = frame.shape

                tip = hand.landmark[8]
                x = int(tip.x * w)
                y = int(tip.y * h)

                for _ in range(4):
                    particles.append([
                        x, y,
                        random.randint(-5, 5),
                        random.randint(-5, 5),
                        255
                    ])

                mp_draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

        for p in particles[:]:
            p[0] += p[2]
            p[1] += p[3]
            p[4] -= 4

            if p[4] <= 0:
                particles.remove(p)
                continue

            cv2.circle(
                frame,
                (p[0], p[1]),
                5,
                (255, p[4], 255),
                -1
            )

        cv2.putText(
            frame,
            "HAND EFFECTS",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 255),
            2
        )

        cv2.imshow("Hand Effects", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
