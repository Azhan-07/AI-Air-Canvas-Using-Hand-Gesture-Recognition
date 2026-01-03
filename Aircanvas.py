import cv2
import mediapipe as mp
import numpy as np
import datetime

class AirCanvas:
    def __init__(self):
        # Webcam 
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.width = 1280
        self.height = 720

        # Canvas
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.prev_x, self.prev_y = 0, 0
        self.brush_size = 6
        self.draw_color = (0, 0, 255)

        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.draw = mp.solutions.drawing_utils

        # Screen Recording
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        filename = f"air_canvas_{datetime.datetime.now().strftime('%H%M%S')}.avi"
        self.recorder = cv2.VideoWriter(filename, fourcc, 20, (self.width, self.height))

    def draw_ui(self, frame):
        # Color Buttons
        self.buttons = [
            ((0, 0), (160, 80), (255, 0, 0), "BLUE"),
            ((160, 0), (320, 80), (0, 255, 0), "GREEN"),
            ((320, 0), (480, 80), (0, 0, 255), "RED"),
            ((480, 0), (640, 80), (0, 0, 0), "BLACK")
        ]

        for btn in self.buttons:
            cv2.rectangle(frame, btn[0], btn[1], btn[2], -1)
            cv2.putText(frame, btn[3],
                        (btn[0][0] + 30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)

        # Close Button
        cv2.rectangle(frame, (1100, 0), (1280, 80), (40, 40, 40), -1)
        cv2.putText(frame, "CLOSE",
                    (1130, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)

    def fingers_up(self, hand):
        tips = [8, 12, 16, 20]
        return [hand.landmark[t].y < hand.landmark[t - 2].y for t in tips]

    def check_ui_touch(self, x, y):
        if y < 80:
            for btn in self.buttons:
                if btn[0][0] < x < btn[1][0]:
                    self.draw_color = btn[2]
                    self.prev_x, self.prev_y = 0, 0
                    return True

            if x > 1100:
                return False
        return True

    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.hands.process(rgb)

            self.draw_ui(frame)

            if result.multi_hand_landmarks:
                for hand in result.multi_hand_landmarks:
                    self.draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)
                    fingers = self.fingers_up(hand)

                    x = int(hand.landmark[8].x * self.width)
                    y = int(hand.landmark[8].y * self.height)

                    # Draw Mode
                    if fingers == [True, False, False, False]:
                        if not self.check_ui_touch(x, y):
                            self.cleanup()
                            return

                        if self.prev_x == 0 and self.prev_y == 0:
                            self.prev_x, self.prev_y = x, y

                        cv2.line(self.canvas,
                                 (self.prev_x, self.prev_y),
                                 (x, y),
                                 self.draw_color,
                                 self.brush_size)
                        self.prev_x, self.prev_y = x, y

                    # Stop Drawing
                    elif fingers == [True, True, False, False]:
                        self.prev_x, self.prev_y = 0, 0

                    # Erase (Fist)
                    elif fingers == [False, False, False, False]:
                        cv2.circle(self.canvas, (x, y), 35, (0, 0, 0), -1)

            final = cv2.add(frame, self.canvas)

            cv2.imshow("AI Air Canvas - OOP Enhanced", final)
            self.recorder.write(final)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        self.recorder.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    AirCanvas().run()
