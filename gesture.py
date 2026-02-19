import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load model
base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

screen_width, screen_height = pyautogui.size()

# Smooth movement variables
prev_x, prev_y = 0, 0
smoothening = 7

# Scroll variable
prev_scroll_y = 0

# Right click cooldown
last_right_click = 0
right_click_delay = 1  # seconds


def process_gesture(frame):
    global prev_x, prev_y, prev_scroll_y, last_right_click

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        for landmarks in result.hand_landmarks:

            h, w, _ = frame.shape

            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            ring_tip = landmarks[16]

            # Convert to pixel coordinates
            x = int(index_tip.x * w)
            y = int(index_tip.y * h)

            # Convert to screen coordinates
            screen_x = np.interp(x, [0, w], [0, screen_width])
            screen_y = np.interp(y, [0, h], [0, screen_height])

            # -------------------------------
            # SMOOTH MOVEMENT
            # -------------------------------
            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            pyautogui.moveTo(curr_x, curr_y)

            prev_x, prev_y = curr_x, curr_y

            # -------------------------------
            # TWO FINGER SCROLL
            # -------------------------------
            distance_scroll = abs(index_tip.y - middle_tip.y)

            if distance_scroll < 0.05:

                if prev_scroll_y != 0:
                    scroll_amount = prev_scroll_y - y
                    pyautogui.scroll(int(scroll_amount * 5))

                prev_scroll_y = y
            else:
                prev_scroll_y = 0

            # -------------------------------
            # THREE FINGER RIGHT CLICK
            # -------------------------------
            distance_right = abs(index_tip.y - ring_tip.y)

            if distance_right < 0.05:
                current_time = time.time()

                if current_time - last_right_click > right_click_delay:
                    pyautogui.rightClick()
                    last_right_click = current_time

    return frame
