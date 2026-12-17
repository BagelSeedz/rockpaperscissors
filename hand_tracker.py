import cv2
import mediapipe as mp
import time
import classifier
import gc

FRAME_SIZE = 100

labels = {
    ord("0"): "ROCK",
    ord("1"): "PAPER",
    ord("2"): "SCISSORS",
    ord("n"): "NONE"
}

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
)

class Tracker:
    def __init__(self):
        self.__landmarker = None

    def initialize_landmarker(self):
        self.__landmarker = HandLandmarker.create_from_options(options)

    def disable_landmarker(self):
        del self.__landmarker
        gc.collect()
        self.__landmarker = None

    def classify(self, frame):
        # BGR -> RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.monotonic() * 1000)
        result = self.__landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            return classifier.classify(landmarks), result

def get_frame(cap: cv2.VideoCapture):
    ret, frame = cap.read()      # Read a frame
    if not ret:
        return None
    return frame

def draw_hand_skeleton(bgr_frame, result):
    frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    height, width = frame.shape[:2]

    connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    for hand in result.hand_landmarks:
        # Convert normalized landmarks to pixel coordinates
        points = [
            (int(lm.x * width), int(lm.y * height))
            for lm in hand
        ]

        # Draw connections between joints
        for connection in connections:
            start = points[connection.start]
            end = points[connection.end]

            cv2.line(frame, start, end, (0, 255, 0), 2)

        # Draw joints
        for point in points:
            cv2.circle(frame, point, 4, (255, 0, 0), -1)

    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
