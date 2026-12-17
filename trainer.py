import cv2
import mediapipe as mp
import time
import csv
import classifier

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

def draw_hand_skeleton(rgb_frame, result):
    frame = rgb_frame.copy()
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

    return frame

def main():
    cap = cv2.VideoCapture(0)

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, brg_frame = cap.read()      # Read a frame
            if not ret:
                print("Frame not captured :(")
                break                    # Stop if frame not captured

            # BGR -> RGB
            rgb_frame = cv2.cvtColor(brg_frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.monotonic() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                classification = classifier.classify(landmarks)
                print(classification)

                rgb_frame = draw_hand_skeleton(rgb_frame, result)
                # RGB -> BGR
                brg_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
                cv2.putText(brg_frame, classification, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Rock Paper Scissors", brg_frame)

            # Press 'q' to quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            if key in labels and result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                features = classifier.extract_features(landmarks)

                if features is not None:
                    label = labels[key]

                    with open("gesture_data.csv", "a", newline="") as file:
                        writer = csv.writer(file)
                        writer.writerow(features + [label])

                    print(f"Saved example: {label}")

    cap.release()                    # Release camera
    cv2.destroyAllWindows()          # Close windows

if __name__ == "__main__":
    main()