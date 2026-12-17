import hand_tracker
import cv2

WIN_IMAGE = "assets/win.jpg"
LOSE_IMAGE = "assets/lose.jpg"
DRAW_IMAGE = "assets/draw.jpg"
THREE_IMAGE = "assets/three.png"
TWO_IMAGE = "assets/two.png"
ONE_IMAGE = "assets/one.png"
ROCK_IMAGE = "assets/rock.jpg"
PAPER_IMAGE = "assets/paper.png"
SCISSORS_IMAGE = "assets/scissors.png"

FRAME_SIZE = 100

def main():
    tracker = hand_tracker.Tracker()
    tracker.initialize_landmarker()

    # Start Webcam
    cap = cv2.VideoCapture(0)

    while True:
        frame = hand_tracker.get_frame(cap)
        if frame is None:
            break

        # Resize
        frame = cv2.resize(frame, (FRAME_SIZE * 4, FRAME_SIZE * 3))

        # Classify
        classification_result = tracker.classify(frame)
        if classification_result is not None:
            classification, result = classification_result
            cv2.putText(frame, classification, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            frame = hand_tracker.draw_hand_skeleton(frame, result)

        # Show Frame
        cv2.imshow("Rock Paper Scissors", frame)

        # Press 'q' to quit
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cap.release()                    # Release camera
    cv2.destroyAllWindows()          # Close windows
    tracker.disable_landmarker()


if __name__ == "__main__":
    main()