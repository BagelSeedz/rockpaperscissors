import hand_tracker
import motion_tracker
import cv2
import random
import asyncio

INTERMISSION_IMAGE_ADDRESS = "assets/intermission.png"
CHOOSING_IMAGE_ADDRESS = "assets/choosing.jpg"
WIN_IMAGE_ADDRESS = "assets/win.jpg"
LOSE_IMAGE_ADDRESS = "assets/lose.jpg"
DRAW_IMAGE_ADDRESS = "assets/draw.jpg"
THREE_IMAGE_ADDRESS = "assets/three.png"
TWO_IMAGE_ADDRESS = "assets/two.png"
ONE_IMAGE_ADDRESS = "assets/one.png"
ROCK_IMAGE_ADDRESS = "assets/rock.jpg"
PAPER_IMAGE_ADDRESS = "assets/paper.png"
SCISSORS_IMAGE_ADDRESS = "assets/scissors.png"

FRAME_SIZE = 100
INTERMISSION_TIME = 2
CHOICE_TIME = 1

def resize_frame(frame, size):
    return cv2.resize(frame, (size * 4, size * 3))

images = {
    "INTERMISSION": resize_frame(cv2.imread(INTERMISSION_IMAGE_ADDRESS), FRAME_SIZE),
    "CHOOSING": resize_frame(cv2.imread(CHOOSING_IMAGE_ADDRESS), FRAME_SIZE),
    "WIN": resize_frame(cv2.imread(WIN_IMAGE_ADDRESS), FRAME_SIZE),
    "LOSE": resize_frame(cv2.imread(LOSE_IMAGE_ADDRESS), FRAME_SIZE),
    "DRAW": resize_frame(cv2.imread(DRAW_IMAGE_ADDRESS), FRAME_SIZE),
    "3": resize_frame(cv2.imread(THREE_IMAGE_ADDRESS), FRAME_SIZE),
    "2": resize_frame(cv2.imread(TWO_IMAGE_ADDRESS), FRAME_SIZE),
    "1": resize_frame(cv2.imread(ONE_IMAGE_ADDRESS), FRAME_SIZE),
    "ROCK": resize_frame(cv2.imread(ROCK_IMAGE_ADDRESS), FRAME_SIZE),
    "PAPER": resize_frame(cv2.imread(PAPER_IMAGE_ADDRESS), FRAME_SIZE),
    "SCISSORS": resize_frame(cv2.imread(SCISSORS_IMAGE_ADDRESS), FRAME_SIZE),
}

choice_table = {
    "ROCK": "SCISSORS",
    "PAPER": "ROCK",
    "SCISSORS": "PAPER"
}

def decide(player_choice, computer_choice):
    if player_choice == computer_choice:
        return "DRAW"
    if choice_table[player_choice] == computer_choice:
        return "WIN"
    else:
        return "LOSE"

class RockPaperScissorsCountdown:
    def __init__(self):
        self.classification = None
        self.image = images['INTERMISSION']
        self.playing = False

    async def game_loop(self):
        while self.playing:
            await asyncio.sleep(INTERMISSION_TIME)

            for i in range(3, 0, -1):
                self.image = images[str(i)]
                await asyncio.sleep(1)

            choice = random.choice(['ROCK', 'PAPER', 'SCISSORS'])
            self.image = images[choice].copy()
            cv2.putText(self.image, choice, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            await asyncio.sleep(CHOICE_TIME)

            if self.classification:
                decision = decide(self.classification, choice)
            else:
                decision = "LOSE"

            self.image = images[decision].copy()

            decision_text = "YOU " + decision
            if decision == "DRAW":
                decision_text = decision
            cv2.putText(self.image, decision_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            
    async def start(self):
        tracker = hand_tracker.Tracker()
        tracker.initialize_landmarker()

        # Start Webcam
        cap = cv2.VideoCapture(0)

        self.playing = True
        game_task = asyncio.create_task(self.game_loop())

        try:
            while True:
                frame = hand_tracker.get_frame(cap)
                if frame is None:
                    break
        
                frame = resize_frame(frame, FRAME_SIZE)
        
                # Classify
                classification_result = tracker.classify(frame)
                if classification_result is not None:
                    self.classification, result = classification_result
                    cv2.putText(frame, self.classification, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    frame = hand_tracker.draw_hand_skeleton(frame, result)
                else:
                    self.classification = None
        
                # Show Frame
                combined_frame = cv2.hconcat([self.image, frame])
                cv2.imshow("Rock Paper Scissors", combined_frame)
        
                # Press 'q' to quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

                # Give game_loop an opportunity to run
                await asyncio.sleep(0.001)

        finally:
            self.playing = False
            game_task.cancel()

            try:
                await game_task
            except asyncio.CancelledError:
                pass

            cap.release()
            cv2.destroyAllWindows()
            tracker.disable_landmarker()


class RockPaperScissorsMotion:
    def __init__(self):
        self.motion_tracker = motion_tracker.MotionTracker()
        self.classification = None
        self.decision = None
        self.image = images['INTERMISSION']
        self.playing = False

    async def game_loop(self):
        while self.playing:
            if self.motion_tracker.beats == 0:
                if self.decision is None:
                    self.image = images["INTERMISSION"]
            elif self.motion_tracker.beats < 4:
                self.decision = None
                self.image = images["CHOOSING"]
            else:
                choice = random.choice(['ROCK', 'PAPER', 'SCISSORS'])
                self.image = images[choice].copy()
                cv2.putText(self.image, choice, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                await asyncio.sleep(CHOICE_TIME)

                if self.classification:
                    self.decision = decide(self.classification, choice)
                else:
                    self.decision = "LOSE"
    
                self.image = images[self.decision].copy()
    
                decision_text = "YOU " + self.decision
                if self.decision == "DRAW":
                    decision_text = self.decision
                cv2.putText(self.image, decision_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                self.motion_tracker.reset()

            await asyncio.sleep(0.01)
            
    async def start(self):
        tracker = hand_tracker.Tracker()
        tracker.initialize_landmarker()

        # Start Webcam
        cap = cv2.VideoCapture(0)

        self.playing = True
        game_task = asyncio.create_task(self.game_loop())

        try:
            while True:
                frame = hand_tracker.get_frame(cap)
                if frame is None:
                    break
        
                frame = resize_frame(frame, FRAME_SIZE)
        
                # Classify
                classification_result = tracker.classify(frame)
                if classification_result is not None:
                    self.classification, result = classification_result
                    cv2.putText(frame, self.classification, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    frame = hand_tracker.draw_hand_skeleton(frame, result)

                    cv2.putText(frame, f"BEATS: {self.motion_tracker.beats}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                    self.motion_tracker.update(result.hand_landmarks[0], self.classification)
                else:
                    self.classification = None
                    self.decision = None
        
                # Show Frame
                combined_frame = cv2.hconcat([self.image, frame])
                cv2.imshow("Rock Paper Scissors", combined_frame)
        
                # Press 'q' to quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

                # Give game_loop an opportunity to run
                await asyncio.sleep(0.001)

        finally:
            self.playing = False
            game_task.cancel()

            try:
                await game_task
            except asyncio.CancelledError:
                pass

            cap.release()
            cv2.destroyAllWindows()
            tracker.disable_landmarker()


def main():
    game = RockPaperScissorsCountdown()
    asyncio.run(game.start())

if __name__ == "__main__":
    main()