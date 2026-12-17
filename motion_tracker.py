import time

class MotionTracker:
    def __init__(self):
        self.beats = 0
        self.state = "WAIT_UP"

        self.previous_y = None
        self.reference_y = None
        self.last_movement = time.monotonic()

        self.threshold = 0.06
        self.smoothing = 0.4

    def reset(self):
        self.beats = 0
        self.state = "WAIT_UP"
        self.previous_y = None
        self.reference_y = None
        self.last_movement = time.monotonic()

    def get_hand_y(self, landmarks):
        indices = [0, 5, 9, 13, 17]

        return sum(
            landmarks[i].y for i in indices
        ) / len(indices)

    def update(self, landmarks, classification):
        # No hand detected
        if landmarks is None:
            self.reset()
            return None

        if self.state == "COMPLETE":
            return None

        # Require ROCK during the first two beats,
        # and while lifting for the third beat.
        if classification != "ROCK" and (
            self.beats < 3 or self.state == "WAIT_UP"
        ):
            self.reset()
            return None

        current_y = self.get_hand_y(landmarks)

        # Smooth movement
        if self.previous_y is None:
            self.previous_y = current_y

        smoothed_y = (
            self.smoothing * current_y +
            (1 - self.smoothing) * self.previous_y
        )

        self.previous_y = smoothed_y

        if self.reference_y is None:
            self.reference_y = smoothed_y

        # Reset incomplete gesture after inactivity
        if time.monotonic() - self.last_movement > 3:
            self.reset()
            self.previous_y = smoothed_y
            self.reference_y = smoothed_y
            return None

        # Waiting for upward movement
        if self.state == "WAIT_UP":

            # Track the lowest position before moving up
            self.reference_y = max(
                self.reference_y,
                smoothed_y
            )

            if self.reference_y - smoothed_y >= self.threshold:
                self.state = "WAIT_DOWN"
                self.reference_y = smoothed_y
                self.last_movement = time.monotonic()

        # Waiting for downward movement
        elif self.state == "WAIT_DOWN":

            # Track highest position
            self.reference_y = min(
                self.reference_y,
                smoothed_y
            )

            if smoothed_y - self.reference_y >= self.threshold:
                self.beats += 1
                self.last_movement = time.monotonic()

                if self.beats == 4:
                    self.state = "COMPLETE"
                    return "THROW"

                self.state = "WAIT_UP"
                self.reference_y = smoothed_y

                return f"BEAT_{self.beats}"

        return None