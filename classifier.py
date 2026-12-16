import math

def extract_features(landmarks):
    wrist = landmarks[0]
    middle_mcp = landmarks[9]

    # Distance from wrist to middle finger knuckle
    scale = math.sqrt(
        (middle_mcp.x - wrist.x) ** 2 +
        (middle_mcp.y - wrist.y) ** 2
    )

    if scale < 1e-6:
        return None

    features = []

    for landmark in landmarks:
        features.extend([
            (landmark.x - wrist.x) / scale,
            (landmark.y - wrist.y) / scale,
            (landmark.z - wrist.z) / scale
        ])

    return features