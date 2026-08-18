import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class HandLandmarkExtractor:
    def __init__(self, model_path="hand_landmarker.task"):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.7
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.detector.detect(mp_image)

        if not results.hand_landmarks:
            return None

        landmarks = results.hand_landmarks[0]
        pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
        return self._normalize_landmarks(pts)

    def _normalize_landmarks(self, pts):
        wrist = pts[0]
        middle_finger_mcp = pts[9]
        translated_pts = pts - wrist
        scale = np.linalg.norm(middle_finger_mcp - wrist)
        if scale < 1e-6:
            return translated_pts
        return translated_pts / scale