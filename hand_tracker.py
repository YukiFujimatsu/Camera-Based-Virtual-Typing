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
            num_hands=2, # 【変更点】最大2つの手を検出するように変更
            min_hand_detection_confidence=0.7
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.detector.detect(mp_image)

        if not results.hand_landmarks:
            return None

        # X座標（手首の位置）でソートして左右を固定
        sorted_hands = sorted(results.hand_landmarks, key=lambda lm: lm[0].x)
        
        combined_pts = np.zeros((42, 3))
        for idx, hand_landmarks in enumerate(sorted_hands[:2]):
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])
            norm_pts = self._normalize_landmarks(pts)
            start_idx = idx * 21
            combined_pts[start_idx : start_idx + 21] = norm_pts

        return combined_pts

    def _normalize_landmarks(self, pts):
        wrist = pts[0]
        middle_finger_mcp = pts[9]
        translated_pts = pts - wrist
        scale = np.linalg.norm(middle_finger_mcp - wrist)
        if scale < 1e-6:
            return translated_pts
        return translated_pts / scale