import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# hand_tracker.py

class HandLandmarkExtractor:
    def __init__(self, model_path="hand_landmarker.task"):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2, 
            min_hand_detection_confidence=0.7
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.mid_x = 0.5  # ★ 追加: 両手追跡時の中心X座標（EMA更新用）

    def process_frame(self, frame):
        H, W = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.detector.detect(mp_image)

        if not results.hand_landmarks:
            return None

        hands = results.hand_landmarks
        if len(hands) >= 2:
            hands = sorted(hands, key=lambda lm: lm[0].x)[:2]
            slots = [0, 1]
            self.mid_x = 0.95 * self.mid_x + 0.05 * ((hands[0][0].x + hands[1][0].x) / 2.0)
        else:
            slots = [0 if hands[0][0].x < self.mid_x else 1]

        combined_pts = np.zeros((42, 3))
        for slot, lm in zip(slots, hands):
            pts = np.array([[p.x * W, p.y * H, p.z * W] for p in lm])
            start_idx = slot * 21
            combined_pts[start_idx : start_idx + 21] = self._normalize_landmarks(pts)

        return combined_pts

    def _normalize_landmarks(self, pts):
        # 原点を手首(0)に戻す
        origin = pts[0]
        translated_pts = pts - origin
        
        # スケール基準は手のひらの幅 (人差し指の付け根5〜小指の付け根17) を維持
        index_mcp = pts[5]
        pinky_mcp = pts[17]
        scale = np.linalg.norm(pinky_mcp - index_mcp)
        
        if scale < 1e-6:
            return translated_pts
        return translated_pts / scale