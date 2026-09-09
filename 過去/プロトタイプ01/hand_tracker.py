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
            num_hands=2, 
            min_hand_detection_confidence=0.7
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.detector.detect(mp_image)

        if not results.hand_landmarks:
            return None

        # 【変更点1】手首(0)ではなく、常に映っている中指の付け根(9)のX座標で左右の手をソート
        sorted_hands = sorted(results.hand_landmarks, key=lambda lm: lm[9].x)
        
        combined_pts = np.zeros((42, 3))
        for idx, hand_landmarks in enumerate(sorted_hands[:2]):
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])
            norm_pts = self._normalize_landmarks(pts)
            start_idx = idx * 21
            combined_pts[start_idx : start_idx + 21] = norm_pts

        return combined_pts

    def _normalize_landmarks(self, pts):
        # 【変更点2】座標の原点を手首(0)から、安定している中指の付け根(9)へ変更
        origin = pts[9]
        translated_pts = pts - origin
        
        # 【変更点3】スケール基準を「人差し指の付け根(5)から小指の付け根(17)までの距離（手のひらの幅）」に変更
        # 手首が画面外でも、手のサイズ差を安定して吸収できます
        index_mcp = pts[5]
        pinky_mcp = pts[17]
        scale = np.linalg.norm(pinky_mcp - index_mcp)
        
        if scale < 1e-6:
            return translated_pts
        return translated_pts / scale