import cv2
import numpy as np
import pandas as pd
import os
import gc
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ALIAS = {
    "semicolon": ";", "slash": "/", "comma": ",", "period": ".",
    "shiftleft": "shift", "shiftright": "shift"
}

def normalize_key(raw):
    k = str(raw).lower().strip()
    if k.startswith("key"): k = k[3:]
    return ALIAS.get(k, k)

def lane_is_screen_left(j): 
    return j <= 5  # 画面左(物理右手)はレーン0〜5(y,h,nまで)

IGNORE_KEYS = {"enter", "backspace", "space", "shift", "capslock", "tab", "ctrl", "alt", "minus"}

TOLERANT_LANE_MAP = {
    "q": [0], "w": [0, 1], "e": [1, 2], "r": [2, 3], "t": [3, 4], "y": [4, 5], "u": [5, 6], "i": [6, 7], "o": [7, 8], "p": [8, 9], "backspace": [10],
    "a": [0], "s": [1], "d": [2], "f": [3], "g": [4], "h": [5], "j": [6], "k": [7], "l": [8], ";": [9], "enter": [10],
    "z": [0, 1], "x": [1, 2], "c": [2, 3], "v": [3, 4], "b": [4, 5], "n": [5, 6], "m": [6, 7], ",": [7, 8], "comma": [7, 8], ".": [8, 9], "period": [8, 9], "/": [9, 10], "shift": [10]
}

EXCLUDED_LANES = {0}      # 画面レーン0 = 物理レーン10 (backspace/enter/shift列)
EVAL_MARGIN = 5           # DPの max_shift と揃える
SCREEN_LEFT_LANES  = list(range(0, 6))    # 物理右手
SCREEN_RIGHT_LANES = list(range(6, 11))   # 物理左手

def get_skin_hsv_thresholds(image_bgr, landmarks, width, height):
    hsv_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h_vals, s_vals, v_vals = [], [], []
    sample_indices = [0, 5, 9, 13, 17, 4, 8, 12, 16, 20]
    for hl in landmarks:
        for idx in sample_indices:
            x = int(hl[idx].x * width)
            y = int(hl[idx].y * height)
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        h, s, v = hsv_image[ny, nx]
                        if s > 10 and v > 10: 
                            h_vals.append(h)
                            s_vals.append(s)
                            v_vals.append(v)
    if not h_vals:
        return np.array([0, 20, 20]), np.array([20, 255, 255])
    
    h_vals = np.array(h_vals)
    h_vals_adj = np.where(h_vals > 160, h_vals - 180, h_vals)
    h_median = np.median(h_vals_adj)
    h_std = np.std(h_vals_adj)
    h_margin = max(15, h_std * 2.0)
    h_min = int(max(0, h_median - h_margin))
    h_max = int(min(179, h_median + h_margin))
    
    s_vals, v_vals = np.array(s_vals), np.array(v_vals)
    s_mean, s_std = np.mean(s_vals), np.std(s_vals)
    v_mean, v_std = np.mean(v_vals), np.std(v_vals)
    
    s_min = int(max(10, s_mean - s_std * 3.0))
    s_max = int(min(255, s_mean + s_std * 2.5))
    v_min = int(max(10, v_mean - v_std * 3.5)) 
    v_max = int(min(255, v_mean + v_std * 2.5))

    lower_skin = np.array([h_min, s_min, v_min], dtype=np.uint8)
    upper_skin = np.array([h_max, s_max, v_max], dtype=np.uint8)
    return lower_skin, upper_skin

def calibrate_system(video_path, csv_path, task_model_path="hand_landmarker.task"):
    if not os.path.exists(task_model_path): return None, None, None, None, None, None
    df_gt = pd.read_csv(csv_path)
    base_options = python.BaseOptions(model_asset_path=task_model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options, num_hands=2, 
        min_hand_detection_confidence=0.5, min_tracking_confidence=0.5
    )
    cap = cv2.VideoCapture(video_path)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    calib_frames = df_gt[df_gt['is_home_calibration'] == 1]['frame_id'].tolist()
    if len(calib_frames) > 10: calib_frames = calib_frames[5:-5]
    all_points = []
    best_frame_image, best_frame_landmarks = None, None

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for frame_id in calib_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if not ret: continue
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect(mp_image)
            fps_points = []
            if res.hand_landmarks:
                for hl in res.hand_landmarks:
                    for idx in [8, 12, 16, 20]:
                        fps_points.append([hl[idx].x * width, hl[idx].y * height])
            if len(fps_points) == 8:
                all_points.append(fps_points)
                if best_frame_image is None:
                    best_frame_image = frame.copy()
                    best_frame_landmarks = res.hand_landmarks
    cap.release()
    if not all_points: return None, None, None, None, None, None
    
    lower_skin, upper_skin = get_skin_hsv_thresholds(best_frame_image, best_frame_landmarks, width, height)
    
    all_points = np.array(all_points)
    for i in range(len(all_points)):
        all_points[i] = all_points[i][all_points[i][:, 0].argsort()]
    mean_points = all_points.mean(axis=0)
    anchor_y = int(mean_points[:, 1].mean())
    sx = np.sort(mean_points[:, 0])
    finger_indices = np.array([0, 1, 2, 3, 6, 7, 8, 9])
    key_pitch, base_x = np.polyfit(finger_indices, sx, 1)

    bounds = [base_x - 3.5 * key_pitch]
    for i in range(10): bounds.append(base_x + (i - 0.5) * key_pitch)
    bounds.append(base_x + 9.5 * key_pitch)
    lane_boundaries = [max(0, min(width, int(b))) for b in bounds]
    
    return anchor_y, lane_boundaries, best_frame_image, best_frame_landmarks, lower_skin, upper_skin

class OpticalFlowInferenceEngine:
    def __init__(self, video_path, csv_path, max_alpha=80):
        self.video_path = video_path
        self.max_alpha = max_alpha
        
        calib = calibrate_system(video_path, csv_path, "hand_landmarker.task")
        if calib[0] is None:
            raise RuntimeError("空間キャリブレーションに失敗しました")
        self.anchor_y, self.lane_boundaries, _, _, self.lower_skin, self.upper_skin = calib
        print(f"  -> 肌色キャリブレーション結果: Hue={self.lower_skin[0]}~{self.upper_skin[0]}, S={self.lower_skin[1]}~{self.upper_skin[1]}, V={self.lower_skin[2]}~{self.upper_skin[2]}")
        
        self.gt_df = pd.read_csv(csv_path)
        impact_df = self.gt_df[self.gt_df['is_impact'] == 1]
        all_gt_frames = impact_df['frame_id'].tolist()
        self.eval_start = min(all_gt_frames) if all_gt_frames else 0
        self.eval_end = max(all_gt_frames) if all_gt_frames else 0
        
        self.gt_list, self.ignored_list = [], []
        eval_df = self.gt_df[(self.gt_df['frame_id'] >= self.eval_start) & (self.gt_df['frame_id'] <= self.eval_end)]
        for _, r in eval_df[eval_df['is_impact'] == 1].iterrows():
            k_str = str(r['pressed_key'])
            if k_str == 'None' or k_str.lower() == 'nan': continue
            for raw_k in k_str.split("|"):
                k = normalize_key(raw_k)
                if not k: continue
                if k in IGNORE_KEYS:
                    self.ignored_list.append({"frame": int(r['frame_id']), "key": k})
                else:
                    self.gt_list.append({"frame": int(r['frame_id']), "key": k})
        
        self.flow_caches = {}
        self.MAX_CACHE_SIZE = 4 
        
        print("\n[1/2] 動画データをメモリに展開し、肌色マスクを生成中...")
        cap = cv2.VideoCapture(self.video_path)
        self.frames = []
        self.skin_masks = []
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.base_y_min = max(0, self.anchor_y - self.max_alpha)
        self.base_y_max = min(self.frame_height, self.anchor_y + self.max_alpha)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            cropped = frame[self.base_y_min:self.base_y_max, :]
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            self.frames.append(gray)
            
            hsv = cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, self.lower_skin, self.upper_skin)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.dilate(mask, kernel, iterations=1)
            self.skin_masks.append(mask)
            
        cap.release()
        print(f"  -> {len(self.frames)} フレームのロードおよびマスク生成完了。")

    def get_or_build_raw_flow(self, winsize, poly_n, poly_sigma):
        cache_key = (winsize, poly_n, poly_sigma)
        if cache_key in self.flow_caches: return self.flow_caches[cache_key]
        if len(self.flow_caches) >= self.MAX_CACHE_SIZE:
            self.flow_caches.pop(next(iter(self.flow_caches)))
            gc.collect()
        num_frames = len(self.frames) - 1
        height, width = self.frames[0].shape
        raw_flow = np.zeros((num_frames, height, width), dtype=np.float16)
        prev_gray = self.frames[0]
        for i in range(num_frames):
            curr_gray = self.frames[i+1]
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, winsize, 3, poly_n, poly_sigma, 0)
            f_y = flow[..., 1]; f_y[f_y < 1.0] = 0
            raw_flow[i] = f_y
            prev_gray = curr_gray
        self.flow_caches[cache_key] = raw_flow
        return raw_flow

    def _compute_lane_acts(self, winsize, poly_n, poly_sigma, lane_weights, lane_alphas):
        raw_flow = self.get_or_build_raw_flow(winsize, poly_n, poly_sigma)
        n_frames, num_lanes = raw_flow.shape[0], len(self.lane_boundaries) - 1
        acts = np.zeros((n_frames, num_lanes), dtype=np.float32)
        for i in range(n_frames):
            curr_mask = self.skin_masks[i + 1]
            for j in range(num_lanes):
                a = lane_alphas[j]
                r_min = max(0, (self.anchor_y - a["top"]) - self.base_y_min)
                r_max = min(raw_flow.shape[1], (self.anchor_y + a["bottom"]) - self.base_y_min)
                x_s, x_e = self.lane_boundaries[j], self.lane_boundaries[j + 1]
                masked = np.where(curr_mask[r_min:r_max, x_s:x_e] > 0, raw_flow[i, r_min:r_max, x_s:x_e], 0)
                n = np.count_nonzero(masked)
                if n > 0:
                    acts[i, j] = np.sum(masked, dtype=np.float32) / np.sqrt(n) * lane_weights[j]
        return acts

    def simulate_detection(self, winsize, poly_n, poly_sigma, flow_thresh,
                           cd_same_lane, cd_same_hand, cd_other_hand, delay,
                           lane_weights, lane_alphas, echo_ratio=float("inf")):
        acts = self._compute_lane_acts(winsize, poly_n, poly_sigma, lane_weights, lane_alphas)
        
        start = max(0, self.eval_start - delay - 2)
        end = min(self.eval_end + 1, acts.shape[0])
        n_frames, L = acts.shape
        
        # ② ピーク判定を argmax より先に全レーンで行う
        prev = np.vstack([np.zeros((1, L), acts.dtype), acts[:-1]])
        nxt  = np.vstack([acts[1:], np.zeros((1, L), acts.dtype)])
        peak = (acts > flow_thresh) & (acts >= prev) & (acts > nxt)      
        for l in EXCLUDED_LANES: 
            peak[:, l] = False
            
        cooldown, cd_ref, preds = np.zeros(L, int), np.zeros(L), []
        for i in range(start, end):
            cooldown = np.maximum(0, cooldown - 1)
            hits = []
            for lanes in (SCREEN_LEFT_LANES, SCREEN_RIGHT_LANES): 
                pk = [l for l in lanes if peak[i, l]]
                if not pk: continue
                # ③ 振幅（echo_ratio）によるブロックの免除判定
                free = [l for l in pk if cooldown[l] == 0 or acts[i, l] >= echo_ratio * cd_ref[l]]
                if free: 
                    hits.append((max(free, key=lambda x: acts[i, x]), False))
                else:    
                    hits.append((max(pk,   key=lambda x: acts[i, x]), True))
                    
            out = i + delay
            if out < self.eval_start - EVAL_MARGIN: continue
            
            cd_before = cooldown.copy()
            for l, blocked in hits:                                  
                preds.append({"frame": out, "lane": l, "is_blocked": blocked,
                              "act": float(acts[i, l]), "cd_left": int(cd_before[l])})
                
            for l_hit, blocked in hits:
                if blocked: continue
                hl = lane_is_screen_left(l_hit)
                for l in range(L):
                    if l == l_hit:
                        cd = cd_same_lane
                    elif lane_is_screen_left(l) == hl:
                        cd = cd_same_hand
                    else:
                        cd = cd_other_hand
                        
                    if cd > cooldown[l]: 
                        cd_ref[l] = acts[i, l_hit]
                    cooldown[l] = max(cooldown[l], cd)
                    
        return sorted(preds, key=lambda p: p["frame"])