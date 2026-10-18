import cv2
import numpy as np
import pandas as pd
import os
import gc
import torch
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from train_model import KeystrokeImpactNet

ALIAS = {
    "semicolon": ";", "slash": "/", "comma": ",", "period": ".",
    "shiftleft": "shift", "shiftright": "shift"
}

def normalize_key(raw):
    k = str(raw).lower().strip()
    if k.startswith("key"): k = k[3:]
    return ALIAS.get(k, k)

# 物理右手（画面左）の担当キー
RIGHT_HAND_KEYS = {"y", "u", "i", "o", "p", "backspace", "h", "j", "k", "l", ";", "enter", "n", "m", ",", ".", "/"}
def get_key_phys_side(clean_k):
    return "R" if clean_k in RIGHT_HAND_KEYS else "L"

def lane_is_screen_left(j): 
    return j <= 5  # ★ 修正: 画面左(物理右手)はレーン0〜5(y,h,nまで)

IGNORE_KEYS = {"enter", "backspace", "space", "shift", "capslock", "tab", "ctrl", "alt", "minus"}

KEYMAP = {
    "top":    {0: "q", 1: "w", 2: "e", 3: "r", 4: "t", 5: "y", 6: "u", 7: "i", 8: "o", 9: "p", 10: "backspace"},
    "middle": {0: "a", 1: "s", 2: "d", 3: "f", 4: "g", 5: "h", 6: "j", 7: "k", 8: "l", 9: ";", 10: "enter"},
    "bottom": {0: "z", 1: "x", 2: "c", 3: "v", 4: "b", 5: "n", 6: "m", 7: ",", 8: ".", 9: "/", 10: "shift"}
}

TOLERANT_LANE_MAP = {
    "q": [0], "w": [0, 1], "e": [1, 2], "r": [2, 3], "t": [3, 4], "y": [4, 5], "u": [5, 6], "i": [6, 7], "o": [7, 8], "p": [8, 9], "backspace": [10],
    "a": [0], "s": [1], "d": [2], "f": [3], "g": [4], "h": [5], "j": [6], "k": [7], "l": [8], ";": [9], "enter": [10],
    "z": [0, 1], "x": [1, 2], "c": [2, 3], "v": [3, 4], "b": [4, 5], "n": [5, 6], "m": [6, 7], ",": [7, 8], "comma": [7, 8], ".": [8, 9], "period": [8, 9], "/": [9, 10], "shift": [10]
}

def get_ground_truth_keys(csv_path):
    df_gt = pd.read_csv(csv_path)
    gt_keys = []
    impacts = df_gt[(df_gt['is_impact'] == 1) & (df_gt['pressed_key'].notna())]
    for _, row in impacts.iterrows():
        key_str = str(row['pressed_key'])
        if key_str == 'None' or key_str.lower() == 'nan':
            continue
        for k in key_str.split("|"):
            clean_k = k.lower().replace("key", "").strip()
            if clean_k and clean_k != "none" and clean_k != "nan":
                gt_keys.append(clean_k)
    return gt_keys

def align_key_sequences(ref, hyp):
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    ptr = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(1, n + 1): dp[i][0] = i; ptr[i][0] = 1
    for j in range(1, m + 1): dp[0][j] = j; ptr[0][j] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i-1] == hyp[j-1] else 1
            val_sub = dp[i-1][j-1] + cost
            val_del = dp[i-1][j] + 1
            val_ins = dp[i][j-1] + 1
            min_val = min(val_sub, val_del, val_ins)
            dp[i][j] = min_val
            if min_val == val_sub: ptr[i][j] = 0
            elif min_val == val_del: ptr[i][j] = 1
            else: ptr[i][j] = 2
    i, j = n, m
    alignment = []
    while i > 0 or j > 0:
        if ptr[i][j] == 0:
            status = "Correct" if ref[i-1] == hyp[j-1] else "Substitution"
            alignment.append((ref[i-1], hyp[j-1], status))
            i -= 1; j -= 1
        elif ptr[i][j] == 1:
            alignment.append((ref[i-1], "NONE", "Deletion"))
            i -= 1
        else:
            alignment.append(("NONE", hyp[j-1], "Insertion"))
            j -= 1
    return alignment[::-1]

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

def compute_cer(pred_seq: str, gt_seq: str) -> float:
    if not gt_seq: return 1.0 if pred_seq else 0.0
    d = np.zeros((len(pred_seq) + 1, len(gt_seq) + 1), dtype=int)
    for i in range(len(pred_seq) + 1): d[i][0] = i
    for j in range(len(gt_seq) + 1): d[0][j] = j
    for i in range(1, len(pred_seq) + 1):
        for j in range(1, len(gt_seq) + 1):
            cost = 0 if pred_seq[i - 1] == gt_seq[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return float(d[len(pred_seq)][len(gt_seq)] / max(len(gt_seq), 1))

class HybridInferenceEngine:
    def __init__(self, pt_file_path, video_path, csv_path, cnn_model_path="keystroke_model.pth", max_alpha=80):
        self.pt_file_path = pt_file_path
        self.video_path = video_path
        self.max_alpha = max_alpha  
        
        self.anchor_y, self.lane_boundaries, _, _, self.lower_skin, self.upper_skin = calibrate_system(video_path, csv_path, "hand_landmarker.task")
        print(f"  -> 肌色キャリブレーション結果: Hue={self.lower_skin[0]}~{self.upper_skin[0]}, S={self.lower_skin[1]}~{self.upper_skin[1]}, V={self.lower_skin[2]}~{self.upper_skin[2]}")
        
        self.gt_df = pd.read_csv(csv_path)
        impact_df = self.gt_df[self.gt_df['is_impact'] == 1]
        self.all_gt_frames = impact_df['frame_id'].tolist()
        self.eval_start = min(self.all_gt_frames) if self.all_gt_frames else 0
        self.eval_end = max(self.all_gt_frames) if self.all_gt_frames else 0
        
        eval_df = self.gt_df[(self.gt_df['frame_id'] >= self.eval_start) & (self.gt_df['frame_id'] <= self.eval_end)]
        filtered_gt = eval_df[~eval_df['pressed_key'].isin(IGNORE_KEYS) & (eval_df['pressed_key'].notna())]
        self.gt_sequence = "".join(filtered_gt['pressed_key'].astype(str).tolist())
        
        self.flow_caches = {}
        self.MAX_CACHE_SIZE = 4 
        
        print("\n[1/3] 動画データをメモリに展開し、肌色マスクを生成中...")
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
        print("[2/3] CNN特徴量の事前ロードと推論を実行中...")
        self.cnn_model_path = cnn_model_path
        self.cnn_T_L, self.cnn_T_R, self.is_trk_L, self.is_trk_R = self._preload_cnn_scores()
        print("  -> CNNスコアのロード完了。")

        self.gt_list = []
        for _, r in eval_df[eval_df['is_impact'] == 1].iterrows():
            k_str = str(r['pressed_key'])
            if k_str == 'None' or k_str.lower() == 'nan': continue
            for raw_k in k_str.split("|"):
                clean_k = normalize_key(raw_k)
                if clean_k and clean_k not in IGNORE_KEYS:
                    self.gt_list.append({"frame": int(r['frame_id']), "key": clean_k})

        self.gt_frames_mode_a = []
        self.gt_seq_mode_b = ""
        for g in self.gt_list:
            f = g["frame"]
            side = get_key_phys_side(g["key"])
            # 物理左手(L)打鍵時に画面右(is_trk_R)が追跡されているか、物理右手(R)打鍵時に画面左(is_trk_L)が追跡されているか
            is_tracked = (side == "L" and self.is_trk_R[f]) if f < len(self.is_trk_R) else False
            is_tracked = is_tracked or ((side == "R" and self.is_trk_L[f]) if f < len(self.is_trk_L) else False)
            if is_tracked:
                self.gt_frames_mode_a.append(f)
            else:
                self.gt_seq_mode_b += g["key"]

    def _preload_cnn_scores(self, cnn_model_path=None):
        if cnn_model_path is None: cnn_model_path = self.cnn_model_path
        data = torch.load(self.pt_file_path, weights_only=False)
        X_all_L, X_all_R = data['X_all_L'], data['X_all_R']
        is_trk_L = data['valid_L'].numpy()
        is_trk_R = data['valid_R'].numpy()
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        past_frames, future_frames = 10, 3
        window_len = past_frames + future_frames + 1
        model = KeystrokeImpactNet(in_features=X_all_L.shape[1], window_len=window_len).to(device)
        model.load_state_dict(torch.load(cnn_model_path, map_location=device, weights_only=True))
        model.eval()

        total_frames = len(X_all_L)
        cnn_T_L, cnn_T_R = np.zeros(total_frames), np.zeros(total_frames)
        
        def is_window_valid(valid_arr, center_idx):
            return np.all(valid_arr[center_idx - past_frames : center_idx + future_frames + 1])

        # ★ 窓内に無効フレームがないインデックスだけ抽出して推論
        valid_idx_L = [i for i in range(past_frames, total_frames - future_frames) if is_window_valid(is_trk_L, i)]
        valid_idx_R = [i for i in range(past_frames, total_frames - future_frames) if is_window_valid(is_trk_R, i)]
        
        from torch.utils.data import DataLoader, TensorDataset
        
        if valid_idx_L:
            windows_L = torch.stack([X_all_L[i - past_frames : i + future_frames + 1] for i in valid_idx_L])
            dataset_L = TensorDataset(windows_L)
            loader_L = DataLoader(dataset_L, batch_size=256, shuffle=False)
            probs_L = []
            with torch.no_grad():
                for batch in loader_L:
                    probs_L.append(torch.sigmoid(model(batch[0].to(device))).cpu().numpy())
            probs_L_flat = np.concatenate(probs_L).flatten()
            for k, idx in enumerate(valid_idx_L):
                cnn_T_L[idx] = probs_L_flat[k]
                
        if valid_idx_R:
            windows_R = torch.stack([X_all_R[i - past_frames : i + future_frames + 1] for i in valid_idx_R])
            dataset_R = TensorDataset(windows_R)
            loader_R = DataLoader(dataset_R, batch_size=256, shuffle=False)
            probs_R = []
            with torch.no_grad():
                for batch in loader_R:
                    probs_R.append(torch.sigmoid(model(batch[0].to(device))).cpu().numpy())
            probs_R_flat = np.concatenate(probs_R).flatten()
            for k, idx in enumerate(valid_idx_R):
                cnn_T_R[idx] = probs_R_flat[k]

        return cnn_T_L, cnn_T_R, is_trk_L, is_trk_R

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

    def simulate_detection(self, winsize_a, poly_n_a, poly_sigma_a, winsize_b, poly_n_b, poly_sigma_b, 
                           cnn_thresh, flow_thresh_b, 
                           sr_top_L, sr_top_R, sr_bot_L, sr_bot_R, sr_mid_L, sr_mid_R,
                           cd_same_lane, cd_same_hand, cd_other_hand, delay_b,
                           lane_weights_a, lane_alphas_a, lane_weights_b, lane_alphas_b,
                           mode_focus="hybrid"):
        
        raw_flow_a = self.get_or_build_raw_flow(winsize_a, poly_n_a, poly_sigma_a)
        raw_flow_b = self.get_or_build_raw_flow(winsize_b, poly_n_b, poly_sigma_b)
        
        pred_list = []
        min_frames = min(len(self.frames) - 1, len(self.cnn_T_L))
        num_lanes = len(self.lane_boundaries) - 1
        
        w_acts_A = np.zeros((min_frames, num_lanes))
        w_acts_B = np.zeros((min_frames, num_lanes))
        cooldown_timers = np.zeros(num_lanes, dtype=int)
        
        for i in range(min_frames):
            curr_mask = self.skin_masks[i + 1] 
            for j in range(num_lanes):
                # ★ 修正: レーン0-5は画面左の手(is_trk_L)、6-10は画面右の手(is_trk_R)を参照
                use_mode_a = self.is_trk_L[i] if lane_is_screen_left(j) else self.is_trk_R[i]

                if use_mode_a and raw_flow_a is not None:
                    a_top, a_bot = lane_alphas_a[j]["top"], lane_alphas_a[j]["bottom"]
                    r_min = max(0, (self.anchor_y - a_top) - self.base_y_min)
                    r_max = min(raw_flow_a.shape[1], (self.anchor_y + a_bot) - self.base_y_min)
                    x_s, x_e = self.lane_boundaries[j], self.lane_boundaries[j+1]
                    
                    lane_flow = raw_flow_a[i, r_min:r_max, x_s:x_e]
                    lane_mask = curr_mask[r_min:r_max, x_s:x_e]
                    masked_flow = np.where(lane_mask > 0, lane_flow, 0)
                    active_area = np.count_nonzero(masked_flow)
                    if active_area > 0:
                        w_acts_A[i, j] = (np.sum(masked_flow, dtype=np.float32) / np.sqrt(active_area)) * lane_weights_a[j]
                    
                elif not use_mode_a and raw_flow_b is not None:
                    a_top, a_bot = lane_alphas_b[j]["top"], lane_alphas_b[j]["bottom"]
                    r_min = max(0, (self.anchor_y - a_top) - self.base_y_min)
                    r_max = min(raw_flow_b.shape[1], (self.anchor_y + a_bot) - self.base_y_min)
                    x_s, x_e = self.lane_boundaries[j], self.lane_boundaries[j+1]
                    
                    lane_flow = raw_flow_b[i, r_min:r_max, x_s:x_e]
                    lane_mask = curr_mask[r_min:r_max, x_s:x_e]
                    masked_flow = np.where(lane_mask > 0, lane_flow, 0)
                    active_area = np.count_nonzero(masked_flow)
                    if active_area > 0:
                        w_acts_B[i, j] = (np.sum(masked_flow, dtype=np.float32) / np.sqrt(active_area)) * lane_weights_b[j]

        LAG_A, W_A = delay_b, 2  

        for i in range(self.eval_start, min(self.eval_end + 1, min_frames)):
            cooldown_timers = np.maximum(0, cooldown_timers - 1)
            
            lo_a, hi_a = max(0, i - LAG_A - W_A), min(min_frames, i - LAG_A + W_A + 1)
            acts_A = w_acts_A[lo_a:hi_a].sum(axis=0) if hi_a > lo_a else w_acts_A[i]
            acts_B = w_acts_B[i]
            
            # ★ 修正: is_trkでゲートしてからスコアを取得
            cnn_score_L = self.cnn_T_L[i] if self.is_trk_L[i] else 0.0
            cnn_score_R = self.cnn_T_R[i] if self.is_trk_R[i] else 0.0
            cnn_max = max(cnn_score_L, cnn_score_R)
            
            is_cnn_hit = False
            if cnn_max > cnn_thresh:
                # 前後のフレームもゲートしてピーク判定
                cnn_prev_L = self.cnn_T_L[i-1] if (i > 0 and self.is_trk_L[i-1]) else 0.0
                cnn_prev_R = self.cnn_T_R[i-1] if (i > 0 and self.is_trk_R[i-1]) else 0.0
                val_prev = max(cnn_prev_L, cnn_prev_R)
                
                cnn_next_L = self.cnn_T_L[i+1] if (i < min_frames-1 and self.is_trk_L[i+1]) else 0.0
                cnn_next_R = self.cnn_T_R[i+1] if (i < min_frames-1 and self.is_trk_R[i+1]) else 0.0
                val_next = max(cnn_next_L, cnn_next_R)
                
                if cnn_max >= val_prev and cnn_max > val_next:
                    is_cnn_hit = True

            is_hit = False
            hit_lane = -1
            final_mode = None

            if is_cnn_hit and mode_focus in ["A", "hybrid"]:
                sum_act_L = np.sum(acts_A[0:6])
                sum_act_R = np.sum(acts_A[6:11])
                
                if self.is_trk_L[i] and self.is_trk_R[i]:
                    is_screen_left_hit = cnn_score_L > cnn_score_R
                else:
                    is_screen_left_hit = sum_act_L > sum_act_R
                
                if is_screen_left_hit:
                    if self.is_trk_L[i] and sum_act_L > 0:
                        is_hit, hit_lane, final_mode = True, int(np.argmax(acts_A[0:6])), "A"
                    else:
                        is_cnn_hit = False
                else:
                    if self.is_trk_R[i] and sum_act_R > 0:
                        hit_lane = 6 + int(np.argmax(acts_A[6:11]))
                        is_hit, final_mode = True, "A"
                    else:
                        is_cnn_hit = False

            if not is_cnn_hit and mode_focus in ["B", "hybrid"]:
                hit_L, hit_R = False, False
                lane_L, lane_R = -1, -1
                
                def is_flow_peak_B(lane):
                    val = acts_B[lane]
                    if val <= flow_thresh_b: return False
                    # ★ 修正: val_prev が自分自身になっていたバグを修正
                    val_prev = w_acts_B[i-1, lane] if i > 0 else 0
                    val_next = w_acts_B[i+1, lane] if i < min_frames - 1 else 0
                    return val >= val_prev and val > val_next

                if not self.is_trk_L[i]:
                    lane_c = int(np.argmax(acts_B[0:6]))
                    if is_flow_peak_B(lane_c):
                        lane_L = lane_c
                        hit_L = True
                
                if not self.is_trk_R[i]:
                    lane_c = 6 + int(np.argmax(acts_B[6:11]))
                    if is_flow_peak_B(lane_c):
                        lane_R = lane_c
                        hit_R = True
                
                if hit_L and hit_R:
                    is_hit, hit_lane, final_mode = (True, lane_L, "B") if acts_B[lane_L] > acts_B[lane_R] else (True, lane_R, "B")
                elif hit_L: is_hit, hit_lane, final_mode = True, lane_L, "B"
                elif hit_R: is_hit, hit_lane, final_mode = True, lane_R, "B"

            if is_hit and hit_lane != -1:
                # ★ 行(row)の判定をクールダウンによる棄却前に行う
                w_acts_raw = acts_A if final_mode == "A" else acts_B
                val = w_acts_raw[hit_lane]
                r_left = (w_acts_raw[hit_lane - 1] if hit_lane > 0 else 0) / val if val > 1e-5 else 0
                r_right = (w_acts_raw[hit_lane + 1] if hit_lane < num_lanes - 1 else 0) / val if val > 1e-5 else 0
                
                is_left_side = (hit_lane <= 4)
                sr_top = sr_top_L if is_left_side else sr_top_R
                sr_bot = sr_bot_L if is_left_side else sr_bot_R
                sr_mid = sr_mid_L if is_left_side else sr_mid_R
                
                if r_left > sr_top and r_left > r_right: row = "top"
                elif r_right > sr_bot and r_right > r_left: row = "bottom"
                elif r_left <= sr_mid and r_right <= sr_mid: row = "middle"
                else:
                    d_top, d_bot, d_mid = abs(r_left - sr_top), abs(r_right - sr_bot), abs(max(r_left, r_right) - sr_mid)
                    min_d = min(d_top, d_bot, d_mid)
                    if min_d == d_top: row = "top"
                    elif min_d == d_bot: row = "bottom"
                    else: row = "middle"
                    
                key_idx = 10 - hit_lane
                key = KEYMAP[row].get(key_idx, "")
                
                if key and key not in IGNORE_KEYS:
                    out_frame = i + delay_b if final_mode == "B" else i
                    
                    # ★ クールダウンで弾かれた場合も「is_blocked=True」として記録
                    if cooldown_timers[hit_lane] > 0:
                        pred_list.append({"frame": out_frame, "key": key, "lane": hit_lane, "mode": final_mode, "is_blocked": True})
                        is_hit = False # 以降の打鍵処理（タイマーリセット等）は行わない
                    else:
                        pred_list.append({"frame": out_frame, "key": key, "lane": hit_lane, "mode": final_mode, "is_blocked": False})
                        # クールダウンタイマーの更新
                        hit_is_left = lane_is_screen_left(hit_lane)
                        for l in range(num_lanes):
                            l_is_left = lane_is_screen_left(l)
                            if l == hit_lane:
                                cooldown_timers[l] = max(cooldown_timers[l], cd_same_lane)
                            elif l_is_left == hit_is_left:
                                cooldown_timers[l] = max(cooldown_timers[l], cd_same_hand)
                            else:
                                cooldown_timers[l] = max(cooldown_timers[l], cd_other_hand)

        pred_list.sort(key=lambda x: x["frame"])
        return pred_list