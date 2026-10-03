import cv2
import numpy as np
import pandas as pd
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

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

def draw_hand_skeleton(image, hand_landmarks, width, height):
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), 
        (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
    ]
    points = [(int(lm.x * width), int(lm.y * height)) for lm in hand_landmarks]
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(points) and end_idx < len(points):
            cv2.line(image, points[start_idx], points[end_idx], (0, 255, 0), 2)
    for p in points:
        cv2.circle(image, p, 3, (0, 255, 0), -1)

def calibrate_system(video_path, csv_path, task_model_path="hand_landmarker.task"):
    if not os.path.exists(task_model_path):
        print(f"エラー: モデル '{task_model_path}' が見つかりません。")
        return None, None, None, None

    df_gt = pd.read_csv(csv_path)
    base_options = python.BaseOptions(model_asset_path=task_model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options, num_hands=2, 
        min_hand_detection_confidence=0.5, min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    calib_frames = df_gt[df_gt['is_home_calibration'] == 1]['frame_id'].tolist()
    if len(calib_frames) > 10:
        calib_frames = calib_frames[5:-5]
        
    all_points = []
    best_frame_image = None
    best_frame_landmarks = None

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
    if not all_points:
        return None, None, None, None
        
    all_points = np.array(all_points)
    for i in range(len(all_points)):
        all_points[i] = all_points[i][all_points[i][:, 0].argsort()]
        
    mean_points = all_points.mean(axis=0)
    anchor_y = int(mean_points[:, 1].mean())
    
    sx = np.sort(mean_points[:, 0])
    finger_indices = np.array([0, 1, 2, 3, 6, 7, 8, 9])
    key_pitch, base_x = np.polyfit(finger_indices, sx, 1)

    bounds = [base_x - 3.5 * key_pitch]
    for i in range(10):
        bounds.append(base_x + (i - 0.5) * key_pitch)
    bounds.append(base_x + 9.5 * key_pitch)
    
    lane_boundaries = [max(0, min(width, int(b))) for b in bounds]
    
    return anchor_y, lane_boundaries, best_frame_image, best_frame_landmarks

# ==============================================================================
# 最適化と評価で共通使用される推論エンジン（打鍵検知・キー判定ロジック）
# ==============================================================================
def detect_keystroke(
    frame_idx, cnn_score, cnn_is_peak,
    is_trk_L, is_trk_R,
    flow_y_a, flow_y_b,
    base_y_min, anchor_y, lane_boundaries,
    p_cnn_thresh, p_flow_thresh_b,
    p_weights_a, p_alphas_a,
    p_weights_b, p_alphas_b,
    sr_top_L, sr_top_R, sr_bot_L, sr_bot_R, sr_mid_L, sr_mid_R,
    prev_w_acts_B, is_cooldown
):
    """
    1フレーム分のハイブリッド打鍵判定とキー特定を行う。
    ・面積割りを完全廃止し、純粋なFlow総和（Sum）を使用。
    ・モードBには上昇エッジ（ピーク）検出を適用。
    戻り値: (key_str, hit_lane, final_mode, 履歴更新用_w_acts_B)
    """
    num_lanes = len(lane_boundaries) - 1
    w_acts_A = np.zeros(num_lanes)
    w_acts_B = np.zeros(num_lanes)

    # 1. 各レーンのアクティベーションを算出（クールダウン中でも裏で計算する）
    for j in range(num_lanes):
        use_mode_a = is_trk_L if j <= 4 else is_trk_R
        x_s, x_e = lane_boundaries[j], lane_boundaries[j+1]
        
        if use_mode_a and flow_y_a is not None:
            a_top, a_bot = p_alphas_a[j]["top"], p_alphas_a[j]["bottom"]
            r_min = max(0, (anchor_y - a_top) - base_y_min)
            r_max = min(flow_y_a.shape[0], (anchor_y + a_bot) - base_y_min)
            lane_flow = flow_y_a[r_min:r_max, x_s:x_e]
            w_acts_A[j] = np.sum(lane_flow, dtype=np.float32) * p_weights_a[j]
            
        elif not use_mode_a and flow_y_b is not None:
            a_top, a_bot = p_alphas_b[j]["top"], p_alphas_b[j]["bottom"]
            r_min = max(0, (anchor_y - a_top) - base_y_min)
            r_max = min(flow_y_b.shape[0], (anchor_y + a_bot) - base_y_min)
            lane_flow = flow_y_b[r_min:r_max, x_s:x_e]
            
            # ★ 面積割りを完全廃止。純粋な総和（Sum）に戻す
            w_acts_B[j] = np.sum(lane_flow, dtype=np.float32) * p_weights_b[j]

    is_hit = False
    hit_lane = -1
    final_mode = None
    key = None

    # クールダウン中でなければ判定を行う
    if not is_cooldown:
        # 2. モードA (追跡手) の判定
        if cnn_is_peak and cnn_score > p_cnn_thresh:
            sum_act_L = np.sum(w_acts_A[0:5])
            sum_act_R = np.sum(w_acts_A[5:11])
            if sum_act_L > sum_act_R:
                if is_trk_L:  
                    is_hit, hit_lane, final_mode = True, int(np.argmax(w_acts_A[0:5])), "A"
            else:
                if is_trk_R:  
                    hit_lane = 5 + int(np.argmax(w_acts_A[5:11]))
                    is_hit, final_mode = True, "A"
                    
        # 3. モードB/C (喪失手・フェイルセーフ) の判定
        if not is_hit:
            hit_L, hit_R = False, False
            lane_L = int(np.argmax(w_acts_B[0:5])) if np.any(w_acts_B[0:5]) else -1
            lane_R = 5 + int(np.argmax(w_acts_B[5:11])) if np.any(w_acts_B[5:11]) else -1
            
            # ★ モードBの上昇エッジ（ピーク）検出
            if not is_trk_L and lane_L != -1 and w_acts_B[lane_L] > p_flow_thresh_b:
                if w_acts_B[lane_L] > prev_w_acts_B[lane_L]: 
                    hit_L = True
            if not is_trk_R and lane_R != -1 and w_acts_B[lane_R] > p_flow_thresh_b:
                if w_acts_B[lane_R] > prev_w_acts_B[lane_R]: 
                    hit_R = True
                
            if hit_L and hit_R:
                is_hit, hit_lane, final_mode = (True, lane_L, "B") if w_acts_B[lane_L] > w_acts_B[lane_R] else (True, lane_R, "B")
            elif hit_L:
                is_hit, hit_lane, final_mode = True, lane_L, "B"
            elif hit_R:
                is_hit, hit_lane, final_mode = True, lane_R, "B"

        # 4. 行特定（漏れ率）アルゴリズム
        if is_hit and hit_lane != -1:
            w_acts_target = w_acts_A if final_mode == "A" else w_acts_B
            val = w_acts_target[hit_lane]
            r_left = (w_acts_target[hit_lane - 1] if hit_lane > 0 else 0) / val if val > 1e-5 else 0
            r_right = (w_acts_target[hit_lane + 1] if hit_lane < num_lanes - 1 else 0) / val if val > 1e-5 else 0
            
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

    return key, hit_lane, final_mode, w_acts_B