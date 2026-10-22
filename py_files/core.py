import cv2
import numpy as np
import pandas as pd
import os
import gc
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# 共通パラメータ設定 (ここで一元管理)
# ==========================================
BEST_PARAMS = {
    "cd_same_lane": 11,
    "cd_same_hand": 3,
    "cd_other_hand": 4,
    "hard_gap": 2,
    "echo_ratio": 0.934,
    "k_median": 0.105,
    "flow": {
        "fb_winsize": 7, "fb_poly_n": 7, "fb_poly_sigma": 1.8, "flow_thresh": 686.2,
        "lane_weights": [1.537, 1.392, 1.314, 1.451, 2.318, 1.677, 2.318, 1.451, 1.314, 1.392, 1.537],
        "lane_alphas_ratio": [{'top': 2.392, 'bottom': 0.267}, {'top': 0.762, 'bottom': 1.204}, {'top': 2.671, 'bottom': 1.423}, {'top': 0.277, 'bottom': 1.407}, {'top': 0.221, 'bottom': 1.284}, {'top': 0.937, 'bottom': 0.456}, {'top': 0.221, 'bottom': 1.284}, {'top': 0.277, 'bottom': 1.407}, {'top': 2.671, 'bottom': 1.423}, {'top': 0.762, 'bottom': 1.204}, {'top': 2.392, 'bottom': 0.267}]
    }
}

# ==========================================
# クロップ(読み込む行)の設計値: 画像はアンカー y ± MAX_ALPHA px だけ読み込む。
# ROI(top/bottom × key_pitch)がこの端に触れると、Farneback の境界の影響で信号が歪む可能性がある
# → ROI の上限は roi_cap_ratio() で『端から ROI_MARGIN_PX 離す』。 evaluate / optimize は必ず MAX_ALPHA を共有すること。
# ==========================================
MAX_ALPHA = 80
ROI_MARGIN_PX = 30

def roi_cap_ratio(max_alpha, key_pitch, margin_px=None):
    """ROI の top / bottom (key_pitch 倍) の上限。 クロップ端から margin_px 離す。"""
    m = ROI_MARGIN_PX if margin_px is None else margin_px
    return max(0.0, (max_alpha - m) / key_pitch)

ALIAS = {
    "semicolon": ";", "slash": "/", "comma": ",", "period": ".",
    "shiftleft": "shift", "shiftright": "shift"
}

def normalize_key(raw):
    k = str(raw).lower().strip()
    if k.startswith("key"): k = k[3:]
    return ALIAS.get(k, k)

def lane_is_screen_left(j): 
    return j <= 5  

IGNORE_KEYS = {"enter", "backspace", "space", "shift", "capslock", "tab", "ctrl", "alt", "minus"}

TOLERANT_LANE_MAP = {
    "q": [0], "w": [0, 1], "e": [1, 2], "r": [2, 3], "t": [3, 4], "y": [4, 5], "u": [5, 6], "i": [6, 7], "o": [7, 8], "p": [8, 9], "backspace": [10],
    "a": [0], "s": [1], "d": [2], "f": [3], "g": [4], "h": [5], "j": [6], "k": [7], "l": [8], ";": [9], "enter": [10],
    "z": [0, 1], "x": [1, 2], "c": [2, 3], "v": [3, 4], "b": [4, 5], "n": [5, 6], "m": [6, 7], ",": [7, 8], "comma": [7, 8], ".": [8, 9], "period": [8, 9], "/": [9, 10], "shift": [10]
}

EXCLUDED_LANES = {0}      
EVAL_MARGIN = 5           
SCREEN_LEFT_LANES  = list(range(0, 6))    
SCREEN_RIGHT_LANES = list(range(6, 11))   

# ==========================================
# 共通DPアライメント・スコア計算 (新バージョン)
# ==========================================
def calc_smooth_time_penalty(frame_diff, margin=3.0, scale=0.5, steepness=1.5):
    f = lambda x: math.log(1.0 + math.exp(steepness * (x - margin)))
    return scale * (f(frame_diff) - f(0.0))

def align_and_evaluate(gt_list, pred_list, ignored_list, lane_map=TOLERANT_LANE_MAP, max_shift=5, penalty_margin=3, return_alignment=False):
    INF = float("inf")
    ev = ([dict(frame=g["frame"], key=g["key"], ign=False) for g in gt_list] +
          [dict(frame=g["frame"], key=g["key"], ign=True) for g in ignored_list])
    ev.sort(key=lambda e: (e["frame"], e["ign"]))  # 同フレームは文字キーを先に
    
    n, m = len(ev), len(pred_list)
    dp = np.full((n + 1, m + 1), INF)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0][0] = 0
    
    for i in range(1, n + 1):
        dp[i][0] = dp[i-1][0] + (0 if ev[i-1]["ign"] else 1)
        ptr[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        ptr[0][j] = 2
        
    for i in range(1, n + 1):
        e = ev[i-1]
        for j in range(1, m + 1):
            p = pred_list[j-1]
            d = abs(e["frame"] - p["frame"])
            sub = INF
            if e["ign"]:
                if d <= 3: sub = dp[i-1][j-1] + 1e-3 * d  # 無視キーはコストほぼ0で吸収
            elif d <= max_shift:
                col = 0 if (10 - p["lane"]) in lane_map.get(e["key"], []) else 1
                sub = dp[i-1][j-1] + col + calc_smooth_time_penalty(d, penalty_margin)
            
            dele = dp[i-1][j] + (0 if e["ign"] else 1)
            ins = dp[i][j-1] + 1
            best = min(sub, dele, ins)
            dp[i][j] = best
            ptr[i][j] = 0 if best == sub else (1 if best == dele else 2)
            
    score = float(dp[n][m] / max(len(gt_list), 1))
    if not return_alignment:
        return score

    rows, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ptr[i][j] == 0:
            e, p = ev[i-1], pred_list[j-1]
            phys = 10 - p["lane"]
            gt_lanes = lane_map.get(e["key"], [])
            if e["ign"]: st = "Ignored"
            else: st = "Correct" if phys in gt_lanes else "Substitution"
            rows.append(dict(Status=st, GT_Key=e["key"], GroundTruth_Lanes=gt_lanes, Predicted_Lane=phys, 
                             GT_Frame=e["frame"], Pred_Frame=p["frame"], Frame_Diff=p["frame"] - e["frame"],
                             Cooldown_Blocked=p.get("is_blocked", False), Act=p.get("act", 0.0), CD_Left=p.get("cd_left", 0)))
            i -= 1; j -= 1
        elif i > 0 and (j == 0 or ptr[i][j] == 1):
            e = ev[i-1]
            if not e["ign"]:
                rows.append(dict(Status="Deletion", GT_Key=e["key"], GroundTruth_Lanes=lane_map.get(e["key"], []), Predicted_Lane=-1, 
                                 GT_Frame=e["frame"], Pred_Frame=-1, Frame_Diff=0,
                                 Cooldown_Blocked=False, Act=0.0, CD_Left=0))
            i -= 1
        else:
            p = pred_list[j-1]
            rows.append(dict(Status="Insertion", GT_Key="NONE", GroundTruth_Lanes=[], Predicted_Lane=10 - p["lane"], 
                             GT_Frame=-1, Pred_Frame=p["frame"], Frame_Diff=0,
                             Cooldown_Blocked=p.get("is_blocked", False), Act=p.get("act", 0.0), CD_Left=p.get("cd_left", 0)))
            j -= 1
    return score, rows[::-1]

# Delay 自動推定関数 (追加)
def estimate_delay(peak_frames, gt_frames, lo=-2, hi=15):
    pf, gf = np.asarray(peak_frames), np.asarray(gt_frames)
    if len(pf) == 0 or len(gf) == 0: return 0
    off = (gf[:, None] - pf[None, :]).ravel()
    off = off[(off >= lo) & (off <= hi)]
    if len(off) == 0: return 0
    h = np.bincount(off - lo, minlength=hi - lo + 1).astype(float)
    return int(np.argmax(np.convolve(h, [1, 1, 1], mode="same")) + lo)

# 新しい超高速連打ブロッカー付き検出ループ (追加)
def run_detect_loop(acts, thresh, cd_sl, cd_sh, cd_oh, echo_ratio, hard_gap=1, excluded=(0,), start=0, end=None):
    n, L = acts.shape; end = n if end is None else end
    prev = np.vstack([np.zeros((1, L), acts.dtype), acts[:-1]])
    nxt = np.vstack([acts[1:], np.zeros((1, L), acts.dtype)])
    peak = (acts > thresh) & (acts >= prev) & (acts > nxt)
    for l in excluded: peak[:, l] = False
    
    cooldown, cd_ref = np.zeros(L, int), np.zeros(L)
    last_hit = {True: -10**9, False: -10**9}
    out = []
    
    for i in range(start, end):
        cooldown = np.maximum(0, cooldown - 1); hits = []
        for is_left, lanes in ((True, SCREEN_LEFT_LANES), (False, SCREEN_RIGHT_LANES)):
            pk = [l for l in lanes if peak[i, l]]
            if not pk: continue
            if i - last_hit[is_left] < hard_gap: # 直前ヒットから hard_gap 未満 → 遮断
                hits.append((max(pk, key=lambda x: acts[i, x]), True, "floor"))
                continue
            free = [l for l in pk if cooldown[l] == 0 or acts[i, l] >= echo_ratio * cd_ref[l]]
            if free: hits.append((max(free, key=lambda x: acts[i, x]), False, ""))
            else:    hits.append((max(pk, key=lambda x: acts[i, x]), True, "cooldown"))

        for l_c, _, _ in hits:
            for l in (SCREEN_LEFT_LANES if l_c <= 5 else SCREEN_RIGHT_LANES):
                if l != l_c and peak[i, l]:
                    out.append(dict(i=i, lane=l, blocked=True, why="lane_loser", act=float(acts[i, l]), cd_left=int(cooldown[l])))

        cd_before = cooldown.copy()
        for l, blocked, why in hits:
            out.append(dict(i=i, lane=l, blocked=blocked, why=why, act=float(acts[i, l]), cd_left=int(cd_before[l])))
            
        for l_hit, blocked, _ in hits:
            if blocked: continue
            last_hit[l_hit <= 5] = i
            hl = l_hit <= 5
            for l in range(L):
                cd = cd_sl if l == l_hit else (cd_sh if (l <= 5) == hl else cd_oh)
                if cd > cooldown[l]: cd_ref[l] = acts[i, l_hit]
                cooldown[l] = max(cooldown[l], cd)
    return out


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
    if not h_vals: return np.array([0, 20, 20]), np.array([20, 255, 255])
    
    h_vals = np.array(h_vals)
    h_vals_adj = np.where(h_vals > 160, h_vals - 180, h_vals)
    h_min, h_max = int(max(0, np.median(h_vals_adj) - max(15, np.std(h_vals_adj)*2))), int(min(179, np.median(h_vals_adj) + max(15, np.std(h_vals_adj)*2)))
    
    s_vals, v_vals = np.array(s_vals), np.array(v_vals)
    s_min, s_max = int(max(10, np.mean(s_vals) - np.std(s_vals)*3)), int(min(255, np.mean(s_vals) + np.std(s_vals)*2.5))
    v_min, v_max = int(max(10, np.mean(v_vals) - np.std(v_vals)*3.5)), int(min(255, np.mean(v_vals) + np.std(v_vals)*2.5))

    return np.array([h_min, s_min, v_min], dtype=np.uint8), np.array([h_max, s_max, v_max], dtype=np.uint8)

def calibrate_system(video_path, csv_path, task_model_path="hand_landmarker.task"):
    if not os.path.exists(task_model_path): return None, None, None, None, None, None, None
    df_gt = pd.read_csv(csv_path)
    base_options = python.BaseOptions(model_asset_path=task_model_path)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2, min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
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
                    for idx in [8, 12, 16, 20]: fps_points.append([hl[idx].x * width, hl[idx].y * height])
            if len(fps_points) == 8:
                all_points.append(fps_points)
                if best_frame_image is None:
                    best_frame_image, best_frame_landmarks = frame.copy(), res.hand_landmarks
    cap.release()
    if not all_points: return None, None, None, None, None, None, None
    
    lower_skin, upper_skin = get_skin_hsv_thresholds(best_frame_image, best_frame_landmarks, width, height)
    all_points = np.array(all_points)
    for i in range(len(all_points)): all_points[i] = all_points[i][all_points[i][:, 0].argsort()]
    mean_points = all_points.mean(axis=0)
    anchor_y = int(mean_points[:, 1].mean())
    sx = np.sort(mean_points[:, 0])
    key_pitch, base_x = np.polyfit(np.array([0, 1, 2, 3, 6, 7, 8, 9]), sx, 1)

    bounds = [base_x - 3.5 * key_pitch]
    for i in range(10): bounds.append(base_x + (i - 0.5) * key_pitch)
    bounds.append(base_x + 9.5 * key_pitch)
    lane_boundaries = [max(0, min(width, int(b))) for b in bounds]
    
    return anchor_y, lane_boundaries, key_pitch, best_frame_image, best_frame_landmarks, lower_skin, upper_skin

class OpticalFlowInferenceEngine:
    def __init__(self, video_path, csv_path, max_alpha=80):
        self.video_path = video_path
        self.max_alpha = max_alpha
        
        calib = calibrate_system(video_path, csv_path, "hand_landmarker.task")
        if calib[0] is None: raise RuntimeError("空間キャリブレーションに失敗しました")
        self.anchor_y, self.lane_boundaries, self.key_pitch, _, _, self.lower_skin, self.upper_skin = calib
        print(f"  -> キャリブレーション完了: キーピッチ={self.key_pitch:.2f}px")
        
        self.gt_df = pd.read_csv(csv_path)
        impact_df = self.gt_df[self.gt_df['is_impact'] == 1]
        all_gt_frames = impact_df['frame_id'].tolist()
        self.eval_start, self.eval_end = (min(all_gt_frames), max(all_gt_frames)) if all_gt_frames else (0, 0)
        
        self.gt_list, self.ignored_list = [], []
        eval_df = self.gt_df[(self.gt_df['frame_id'] >= self.eval_start) & (self.gt_df['frame_id'] <= self.eval_end)]
        for _, r in eval_df[eval_df['is_impact'] == 1].iterrows():
            k_str = str(r['pressed_key'])
            if k_str == 'None' or k_str.lower() == 'nan': continue
            for raw_k in k_str.split("|"):
                k = normalize_key(raw_k)
                if not k: continue
                (self.ignored_list if k in IGNORE_KEYS else self.gt_list).append({"frame": int(r['frame_id']), "key": k})
        
        self.profile_caches = {}
        self.MAX_CACHE_SIZE = 4 
        
        print("\n[1/2] 動画データをメモリに展開し、肌色マスクを生成中...")
        cap = cv2.VideoCapture(self.video_path)
        self.frames, self.skin_masks = [], []
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.base_y_min = max(0, self.anchor_y - self.max_alpha)
        self.base_y_max = min(self.frame_height, self.anchor_y + self.max_alpha)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        while True:
            ret, frame = cap.read()
            if not ret: break
            cropped = frame[self.base_y_min:self.base_y_max, :]
            self.frames.append(cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY))
            mask = cv2.inRange(cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV), self.lower_skin, self.upper_skin)
            self.skin_masks.append(cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), kernel, iterations=1))
        cap.release()

    def get_or_build_profiles(self, winsize, poly_n, poly_sigma):
        cache_key = (winsize, poly_n, poly_sigma)
        if cache_key in self.profile_caches: return self.profile_caches[cache_key]
        if len(self.profile_caches) >= self.MAX_CACHE_SIZE:
            self.profile_caches.pop(next(iter(self.profile_caches)))
            gc.collect()
            
        N = len(self.frames) - 1
        height = self.frames[0].shape[0]
        nl = len(self.lane_boundaries) - 1
        
        S, C = np.zeros((N, nl, height + 1), dtype=np.float32), np.zeros((N, nl, height + 1), dtype=np.float32)
        cutoff = max(1.0, 0.05 * self.key_pitch)
        
        prev_gray = self.frames[0]
        for i in range(N):
            curr_gray = self.frames[i+1]
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, winsize, 3, poly_n, poly_sigma, 0)
            f_y = flow[..., 1]
            f_y[f_y < cutoff] = 0
            
            f_masked = np.where(self.skin_masks[i + 1] > 0, f_y, 0).astype(np.float32)
            c_masked = (f_masked > 0).astype(np.float32)
            
            for j in range(nl):
                xs, xe = self.lane_boundaries[j], self.lane_boundaries[j + 1]
                S[i, j, 1:] = np.cumsum(f_masked[:, xs:xe].sum(axis=1))
                C[i, j, 1:] = np.cumsum(c_masked[:, xs:xe].sum(axis=1))
            prev_gray = curr_gray
            
        self.profile_caches[cache_key] = (S, C)
        return S, C

    def _compute_lane_acts_fast(self, S, C, lane_weights, lane_alphas_ratio):
        N, nl, H1 = S.shape
        acts = np.zeros((N, nl), np.float32)
        
        # 重みの正規化（縮退防止）
        weights = np.array(lane_weights)
        if np.mean(weights) > 0: weights = weights / np.mean(weights)
        
        for j in range(nl):
            a_top = int(lane_alphas_ratio[j]["top"] * self.key_pitch)
            a_bot = int(lane_alphas_ratio[j]["bottom"] * self.key_pitch)
            
            r0 = max(0, self.anchor_y - a_top - self.base_y_min)
            r1 = min(H1 - 1, self.anchor_y + a_bot - self.base_y_min)
            
            if r1 > r0:
                s = S[:, j, r1] - S[:, j, r0]
                n = C[:, j, r1] - C[:, j, r0]
                acts[:, j] = np.where(n > 0, s / np.sqrt(np.maximum(n, 1)) * weights[j], 0)
        return acts

    def simulate_detection(self, winsize, poly_n, poly_sigma, flow_thresh,
                           cd_same_lane, cd_same_hand, cd_other_hand, hard_gap,
                           lane_weights, lane_alphas_ratio, echo_ratio=float("inf"), k_median=0.0,
                           lane_thresh_mult=None, acts_override=None):
        # lane_thresh_mult : 長さ11 (画面レーン順) の閾値倍率。 None なら全レーン 1.0 (従来と同一)
        # acts_override    : k_median 適用前の acts (N x 11) を直接与える。 ROI 実験用 (roi_sweep.py)。 None なら従来どおり計算
        S, C = self.get_or_build_profiles(winsize, poly_n, poly_sigma)
        acts = self._compute_lane_acts_fast(S, C, lane_weights, lane_alphas_ratio)
        if acts_override is not None: acts = np.array(acts_override, np.float32)
        
        if k_median > 0:
            for lanes in (SCREEN_LEFT_LANES, SCREEN_RIGHT_LANES):
                pool = [l for l in lanes if l not in EXCLUDED_LANES]
                if pool:
                    med = np.median(acts[:, pool], axis=1, keepdims=True)
                    acts[:, pool] = np.maximum(0, acts[:, pool] - k_median * med)

        start = max(0, self.eval_start - 17) # 広めに取る
        end = min(self.eval_end + 1, acts.shape[0])
        
        # 新しい検出ループを呼び出す
        thr_vec = flow_thresh if lane_thresh_mult is None else flow_thresh * np.asarray(lane_thresh_mult, float)
        raw_preds = run_detect_loop(acts, thr_vec, cd_same_lane, cd_same_hand, cd_other_hand, echo_ratio, hard_gap, excluded=EXCLUDED_LANES, start=start, end=end)
        
        # delayの自動推論
        valid_peaks = [p["i"] for p in raw_preds if not p["blocked"]]
        gt_frames = [g["frame"] for g in self.gt_list]
        delay = estimate_delay(valid_peaks, gt_frames)

        self.last_acts, self.last_delay, self.last_flow_thresh = acts, delay, flow_thresh
        
        # 最終的な予測リストの構築
        preds = []
        for rp in raw_preds:
            out_frame = rp["i"] + delay
            if out_frame < self.eval_start - EVAL_MARGIN: continue
            preds.append({
                "frame": out_frame,
                "lane": rp["lane"],
                "is_blocked": rp["blocked"],
                "act": rp["act"],
                "cd_left": rp["cd_left"],
                "why": rp["why"]
            })
                    
        return sorted(preds, key=lambda p: p["frame"])