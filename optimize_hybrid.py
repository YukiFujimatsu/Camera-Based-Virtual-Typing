#!/usr/bin/env python
# coding: utf-8

# In[2]:


#!/usr/bin/env python
# coding: utf-8

import cv2
import numpy as np
import pandas as pd
import os
import glob
import sys
import optuna
import core
import gc
import torch
import re

from train_model import KeystrokeImpactNet, train

IGNORE_KEYS = {"enter", "backspace", "space", "shift", "capslock", "tab", "ctrl", "alt", "minus"}

def get_dataset_files(pattern="dataset_*_processed.pt"):
    files = glob.glob(pattern)
    def extract_number(filepath):
        numbers = re.findall(r'\d+', os.path.basename(filepath))
        return int(numbers[0]) if numbers else 0
    return sorted(files, key=extract_number)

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

def compute_timing_f1(pred_frames, gt_frames, tolerance=5):
    matched_gts, matched_preds = set(), set()
    for gt in gt_frames:
        best_pred, min_diff = -1, float('inf')
        for p in pred_frames:
            if p in matched_preds: continue
            diff = abs(p - gt)
            if diff <= tolerance and diff < min_diff:
                min_diff, best_pred = diff, p
        if best_pred != -1:
            matched_gts.add(gt); matched_preds.add(best_pred)
            
    total_gt, total_pred = max(len(gt_frames), 1), max(len(pred_frames), 1)
    recall, precision = len(matched_gts) / total_gt, len(matched_gts) / total_pred
    return (2 * precision * recall) / max(precision + recall, 1e-5)

class HybridBayesianOptimizer:
    def __init__(self, pt_file_path, video_path, csv_path, cnn_model_path="keystroke_model.pth", max_alpha=80):
        self.pt_file_path = pt_file_path
        self.video_path = video_path
        self.max_alpha = max_alpha  
        
        self.anchor_y, self.lane_boundaries, _, _ = core.calibrate_system(video_path, csv_path, "hand_landmarker.task")
        self.gt_df = pd.read_csv(csv_path)
        
        impact_df = self.gt_df[self.gt_df['is_impact'] == 1]
        self.all_gt_frames = impact_df['frame_id'].tolist()
        self.eval_start = min(self.all_gt_frames) if self.all_gt_frames else 0
        self.eval_end = max(self.all_gt_frames) if self.all_gt_frames else 0
        
        eval_df = self.gt_df[(self.gt_df['frame_id'] >= self.eval_start) & (self.gt_df['frame_id'] <= self.eval_end)]
        filtered_gt = eval_df[~eval_df['pressed_key'].isin(IGNORE_KEYS) & (eval_df['pressed_key'].notna())]
        self.gt_sequence = "".join(filtered_gt['pressed_key'].astype(str).tolist())
        self.gt_frames_filtered = filtered_gt[filtered_gt['is_impact'] == 1]['frame_id'].tolist()
        
        self.gt_seq_mode_a = ""
        self.gt_seq_mode_b = ""
        
        self.flow_caches = {}
        self.MAX_CACHE_SIZE = 4 
        
        print("\n[1/3] 動画データをメモリに展開中...")
        cap = cv2.VideoCapture(self.video_path)
        self.frames = []
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.base_y_min = max(0, self.anchor_y - self.max_alpha)
        self.base_y_max = min(self.frame_height, self.anchor_y + self.max_alpha)
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            gray = cv2.cvtColor(frame[self.base_y_min:self.base_y_max, :], cv2.COLOR_BGR2GRAY)
            self.frames.append(gray)
        cap.release()
        
        print(f"  -> {len(self.frames)} フレームのメモリロード完了。")
        print("[2/3] CNN特徴量の事前ロードと推論を実行中...")
        
        self.cnn_model_path = cnn_model_path
        self.cnn_T, self.is_trk_L, self.is_trk_R = self._preload_cnn_scores()
        
        for _, row in filtered_gt.iterrows():
            f = int(row['frame_id'])
            key = str(row['pressed_key'])
            lanes = core.TOLERANT_LANE_MAP.get(key, [5])
            side = "L" if sum(lanes) / len(lanes) <= 4.5 else "R"
            
            is_mode_a = (side == "L" and self.is_trk_R[f]) or (side == "R" and self.is_trk_L[f])
            if is_mode_a:
                self.gt_seq_mode_a += key
            else:
                self.gt_seq_mode_b += key
                
        print("  -> CNNスコアのロード完了。")

    def _preload_cnn_scores(self, cnn_model_path=None):
        if cnn_model_path is None: cnn_model_path = self.cnn_model_path
        data = torch.load(self.pt_file_path, weights_only=False)
        X_all = data['X_all']
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        past_frames, future_frames = 10, 3
        window_len = past_frames + future_frames + 1
        model = KeystrokeImpactNet(in_features=X_all.shape[1], window_len=window_len).to(device)
        model.load_state_dict(torch.load(cnn_model_path, map_location=device, weights_only=True))
        model.eval()

        total_frames = len(X_all)
        cnn_T = np.zeros(total_frames)
        
        windows = [X_all[i - past_frames : i + future_frames + 1] for i in range(past_frames, total_frames - future_frames)]
        if len(windows) > 0:
            from torch.utils.data import DataLoader, TensorDataset
            dataset = TensorDataset(torch.stack(windows))
            loader = DataLoader(dataset, batch_size=256, shuffle=False)
            all_probs = []
            with torch.no_grad():
                for batch in loader:
                    probs = torch.sigmoid(model(batch[0].to(device))).cpu().numpy()
                    all_probs.append(probs)
            all_probs = np.concatenate(all_probs, axis=0).flatten()
            cnn_T[past_frames : past_frames + len(all_probs)] = all_probs

        is_trk_L = data['valid_L'].numpy()
        is_trk_R = data['valid_R'].numpy()
        
        return cnn_T, is_trk_L, is_trk_R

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
                           cooldown_frames, 
                           lane_weights_a, lane_alphas_a, lane_weights_b, lane_alphas_b,
                           mode_focus="hybrid"):
        
        raw_flow_a = self.get_or_build_raw_flow(winsize_a, poly_n_a, poly_sigma_a) if mode_focus in ["A", "hybrid"] else None
        raw_flow_b = self.get_or_build_raw_flow(winsize_b, poly_n_b, poly_sigma_b) if mode_focus in ["B", "hybrid"] else None
        
        pred_list, cooldown = [], 0
        min_frames = min(len(self.frames) - 1, len(self.cnn_T))
        num_lanes = len(self.lane_boundaries) - 1
        
        # 配列化して過去・未来のアクティベーションにアクセスできるようにする
        w_acts_A_all = np.zeros((min_frames, num_lanes))
        w_acts_B_all = np.zeros((min_frames, num_lanes))
        
        for i in range(min_frames):
            for j in range(num_lanes):
                use_mode_a = self.is_trk_L[i] if j <= 4 else self.is_trk_R[i]
                x_s, x_e = self.lane_boundaries[j], self.lane_boundaries[j+1]
                
                if use_mode_a and raw_flow_a is not None:
                    a_top, a_bot = lane_alphas_a[j]["top"], lane_alphas_a[j]["bottom"]
                    r_min = max(0, (self.anchor_y - a_top) - self.base_y_min)
                    r_max = min(raw_flow_a.shape[1], (self.anchor_y + a_bot) - self.base_y_min)
                    lane_flow = raw_flow_a[i, r_min:r_max, x_s:x_e]
                    w_acts_A_all[i, j] = np.sum(lane_flow, dtype=np.float32) * lane_weights_a[j]
                    
                elif not use_mode_a and raw_flow_b is not None:
                    a_top, a_bot = lane_alphas_b[j]["top"], lane_alphas_b[j]["bottom"]
                    r_min = max(0, (self.anchor_y - a_top) - self.base_y_min)
                    r_max = min(raw_flow_b.shape[1], (self.anchor_y + a_bot) - self.base_y_min)
                    lane_flow = raw_flow_b[i, r_min:r_max, x_s:x_e]
                    # ★ 面積割りを完全削除し、純粋なSumを使用
                    w_acts_B_all[i, j] = np.sum(lane_flow, dtype=np.float32) * lane_weights_b[j]

        # ピーク検出＆打鍵判定ループ
        for i in range(self.eval_start, min(self.eval_end + 1, min_frames - 1)):
            if cooldown > 0:
                cooldown -= 1
                continue
                
            w_acts_A = w_acts_A_all[i]
            w_acts_B_curr = w_acts_B_all[i]
            w_acts_B_prev = w_acts_B_all[i-1] if i > 0 else np.zeros(num_lanes)
            w_acts_B_next = w_acts_B_all[i+1]
            
            is_hit = False
            hit_lane = -1
            final_mode = None
            
            cnn_is_peak = False
            if self.cnn_T[i] > cnn_thresh:
                val_prev = self.cnn_T[i-1] if i > 0 else 0
                val_next = self.cnn_T[i+1]
                if self.cnn_T[i] > val_prev and self.cnn_T[i] >= val_next:
                    cnn_is_peak = True

            # モードA判定
            if cnn_is_peak:
                sum_act_L = np.sum(w_acts_A[0:5])
                sum_act_R = np.sum(w_acts_A[5:11])
                if sum_act_L > sum_act_R:
                    if self.is_trk_L[i]:
                        is_hit, hit_lane, final_mode = True, int(np.argmax(w_acts_A[0:5])), "A"
                else:
                    if self.is_trk_R[i]:
                        hit_lane = 5 + int(np.argmax(w_acts_A[5:11]))
                        is_hit, final_mode = True, "A"
                        
            # モードB/C判定（★完全版ピーク検出）
            if not is_hit:
                hit_L, hit_R = False, False
                lane_L, lane_R = -1, -1
                
                if not self.is_trk_L[i]:
                    valid_L = [j for j in range(5) if w_acts_B_curr[j] > flow_thresh_b and w_acts_B_curr[j] > w_acts_B_prev[j] and w_acts_B_curr[j] >= w_acts_B_next[j]]
                    if valid_L:
                        lane_L = max(valid_L, key=lambda j: w_acts_B_curr[j])
                        hit_L = True
                
                if not self.is_trk_R[i]:
                    valid_R = [j for j in range(5, 11) if w_acts_B_curr[j] > flow_thresh_b and w_acts_B_curr[j] > w_acts_B_prev[j] and w_acts_B_curr[j] >= w_acts_B_next[j]]
                    if valid_R:
                        lane_R = max(valid_R, key=lambda j: w_acts_B_curr[j])
                        hit_R = True
                        
                if hit_L and hit_R:
                    is_hit, hit_lane, final_mode = (True, lane_L, "B") if w_acts_B_curr[lane_L] > w_acts_B_curr[lane_R] else (True, lane_R, "B")
                elif hit_L: is_hit, hit_lane, final_mode = True, lane_L, "B"
                elif hit_R: is_hit, hit_lane, final_mode = True, lane_R, "B"

            # 行（キー）判定
            if is_hit and hit_lane != -1:
                w_acts_target = w_acts_A if final_mode == "A" else w_acts_B_curr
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
                key = core.KEYMAP[row].get(key_idx, "")
                if key:
                    cooldown = cooldown_frames
                    if key not in IGNORE_KEYS:
                        pred_list.append({"frame": i, "key": key, "lane": hit_lane, "mode": final_mode})

        return pred_list

def objective_stage1(trial, opt):
    winsize_a = trial.suggest_categorical("fb_winsize_a", [11, 13, 15, 17])
    poly_n_a = trial.suggest_categorical("fb_poly_n_a", [5, 7])
    poly_sigma_a = trial.suggest_float("fb_poly_sigma_a", 1.1, 1.5, step=0.1) if poly_n_a == 5 else trial.suggest_float("fb_poly_sigma_a", 1.5, 2.0, step=0.1)
    
    cnn_thresh = trial.suggest_float("cnn_thresh", 0.3, 0.95)
    cooldown = trial.suggest_int("cooldown", 5, 25)

    num_lanes = len(opt.lane_boundaries) - 1
    l_weights = [1.0] * num_lanes
    l_alphas = [{"top": 35, "bottom": 10}] * num_lanes

    pred_list = opt.simulate_detection(winsize_a, poly_n_a, poly_sigma_a, 11, 5, 1.1, 
                                      cnn_thresh, 99999.0, 
                                      0.25, 0.25, 0.15, 0.15, 0.1, 0.1,
                                      cooldown, l_weights, l_alphas, l_weights, l_alphas,
                                      mode_focus="A")
    
    pred_frames = [p["frame"] for p in pred_list]
    return 1.0 - compute_timing_f1(pred_frames, opt.all_gt_frames, tolerance=5)

def objective_stage2(trial, opt, best_s1):
    winsize_b = trial.suggest_categorical("fb_winsize_b", [11, 13, 15, 17])
    poly_n_b = trial.suggest_categorical("fb_poly_n_b", [5, 7])
    poly_sigma_b = trial.suggest_float("fb_poly_sigma_b", 1.1, 1.5, step=0.1) if poly_n_b == 5 else trial.suggest_float("fb_poly_sigma_b", 1.5, 2.0, step=0.1)
    
    # ★ 面積割りなしに対応して、閾値の探索範囲を大幅に拡大
    flow_thresh_b = trial.suggest_float("flow_thresh_b", 100, 15000, log=True)
    cooldown = best_s1["cooldown"]

    num_lanes = len(opt.lane_boundaries) - 1
    l_weights = [1.0] * num_lanes
    l_alphas = [{"top": 35, "bottom": 10}] * num_lanes

    pred_list = opt.simulate_detection(11, 5, 1.1, winsize_b, poly_n_b, poly_sigma_b, 
                                      0.99, flow_thresh_b, 
                                      0.25, 0.25, 0.15, 0.15, 0.1, 0.1,
                                      cooldown, l_weights, l_alphas, l_weights, l_alphas,
                                      mode_focus="B")
    
    pred_keys = "".join([p["key"] for p in pred_list])
    return compute_cer(pred_keys, opt.gt_seq_mode_b)

def objective_stage3(trial, opt, best_s1, best_s2):
    num_lanes = len(opt.lane_boundaries) - 1
    w_a, p_a, ps_a = best_s1["fb_winsize_a"], best_s1["fb_poly_n_a"], best_s1["fb_poly_sigma_a"]
    w_b, p_b, ps_b = best_s2["fb_winsize_b"], best_s2["fb_poly_n_b"], best_s2["fb_poly_sigma_b"]
    cooldown = best_s1["cooldown"]
    
    cnn_thresh = trial.suggest_float("cnn_thresh_s3", max(0.1, best_s1["cnn_thresh"] - 0.1), min(0.99, best_s1["cnn_thresh"] + 0.1))
    flow_thresh_b = trial.suggest_float("flow_thresh_b_s3", best_s2["flow_thresh_b"] * 0.8, best_s2["flow_thresh_b"] * 1.2)

    sr_top_L = trial.suggest_float("spill_ratio_top_L", 0.05, 0.40, step=0.05)
    sr_top_R = trial.suggest_float("spill_ratio_top_R", 0.05, 0.40, step=0.05)
    sr_bot_L = trial.suggest_float("spill_ratio_bottom_L", 0.05, 0.40, step=0.05)
    sr_bot_R = trial.suggest_float("spill_ratio_bottom_R", 0.05, 0.40, step=0.05)
    sr_mid_L = trial.suggest_float("spill_ratio_mid_L", 0.05, 0.20, step=0.05)
    sr_mid_R = trial.suggest_float("spill_ratio_mid_R", 0.05, 0.20, step=0.05)

    l_weights_a, l_alphas_a, l_weights_b, l_alphas_b = [], [], [], []
    for i in range(num_lanes):
        if i in [3, 4, 5, 6]:
            w_a_L = trial.suggest_float(f"weight_a_L{i}", 0.5, 1.5)
            a_top_a = trial.suggest_int(f"alpha_top_a_L{i}", 20, 45, step=5)
            a_bot_a = trial.suggest_int(f"alpha_bot_a_L{i}", 5, 15, step=5)
            w_b_L = trial.suggest_float(f"weight_b_L{i}", 0.5, 1.5)
            a_top_b = trial.suggest_int(f"alpha_top_b_L{i}", 20, 45, step=5)
            a_bot_b = trial.suggest_int(f"alpha_bot_b_L{i}", 5, 15, step=5)
        else:
            w_a_L = trial.suggest_float(f"weight_a_L{i}", 1.0, 3.0)
            a_top_a = trial.suggest_int(f"alpha_top_a_L{i}", 30, 60, step=5)
            a_bot_a = trial.suggest_int(f"alpha_bot_a_L{i}", 5, 20, step=5)
            w_b_L = trial.suggest_float(f"weight_b_L{i}", 1.0, 3.0)
            a_top_b = trial.suggest_int(f"alpha_top_b_L{i}", 30, 60, step=5)
            a_bot_b = trial.suggest_int(f"alpha_bot_b_L{i}", 5, 20, step=5)
            
        l_weights_a.append(w_a_L); l_alphas_a.append({"top": a_top_a, "bottom": a_bot_a})
        l_weights_b.append(w_b_L); l_alphas_b.append({"top": a_top_b, "bottom": a_bot_b})

    pred_list = opt.simulate_detection(w_a, p_a, ps_a, w_b, p_b, ps_b, 
                                      cnn_thresh, flow_thresh_b, 
                                      sr_top_L, sr_top_R, sr_bot_L, sr_bot_R, sr_mid_L, sr_mid_R,
                                      cooldown, l_weights_a, l_alphas_a, l_weights_b, l_alphas_b,
                                      mode_focus="hybrid")
    pred_keys = "".join([p["key"] for p in pred_list])
    return compute_cer(pred_keys, opt.gt_sequence)

def run_hybrid_optimization(test_target_num, n_trials_s1=100, n_trials_s2=100, n_trials_s3=300):
    test_pt_file = f"dataset_{test_target_num}_processed.pt"
    test_video_path, test_csv_path = f"./データ/{test_target_num}/video.MOV", f"./データ/{test_target_num}/dataset_{test_target_num}.csv"
    if not os.path.exists(test_video_path): test_video_path = f"./データ/{test_target_num}/video.mp4"

    print("\n=== ハイブリッド 3段階独立最適化開始 ===")
    opt = HybridBayesianOptimizer(pt_file_path=test_pt_file, video_path=test_video_path, csv_path=test_csv_path)
    optuna.logging.set_verbosity(optuna.logging.ERROR)

    print(f"\n[Stage 1] モードA(CNN)専念の最適化 (Trials: {n_trials_s1})")
    study1 = optuna.create_study(direction="minimize")
    def cb_s1(study, trial): sys.stdout.write(f"\r  -> 探索中: {trial.number+1}/{n_trials_s1} | Best F1: {1.0 - study.best_value:.4f} "); sys.stdout.flush()
    study1.optimize(lambda t: objective_stage1(t, opt), n_trials=n_trials_s1, callbacks=[cb_s1], gc_after_trial=True)
    best_s1 = study1.best_params
    print(f"\n  -> 完了！ Mode A ベストF1: {1.0 - study1.best_value:.4f}")

    print(f"\n[Stage 2] モードB(Flow)専念の最適化 (Trials: {n_trials_s2})")
    study2 = optuna.create_study(direction="minimize")
    def cb_s2(study, trial): sys.stdout.write(f"\r  -> 探索中: {trial.number+1}/{n_trials_s2} | Best CER: {study.best_value:.2%} "); sys.stdout.flush()
    study2.optimize(lambda t: objective_stage2(t, opt, best_s1), n_trials=n_trials_s2, callbacks=[cb_s2], gc_after_trial=True)
    best_s2 = study2.best_params
    print(f"\n  -> 完了！ Mode B ベストCER: {study2.best_value:.2%}")

    print(f"\n[Stage 3] 統合 & 空間・漏れ率の微調整 (Trials: {n_trials_s3})")
    study3 = optuna.create_study(direction="minimize")
    def cb_s3(study, trial): sys.stdout.write(f"\r  -> 探索中: {trial.number+1}/{n_trials_s3} | Best CER: {study.best_value:.2%} "); sys.stdout.flush()
    study3.optimize(lambda t: objective_stage3(t, opt, best_s1, best_s2), n_trials=n_trials_s3, callbacks=[cb_s3], gc_after_trial=True)

    p3 = study3.best_params
    num_lanes = len(opt.lane_boundaries) - 1
    weights_a = [round(p3[f"weight_a_L{i}"], 3) for i in range(num_lanes)]
    alphas_a = [{"top": p3[f"alpha_top_a_L{i}"], "bottom": p3[f"alpha_bot_a_L{i}"]} for i in range(num_lanes)]
    weights_b = [round(p3[f"weight_b_L{i}"], 3) for i in range(num_lanes)]
    alphas_b = [{"top": p3[f"alpha_top_b_L{i}"], "bottom": p3[f"alpha_bot_b_L{i}"]} for i in range(num_lanes)]

    print("\n\n===========================================")
    print(" 🎯 3段階 最適化が完了しました！")
    print(f" 最終 Error Rate (CER): {study3.best_value:.2%}\n")
    print("BEST_PARAMS = {")
    print(f"\"spill_ratio_top_L\": {round(p3['spill_ratio_top_L'], 3)},")
    print(f"\"spill_ratio_top_R\": {round(p3['spill_ratio_top_R'], 3)},")
    print(f"\"spill_ratio_bottom_L\": {round(p3['spill_ratio_bottom_L'], 3)},")
    print(f"\"spill_ratio_bottom_R\": {round(p3['spill_ratio_bottom_R'], 3)},")
    print(f"\"spill_ratio_mid_L\": {round(p3['spill_ratio_mid_L'], 3)},")
    print(f"\"spill_ratio_mid_R\": {round(p3['spill_ratio_mid_R'], 3)},")
    print(f"\"cooldown\": {best_s1['cooldown']},")
    print("\"mode_a\": {")
    print(f"\"fb_winsize\": {best_s1['fb_winsize_a']}, \"fb_poly_n\": {best_s1['fb_poly_n_a']}, \"fb_poly_sigma\": {round(best_s1['fb_poly_sigma_a'], 3)}, \"cnn_thresh\": {round(p3['cnn_thresh_s3'], 3)},")
    print(f"\"lane_weights\": {weights_a}, \n\"lane_alphas\": {alphas_a}")
    print("}, \n\"mode_b\": {")
    print(f"\"fb_winsize\": {best_s2['fb_winsize_b']}, \"fb_poly_n\": {best_s2['fb_poly_n_b']}, \"fb_poly_sigma\": {round(best_s2['fb_poly_sigma_b'], 3)}, \"flow_thresh\": {round(p3['flow_thresh_b_s3'], 1)},")
    print(f"\"lane_weights\": {weights_b}, \n\"lane_alphas\": {alphas_b}")
    print("}\n}")
    return study3.best_params

if __name__ == "__main__":
    run_hybrid_optimization("999", n_trials_s1=100, n_trials_s2=100, n_trials_s3=300)

