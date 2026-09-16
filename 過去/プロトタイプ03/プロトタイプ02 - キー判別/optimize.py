# %%
import cv2
import numpy as np
import pandas as pd
import os
import glob
import sys
import optuna
import core
import gc

class BayesianOptimizer:
    def __init__(self, video_path, csv_path, task_model_path="hand_landmarker.task", max_alpha=80):
        self.video_path = video_path
        self.max_alpha = max_alpha  
        
        self.anchor_y, self.lane_boundaries, _, _ = core.calibrate_system(video_path, csv_path, task_model_path)
        self.gt_keys = core.get_ground_truth_keys(csv_path)
        
        self.flow_caches = {}
        self.MAX_CACHE_SIZE = 2  # メモリ制限
        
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

    def get_or_build_raw_flow(self, winsize, poly_n, poly_sigma):
        cache_key = (winsize, poly_n, poly_sigma)
        
        if cache_key in self.flow_caches:
            return self.flow_caches[cache_key]
            
        if len(self.flow_caches) >= self.MAX_CACHE_SIZE:
            self.flow_caches.clear()
            gc.collect()
            
        num_frames = len(self.frames) - 1
        height, width = self.frames[0].shape
        
        raw_flow_history = np.zeros((num_frames, height, width), dtype=np.float16)
        
        prev_gray = self.frames[0]
        for i in range(num_frames):
            curr_gray = self.frames[i+1]
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, curr_gray, None, 
                0.5, 3, winsize, 3, poly_n, poly_sigma, 0
            )
            flow_y = flow[..., 1]
            flow_y[flow_y < 1.0] = 0
            raw_flow_history[i] = flow_y
            prev_gray = curr_gray
            
        self.flow_caches[cache_key] = raw_flow_history
        return raw_flow_history

    def simulate_detection(self, winsize, poly_n, poly_sigma, flow_thresh, spill_ratio, cooldown_frames, lane_weights, lane_alphas):
        raw_flow = self.get_or_build_raw_flow(winsize, poly_n, poly_sigma)
        num_frames = raw_flow.shape[0]
        num_lanes = len(self.lane_boundaries) - 1
        
        typed_keys = []
        cooldown = 0
        
        for i in range(num_frames):
            current_flow_img = raw_flow[i]
            weighted_acts = np.zeros(num_lanes)
            
            for j in range(num_lanes):
                a_top = lane_alphas[j]["top"]
                a_bot = lane_alphas[j]["bottom"]
                
                rel_y_min = max(0, (self.anchor_y - a_top) - self.base_y_min)
                rel_y_max = min(current_flow_img.shape[0], (self.anchor_y + a_bot) - self.base_y_min)
                
                x_start = self.lane_boundaries[j]
                x_end = self.lane_boundaries[j+1]
                
                raw_val = np.sum(
                    current_flow_img[rel_y_min:rel_y_max, x_start:x_end], dtype=np.float32
                )
                weight = lane_weights[j]
                weighted_acts[j] = raw_val * weight

            if np.max(weighted_acts) > flow_thresh and cooldown == 0:
                peak = np.argmax(weighted_acts)
                val = weighted_acts[peak]
                
                if val > 1e-5:
                    r_left = (weighted_acts[peak - 1] if peak > 0 else 0) / val
                    r_right = (weighted_acts[peak + 1] if peak < len(weighted_acts)-1 else 0) / val
                else:
                    r_left, r_right = 0, 0
                
                if r_left > spill_ratio and r_left > r_right: row = "top"
                elif r_right > spill_ratio and r_right > r_left: row = "bottom"
                else: row = "middle"
                    
                key = core.KEYMAP[row].get(peak, "")
                if key: typed_keys.append(key)
                cooldown = cooldown_frames 
                
            if cooldown > 0: cooldown -= 1
            
        return typed_keys


# =========================================================================
# 第1段階 (Stage 1): 画像処理パラメータ ＋ 全体しきい値の最適化
# =========================================================================
def objective_stage1(trial, opt):
    # 1. 最適化するパラメータ
    winsize = trial.suggest_categorical("fb_winsize", [11, 13, 15, 17])
    poly_n = trial.suggest_categorical("fb_poly_n", [5, 7])
    poly_sigma = trial.suggest_float("fb_poly_sigma", 1.1, 1.5, step=0.1) if poly_n == 5 else trial.suggest_float("fb_poly_sigma", 1.5, 2.0, step=0.1)
    
    # 60FPSに合わせた探索範囲
    flow_thresh = trial.suggest_float("flow_thresh", 500, 3000, step=100)
    spill_ratio = trial.suggest_float("spill_ratio", 0.05, 0.40, step=0.05)
    cooldown = trial.suggest_int("cooldown", 20, 60)

    # 2. 固定するパラメータ
    lane_weights = [1.0] * 11
    lane_alphas = [{"top": 35, "bottom": 10}] * 11

    # 3. シミュレーションと評価
    det_keys = opt.simulate_detection(
        winsize, poly_n, poly_sigma, 
        flow_thresh, spill_ratio, cooldown, lane_weights, lane_alphas
    )
    
    aligns = core.align_key_sequences(opt.gt_keys, det_keys)
    errors = sum(1 for _, _, st in aligns if st != "Correct")
    return errors / len(opt.gt_keys) if opt.gt_keys else 1.0


# =========================================================================
# 第2段階 (Stage 2): レーン別の感度・ROI（軽い処理）の超高速・大規模探索
# =========================================================================
def objective_stage2(trial, opt, best_s1):
    # 1. 第1段階で決定したパラメータを固定
    winsize = best_s1["fb_winsize"]
    poly_n = best_s1["fb_poly_n"]
    poly_sigma = best_s1["fb_poly_sigma"]
    spill_ratio = best_s1["spill_ratio"]
    cooldown = best_s1["cooldown"]
    base_thresh = best_s1["flow_thresh"]
    flow_thresh = trial.suggest_float("flow_thresh_s2", base_thresh * 0.7, base_thresh * 1.3)

    # 2. 最適化するパラメータ（全33個）
    lane_weights = []
    lane_alphas = []
    for i in range(11):
        if i in [3, 4, 5, 6]: # 人差し指付近 (動きが大きい)
            w = trial.suggest_float(f"weight_L{i}", 0.5, 1.5)
            a_top = trial.suggest_int(f"alpha_top_L{i}", 20, 45, step=5)
            a_bot = trial.suggest_int(f"alpha_bot_L{i}", 5, 15, step=5)
        else: # 小指など (動きが小さい)
            w = trial.suggest_float(f"weight_L{i}", 1.0, 3.0)
            a_top = trial.suggest_int(f"alpha_top_L{i}", 30, 60, step=5)
            a_bot = trial.suggest_int(f"alpha_bot_L{i}", 5, 20, step=5)
            
        lane_weights.append(w)
        lane_alphas.append({"top": a_top, "bottom": a_bot})

    # 3. シミュレーションと評価
    det_keys = opt.simulate_detection(
        winsize, poly_n, poly_sigma, 
        flow_thresh, spill_ratio, cooldown, lane_weights, lane_alphas
    )
    
    aligns = core.align_key_sequences(opt.gt_keys, det_keys)
    errors = sum(1 for _, _, st in aligns if st != "Correct")
    return errors / len(opt.gt_keys) if opt.gt_keys else 1.0


# =========================================================================
# 実行部
# =========================================================================
def run_bayesian_optimization_2stage(folder_id, n_trials_stage1=150, n_trials_stage2=400):
    target_dir = os.path.join("データ", folder_id)
    vids = glob.glob(os.path.join(target_dir, "*.[Mm][Oo][Vv]")) + glob.glob(os.path.join(target_dir, "*.mp4"))
    csv_path = os.path.join(target_dir, f"dataset_{folder_id}.csv")
    
    if not vids or not os.path.exists(csv_path):
        return print("データが見つかりません。")

    opt = BayesianOptimizer(vids[0], csv_path)
    if not opt.anchor_y: return

    optuna.logging.set_verbosity(optuna.logging.ERROR)

    # -------------------------------------------------------------
    # Stage 1 実行
    # -------------------------------------------------------------
    print(f"\n[2/3] Stage 1: 画像処理・全体しきい値の探索を開始... (トライアル数: {n_trials_stage1})")
    study1 = optuna.create_study(direction="minimize")
    
    def progress_callback_s1(study, trial):
        sys.stdout.write(f"\r  -> Stage 1 探索中: {trial.number+1}/{n_trials_stage1} | Best CER: {study.best_value:.2%}   ")
        sys.stdout.flush()

    study1.optimize(lambda trial: objective_stage1(trial, opt), n_trials=n_trials_stage1, callbacks=[progress_callback_s1], gc_after_trial=True)
    
    best_s1 = study1.best_params
    print(f"\n  -> Stage 1 完了！ 最適ベースライン CER: {study1.best_value:.2%}")
    print(f"     [ winsize={best_s1['fb_winsize']}, thresh={best_s1['flow_thresh']:.1f}, cooldown={best_s1['cooldown']} ]")

    # -------------------------------------------------------------
    # Stage 2 実行
    # -------------------------------------------------------------
    print(f"\n[3/3] Stage 2: レーン別 微調整の超高速探索を開始... (トライアル数: {n_trials_stage2})")
    study2 = optuna.create_study(direction="minimize")
    
    def progress_callback_s2(study, trial):
        sys.stdout.write(f"\r  -> Stage 2 探索中: {trial.number+1}/{n_trials_stage2} | Best CER: {study.best_value:.2%}   ")
        sys.stdout.flush()

    # Stage 1の結果を渡して実行
    study2.optimize(lambda trial: objective_stage2(trial, opt, best_s1), n_trials=n_trials_stage2, callbacks=[progress_callback_s2], gc_after_trial=True)

    # -------------------------------------------------------------
    # 結果統合と出力
    # -------------------------------------------------------------
    print("\n\n===========================================")
    print(" 🎯 二段階最適化が完了しました！")
    print(f" 最終 Error Rate (CER): {study2.best_value:.2%}\n")
    
    p2 = study2.best_params
    weights = [round(p2[f"weight_L{i}"], 3) for i in range(11)]
    alphas = [{"top": p2[f"alpha_top_L{i}"], "bottom": p2[f"alpha_bot_L{i}"]} for i in range(11)]

    print(" 【コピペ用 ベストパラメータ】")
    print("BEST_PARAMS = {")
    print(f"\"fb_winsize\": {best_s1['fb_winsize']},")
    print(f"\"fb_poly_n\": {best_s1['fb_poly_n']},")
    print(f"\"fb_poly_sigma\": {round(best_s1['fb_poly_sigma'], 3)},")
    print(f"\"flow_thresh\": {round(p2['flow_thresh_s2'], 1)},")
    print(f"\"spill_ratio\": {round(best_s1['spill_ratio'], 3)},")
    print(f"\"cooldown\": {best_s1['cooldown']},")
    print(f"\"lane_weights\": {weights},")
    print(f"\"lane_alphas\": [")
    for i in range(11):
        comma = "," if i < 10 else ""
        print(f"{{\"top\": {alphas[i]['top']}, \"bottom\": {alphas[i]['bottom']}}}{comma}")
    print("]")
    print("}")
    print("===========================================")
    
    df_trials = study2.trials_dataframe()
    df_trials.columns = [c.replace('params_', '') for c in df_trials.columns]
    output_path = f"bayesian_optimization_result_{folder_id}_stage2.csv"
    df_trials.to_csv(output_path, index=False)
    print(f" 詳細な全探索履歴を '{output_path}' に保存しました。")

if __name__ == "__main__":
    # ご指定の試行回数 (Stage1: 150回, Stage2: 400回)
    run_bayesian_optimization_2stage("003", n_trials_stage1=150, n_trials_stage2=600)


