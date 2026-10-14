#!/usr/bin/env python
# coding: utf-8

import os
import glob
import sys
import optuna
import core
import re
import numpy as np

def get_dataset_files(pattern="dataset_*_processed.pt"):
    files = glob.glob(pattern)
    def extract_number(filepath):
        numbers = re.findall(r'\d+', os.path.basename(filepath))
        return int(numbers[0]) if numbers else 0
    return sorted(files, key=extract_number)

class EarlyStoppingCallback:
    def __init__(self, patience: int):
        self.patience = patience
        self.best_value = None
        self.wait = 0

    def __call__(self, study: optuna.study.Study, trial: optuna.trial.FrozenTrial) -> None:
        if self.best_value is None:
            self.best_value = study.best_value
        elif study.best_value < self.best_value:
            self.best_value = study.best_value
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(f"\n  -> [Early Stopping] {self.patience}回連続で改善が見られないため探索を打ち切ります。")
                study.stop()

def build_gt_lists(opt):
    gt_list_all = []
    gt_list_b = []
    
    impact_df = opt.gt_df[opt.gt_df['is_impact'] == 1]
    all_gt_frames = impact_df['frame_id'].tolist()
    eval_start = min(all_gt_frames) if all_gt_frames else 0
    eval_end = max(all_gt_frames) if all_gt_frames else 0
    
    eval_df = opt.gt_df[(opt.gt_df['frame_id'] >= eval_start) & (opt.gt_df['frame_id'] <= eval_end)]
    
    for _, row in eval_df[(eval_df['is_impact'] == 1) & (eval_df['pressed_key'].notna())].iterrows():
        f = int(row['frame_id'])
        k_str = str(row['pressed_key'])
        if k_str == 'None' or k_str.lower() == 'nan': continue
        for k in k_str.split("|"):
            clean_k = k.lower().replace("key", "").strip()
            if clean_k and clean_k not in core.IGNORE_KEYS:
                item = {"frame": f, "key": clean_k}
                gt_list_all.append(item)
                
                lanes = core.TOLERANT_LANE_MAP.get(clean_k, [5])
                phys_side = "L" if sum(lanes) / len(lanes) <= 4.5 else "R"
                
                if f < len(opt.cnn_T_L):
                    is_tracked = (phys_side == "L" and opt.is_trk_R[f]) or (phys_side == "R" and opt.is_trk_L[f])
                    if not is_tracked:
                        gt_list_b.append(item)
                else:
                    gt_list_b.append(item)
                    
    return gt_list_all, gt_list_b

# ★ 新規追加: タイミング最適化用スコア (F1最大化 + フレーム誤差の最小化)
def compute_timing_score(pred_frames, gt_frames, tolerance=5):
    if not gt_frames:
        return 1.0 if pred_frames else 0.0
        
    matched_gts, matched_preds = set(), set()
    errors = []
    for gt in gt_frames:
        best_pred, min_diff = -1, float('inf')
        for p in pred_frames:
            if p in matched_preds: continue
            diff = abs(p - gt)
            if diff <= tolerance and diff < min_diff:
                min_diff, best_pred = diff, p
        if best_pred != -1:
            matched_gts.add(gt)
            matched_preds.add(best_pred)
            errors.append(min_diff)
            
    total_gt, total_pred = max(len(gt_frames), 1), max(len(pred_frames), 1)
    recall = len(matched_gts) / total_gt
    precision = len(matched_gts) / total_pred
    f1 = (2 * precision * recall) / max(precision + recall, 1e-5)
    
    # 誤差(ズレ)の平均を計算。これにより delay_b がジャストのタイミングに収束しやすくなる
    mean_err = sum(errors) / max(len(errors), 1)
    
    # (1 - F1) をベースに、1フレームのズレにつき 0.01 のペナルティを加算
    return (1.0 - f1) + (0.01 * mean_err)

def compute_time_aware_col_cer(pred_list, gt_list, max_shift=15, penalty_margin=5):
    if not gt_list: return 1.0 if pred_list else 0.0
    n, m = len(gt_list), len(pred_list)
    dp = np.full((n + 1, m + 1), float('inf'))
    
    dp[0][0] = 0
    for i in range(1, n + 1): dp[i][0] = i
    for j in range(1, m + 1): dp[0][j] = j
        
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            f_gt = gt_list[i-1]["frame"]
            f_pred = pred_list[j-1]["frame"]
            frame_diff = abs(f_gt - f_pred)
            
            if frame_diff > max_shift:
                val_sub = float('inf')
            else:
                gt_key = gt_list[i-1]["key"]
                pred_lane = pred_list[j-1]["lane"]
                phys_pred_lane = 10 - pred_lane
                allowed_lanes = core.TOLERANT_LANE_MAP.get(gt_key, [])
                
                col_cost = 0 if phys_pred_lane in allowed_lanes else 1
                time_penalty = (frame_diff - penalty_margin) * 0.1 if frame_diff > penalty_margin else 0.0
                val_sub = dp[i-1][j-1] + col_cost + time_penalty
                
            val_del = dp[i-1][j] + 1
            val_ins = dp[i][j-1] + 1
            dp[i][j] = min(val_sub, val_del, val_ins)
            
    return float(dp[n][m] / max(n, 1))

def objective_stage1(trial, opt):
    winsize_a = trial.suggest_categorical("fb_winsize_a", [11, 13, 15, 17])
    poly_n_a = trial.suggest_categorical("fb_poly_n_a", [5, 7])
    poly_sigma_a = trial.suggest_float("fb_poly_sigma_a", 1.1, 1.5, step=0.1) if poly_n_a == 5 else trial.suggest_float("fb_poly_sigma_a", 1.5, 2.0, step=0.1)
    
    cnn_thresh = trial.suggest_float("cnn_thresh", 0.3, 0.95)
    
    cd_same_lane = trial.suggest_int("cd_same_lane", 5, 20)
    cd_same_hand = trial.suggest_int("cd_same_hand", 0, 15)
    cd_other_hand = trial.suggest_int("cd_other_hand", 0, 10)

    num_lanes = len(opt.lane_boundaries) - 1
    l_weights = [1.0] * num_lanes
    l_alphas = [{"top": 35, "bottom": 10}] * num_lanes

    pred_list = opt.simulate_detection(winsize_a, poly_n_a, poly_sigma_a, 11, 5, 1.1, 
                                      cnn_thresh, 99999.0, 
                                      0.25, 0.25, 0.15, 0.15, 0.1, 0.1,
                                      cd_same_lane, cd_same_hand, cd_other_hand, 0,
                                      l_weights, l_alphas, l_weights, l_alphas,
                                      mode_focus="A")
    
    pred_frames = [p["frame"] for p in pred_list]
    # ★ 変更: タイミング特化の新しいスコア関数を使用
    return compute_timing_score(pred_frames, opt.gt_frames_mode_a, tolerance=5)

def objective_stage2(trial, opt, best_s1, gt_list_b):
    winsize_b = trial.suggest_categorical("fb_winsize_b", [11, 13, 15, 17])
    poly_n_b = trial.suggest_categorical("fb_poly_n_b", [5, 7])
    poly_sigma_b = trial.suggest_float("fb_poly_sigma_b", 1.1, 1.5, step=0.1) if poly_n_b == 5 else trial.suggest_float("fb_poly_sigma_b", 1.5, 2.0, step=0.1)
    
    flow_thresh_b = trial.suggest_float("flow_thresh_b", 100, 15000, log=True)
    delay_b = trial.suggest_int("delay_b", 0, 10)
    
    cd_sl = best_s1["cd_same_lane"]
    cd_sh = best_s1["cd_same_hand"]
    cd_oh = best_s1["cd_other_hand"]

    num_lanes = len(opt.lane_boundaries) - 1
    l_weights = [1.0] * num_lanes
    l_alphas = [{"top": 35, "bottom": 10}] * num_lanes

    w_a = best_s1["fb_winsize_a"]
    p_a = best_s1["fb_poly_n_a"]
    ps_a = best_s1["fb_poly_sigma_a"]
    cnn_t = best_s1["cnn_thresh"]

    pred_list = opt.simulate_detection(w_a, p_a, ps_a, winsize_b, poly_n_b, poly_sigma_b, 
                                      cnn_t, flow_thresh_b, 
                                      0.25, 0.25, 0.15, 0.15, 0.1, 0.1,
                                      cd_sl, cd_sh, cd_oh, delay_b,
                                      l_weights, l_alphas, l_weights, l_alphas,
                                      mode_focus="B")
    
    pred_b = [p for p in pred_list if p["mode"] == "B"]
    
    # ★ 変更: delay_b を正確に決定するため、列CERではなくタイミング特化指標で評価
    pred_frames = [p["frame"] for p in pred_b]
    gt_frames = [g["frame"] for g in gt_list_b]
    return compute_timing_score(pred_frames, gt_frames, tolerance=5)

def objective_stage3(trial, opt, best_s1, best_s2, gt_list_all):
    num_lanes = len(opt.lane_boundaries) - 1
    w_a, p_a, ps_a = best_s1["fb_winsize_a"], best_s1["fb_poly_n_a"], best_s1["fb_poly_sigma_a"]
    w_b, p_b, ps_b = best_s2["fb_winsize_b"], best_s2["fb_poly_n_b"], best_s2["fb_poly_sigma_b"]
    
    cd_sl = best_s1["cd_same_lane"]
    cd_sh = best_s1["cd_same_hand"]
    cd_oh = best_s1["cd_other_hand"]
    delay_b = best_s2["delay_b"]
    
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
                                      cd_sl, cd_sh, cd_oh, delay_b,
                                      l_weights_a, l_alphas_a, l_weights_b, l_alphas_b,
                                      mode_focus="hybrid")
    
    # Stage 3 は空間情報の微調整なので、Col CER (列エラー率) のまま
    return compute_time_aware_col_cer(pred_list, gt_list_all)

def run_hybrid_optimization(test_target_num, max_trials_s1=200, patience_s1=30, max_trials_s2=200, patience_s2=30, max_trials_s3=500, patience_s3=50):
    test_pt_file = f"dataset_{test_target_num}_processed.pt"
    test_video_path, test_csv_path = f"./データ/{test_target_num}/video.MOV", f"./データ/{test_target_num}/dataset_{test_target_num}.csv"
    if not os.path.exists(test_video_path): test_video_path = f"./データ/{test_target_num}/video.mp4"

    print("\n=== ハイブリッド 3段階独立最適化開始 (早期終了つき) ===")
    opt = core.HybridInferenceEngine(pt_file_path=test_pt_file, video_path=test_video_path, csv_path=test_csv_path)
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    
    gt_list_all, gt_list_b = build_gt_lists(opt)

    print(f"\n[Stage 1] モードA(CNN)専念の最適化 (Max Trials: {max_trials_s1}, Patience: {patience_s1})")
    study1 = optuna.create_study(direction="minimize")
    es_s1 = EarlyStoppingCallback(patience_s1)
    def cb_s1(study, trial):
        sys.stdout.write(f"\r  -> 探索中: {trial.number+1}/{max_trials_s1} | Best Timing Cost: {study.best_value:.4f} "); sys.stdout.flush()
        es_s1(study, trial)
    study1.optimize(lambda t: objective_stage1(t, opt), n_trials=max_trials_s1, callbacks=[cb_s1], gc_after_trial=True)
    best_s1 = study1.best_params
    print(f"\n  -> 完了！ Mode A ベスト Cost: {study1.best_value:.4f}")

    print(f"\n[Stage 2] モードB(Flow)専念の最適化 (Max Trials: {max_trials_s2}, Patience: {patience_s2})")
    study2 = optuna.create_study(direction="minimize")
    es_s2 = EarlyStoppingCallback(patience_s2)
    def cb_s2(study, trial):
        sys.stdout.write(f"\r  -> 探索中: {trial.number+1}/{max_trials_s2} | Best Timing Cost: {study.best_value:.4f} "); sys.stdout.flush()
        es_s2(study, trial)
    study2.optimize(lambda t: objective_stage2(t, opt, best_s1, gt_list_b), n_trials=max_trials_s2, callbacks=[cb_s2], gc_after_trial=True)
    best_s2 = study2.best_params
    print(f"\n  -> 完了！ Mode B ベスト Cost: {study2.best_value:.4f}")

    print(f"\n[Stage 3] 統合 & 空間・漏れ率の微調整 (Max Trials: {max_trials_s3}, Patience: {patience_s3})")
    study3 = optuna.create_study(direction="minimize")
    es_s3 = EarlyStoppingCallback(patience_s3)
    def cb_s3(study, trial):
        sys.stdout.write(f"\r  -> 探索中: {trial.number+1}/{max_trials_s3} | Best Time-Aware Col CER: {study.best_value:.2%} "); sys.stdout.flush()
        es_s3(study, trial)
    study3.optimize(lambda t: objective_stage3(t, opt, best_s1, best_s2, gt_list_all), n_trials=max_trials_s3, callbacks=[cb_s3], gc_after_trial=True)

    p3 = study3.best_params
    num_lanes = len(opt.lane_boundaries) - 1
    weights_a = [round(p3[f"weight_a_L{i}"], 3) for i in range(num_lanes)]
    alphas_a = [{"top": p3[f"alpha_top_a_L{i}"], "bottom": p3[f"alpha_bot_a_L{i}"]} for i in range(num_lanes)]
    weights_b = [round(p3[f"weight_b_L{i}"], 3) for i in range(num_lanes)]
    alphas_b = [{"top": p3[f"alpha_top_b_L{i}"], "bottom": p3[f"alpha_bot_b_L{i}"]} for i in range(num_lanes)]

    print("\n\n===========================================")
    print(" 🎯 3段階 最適化が完了しました！")
    print(f" 最終 Time-Aware Col CER: {study3.best_value:.2%}\n")
    print("BEST_PARAMS = {")
    print(f"\"spill_ratio_top_L\": {round(p3['spill_ratio_top_L'], 3)},")
    print(f"\"spill_ratio_top_R\": {round(p3['spill_ratio_top_R'], 3)},")
    print(f"\"spill_ratio_bottom_L\": {round(p3['spill_ratio_bottom_L'], 3)},")
    print(f"\"spill_ratio_bottom_R\": {round(p3['spill_ratio_bottom_R'], 3)},")
    print(f"\"spill_ratio_mid_L\": {round(p3['spill_ratio_mid_L'], 3)},")
    print(f"\"spill_ratio_mid_R\": {round(p3['spill_ratio_mid_R'], 3)},")
    print(f"\"cd_same_lane\": {best_s1['cd_same_lane']},")
    print(f"\"cd_same_hand\": {best_s1['cd_same_hand']},")
    print(f"\"cd_other_hand\": {best_s1['cd_other_hand']},")
    print(f"\"delay_b\": {best_s2['delay_b']},")
    print("\"mode_a\": {")
    print(f"\"fb_winsize\": {best_s1['fb_winsize_a']}, \"fb_poly_n\": {best_s1['fb_poly_n_a']}, \"fb_poly_sigma\": {round(best_s1['fb_poly_sigma_a'], 3)}, \"cnn_thresh\": {round(p3['cnn_thresh_s3'], 3)},")
    print(f"\"lane_weights\": {weights_a}, \n\"lane_alphas\": {alphas_a}")
    print("}, \n\"mode_b\": {")
    print(f"\"fb_winsize\": {best_s2['fb_winsize_b']}, \"fb_poly_n\": {best_s2['fb_poly_n_b']}, \"fb_poly_sigma\": {round(best_s2['fb_poly_sigma_b'], 3)}, \"flow_thresh\": {round(p3['flow_thresh_b_s3'], 1)},")
    print(f"\"lane_weights\": {weights_b}, \n\"lane_alphas\": {alphas_b}")
    print("}\n}")
    return study3.best_params

if __name__ == "__main__":
    run_hybrid_optimization("999")