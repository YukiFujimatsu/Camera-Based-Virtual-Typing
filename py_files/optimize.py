#!/usr/bin/env python
# coding: utf-8

# In[2]:


#!/usr/bin/env python
# coding: utf-8

import os
import sys
import optuna
import core as core

LANE_GROUPS = { 0: [0, 10], 1: [1, 9], 2: [2, 8], 3: [3, 7], 4: [4, 6], 5: [5] }
DEFAULT_WEIGHTS = [1.0] * 11
DEFAULT_ALPHAS_RATIO = [{"top": 1.0, "bottom": 0.3} for _ in range(11)]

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
                print(f"\n  -> [Early Stopping] {self.patience}回連続で改善が見られないため打ち切ります。")
                study.stop()

def make_callback(label, max_trials, patience):
    es = EarlyStoppingCallback(patience)
    def cb(study, trial):
        sys.stdout.write(f"\r  -> [{label}] {trial.number+1}/{max_trials} | Best Col CER: {study.best_value:.2%} ")
        sys.stdout.flush()
        es(study, trial)
    return cb

def objective_stage1(trial, opt, gt_list, ignored_list):
    winsize = trial.suggest_categorical("fb_winsize", [7, 9, 11, 13, 15, 17])
    poly_n = trial.suggest_categorical("fb_poly_n", [5, 7])
    poly_sigma = (trial.suggest_float("fb_poly_sigma", 1.1, 1.5, step=0.1) if poly_n == 5
                  else trial.suggest_float("fb_poly_sigma", 1.5, 2.0, step=0.1))
    flow_thresh = trial.suggest_float("flow_thresh", 100, 15000, log=True)
    
    hard_gap = trial.suggest_int("hard_gap", 1, 3) # Delayの代わりにこれを探索
    cd_sl = trial.suggest_int("cd_same_lane", 4, 15)
    cd_sh = trial.suggest_int("cd_same_hand", 0, 10)
    cd_oh = trial.suggest_int("cd_other_hand", 0, 8)
    echo_ratio = trial.suggest_float("echo_ratio", 0.3, 1.0)
    k_median = trial.suggest_float("k_median", 0.0, 1.0)
    
    preds = opt.simulate_detection(winsize, poly_n, poly_sigma, flow_thresh, cd_sl, cd_sh, cd_oh, hard_gap, 
                                   DEFAULT_WEIGHTS, DEFAULT_ALPHAS_RATIO, echo_ratio, k_median)
    valid = [p for p in preds if not p.get("is_blocked", False)]
    return core.align_and_evaluate(gt_list, valid, ignored_list)

def objective_stage2(trial, opt, s1, gt_list, ignored_list):
    flow_thresh = trial.suggest_float("flow_thresh_s2", s1["flow_thresh"] * 0.5, s1["flow_thresh"] * 1.5)
    weights, alphas = [1.0] * 11, [{"top": 1.0, "bottom": 0.3} for _ in range(11)]
    for g_id, lanes in LANE_GROUPS.items():
        w     = trial.suggest_float(f"weight_G{g_id}", 0.5, 3.0)
        a_top = trial.suggest_float(f"alpha_top_ratio_G{g_id}", 0.2, 3.0)
        a_bot = trial.suggest_float(f"alpha_bot_ratio_G{g_id}", 0.1, 1.5)
        for lane in lanes:
            weights[lane], alphas[lane] = w, {"top": a_top, "bottom": a_bot}
            
    preds = opt.simulate_detection(s1["fb_winsize"], s1["fb_poly_n"], s1["fb_poly_sigma"], flow_thresh,
                                   s1["cd_same_lane"], s1["cd_same_hand"], s1["cd_other_hand"], s1["hard_gap"],
                                   weights, alphas, s1["echo_ratio"], s1["k_median"])
    valid = [p for p in preds if not p.get("is_blocked", False)]
    return core.align_and_evaluate(gt_list, valid, ignored_list)

def run_flow_optimization(test_target_num, max_trials_s1=200, patience_s1=30, max_trials_s2=500, patience_s2=50):
    test_video_path, test_csv_path = f"./データ/{test_target_num}/video.MOV", f"./データ/{test_target_num}/dataset_{test_target_num}.csv"
    if not os.path.exists(test_video_path): test_video_path = f"./データ/{test_target_num}/video.mp4"

    opt = core.OpticalFlowInferenceEngine(video_path=test_video_path, csv_path=test_csv_path)
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    
    gt_list, ignored_list = opt.gt_list, opt.ignored_list

    study1 = optuna.create_study(direction="minimize")
    study1.enqueue_trial({
        "fb_winsize": core.BEST_PARAMS["flow"]["fb_winsize"],
        "fb_poly_n": core.BEST_PARAMS["flow"]["fb_poly_n"],
        "fb_poly_sigma": core.BEST_PARAMS["flow"]["fb_poly_sigma"],
        "flow_thresh": core.BEST_PARAMS["flow"]["flow_thresh"],
        "hard_gap": core.BEST_PARAMS["hard_gap"],
        "cd_same_lane": core.BEST_PARAMS["cd_same_lane"],
        "cd_same_hand": core.BEST_PARAMS["cd_same_hand"],
        "cd_other_hand": core.BEST_PARAMS["cd_other_hand"],
        "echo_ratio": core.BEST_PARAMS["echo_ratio"],
        "k_median": core.BEST_PARAMS["k_median"]
    })
    
    cb_s1 = make_callback("Stage 1", max_trials_s1, patience_s1)
    study1.optimize(lambda t: objective_stage1(t, opt, gt_list, ignored_list), n_trials=max_trials_s1, callbacks=[cb_s1], gc_after_trial=True)
    best_s1 = study1.best_params

    study2 = optuna.create_study(direction="minimize")
    s2_init = {"flow_thresh_s2": best_s1["flow_thresh"]}
    for g_id, lanes in LANE_GROUPS.items():
        base_lane = lanes[0]
        s2_init[f"weight_G{g_id}"] = core.BEST_PARAMS["flow"]["lane_weights"][base_lane]
        s2_init[f"alpha_top_ratio_G{g_id}"] = core.BEST_PARAMS["flow"]["lane_alphas_ratio"][base_lane]["top"]
        s2_init[f"alpha_bot_ratio_G{g_id}"] = core.BEST_PARAMS["flow"]["lane_alphas_ratio"][base_lane]["bottom"]
            
    study2.enqueue_trial(s2_init)
    cb_s2 = make_callback("Stage 2", max_trials_s2, patience_s2)
    study2.optimize(lambda t: objective_stage2(t, opt, best_s1, gt_list, ignored_list), n_trials=max_trials_s2, callbacks=[cb_s2], gc_after_trial=True)
    p2 = study2.best_params
    
    weights, alphas = [1.0]*11, [{"top":1.0,"bottom":0.3} for _ in range(11)]
    for g_id, lanes in LANE_GROUPS.items():
        for lane in lanes:
            weights[lane] = round(p2[f"weight_G{g_id}"], 3)
            alphas[lane] = {"top": round(p2[f"alpha_top_ratio_G{g_id}"], 3), "bottom": round(p2[f"alpha_bot_ratio_G{g_id}"], 3)}

    print("\nBEST_PARAMS = {")
    print(f"\"cd_same_lane\": {best_s1['cd_same_lane']},")
    print(f"\"cd_same_hand\": {best_s1['cd_same_hand']},")
    print(f"\"cd_other_hand\": {best_s1['cd_other_hand']},")
    print(f"\"hard_gap\": {best_s1['hard_gap']},")
    print(f"\"echo_ratio\": {round(best_s1['echo_ratio'], 3)},")
    print(f"\"k_median\": {round(best_s1['k_median'], 3)},")
    print("\"flow\": {")
    print(f"\"fb_winsize\": {best_s1['fb_winsize']}, \"fb_poly_n\": {best_s1['fb_poly_n']}, \"fb_poly_sigma\": {round(best_s1['fb_poly_sigma'], 3)}, \"flow_thresh\": {round(p2['flow_thresh_s2'], 1)},")
    print(f"\"lane_weights\": {weights},")
    print(f"\"lane_alphas_ratio\": {alphas}")
    print("}")
    print("}")
    return study2.best_params

if __name__ == "__main__":
    run_flow_optimization("999")

