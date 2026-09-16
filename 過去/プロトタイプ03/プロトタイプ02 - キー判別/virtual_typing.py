# %%
import cv2
import numpy as np
import pandas as pd
import os
import glob
import core

# =====================================================================
# ここに optimize.py で見つけた【ベストパラメータ】を転記してください
# =====================================================================
BEST_PARAMS = {
    "fb_winsize": 17,
    "fb_poly_n": 7,
    "fb_poly_sigma": 1.9,
    "flow_thresh": 463.6,
    "spill_ratio": 0.25,
    "cooldown": 22,
    "lane_weights": [2.759, 2.601, 1.182, 0.713, 1.433, 0.567, 0.787, 1.145, 1.897, 1.038, 1.313],
    "lane_alphas": [
        {"top": 30, "bottom": 20},
        {"top": 30, "bottom": 20},
        {"top": 30, "bottom": 15},
        {"top": 35, "bottom": 15},
        {"top": 45, "bottom": 15},
        {"top": 25, "bottom": 15},
        {"top": 30, "bottom": 10},
        {"top": 35, "bottom": 10},
        {"top": 40, "bottom": 20},
        {"top": 30, "bottom": 10},
        {"top": 35, "bottom": 10}
    ]
}

class VirtualTypingSystem:
    def __init__(self, video_path, csv_path, task_model_path="hand_landmarker.task"):
        self.video_path = video_path
        self.p = BEST_PARAMS
        
        self.anchor_y, self.lane_boundaries, _, _ = core.calibrate_system(video_path, csv_path, task_model_path)
        self.gt_keys = core.get_ground_truth_keys(csv_path)

    def detect_keystrokes(self):
        if not self.anchor_y: return []
        
        cap = cv2.VideoCapture(self.video_path)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # メモリ節約のため、全レーンをカバーする最大の枠を計算
        max_a_top = max([a["top"] for a in self.p["lane_alphas"]])
        max_a_bot = max([a["bottom"] for a in self.p["lane_alphas"]])
        
        base_y_min = max(0, self.anchor_y - max_a_top)
        base_y_max = min(height, self.anchor_y + max_a_bot)
        
        ret, prev_frame = cap.read()
        if not ret: return []
        prev_gray = cv2.cvtColor(prev_frame[base_y_min:base_y_max, :], cv2.COLOR_BGR2GRAY)
        
        typed_keys = []
        cooldown = 0
        num_lanes = len(self.lane_boundaries) - 1
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            gray = cv2.cvtColor(frame[base_y_min:base_y_max, :], cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 
                0.5, 3, self.p["fb_winsize"], 3, self.p["fb_poly_n"], self.p["fb_poly_sigma"], 0
            )
            flow_y = flow[..., 1]
            flow_y[flow_y < 1.0] = 0 
            
            weighted_acts = np.zeros(num_lanes)
            for i in range(num_lanes):
                # このレーンのROI設定に基づく相対Y座標
                a_top = self.p["lane_alphas"][i]["top"]
                a_bot = self.p["lane_alphas"][i]["bottom"]
                
                rel_y_min = max(0, (self.anchor_y - a_top) - base_y_min)
                rel_y_max = min(gray.shape[0], (self.anchor_y + a_bot) - base_y_min)
                
                x_start = self.lane_boundaries[i]
                x_end = self.lane_boundaries[i+1]
                
                raw_val = np.sum(flow_y[rel_y_min:rel_y_max, x_start:x_end])
                weight = self.p["lane_weights"][i]
                weighted_acts[i] = raw_val * weight
            
            if np.max(weighted_acts) > self.p["flow_thresh"] and cooldown == 0:
                peak = np.argmax(weighted_acts)
                val = weighted_acts[peak]
                
                r_left = (weighted_acts[peak - 1] if peak > 0 else 0) / val if val > 0 else 0
                r_right = (weighted_acts[peak + 1] if peak < len(weighted_acts)-1 else 0) / val if val > 0 else 0
                
                if r_left > self.p["spill_ratio"] and r_left > r_right: row = "top"
                elif r_right > self.p["spill_ratio"] and r_right > r_left: row = "bottom"
                else: row = "middle"
                    
                key = core.KEYMAP[row].get(peak, "")
                if key: typed_keys.append(key)
                cooldown = self.p["cooldown"]
                
            if cooldown > 0: cooldown -= 1
            prev_gray = gray
            
        cap.release()
        return typed_keys

def run_batch_evaluation(folder_ids, output_csv="typing_evaluation_log.csv"):
    all_results = []
    for fid in folder_ids:
        print(f"\nProcessing Folder: [{fid}] ...")
        target_dir = os.path.join("データ", fid)
        vids = glob.glob(os.path.join(target_dir, "*.[Mm][Oo][Vv]")) + glob.glob(os.path.join(target_dir, "*.mp4"))
        csv_path = os.path.join(target_dir, f"dataset_{fid}.csv")
        
        if not vids or not os.path.exists(csv_path): continue
            
        system = VirtualTypingSystem(vids[0], csv_path)
        if not system.anchor_y: continue
            
        det_keys = system.detect_keystrokes()
        alignments = core.align_key_sequences(system.gt_keys, det_keys)
        
        err_count = sum(1 for _, _, st in alignments if st != "Correct")
        print(f" -> Error Rate: {err_count / len(system.gt_keys) if system.gt_keys else 0:.2%} (Err: {err_count} / GT: {len(system.gt_keys)})")
        
        for gk, dk, st in alignments:
            all_results.append({"Folder_ID": fid, "GT_Key": gk, "Detected_Key": dk, "Error_Type": st})
            
    if all_results:
        pd.DataFrame(all_results).to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f" -> 保存完了: {output_csv}")

if __name__ == "__main__":
    run_batch_evaluation(["003"])


