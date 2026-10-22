#!/usr/bin/env python
# coding: utf-8

# In[2]:


import glob
import json
import os
import sys
import cv2
import pandas as pd
import numpy as np
import bisect
import winsound

# ==============================================================
# ホームポジションに基づく左右キーの定義
# ==============================================================
LEFT_KEYS = {"q", "w", "e", "r", "t", "a", "s", "d", "f", "g", "z", "x", "c", "v", "b", "shift"}
RIGHT_KEYS = {"y", "u", "i", "o", "p", "backspace", "h", "j", "k", "l", ";", "enter", "n", "m", ",", ".", "/", "comma", "period"}

def get_hand_side(key_str):
    if pd.isna(key_str) or str(key_str).strip() == "" or str(key_str) == "None":
        return "None"
    keys = str(key_str).lower().split("|")
    has_left = has_right = False
    for k in keys:
        clean_k = k.replace("key", "").strip()
        if clean_k in LEFT_KEYS: has_left = True
        elif clean_k in RIGHT_KEYS: has_right = True
    if has_left and has_right: return "B"
    elif has_left: return "L"
    elif has_right: return "R"
    else: return "U"

def process_keystroke_dataset(folder_id: str, diff_threshold: float = 25.0, is_test_data: bool = False):
    target_dir = os.path.join("データ", folder_id)
    if not os.path.exists(target_dir):
        return print(f"エラー: フォルダ '{target_dir}' が存在しません。")

    video_files = glob.glob(os.path.join(target_dir, "*.MOV")) + glob.glob(os.path.join(target_dir, "*.mp4"))
    json_files = glob.glob(os.path.join(target_dir, "*.json"))
    if not video_files or not json_files:
        return print("エラー: 動画またはJSONファイルが見つかりません。")

    video_path, json_log_path = video_files[0], json_files[0]
    output_csv_path = os.path.join(target_dir, f"dataset_{folder_id}.csv")

    data_type_str = "テストデータ" if is_test_data else "学習データ"
    print(f"=== [処理開始: {target_dir} ({data_type_str})] ===")
    
    with open(json_log_path, "r") as f:
        logs = json.load(f)

    keydown_logs = [l for l in logs if l["event"] == "keydown"]
    keyup_logs = [l for l in logs if l["event"] == "keyup"]

    min_required_keys = 3 if is_test_data else 1
    if len(keydown_logs) < min_required_keys:
        return print(f"エラー: JSON内にキー押下ログが不足しています。")

    # 1. 動画のフレームタイムスタンプ(VFR対応)を取得
    print("動画のフレームタイムスタンプを解析中...")
    cap = cv2.VideoCapture(video_path)
    frame_timestamps_ms = []
    while True:
        ret, _ = cap.read()
        if not ret: break
        frame_timestamps_ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        
    frame_count = len(frame_timestamps_ms)
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret, first_frame = cap.read()
    orig_h, orig_w, _ = first_frame.shape
    scale = 1000.0 / orig_w if orig_w > 1000 else 1.0
    display_frame = cv2.resize(first_frame, (int(orig_w * scale), int(orig_h * scale)))

    print("【操作】光る領域をドラッグで選択し、Enterキーを押してください。")
    roi_rect = cv2.selectROI("Select Flash Region", display_frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select Flash Region")

    x, y, w, h = [int(v / scale) for v in roi_rect]
    if w == 0 or h == 0: return sys.exit(1)

    # 2. フラッシュフレーム検出
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    detected_flash_frames = []
    frame_idx, prev_mean_val = 0, None

    while True:
        ret, frame = cap.read()
        if not ret: break
        mean_val = np.mean(frame[y : y + h, x : x + w])
        if prev_mean_val is not None and (mean_val - prev_mean_val > diff_threshold):
            detected_flash_frames.append({
                "frame_idx": frame_idx,
                "timestamp_ms": frame_timestamps_ms[frame_idx], # ★ 実時間を記録
            })
        prev_mean_val = mean_val
        frame_idx += 1
    cap.release()

    target_flash_count = 2 if is_test_data else 1
    isolated_flashes = []
    for f_info in detected_flash_frames:
        if not isolated_flashes or f_info["frame_idx"] > isolated_flashes[-1]["frame_idx"] + 10:
            isolated_flashes.append(f_info)
            if len(isolated_flashes) == target_flash_count: break

    if len(isolated_flashes) < target_flash_count:
        return print(f"エラー: 画面上の発光を {target_flash_count} 回検出できませんでした。")

    # 3. オフセット計算
    if is_test_data:
        vid_flash_1_ms, vid_flash_2_ms = isolated_flashes[0]["timestamp_ms"], isolated_flashes[1]["timestamp_ms"]
        js_keydown_1_ms, js_keydown_2_ms = keydown_logs[0]["high_res_timestamp_ms"], keydown_logs[1]["high_res_timestamp_ms"]
        best_offset = ((vid_flash_1_ms - js_keydown_1_ms) + (vid_flash_2_ms - js_keydown_2_ms)) / 2.0
        sync_ku_cands = [ku for ku in keyup_logs if ku["code"] == keydown_logs[0]["code"] and ku["high_res_timestamp_ms"] > js_keydown_1_ms]
        first_keyup_ms = sync_ku_cands[0]["high_res_timestamp_ms"] if sync_ku_cands else js_keydown_1_ms + 100.0
        calib_start_ms, calib_end_ms = first_keyup_ms + best_offset, js_keydown_2_ms + best_offset
        target_keydown_logs = keydown_logs[2:]
    else:
        vid_flash_1_ms = isolated_flashes[0]["timestamp_ms"]
        js_keydown_1_ms = keydown_logs[0]["high_res_timestamp_ms"]
        best_offset = vid_flash_1_ms - js_keydown_1_ms
        calib_start_ms = calib_end_ms = 0.0
        target_keydown_logs = keydown_logs

    # 4. JSONの履歴をVFRフレームにマッピング
    impact_frames_map = {}
    for kd in target_keydown_logs:
        kd_vid_time = kd["high_res_timestamp_ms"] + best_offset
        
        # 二分探索で最も近い実時間フレームを取得
        idx = bisect.bisect_left(frame_timestamps_ms, kd_vid_time)
        if idx == 0: f_idx = 0
        elif idx == len(frame_timestamps_ms): f_idx = len(frame_timestamps_ms) - 1
        else:
            before, after = frame_timestamps_ms[idx - 1], frame_timestamps_ms[idx]
            f_idx = idx - 1 if (kd_vid_time - before) < (after - kd_vid_time) else idx
        
        if f_idx in impact_frames_map: impact_frames_map[f_idx] += "|" + kd["code"]
        else: impact_frames_map[f_idx] = kd["code"]

    # 5. CSV構築
    sync_flash_frames = [f["frame_idx"] for f in isolated_flashes]
    gt_records = []
    for idx in range(frame_count):
        current_time_ms = frame_timestamps_ms[idx]
        is_home_calibration = 1 if (is_test_data and calib_start_ms <= current_time_ms < calib_end_ms) else 0
        is_sync_flash = 1 if idx in sync_flash_frames else 0
        is_impact = 1 if idx in impact_frames_map else 0
        pressed_key_str = impact_frames_map[idx] if is_impact == 1 else "None"

        gt_records.append({
            "frame_id": idx, "timestamp_ms": round(current_time_ms, 2),
            "is_impact": is_impact, "is_pressing": is_impact,
            "pressed_key": pressed_key_str, "is_sync_flash": is_sync_flash,
            "is_home_calibration": is_home_calibration,
        })

    df_gt = pd.DataFrame(gt_records)
    # ★ 左右判定ラベル (hand_side) を自動追加
    df_gt['hand_side'] = df_gt['pressed_key'].apply(get_hand_side)
    df_gt.to_csv(output_csv_path, index=False)

    merged_keys = {k: v for k, v in impact_frames_map.items() if "|" in v}
    print("\n=======================================")
    print("  データセットの出力成功!")
    print(f"  JSONの評価対象打鍵数: {len(target_keydown_logs)} 回")
    print(f"  CSVに記録された Impact数（正解）: {df_gt['is_impact'].sum()} 回")
    if merged_keys: print(f"  ※ 同フレーム重複打鍵: {len(merged_keys)} 件")
    print("=======================================\n")

if __name__ == "__main__":
    # 【1】学習データの一括処理（VFR対応＆左右ラベル付与）
    for i in range(4, 37):
        folder_num = str(i).zfill(3)
        print(f"\n--- {folder_num} を処理中 ---")
        process_keystroke_dataset(folder_num, diff_threshold=25.0, is_test_data=False)

