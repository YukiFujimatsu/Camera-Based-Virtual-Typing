#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# coding: utf-8

import glob
import os
import json
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import cv2
from hand_tracker import HandLandmarkExtractor
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import torch
from core import normalize_key, IGNORE_KEYS, get_key_phys_side

# 手ごとに連続区間で処理するための関数
def segments(valid):
    idx = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    return zip(idx[::2], idx[1::2])

def preprocess_hand(X, valid):
    X = X.copy()
    for s, e in segments(valid):
        if e - s >= 5: 
            X[s:e] = savgol_filter(X[s:e], window_length=5, polyorder=2, axis=0)
            
    vel, acc = np.zeros_like(X), np.zeros_like(X)
    v = valid[1:] & valid[:-1]
    vel[1:][v] = X[1:][v] - X[:-1][v]
    a = v[1:] & v[:-1]
    acc[2:][a] = vel[2:][a] - vel[1:-1][a]
    return X, vel, acc

def extract_raw_features(X_pos, valid_mask):
    # 片手分 (N, 21, 3) の処理
    X_pos_proc, X_vel, X_acc = preprocess_hand(X_pos, valid_mask)
    
    tips_idx = [4, 8, 12, 16, 20]
    mcps_idx = [2, 5, 9, 13, 17]
    
    y_drop = X_pos_proc[:, tips_idx, 1] - X_pos_proc[:, mcps_idx, 1]
    dy_drop = X_vel[:, tips_idx, 1] - X_vel[:, mcps_idx, 1]
    y_acc_tips = X_acc[:, tips_idx, 1]
    
    # 21*3=63 -> Pos, Vel, Acc で 189次元
    X_comb = np.concatenate([X_pos_proc, X_vel, X_acc], axis=-1).reshape(len(X_pos_proc), -1)
    # Horiz: 5+5+5 = 15次元
    X_horiz = np.concatenate([y_drop, dy_drop, y_acc_tips], axis=-1)
    
    # 計204次元
    X_flat = np.concatenate([X_comb, X_horiz], axis=-1)
    X_flat[~valid_mask] = 0.0
    return X_flat

def build_dataset_from_directory(
    base_dir: str = './データ', target_dir: str = None,
    past_frames: int = 10, future_frames: int = 3, sigma: float = 0.8,
):
    extractor = HandLandmarkExtractor()
    all_subdirs = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    subdirs = [d for d in all_subdirs if target_dir in d] if target_dir else all_subdirs

    all_data_cache = []
    global_valid_data = []

    print("\n=== [パス1] 全動画の特徴量抽出と統計量計算 ===")
    for dir_name in subdirs:
        if '(ゴミ)' in dir_name: continue
        dir_path = os.path.join(base_dir, dir_name)
        mov_files = glob.glob(os.path.join(dir_path, '*.MOV')) + glob.glob(os.path.join(dir_path, '*.mov')) + glob.glob(os.path.join(dir_path, '*.mp4'))
        csv_files = glob.glob(os.path.join(dir_path, '*.csv'))
        if not mov_files or not csv_files: continue

        video_path, csv_path = mov_files[0], csv_files[0]
        print(f"  -> 特徴量抽出中: {dir_name}")

        df_labels = pd.read_csv(csv_path)
        cap = cv2.VideoCapture(video_path)
        features_list = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            norm_pts = extractor.process_frame(frame)
            features_list.append(norm_pts if norm_pts is not None else np.zeros((42, 3)))
        cap.release()

        X_pos = np.array(features_list)
        
        valid_mask_L = np.any(X_pos[:, 0:21, :] != 0, axis=(1, 2))
        valid_mask_R = np.any(X_pos[:, 21:42, :] != 0, axis=(1, 2))

        X_flat_L = extract_raw_features(X_pos[:, 0:21, :], valid_mask_L)
        X_flat_R = extract_raw_features(X_pos[:, 21:42, :], valid_mask_R)

        if np.any(valid_mask_L): global_valid_data.append(X_flat_L[valid_mask_L])
        if np.any(valid_mask_R): global_valid_data.append(X_flat_R[valid_mask_R])

        all_data_cache.append({
            'dir_name': dir_name,
            'df_labels': df_labels,
            'X_flat_L': X_flat_L,
            'valid_mask_L': valid_mask_L,
            'X_flat_R': X_flat_R,
            'valid_mask_R': valid_mask_R
        })

    if not all_data_cache:
        print("処理対象のデータがありませんでした。")
        return

    # グローバルなZ-score統計量の計算 (推論時にも使用)
    if global_valid_data:
        global_valid_concat = np.concatenate(global_valid_data, axis=0)
        global_mean = np.mean(global_valid_concat, axis=0)
        global_std = np.std(global_valid_concat, axis=0) + 1e-8
    else:
        global_mean = np.zeros(204)
        global_std = np.ones(204)

    with open('normalization_stats.json', 'w') as f:
        json.dump({'mean': global_mean.tolist(), 'std': global_std.tolist()}, f)
    print("-> グローバル統計量を normalization_stats.json に保存しました。")

    print("\n=== [パス2] 正規化の適用とデータセット構築 ===")
    for item in all_data_cache:
        dir_name = item['dir_name']
        output_pt_path = f'dataset_{dir_name[0:3]}_processed.pt'
        df_labels = item['df_labels']
        X_flat_L, valid_mask_L = item['X_flat_L'], item['valid_mask_L']
        X_flat_R, valid_mask_R = item['X_flat_R'], item['valid_mask_R']

        # ★ 修正: 正規化済みを使う (204次元すべてに一括適用)
        if np.any(valid_mask_L):
            X_flat_L[valid_mask_L] = np.clip((X_flat_L[valid_mask_L] - global_mean) / global_std, -5.0, 5.0)
        if np.any(valid_mask_R):
            X_flat_R[valid_mask_R] = np.clip((X_flat_R[valid_mask_R] - global_mean) / global_std, -5.0, 5.0)

        y_impact_L = np.zeros(len(X_flat_L))
        y_impact_R = np.zeros(len(X_flat_R))
        
        impact_rows = df_labels[df_labels['is_impact'] == 1]
        radius = int(np.ceil(3 * sigma))
        count_total = len(impact_rows)

        for _, row in impact_rows.iterrows():
            f = int(row['frame_id'])
            raw_key_str = str(row.get('pressed_key', ''))
            
            keys = [normalize_key(k) for k in raw_key_str.split('|')]
            typed = [k for k in keys if k not in IGNORE_KEYS and k not in ('none', 'nan')]
            if not typed: continue

            sides = {get_key_phys_side(k) for k in typed}

            if 'R' in sides and valid_mask_L[f]: # L: 画面左側 = 物理右手(R)
                for offset in range(-radius, radius + 1):
                    idx = f + offset
                    if 0 <= idx < len(y_impact_L):
                        y_impact_L[idx] = max(y_impact_L[idx], np.exp(-(offset**2) / (2 * sigma**2)))
                        
            if 'L' in sides and valid_mask_R[f]: # R: 画面右側 = 物理左手(L)
                for offset in range(-radius, radius + 1):
                    idx = f + offset
                    if 0 <= idx < len(y_impact_R):
                        y_impact_R[idx] = max(y_impact_R[idx], np.exp(-(offset**2) / (2 * sigma**2)))

        # 無効フレーム(0)を含むウィンドウは学習に使わないようゾーン登録
        invalid_frames_L = set(np.where(~valid_mask_L)[0])
        invalid_frames_R = set(np.where(~valid_mask_R)[0])

        inv_zones_L = {inv_f + offset for inv_f in invalid_frames_L for offset in range(-past_frames, future_frames + 1)}
        inv_zones_R = {inv_f + offset for inv_f in invalid_frames_R for offset in range(-past_frames, future_frames + 1)}

        X_win_L, y_win_L, X_win_R, y_win_R = [], [], [], []

        for i in range(past_frames, len(X_flat_L) - future_frames):
            if i not in inv_zones_L:
                X_win_L.append(X_flat_L[i - past_frames : i + future_frames + 1])
                y_win_L.append(y_impact_L[i])
            if i not in inv_zones_R:
                X_win_R.append(X_flat_R[i - past_frames : i + future_frames + 1])
                y_win_R.append(y_impact_R[i])

        print(f"  [{dir_name}] 打鍵数: {count_total} -> 生成サンプル: 左手={len(X_win_L)}, 右手={len(X_win_R)}")

        if len(X_win_L) > 0 or len(X_win_R) > 0:
            torch.save({
                'X_L': torch.tensor(np.array(X_win_L), dtype=torch.float32) if X_win_L else torch.empty(0),
                'y_L': torch.tensor(np.array(y_win_L), dtype=torch.float32) if y_win_L else torch.empty(0),
                'X_R': torch.tensor(np.array(X_win_R), dtype=torch.float32) if X_win_R else torch.empty(0),
                'y_R': torch.tensor(np.array(y_win_R), dtype=torch.float32) if y_win_R else torch.empty(0),
                'X_all_L': torch.tensor(X_flat_L, dtype=torch.float32), 
                'X_all_R': torch.tensor(X_flat_R, dtype=torch.float32),
                'valid_L': torch.tensor(valid_mask_L, dtype=torch.bool), 
                'valid_R': torch.tensor(valid_mask_R, dtype=torch.bool)
            }, output_pt_path)

if __name__ == '__main__':
    build_dataset_from_directory()
    
    pt_files = glob.glob('dataset_*_processed.pt')
    if pt_files:
        print("\n=== データセット作成完了。引き続きCNNモデルの学習を開始します ===")
        import train_model
        train_model.train(pt_files)

