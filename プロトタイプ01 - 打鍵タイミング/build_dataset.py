import glob
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
from hand_tracker import HandLandmarkExtractor
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import torch
import winsound


def build_dataset_from_directory(
    base_dir: str = './データ',
    target_dir: str = None,  # 特定のフォルダのみ処理したい場合（例: "005"）
    past_frames: int = 10,  # 過去方向への時間窓（10コマ）
    future_frames: int = 3,  # 未来方向への時間窓（3コマ = 約100ms遅延）
    sigma: float = 0.8,  # 打鍵ラベルのシグマ値
):
    extractor = HandLandmarkExtractor()

    # 全フォルダを取得してソート
    all_subdirs = sorted([
        d
        for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ])

    # 特定のフォルダ名が指定されている場合はフィルタリング
    if target_dir:
        subdirs = [d for d in all_subdirs if target_dir in d]
        if not subdirs:
            print(
                f"エラー: 指定されたフォルダ '{target_dir}' が '{base_dir}'"
                ' 内に見つかりませんでした。'
            )
            return
    else:
        subdirs = all_subdirs

    for dir_name in subdirs:
        if '(ゴミ)' in dir_name:
            print(f'[SKIP] ゴミフォルダをスキップしました: {dir_name}')
            continue

        dir_path = os.path.join(base_dir, dir_name)

        mov_files = glob.glob(os.path.join(dir_path, '*.MOV')) + glob.glob(
            os.path.join(dir_path, '*.mov')
        )
        csv_files = glob.glob(os.path.join(dir_path, '*.csv'))

        if not mov_files or not csv_files:
            print(f'[SKIP] MOVまたはCSVが見つかりません: {dir_name}')
            continue

        video_path = mov_files[0]
        csv_path = csv_files[0]
        output_pt_path = f'dataset_{dir_name[0:3]}_processed.pt'

        print(f'\n=== [処理開始] フォルダ: {dir_name} ===')
        print(f'  動画ファイル: {video_path}')
        print(f'  CSVファイル : {csv_path}')

        # --- 1. 動画からランドマーク抽出 ---
        df_labels = pd.read_csv(csv_path)
        cap = cv2.VideoCapture(video_path)
        features_list = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            norm_pts = extractor.process_frame(frame)
            if norm_pts is None:
                norm_pts = np.zeros((42, 3))

            features_list.append(norm_pts)

        cap.release()

        X_pos = np.array(features_list)

        # --- 1.2 有効フレーム（手が存在するフレーム）のマスク判定 ---
        valid_mask = np.any(X_pos != 0, axis=(1, 2))

        # --- 1.5 座標データのノイズ除去 (Savitzky-Golay フィルタ) ---
        if np.sum(valid_mask) >= 5:
            X_pos[valid_mask] = savgol_filter(
                X_pos[valid_mask], window_length=5, polyorder=2, axis=0
            )

        # --- 1.8 横アングル特化特徴量の算出 (両手10本分) ---
        tips_idx = [4, 8, 12, 16, 20, 25, 29, 33, 37, 41]
        mcps_idx = [2, 5, 9, 13, 17, 23, 26, 30, 34, 38]

        y_drop = X_pos[:, tips_idx, 1] - X_pos[:, mcps_idx, 1]

        X_vel = np.zeros_like(X_pos)
        X_acc = np.zeros_like(X_pos)

        valid_vel = valid_mask[1:] & valid_mask[:-1]
        X_vel_diff = X_pos[1:] - X_pos[:-1]
        X_vel[1:][valid_vel] = X_vel_diff[valid_vel]

        valid_acc = valid_vel[1:] & valid_vel[:-1]
        X_acc_diff = X_vel[2:] - X_vel[1:-1]
        X_acc[2:][valid_acc] = X_acc_diff[valid_acc]

        y_vel_tips = X_vel[:, tips_idx, 1]
        y_vel_mcps = X_vel[:, mcps_idx, 1]
        dy_drop = y_vel_tips - y_vel_mcps

        y_acc_tips = X_acc[:, tips_idx, 1]

        # 【修正】標準化前の早期クリッピング(np.clip)を削除し、ピークを維持
        X_horizontal = np.concatenate([y_drop, dy_drop, y_acc_tips], axis=-1)

        # --- 3. 未検出フレーム（0埋め）を除外した標準化 (Z-score Scaling) ---
        if np.sum(valid_mask) > 0:
            mean_pos = np.mean(X_pos[valid_mask], axis=0)
            std_pos = np.std(X_pos[valid_mask], axis=0) + 1e-8
            X_pos[valid_mask] = (X_pos[valid_mask] - mean_pos) / std_pos
            X_pos[valid_mask] = np.clip(X_pos[valid_mask], -5.0, 5.0)

            mean_vel = np.mean(X_vel[valid_mask], axis=0)
            std_vel = np.std(X_vel[valid_mask], axis=0) + 1e-8
            X_vel[valid_mask] = (X_vel[valid_mask] - mean_vel) / std_vel
            X_vel[valid_mask] = np.clip(X_vel[valid_mask], -5.0, 5.0)

            mean_acc = np.mean(X_acc[valid_mask], axis=0)
            std_acc = np.std(X_acc[valid_mask], axis=0) + 1e-8
            X_acc[valid_mask] = (X_acc[valid_mask] - mean_acc) / std_acc
            X_acc[valid_mask] = np.clip(X_acc[valid_mask], -5.0, 5.0)

            mean_h = np.mean(X_horizontal[valid_mask], axis=0)
            std_h = np.std(X_horizontal[valid_mask], axis=0) + 1e-8
            X_horizontal[valid_mask] = (
                X_horizontal[valid_mask] - mean_h
            ) / std_h
            X_horizontal[valid_mask] = np.clip(
                X_horizontal[valid_mask], -5.0, 5.0
            )

        # --- 4. 特徴量の結合と平坦化 (Total_Frames, 408) ---
        X_combined = np.concatenate([X_pos, X_vel, X_acc], axis=-1)
        X_flat_base = X_combined.reshape(len(X_combined), -1)

        X_flat = np.concatenate([X_flat_base, X_horizontal], axis=-1)
        X_flat[~valid_mask] = 0.0

        # --- 5. 時間窓スライシングとガウシアンラベル化 ---
        X_windows = []
        y_impact_base = np.zeros(len(X_flat))
        impact_frames = df_labels[df_labels['is_impact'] == 1][
            'frame_id'
        ].values

        radius = int(np.ceil(3 * sigma))

        for f in impact_frames:
            for offset in range(-radius, radius + 1):
                idx = f + offset
                if 0 <= idx < len(y_impact_base):
                    gaussian_val = np.exp(-(offset**2) / (2 * sigma**2))
                    y_impact_base[idx] = max(y_impact_base[idx], gaussian_val)

        y_impact = []
        for i in range(past_frames, len(X_flat) - future_frames):
            window = X_flat[i - past_frames : i + future_frames + 1]
            X_windows.append(window)
            y_impact.append(y_impact_base[i])

        X_tensor = torch.tensor(np.array(X_windows), dtype=torch.float32)
        y_tensor = torch.tensor(np.array(y_impact), dtype=torch.float32)

        # --- 6. PTファイル出力 ---
        torch.save({'X': X_tensor, 'y': y_tensor}, output_pt_path)
        print(f'  -> 保存完了: {output_pt_path} (Shape: {X_tensor.shape})')


if __name__ == '__main__':
    # 【パターンA】特定フォルダだけを実行したい場合（例: "015" フォルダのみ）
    # build_dataset_from_directory(base_dir="./データ", target_dir="027")

    # 【パターンB】全フォルダを一括処理したい場合
    build_dataset_from_directory(base_dir='./データ')

    winsound.Beep(659, 2500)