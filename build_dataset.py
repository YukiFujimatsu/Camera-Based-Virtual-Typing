import pandas as pd
import numpy as np
import cv2
import torch
from hand_tracker import HandLandmarkExtractor  # 同一フォルダの hand_tracker.py から読み込み

def build_training_dataset(video_path: str, csv_path: str, output_pt_path: str, window_size: int = 3):
    df_labels = pd.read_csv(csv_path)
    
    cap = cv2.VideoCapture(video_path)
    extractor = HandLandmarkExtractor()
    
    features_list = []
    frame_id = 0

    print("動画から手指の3D座標を抽出中...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        norm_pts = extractor.process_frame(frame)
        
        # 手が検出されないフレームは 0 埋め
        if norm_pts is None:
            norm_pts = np.zeros((21, 3))
            
        features_list.append(norm_pts)
        frame_id += 1
        
    cap.release()
    
    X_raw = np.array(features_list) # Shape: (Total_Frames, 21, 3)
    
    X_windows = []
    y_impact = []
    
    # 時間窓（前後 window_size フレーム）のスライシング
    for i in range(window_size, len(X_raw) - window_size):
        # (2 * window_size + 1, 21, 3) -> 1Dベクトルに平坦化 (Window_Len, 63)
        window = X_raw[i - window_size : i + window_size + 1].reshape(-1, 21 * 3)
        X_windows.append(window)
        
        # CSVから正解ラベルを取得
        target_label = df_labels.loc[df_labels['frame_id'] == i, 'is_impact'].values[0]
        y_impact.append(target_label)
        
    X_tensor = torch.tensor(np.array(X_windows), dtype=torch.float32)
    y_tensor = torch.tensor(np.array(y_impact), dtype=torch.float32)
    
    # 学習用ファイル（PyTorch Tensor）として保存
    torch.save({'X': X_tensor, 'y': y_tensor}, output_pt_path)
    print(f"\nデータセット作成成功!")
    print(f"保存先: {output_pt_path}")
    print(f"X (入力テンソル Shape): {X_tensor.shape}") # (サンプル数, 時間窓の長さ, 63)
    print(f"y (正解ラベル Shape): {y_tensor.shape}")

if __name__ == "__main__":
    build_training_dataset(
        video_path='IMG_4460.MOV',
        csv_path='dataset_001.csv',
        output_pt_path='dataset_001_processed.pt',
        window_size=3
    )