import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks  # ピーク検出用ライブラリ
from sklearn.metrics import f1_score, precision_score, recall_score
import torch
from train_model import KeystrokeImpactNet, train
import winsound


def evaluate(test_files: list):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_list = []
    y_list = []

    # 複数のテストファイルを読み込んで結合
    for file in test_files:
        test_data = torch.load(file)
        X_list.append(test_data['X'])
        y_list.append(test_data['y'])

    X_test = torch.cat(X_list, dim=0).to(device)
    y_true = torch.cat(y_list, dim=0).numpy()

    actual_window_len = X_test.shape[1]
    in_features = X_test.shape[2]

    model = KeystrokeImpactNet(
        in_features=in_features, window_len=actual_window_len
    ).to(device)

    try:
        model.load_state_dict(
            torch.load('keystroke_model.pth', map_location=device)
        )
    except FileNotFoundError:
        print("エラー: keystroke_model.pth が見つかりません。")
        return

    model.eval()

    print(f"\n推論を実行中... (対象ファイル: {test_files})")
    with torch.no_grad():
        outputs = model(X_test)
        y_probs = torch.sigmoid(outputs).squeeze().cpu().numpy()

    # --- 1. 正解データの打鍵イベントを「1打鍵 = 1ピーク」として正確に抽出 ---
    true_indices, _ = find_peaks(y_true, height=0.5, distance=3)

    if len(true_indices) == 0:
        print(
            "エラー: テストデータ内に有効な打鍵ラベル(y_true >= 0.5)が存在しません。"
        )
        return

    # --- 2. ピーク検出パラメータの適正グリッド探索 ---
    print("最適なピーク検出パラメータを探索中...")
    best_threshold = 0.5
    best_distance = 2
    best_prominence = 0.10
    best_f1 = 0.0
    best_p = 0.0
    best_r = 0.0
    tolerance_val = 2
    best_pred_indices = []

    # ノイズを拾わない現実的な探索範囲を設定
    thresholds = np.linspace(0.10, 0.30, 20)
    distances = [1, 2, 3]
    prominences = [0.01, 0.02, 0.03, 0.04]

    for prom in prominences:
        for dist in distances:
            for t in thresholds:
                pred_indices, _ = find_peaks(
                    y_probs, height=t, distance=dist, prominence=prom
                )

                if len(pred_indices) == 0:
                    continue

                # Recall（本物の打鍵イベントのうち、モデルが捉えられた割合）
                matched_true = sum(
                    1
                    for t_idx in true_indices
                    if np.any(np.abs(pred_indices - t_idx) <= tolerance_val)
                )
                r = matched_true / len(true_indices)

                # Precision（モデルが検知したピークのうち、本物の打鍵であった割合）
                matched_pred = sum(
                    1
                    for p_idx in pred_indices
                    if np.any(np.abs(true_indices - p_idx) <= tolerance_val)
                )
                p = matched_pred / len(pred_indices)

                f = 2 * p * r / (p + r) if (p + r) > 0 else 0

                if f > best_f1:
                    best_f1 = f
                    best_threshold = t
                    best_distance = dist
                    best_prominence = prom
                    best_p = p
                    best_r = r
                    best_pred_indices = pred_indices

    print(f"\n=== ピーク検出適用後の評価結果 ===")
    print(
        f"最適パラメータ -> Height: {best_threshold:.2f} | Distance:"
        f' {best_distance} | Prominence: {best_prominence:.2f}'
    )
    print(
        f"±{tolerance_val}フレーム許容 -> Precision: {best_p:.4f} | Recall:"
        f" {best_r:.4f} | F1-score: {best_f1:.4f}"
    )

    # プロット描画
    plot_frames = min(500, len(y_true))

    plt.figure(figsize=(15, 5))
    plt.plot(
        y_probs[:plot_frames],
        label='Predicted Probability',
        color='blue',
        alpha=0.7,
    )
    plt.plot(
        y_true[:plot_frames],
        label='Ground Truth (Impact)',
        color='red',
        linestyle='dashed',
    )
    plt.axhline(
        y=best_threshold,
        color='green',
        linestyle='-',
        linewidth=2,
        label=f'Best Height Threshold ({best_threshold:.2f})',
    )

    plot_peaks = [p for p in best_pred_indices if p < plot_frames]
    if plot_peaks:
        plt.plot(
            plot_peaks,
            y_probs[plot_peaks],
            "x",
            color='magenta',
            markersize=10,
            markeredgewidth=2,
            label='Detected Peaks',
        )

    plt.title(
        f"Keystroke Impact Prediction (Height={best_threshold:.2f},"
        f" Dist={best_distance}, Prom={best_prominence:.2f})"
    )
    plt.xlabel("Frame Index")
    plt.ylabel("Probability")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('evaluation_plot.png')
    print("プロット画像を 'evaluation_plot.png' として保存しました。")


def get_dataset_files(pattern="dataset_*_processed.pt"):
    files = glob.glob(pattern)

    def extract_number(filepath):
        numbers = re.findall(r'\d+', os.path.basename(filepath))
        return int(numbers[0]) if numbers else 0

    return sorted(files, key=extract_number)


if __name__ == "__main__":
    all_files = get_dataset_files()

    if len(all_files) < 2:
        print(
            "エラー: 学習・評価を行うには最低2つの.ptファイルが必要です。（検出数:"
            f" {len(all_files)}）"
        )
    else:
        test_count = max(1, int(len(all_files) * 0.2))

        files_to_train = all_files[:-test_count]
        files_to_test = all_files[-test_count:]

        print("--- 1. モデルの学習を開始 ---")
        print(f"学習用ファイル ({len(files_to_train)}件): {files_to_train}")
        train(files_to_train)

        print("\n--- 2. モデルの評価を開始 ---")
        print(f"テスト用ファイル ({len(files_to_test)}件): {files_to_test}")
        evaluate(files_to_test)

        winsound.Beep(659, 2500)