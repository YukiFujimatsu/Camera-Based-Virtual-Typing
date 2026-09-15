# %%
import glob
import json
import os
import sys
import cv2
import pandas as pd
import numpy as np

def process_keystroke_dataset(folder_id: str, diff_threshold: float = 25.0):
    target_dir = os.path.join("データ", folder_id)

    if not os.path.exists(target_dir):
        print(f"エラー: フォルダ '{target_dir}' が存在しません。")
        sys.exit(1)

    # MOV (または mp4) と JSON ファイルの自動検索
    video_files = (glob.glob(os.path.join(target_dir, "*.MOV")) + glob.glob(os.path.join(target_dir, "*.mp4")))
    json_files = glob.glob(os.path.join(target_dir, "*.json"))

    if not video_files or not json_files:
        print("エラー: 動画またはJSONファイルが見つかりません。")
        sys.exit(1)

    video_path = video_files[0]
    json_log_path = json_files[0]
    output_csv_path = os.path.join(target_dir, f"dataset_{folder_id}.csv")

    print(f"=== [処理開始: {target_dir}] ===")
    
    # 1. JSONログの読み込み
    try:
        with open(json_log_path, "r") as f:
            logs = json.load(f)
    except Exception as e:
        print(f"JSON読み込みエラー: {e}")
        sys.exit(1)

    keydown_logs = [l for l in logs if l["event"] == "keydown"]
    keyup_logs = [l for l in logs if l["event"] == "keyup"]

    if len(keydown_logs) < 3:
        print("エラー: JSON内にキー押下ログが不足しています（同期用2件 + タイピング最低1件が必要）。")
        sys.exit(1)

    # 2. 動画の読み込みとROI選択
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, first_frame = cap.read()
    orig_h, orig_w, _ = first_frame.shape
    scale = 1000.0 / orig_w if orig_w > 1000 else 1.0
    display_frame = cv2.resize(first_frame, (int(orig_w * scale), int(orig_h * scale)))

    print("【操作】光る領域をドラッグで選択し、Enterキーを押してください。")
    roi_rect = cv2.selectROI("Select Flash Region", display_frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select Flash Region")

    x, y, w, h = [int(v / scale) for v in roi_rect]
    if w == 0 or h == 0:
        print("範囲選択がキャンセルされました。")
        sys.exit(1)

    # 3. 差分解析による物理発光フレームの自動検出
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    detected_flash_frames = []
    frame_idx = 0
    prev_mean_val = None

    while True:
        ret, frame = cap.read()
        if not ret: break

        roi = frame[y : y + h, x : x + w]
        mean_val = np.mean(roi)

        if prev_mean_val is not None:
            diff = mean_val - prev_mean_val
            if diff > diff_threshold:
                detected_flash_frames.append({
                    "frame_idx": frame_idx,
                    "timestamp_ms": (frame_idx / fps) * 1000.0,
                })

        prev_mean_val = mean_val
        frame_idx += 1
    cap.release()

    # 連続発光フレームから発光開始コマ（Impact Moment）を独立したグループとして抽出
    isolated_flashes = []
    for f_info in detected_flash_frames:
        # 10フレーム(約333ms)以上離れていれば別個のフラッシュとみなす
        if not isolated_flashes or f_info["frame_idx"] > isolated_flashes[-1]["frame_idx"] + 10:
            isolated_flashes.append(f_info)
            if len(isolated_flashes) == 2:
                break # 最初の2発(同期用)を見つけたら探索終了

    if len(isolated_flashes) < 2:
        print("エラー: 画面上の発光を2回検出できませんでした。")
        sys.exit(1)

    # 4. 2打鍵分のオフセットを計算して平均をとる
    vid_flash_1_ms = isolated_flashes[0]["timestamp_ms"]
    vid_flash_2_ms = isolated_flashes[1]["timestamp_ms"]
    
    js_keydown_1_ms = keydown_logs[0]["high_res_timestamp_ms"]
    js_keydown_2_ms = keydown_logs[1]["high_res_timestamp_ms"]
    
    offset_1 = vid_flash_1_ms - js_keydown_1_ms
    offset_2 = vid_flash_2_ms - js_keydown_2_ms
    best_offset = (offset_1 + offset_2) / 2.0

    print(f"  1打鍵目オフセット: {offset_1:+.2f} ms")
    print(f"  2打鍵目オフセット: {offset_2:+.2f} ms")
    print(f"  -> 採用(平均)オフセット: {best_offset:+.2f} ms")

    # 5. キャリブレーション期間の設定（1打鍵目の離鍵 〜 2打鍵目の押下）
    sync_ku_cands = [ku for ku in keyup_logs if ku["code"] == keydown_logs[0]["code"] and ku["high_res_timestamp_ms"] > js_keydown_1_ms]
    first_keyup_ms = sync_ku_cands[0]["high_res_timestamp_ms"] if sync_ku_cands else js_keydown_1_ms + 100.0
    
    calib_start_ms = first_keyup_ms + best_offset
    calib_end_ms = js_keydown_2_ms + best_offset

    # 6. JSONの全タイピング履歴(3番目以降)をフレーム番号に変換
    impact_frames_map = {}
    for kd in keydown_logs[2:]:
        kd_vid_time = kd["high_res_timestamp_ms"] + best_offset
        f_idx = int(round(kd_vid_time / 1000.0 * fps))
        # 同じフレーム（33ms以内）に複数キーが被った場合は "|" で繋ぐ
        if f_idx in impact_frames_map:
            impact_frames_map[f_idx] += "|" + kd["code"]
        else:
            impact_frames_map[f_idx] = kd["code"]

    # 7. CSV構築
    sync_flash_frames = [isolated_flashes[0]["frame_idx"], isolated_flashes[1]["frame_idx"]]
    
    gt_records = []
    for idx in range(frame_count):
        current_time_ms = (idx / fps) * 1000.0
        
        is_home_calibration = 1 if calib_start_ms <= current_time_ms < calib_end_ms else 0
        is_sync_flash = 1 if idx in sync_flash_frames else 0
        
        # タイピング(3打鍵目以降)の記録
        is_impact = 1 if idx in impact_frames_map else 0
        pressed_key_str = impact_frames_map[idx] if is_impact == 1 else "None"

        gt_records.append({
            "frame_id": idx,
            "timestamp_ms": round(current_time_ms, 2),
            "is_impact": is_impact,
            "is_pressing": is_impact, # optimize処理の互換性のため統合
            "pressed_key": pressed_key_str,
            "is_sync_flash": is_sync_flash,
            "is_home_calibration": is_home_calibration,
        })

    # "|" が含まれる（同じフレームに複数キーが存在する）要素を探す
    merged_keys = {
        k: v for k, v in impact_frames_map.items() if "|" in v
    }
    print(f"同フレームで重複した打鍵コマ数: {len(merged_keys)} 件")
    print(f"重複データの内容: {merged_keys}")

    df_gt = pd.DataFrame(gt_records)
    df_gt.to_csv(output_csv_path, index=False)

    print("\n=======================================")
    print("  データセットの出力成功!")
    print(f"  JSONの評価対象打鍵数（同期2回除く）: {len(keydown_logs) - 2} 回")
    print(f"  CSVに記録された Impact数（正解）   : {df_gt['is_impact'].sum()} 回")
    print("=======================================\n")

if __name__ == "__main__":
    process_keystroke_dataset("003")


