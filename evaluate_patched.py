#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python
# coding: utf-8

import os
import pandas as pd
import numpy as np
import core as core
from diagnostics import lane_detectability, mark_blocked_dels
from autopsy import classify_misses, summarize_misses, gap_table, plot_strips, roi_report, geometry_probe

def summarize(df_res, total_gt, ablation_df=None, output_txt="評価結果.txt"):
    """評価結果をコンソールにはシンプルに、ファイルには詳細に書き出す"""
    n = max(total_gt, 1)
    
    ign_cnt = (df_res["Status"] == "Ignored").sum()
    sub  = (df_res["Status"] == "Substitution").sum()
    dele = (df_res["Status"] == "Deletion").sum()
    ins  = (df_res["Status"] == "Insertion").sum()
    del_cd = ((df_res["Status"] == "Deletion") & df_res["Cooldown_Blocked"]).sum()

    paired = df_res[df_res["Status"].isin(["Correct", "Substitution"])]
    tp = (paired["Frame_Diff"].abs() <= 2).sum()
    recall, precision = tp / n, tp / max(len(paired) + ins, 1)
    f1 = 2 * recall * precision / max(recall + precision, 1e-9)

    # ▼ コンソール出力用の基本テキスト
    basic_lines = [
        "============================================================",
        " 📊 フロー推論モデル 超詳細評価結果",
        "============================================================",
        f"列エラー率 (Col CER) : {(sub+dele+ins)/n:.2%}",
        f"  列誤認率   (Sub)   : {sub/n:.2%} ({sub}件)",
        f"  列見逃し率 (Del)   : {dele/n:.2%} ({dele}件) [CD弾き: {del_cd}件]",
        f"  列過剰検知率 (Ins) : {ins/n:.2%} ({ins}件) [無視キー由来除外: {ign_cnt}件]",
        f"タイミングF1(±2F)    : {f1:.2%} (Recall {recall:.2%}, Precision {precision:.2%}, 平均誤差 {paired['Frame_Diff'].abs().mean():.1f}F)",
        "============================================================"
    ]
    
    # ここで指定された内容のみを print
    print("\n" + "\n".join(basic_lines))

    # ▼ ファイル出力用の詳細テキスト (原因内訳やアブレーションを追加)
    out_lines = basic_lines.copy()
    
    if "Del_Reason" in df_res.columns:
        del_reasons = df_res[df_res["Status"] == "Deletion"]["Del_Reason"].value_counts()
        out_lines.append("\n【見逃し(Del)の原因内訳】")
        for reason, count in del_reasons.items():
            if reason:
                out_lines.append(f"  - {reason}: {count}件")

    if ablation_df is not None:
        out_lines.append("\n【アブレーションテスト & 上限値 (Col CER)】")
        out_lines.append(ablation_df.to_markdown(index=False))
        
    out_lines.append("\n============================================================")
    
    # テキストファイルへの書き込み
    out_text = "\n".join(out_lines) + "\n"
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(out_text)
    print(f"✅ 詳細データを含む総合評価結果を '{output_txt}' に保存しました。")

def generate_confusion_matrix(df_res):
    valid = df_res[df_res["Status"].isin(["Correct", "Substitution"])].copy()
    if valid.empty: return pd.DataFrame()
    valid["GT_Lane_Single"] = valid["GroundTruth_Lanes"].apply(lambda x: x[0] if isinstance(x, list) and len(x)>0 else -1)
    cm = pd.crosstab(valid["GT_Lane_Single"], valid["Predicted_Lane"], 
                     rownames=["GT_Lane(True)"], colnames=["Pred_Lane"], margins=True)
    return cm

class FlowEvaluator:
    def __init__(self, target_num):
        self.p = core.BEST_PARAMS
        video_path = f"./データ/{target_num}/video.MOV"
        if not os.path.exists(video_path): video_path = f"./データ/{target_num}/video.mp4"
        csv_path = f"./データ/{target_num}/dataset_{target_num}.csv"
        
        self.opt = core.OpticalFlowInferenceEngine(video_path, csv_path, max_alpha=core.MAX_ALPHA)
        self.gt_list, self.ignored_list = self.opt.gt_list, self.opt.ignored_list

    def evaluate(self):
        pred_list = self._run_sim(self.p)
        valid_preds = [p for p in pred_list if not p.get("is_blocked", False)]
        blocked_preds = [p for p in pred_list if p.get("is_blocked", False)]
        
        _, alignments = core.align_and_evaluate(self.gt_list, valid_preds, self.ignored_list, return_alignment=True)
        df_res = pd.DataFrame(alignments)

        delay = getattr(self.opt, "last_delay", 0)
        
        # 1. ブロックされた理由を詳細に復元
        df_res = mark_blocked_dels(df_res, blocked_preds)
        
        # 2. 見逃し(Del)の検死 (※ _run_ablations は opt.last_* を上書きするので、必ずその前に行う)
        if hasattr(self.opt, "last_acts"):
            acts, thr = self.opt.last_acts, self.opt.last_flow_thresh
            f = self.p["flow"]

            # 2-0. ROI がクロップ(max_alpha)に収まっているか
            print("\n=== ROI がクロップに収まっているか (roi_report) ===")
            print(roi_report(self.opt, f["lane_alphas_ratio"]).to_string())

            # 2-1. レーンごとの検出力 (閾値の問題か信号の問題か)
            print("\n=== 🩺 レーンごとの検出力診断 (lane_detectability) ===")
            print(lane_detectability(acts, self.opt.gt_list, delay, core.TOLERANT_LANE_MAP, thr, ignored_list=self.opt.ignored_list,
                                      eval_range=(max(0, self.opt.eval_start - 17), self.opt.eval_end + 1), neg_scope="lane").to_string())   # 偽ピークは検出ループの範囲内・レーン単位で数える

            # 2-2. Del の分類 (flat / sub_threshold / 局所最大なし / blocked ...)
            miss = classify_misses(acts, df_res, delay, thr)
            df_res["Del_Reason"] = miss["cls"].reindex(df_res.index).fillna("")
            summarize_misses(miss)
            miss.to_csv("log_miss_autopsy.csv")

            # 2-3. 'a' は直前に同じ手のキーがあると落ちやすいか + ストリップ図
            tab, pval = gap_table(df_res, "a")
            print("\n=== 'a' の見逃しと直前の同手キー間隔 ===")
            print(tab.to_string(), f"\nFisher exact p = {pval:.3f}")
            try:
                plot_strips(acts, df_res, delay, thr, "a", "autopsy_a.png")
            except ImportError:
                print("(matplotlib が無いので autopsy_a.png は作りません)")

            # 2-4. 『信号なし/閾値未満』の打鍵は、フローがどこへ逃げているか (生フローを再計算)
            sel = miss[miss["cls"].isin(["flat", "sub_threshold"])]
            if len(sel):
                gp = geometry_probe(self.opt, sel, delay, f["fb_winsize"], f["fb_poly_n"], f["fb_poly_sigma"],
                                    f["lane_weights"], f["lane_alphas_ratio"], thr)
                print("\n=== 信号が出ない打鍵のフロー所在 (geometry_probe) ===")
                print(gp.to_string())
                print(gp["verdict"].value_counts().to_string())
                gp.to_csv("log_geometry_probe.csv")

        # Blocked予測ログ出力
        df_blocked = pd.DataFrame(blocked_preds)
        df_blocked.to_csv("log_blocked_preds.csv", index=False)
        
        # メインログ出力
        df_res.to_csv("log_main_evaluation.csv", index=False)

        # 混同行列出力 (CSVのみ、printはしない)
        cm = generate_confusion_matrix(df_res)
        cm.to_csv("log_confusion_matrix.csv")

        # アブレーションテスト実行 (CSV用のDataFrame取得のみ、printはしない)
        df_ablation = self._run_ablations(valid_preds)
        
        # ★ コンソールには基本情報のみ、テキストファイルにはすべて出力
        summarize(df_res, len(self.gt_list), ablation_df=df_ablation, output_txt="評価結果.txt")

    def _run_sim(self, p_dict):
        f = p_dict["flow"]
        return self.opt.simulate_detection(
            winsize=f["fb_winsize"], poly_n=f["fb_poly_n"], poly_sigma=f["fb_poly_sigma"], flow_thresh=f["flow_thresh"],
            cd_same_lane=p_dict.get("cd_same_lane", 0), cd_same_hand=p_dict.get("cd_same_hand", 0), 
            cd_other_hand=p_dict.get("cd_other_hand", 0), hard_gap=p_dict.get("hard_gap", 1), 
            lane_weights=f["lane_weights"], lane_alphas_ratio=f["lane_alphas_ratio"], echo_ratio=p_dict.get("echo_ratio", 0), k_median=p_dict.get("k_median", 0))

    def _run_ablations(self, baseline_preds):
        results = []
        
        base_score = core.align_and_evaluate(self.gt_list, baseline_preds, self.ignored_list)
        results.append({"Condition": "1. Baseline (現状)", "Col CER": f"{base_score:.2%}"})
        
        p_no_cd = self.p.copy()
        p_no_cd.update({"cd_same_lane": 0, "cd_same_hand": 0, "cd_other_hand": 0, "hard_gap": 0, "echo_ratio": 0.0})
        preds_no_cd = [p for p in self._run_sim(p_no_cd) if not p.get("is_blocked", False)]
        score_no_cd = core.align_and_evaluate(self.gt_list, preds_no_cd, self.ignored_list)
        results.append({"Condition": "2. No Cooldowns (連打制限なし)", "Col CER": f"{score_no_cd:.2%}"})
        
        score_no_ign = core.align_and_evaluate(self.gt_list, baseline_preds, [])
        results.append({"Condition": "3. Exclude Ignore_Keys (Space等無視)", "Col CER": f"{score_no_ign:.2%}"})
        
        oracle_preds = []
        for p in baseline_preds:
            closest_gt = min(self.gt_list, key=lambda g: abs(g["frame"] - p["frame"]))
            if abs(closest_gt["frame"] - p["frame"]) <= 5:
                gt_lanes = core.TOLERANT_LANE_MAP.get(closest_gt["key"], [10 - p["lane"]])
                oracle_preds.append({"frame": p["frame"], "lane": 10 - gt_lanes[0], "is_blocked": False})
            else:
                oracle_preds.append(p)
        score_oracle = core.align_and_evaluate(self.gt_list, oracle_preds, self.ignored_list)
        results.append({"Condition": "4. Oracle Lanes (レーン完全正解)", "Col CER": f"{score_oracle:.2%}"})

        return pd.DataFrame(results)

if __name__ == "__main__":
    evaluator = FlowEvaluator("999")
    evaluator.evaluate()


# In[4]:


import sys
import shutil
import subprocess
from pathlib import Path

# 出力先の新しいフォルダ名
output_dir = Path("py_files")
output_dir.mkdir(exist_ok=True)

# 1. 変換前に「元からある .py ファイル」のリストを取得
original_py_files = list(Path(".").glob("*.py"))

# 実行中のスクリプトパス（Notebook等では None になる）
current_script = Path(__file__).resolve() if "__file__" in globals() else None

# 2. .ipynb ファイルを新しいフォルダ（output_dir）内に直接 .py として変換出力
for ipynb_file in Path(".").glob("*.ipynb"):
    subprocess.run([
        sys.executable, "-m", "nbconvert", "--to", "script",
        str(ipynb_file),
        "--output-dir", str(output_dir)
    ])

# 3. 元からあった .py ファイルを新しいフォルダへコピー（元の場所に残る）
for py_file in original_py_files:
    # 実行中のスクリプト自体は除外してコピー
    if current_script is None or py_file.resolve() != current_script:
        shutil.copy2(py_file, output_dir / py_file.name)

