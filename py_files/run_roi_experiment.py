#!/usr/bin/env python
# coding: utf-8

# In[1]:


# evaluate_patched.py と同じフォルダで実行 (core.py は core_patched.py、diagnostics.py は v2、autopsy.py / roi_sweep.py を配置)
# ※ roi_sweep の結果は目安 (FP予算の指標は実パイプラインとずれる)。 ROI の採用判断は run_roi_grid.py で行う。
import core, evaluate_patched as ev, roi_sweep as R

E = ev.FlowEvaluator("999")
res = R.run_experiment(E.opt, core, E.p, lane=10, cache_path="rowprofile_lane10.npz")   # 2 回目以降は動画を読み直さない
res["sweep"].to_csv("log_roi_sweep.csv", index=False)
res["e2e"].to_csv("log_roi_e2e.csv", index=False)
res["mult"].to_csv("log_lane_mult.csv", index=False)
# 再現性(43.6%)の原因切り分け: margin_*_px が大きい ROI でも rel_err_median が大きければ、クロップ境界ではなく帯の切り出し/前処理の差
rt = R.repro_table(E.opt, core, E.p, res["S1"], res["C1"], lane=10)
print("\n=== 再現性 (全行プロファイル vs エンジンの act) ===\n" + rt.to_string(index=False))
rt.to_csv("log_repro_table.csv", index=False)

