#!/usr/bin/env python
# coding: utf-8

# In[1]:


# evaluate_patched.py と同じフォルダで実行。 動画は再読込しない (数十秒〜数分)。
# 実パイプライン(クロップ経由の通常経路)のまま lane10 の ROI と閾値倍率を格子評価し、前後半CVで安定性を確認する。
import core, evaluate_patched as ev, roi_grid as G

E = ev.FlowEvaluator("999")
res = G.real_grid(E.opt, core, E.p, lane=10,
                  tops=(0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4),      # roi_sweep で top=0.2 が格子の端で最良 → さらに小さい側も見る
                  bots=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8),             # クロップ(0.84)の内側のみ
                  mults=(0.8, 0.9, 1.0, 1.15, 1.3))
res["grid"].to_csv("log_roi_grid.csv", index=False)

