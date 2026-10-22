# evaluate_patched.py と同じフォルダで実行 (core.py は core_patched.py に差し替え、diagnostics.py は v2、autopsy.py / roi_sweep.py を配置)
import core, evaluate_patched as ev, roi_sweep as R

E = ev.FlowEvaluator("999")
res = R.run_experiment(E.opt, core, E.p, lane=10)            # lane=10: 'a' (画面右端の小指)
res["sweep"].to_csv("log_roi_sweep.csv", index=False)
res["e2e"].to_csv("log_roi_e2e.csv", index=False)
res["mult"].to_csv("log_lane_mult.csv", index=False)
