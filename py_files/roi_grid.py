"""実パイプライン(クロップ経由の通常経路)のまま、あるレーンの ROI (top, bottom) とレーン閾値倍率を格子で評価する。
 - 動画は再読込しない (get_or_build_profiles のキャッシュを使う)。 core_patched.py の lane_thresh_mult が必要。
 - 各セルの誤り(Sub+Del+Ins)を『前半/後半』に分けて数え、片方で選んだセルをもう片方で検証する(前後半CV)。
 - 1 セルだけ突出していても採用しない: 近傍 3x3 の平均誤りが最小の『安定した領域』も出す。
"""
import copy
import numpy as np
import pandas as pd
from roi_sweep import sim_kwargs


def score_halves(eng, core, preds, lane, mid):
    valid = [q for q in preds if not q.get("is_blocked", False)]
    score, rows = core.align_and_evaluate(eng.gt_list, valid, eng.ignored_list, return_alignment=True)
    lane_keys = {g["key"] for g in eng.gt_list
                 if core.TOLERANT_LANE_MAP.get(g["key"]) and 10 - core.TOLERANT_LANE_MAP[g["key"]][0] == lane}
    c = dict(Sub=0, Del=0, Ins=0, errA=0, errB=0, Del_lane=0, Ins_lane=0)
    for r in rows:
        st = r["Status"]
        if st == "Substitution": k, fr = "Sub", r["GT_Frame"]
        elif st == "Deletion":   k, fr = "Del", r["GT_Frame"]
        elif st == "Insertion":  k, fr = "Ins", r["Pred_Frame"]
        else: continue
        c[k] += 1
        c["errA" if fr <= mid else "errB"] += 1
        if st == "Deletion" and r["GT_Key"] in lane_keys: c["Del_lane"] += 1
        if st == "Insertion" and 10 - r["Predicted_Lane"] == lane: c["Ins_lane"] += 1
    n = max(len(eng.gt_list), 1)
    c["err"] = c["Sub"] + c["Del"] + c["Ins"]
    c["CER_count"] = round(c["err"] / n * 100, 2)
    c["CER_dp"] = round(score * 100, 2)
    return c


def real_grid(eng, core, p, lane=10, tops=(0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4), bots=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
              mults=(0.8, 0.9, 1.0, 1.15, 1.3), verbose=True):
    """p は変更しない。 戻り値 dict: grid (全セル), base (現行セル), picks (推奨), smoothed (近傍平均が最小のセル)"""
    kw0 = sim_kwargs(p)
    mid = float(np.median([g["frame"] for g in eng.gt_list]))
    n_a = sum(1 for g in eng.gt_list if g["frame"] <= mid)
    cur = p["flow"]["lane_alphas_ratio"][lane]

    def run(T, B, m):
        al = copy.deepcopy(p["flow"]["lane_alphas_ratio"])
        al[lane] = dict(top=T, bottom=B)
        vec = np.ones(11); vec[lane] = m
        preds = eng.simulate_detection(**dict(kw0, lane_alphas_ratio=al), lane_thresh_mult=vec)
        return score_halves(eng, core, preds, lane, mid)

    base = dict(top=cur["top"], bottom=cur["bottom"], mult=1.0, **run(cur["top"], cur["bottom"], 1.0))
    rows = [dict(top=T, bottom=B, mult=m, **run(T, B, m)) for T in tops for B in bots for m in mults]
    g = pd.DataFrame(rows)

    # 近傍 3x3 (同じ mult 内) の平均誤り = 『1 セルだけの偶然』を避けた安定度
    ti, bi = {t: i for i, t in enumerate(tops)}, {b: i for i, b in enumerate(bots)}
    sm = []
    for r in g.itertuples():
        nb = g[(g.mult == r.mult) & (abs(g.top.map(ti) - ti[r.top]) <= 1) & (abs(g.bottom.map(bi) - bi[r.bottom]) <= 1)]
        sm.append(float(nb.err.mean()))
    g["err_smooth"] = np.round(sm, 2)

    best = g.sort_values(["err", "err_smooth"]).iloc[0]
    smooth = g.sort_values(["err_smooth", "err"]).iloc[0]
    pickA = g.sort_values(["errA", "err_smooth"]).iloc[0]       # 前半で選ぶ → 後半で検証
    pickB = g.sort_values(["errB", "err_smooth"]).iloc[0]       # 後半で選ぶ → 前半で検証
    cell = lambda r: (float(r.top), float(r.bottom), float(r.mult))
    cv = dict(A_to_B=dict(cell=cell(pickA), base_errB=int(base["errB"]), cell_errB=int(pickA.errB)),
              B_to_A=dict(cell=cell(pickB), base_errA=int(base["errA"]), cell_errA=int(pickB.errA)))
    heldout_gain = int(base["errB"] - pickA.errB) + int(base["errA"] - pickB.errA)
    if verbose:
        print(f"[基準] 現行 lane{lane} ROI top={cur['top']:.3f}/bottom={cur['bottom']:.3f} mult=1.0: 誤り {base['err']} "
              f"(Sub {base['Sub']}/Del {base['Del']}/Ins {base['Ins']}; 前半 {base['errA']}, 後半 {base['errB']}; 前半GT {n_a}件)  CER_count {base['CER_count']}%")
        piv = g[g.mult == 1.0].pivot(index="top", columns="bottom", values="err")
        print(f"\n=== 誤り件数 Sub+Del+Ins (mult=1.0, 行=top ピッチ, 列=bottom ピッチ) ===\n{piv.to_string()}")
        mm = g.groupby("mult").err.min()
        print(f"\n=== mult ごとの最小誤り (ROI は最良) ===\n{mm.to_string()}")
        show = ["top", "bottom", "mult", "Sub", "Del", "Ins", "err", "errA", "errB", "err_smooth", "Del_lane", "Ins_lane", "CER_count", "CER_dp"]
        print("\n=== 上位 8 セル (誤り件数順) ===")
        print(g.sort_values(["err", "err_smooth"]).head(8)[show].to_string(index=False))
        print("\n=== 近傍平均が最小の安定領域 ===")
        print(g.loc[[smooth.name], show].to_string(index=False))
        print(f"\n=== 前後半CV ===\n 前半で選択 {cv['A_to_B']['cell']} → 後半の誤り {cv['A_to_B']['base_errB']} → {cv['A_to_B']['cell_errB']}"
              f"\n 後半で選択 {cv['B_to_A']['cell']} → 前半の誤り {cv['B_to_A']['base_errA']} → {cv['B_to_A']['cell_errA']}"
              f"\n 検証側の改善の合計 = {heldout_gain} 件 (正なら、選んだセルは見ていない半分でも改善)")
        T, B, M = float(smooth.top), float(smooth.bottom), float(smooth.mult)
        print(f"\n--- 採用する場合 (安定領域のセル) ---\n BEST_PARAMS['flow']['lane_alphas_ratio'][{lane}] = {{'top': {T}, 'bottom': {B}}}   # lane0 も同じ値にしておく(除外レーンなので影響なし)"
              + (f"\n lane_thresh_mult[{lane}] = {M}   # 1.0 と誤りが同程度なら 1.0 を採用 (閾値は Stage 2 の weight で再調整される)" if M != 1.0 else ""))
    return dict(grid=g, base=base, best=best, smooth=smooth, cv=cv, heldout_gain=heldout_gain)
