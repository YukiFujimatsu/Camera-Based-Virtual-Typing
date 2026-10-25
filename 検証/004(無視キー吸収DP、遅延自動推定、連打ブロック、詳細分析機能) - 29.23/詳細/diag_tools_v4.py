"""diag_tools_v4: 『オプティカルフロー単体 + 上位候補出力』方針用。 依存: numpy, pandas, core(孤立ルールのパッチ済み)
  1) sweep_isolated_weak : 小指レーンの弱ピークを『同じ手の他レーンが十分小さいときだけ』低閾値で拾う掃引(全体+前半/後半)
  2) tier2_stats         : 採用されなかった候補(ブロック + 閾値未満の山)を後段に渡した場合の 見逃し回収数 と 余計な候補数
前提: acts は run_detect_loop に渡す最終値 (N,11) 内部レーン (= 10 - 物理レーン)。
"""
import ast
import numpy as np
import pandas as pd

KEYS = ["a", "s", "d", "f", "g", "h", "j", "k", "l", ";", "↵"]


def _lanes(df):
    if len(df) and isinstance(df["GroundTruth_Lanes"].iloc[0], str):
        df = df.copy(); df["GroundTruth_Lanes"] = df["GroundTruth_Lanes"].apply(ast.literal_eval)
    return df


def _setup(df_res, eval_range, gt_list, ign_list, margin):
    ev = df_res[df_res.GT_Frame >= 0]
    if gt_list is None:
        gt_list = [dict(frame=int(r.GT_Frame), key=r.GT_Key) for _, r in ev[ev.Status.isin(["Correct", "Substitution", "Deletion"])].iterrows()]
    if ign_list is None:
        ign_list = [dict(frame=int(r.GT_Frame), key=r.GT_Key) for _, r in ev[ev.Status == "Ignored"].iterrows()]
    if eval_range is None:       # 先頭の Insertion が評価範囲外に落ちないよう、予測の最小フレームも考慮する (v3 の不一致の原因)
        pf = df_res[df_res.Pred_Frame >= 0].Pred_Frame
        eval_range = (min(int(ev.GT_Frame.min()), int(pf.min()) + margin), max(int(ev.GT_Frame.max()), int(pf.max())))
    return gt_list, ign_list, eval_range


def sweep_isolated_weak(acts, df_res, delay, params, thr, lane_phys, gains_lo, iso_ratios,
                        eval_range=None, gt_list=None, ign_list=None):
    """lane_phys の閾値を gain 倍(<1)まで下げるが、『同じ手の他レーンの i-1..i+1 の最大 × iso_ratio 以上』のときだけ有効にする。
    gain=1.0 の行 = 現行(ベースライン)。eval_range/gt_list/ign_list は opt.eval_start 等を渡せば完全再現になる。"""
    import core
    df_res = _lanes(df_res); gt_list, ign_list, (es, ee) = _setup(df_res, eval_range, gt_list, ign_list, core.EVAL_MARGIN)
    split = float(np.median([g["frame"] for g in gt_list])); n_all = len(gt_list)
    n1 = sum(g["frame"] < split for g in gt_list); n2 = n_all - n1
    combos = [(1.0, None)] + [(g, r) for g in gains_lo for r in iso_ratios]
    out = []
    for g, rho in combos:
        thr_lo = np.full(11, float(thr)); thr_lo[10 - lane_phys] *= g
        raw = core.run_detect_loop(acts, np.full(11, float(thr)), params["cd_same_lane"], params["cd_same_hand"], params["cd_other_hand"],
                                   params["echo_ratio"], params["hard_gap"], excluded=core.EXCLUDED_LANES,
                                   start=max(0, es - 17), end=min(ee + 1, len(acts)),
                                   thr_lo=None if rho is None else thr_lo, iso_ratio=rho)
        preds = sorted([dict(frame=rp["i"] + delay, lane=rp["lane"], is_blocked=False) for rp in raw
                        if not rp["blocked"] and rp["i"] + delay >= es - core.EVAL_MARGIN], key=lambda p: p["frame"])
        _, rows = core.align_and_evaluate(gt_list, preds, ign_list, return_alignment=True)
        d = pd.DataFrame(rows); err = d[d.Status.isin(["Substitution", "Deletion", "Insertion"])].copy()
        err["ref"] = np.where(err.GT_Frame >= 0, err.GT_Frame, err.Pred_Frame); k = d[d.GT_Key == KEYS[lane_phys]]
        out.append(dict(gain_lo=g, iso=rho, Sub=int((d.Status == "Substitution").sum()), Del=int((d.Status == "Deletion").sum()),
                        Ins=int((d.Status == "Insertion").sum()), errors=len(err), CER_all=round(len(err) / n_all * 100, 2),
                        d_h1=None, d_h2=None, key_correct=int((k.Status == "Correct").sum()),
                        _e1=int((err.ref < split).sum()), _e2=int((err.ref >= split).sum())))
    t = pd.DataFrame(out)
    t["d_h1"] = t._e1 - t._e1.iloc[0]; t["d_h2"] = t._e2 - t._e2.iloc[0]; t["d_err"] = t.errors - t.errors.iloc[0]
    t["adopt"] = (t.d_err <= -3) & (t.d_h1 <= 0) & (t.d_h2 <= 0)       # 採用基準: 3件以上減 かつ 前半・後半とも悪化なし
    t.loc[0, "adopt"] = False
    return t.drop(columns=["_e1", "_e2"])


def check_baseline(t, sub=13, dele=22, ins=22):
    r = t.iloc[0]; ok = (r.Sub, r.Del, r.Ins) == (sub, dele, ins)
    print(("OK 再現" if ok else "NG 不一致") + f": Sub{int(r.Sub)}/Del{int(r.Del)}/Ins{int(r.Ins)} (期待 {sub}/{dele}/{ins})"); return ok


def tier2_stats(acts, df_res, thr, delay, frac=0.5, win=3, lo=None, hi=None):
    """採用されなかった候補 = 『閾値の frac 倍以上の局所極大(ブロックされた予測を含む)』のうち採用予測と重ならないもの。
    これを後段に『低信頼候補』として渡した場合に、Del を何件拾えるか(許容レーン一致, GT±win F)と、候補が何個余計に出るか。"""
    df_res = _lanes(df_res); ev = df_res[df_res.GT_Frame >= 0]
    lo = int(ev.GT_Frame.min()) - 5 if lo is None else lo; hi = int(ev.GT_Frame.max()) + 5 if hi is None else hi
    prev = np.vstack([np.zeros((1, 11)), acts[:-1]]); nxt = np.vstack([acts[1:], np.zeros((1, 11))])
    lm = (acts >= prev) & (acts > nxt) & (acts >= frac * thr); lm[:, 0] = False           # 内部レーン0は除外レーン
    ii, ll = np.nonzero(lm); cand = pd.DataFrame(dict(frame=ii + delay, phys=10 - ll, act=acts[ii, ll]))
    cand = cand[(cand.frame >= lo) & (cand.frame <= hi)]
    acc = df_res[df_res.Pred_Frame >= 0]
    taken = np.zeros(len(cand), bool); cf, cp = cand.frame.to_numpy(), cand.phys.to_numpy()
    for _, a in acc.iterrows(): taken |= (np.abs(cf - a.Pred_Frame) <= 1) & (cp == a.Predicted_Lane)
    t2 = cand[~taken].copy()
    rows = []
    for _, r in df_res[df_res.Status == "Deletion"].iterrows():
        h = t2[((t2.frame - r.GT_Frame).abs() <= win) & t2.phys.isin(r.GroundTruth_Lanes)]
        rows.append(dict(key=r.GT_Key, frame=int(r.GT_Frame), covered=len(h) > 0, best_act=round(float(h.act.max())) if len(h) else 0,
                         ratio=round(float(h.act.max()) / thr, 2) if len(h) else 0.0))
    d = pd.DataFrame(rows); n_gt = int(df_res.Status.isin(["Correct", "Substitution", "Deletion"]).sum())
    print(f"Del {len(d)}件中 {int(d.covered.sum())}件が候補に含まれる / 候補総数(未採用) {len(t2)}個 = GT100打鍵あたり {len(t2) / n_gt * 100:.0f}個 (frac={frac})")
    return d, t2
