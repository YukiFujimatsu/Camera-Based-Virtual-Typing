"""'a'のような弱いレーンが「閾値の問題」か「信号そのものの問題」かを切り分ける診断。
使い方 (evaluate側):
    acts  = opt.last_acts        # core.simulate_detection で保存(下記パッチ)
    table = lane_detectability(acts, opt.gt_list, opt.last_delay, core.TOLERANT_LANE_MAP,
                               opt.last_flow_thresh, ignored_list=opt.ignored_list)
    print(table.to_string())
"""
import numpy as np
import pandas as pd

def _local_max_mask(a):
    z = np.zeros((1, a.shape[1]), a.dtype)
    return (a >= np.vstack([z, a[:-1]])) & (a > np.vstack([a[1:], z]))

def lane_detectability(acts, gt_list, delay, lane_map, thresh, ignored_list=(), win=3,
                       idle_margin=8, mults=(1.0, 0.85, 0.7, 0.55), eval_range=None, neg_scope="any", lane_margin=4, ign_margin=3):
    """GT打鍵ごとの『正解レーン付近のピーク高さ(陽性)』と、打鍵から離れた時間帯の『局所最大の高さ(陰性)』を
    GTレーン(物理)別に比べる。
      auc          : 陽性が陰性より高い確率(同じ『±win窓の最大値』同士で比較)。≈1なのに recall が低い → 閾値の問題 / ≈0.5〜0.7 → 信号・ROIの問題
      recall@m     : 閾値を m 倍にしたときの陽性の検出率
      idle_fp@m    : そのときの陰性(打鍵と無関係なピーク)の本数
      eval_range   : (lo, hi) 検出ループを実際に回すフレーム範囲 [lo, hi)。 指定すると範囲外(打鍵前後の手の出入りなど)は
                     idle として数えない。 core.simulate_detection は start=max(0,eval_start-17), end=eval_end+1 で回す。
                     (v1 は全フレームを数えていたため、倍率を下げたときの偽ピークを過大に見積もっていた)
      neg_scope    : 'any'  = v1 と同じ (どのキーの打鍵からも idle_margin 以上離れた時刻だけを陰性とする)
                     'lane' = そのレーンで打たれた打鍵(許容レーンを含む)の ±lane_margin と、無視キーの ±ign_margin だけを除外し、
                              『他のキーの打鍵中に出る共動』も陰性(=偽ピーク)に数える。 連打区間では 'any' だと陰性がほぼ残らないので、
                              eval_range を使うときは 'lane' を推奨 (実パイプラインで Ins になる動きに近い)
    """
    N, L = acts.shape
    ev = [g["frame"] - delay for g in gt_list] + [g["frame"] - delay for g in ignored_list]
    near = np.zeros(N, bool)
    for f in ev:
        near[max(0, f - idle_margin): min(N, f + idle_margin + 1)] = True
    if eval_range is not None:
        out_ = np.ones(N, bool)
        out_[max(0, eval_range[0]):min(N, eval_range[1])] = False
        near = near | out_                              # 範囲外は『打鍵の近く』扱い = idle の対象から外す
    lm = _local_max_mask(acts)
    # 陰性の「窓最大」: 陽性と同じ統計量(±win の最大値)を、打鍵と無関係な時間帯の重ならない窓で取る(比較の偏りを避ける)
    idle_centers = [c for c in range(win, N - win, 2 * win + 1) if not near[max(0, c - win): c + win + 1].any()]
    pos = {}
    for g in gt_list:
        phys = lane_map.get(g["key"], [])
        if not phys: continue
        p = g["frame"] - delay
        lo, hi = max(0, p - win), min(N, p + win + 1)
        v = max(acts[lo:hi, 10 - l].max() for l in phys)
        pos.setdefault(phys[0], []).append(v)
    def _near_lane(gl):
        nl = np.zeros(N, bool)
        for g in gt_list:
            ph = lane_map.get(g["key"], [])
            if gl in ph:
                f = g["frame"] - delay
                nl[max(0, f - lane_margin): min(N, f + lane_margin + 1)] = True
        for g in ignored_list:
            f = g["frame"] - delay
            nl[max(0, f - ign_margin): min(N, f + ign_margin + 1)] = True
        if eval_range is not None:
            nl[:max(0, eval_range[0])] = True
            nl[min(N, eval_range[1]):] = True
        return nl

    rows = []
    for gl, vs in sorted(pos.items()):
        s_ = 10 - gl                                   # 画面レーン
        if neg_scope == "lane":
            near_l = _near_lane(gl)
            centers = [c for c in range(win, N - win, 2 * win + 1) if not near_l[max(0, c - win): c + win + 1].any()]
        else:
            near_l, centers = near, idle_centers
        neg_win = np.array([acts[c - win: c + win + 1, s_].max() for c in centers])
        fp_pk = acts[lm[:, s_] & ~near_l, s_]          # 偽ピーク数は『局所最大』で数える(検出器の動作と同じ)
        vs = np.asarray(vs)
        auc = float((vs[:, None] > neg_win[None, :]).mean() + 0.5 * (vs[:, None] == neg_win[None, :]).mean()) if len(neg_win) else np.nan
        row = dict(gt_lane=gl, n=len(vs), auc=round(auc, 3), pos_median=round(float(np.median(vs))),
                   idle_median=round(float(np.median(neg_win))) if len(neg_win) else np.nan, n_neg_windows=len(neg_win))
        for m in mults:
            row[f"recall@{m}"] = round(float((vs >= m * thresh).mean()), 2)
            row[f"idle_fp@{m}"] = int((fp_pk >= m * thresh).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def mark_blocked_dels(df_res, blocked_preds, max_shift=5):
    """Deletion 行に『同じレーンの blocked 予測が±max_shift以内にあったか』と理由(floor/cooldown/lane_loser)を付ける。
    新しい align_and_evaluate は Deletion の Cooldown_Blocked を常に False にするので、これで『CD弾き』を復元する。"""
    df_res = df_res.copy()
    df_res["Block_Why"] = ""
    for idx, r in df_res[df_res["Status"] == "Deletion"].iterrows():
        for b in blocked_preds:
            if abs(b["frame"] - r["GT_Frame"]) <= max_shift and (10 - b["lane"]) in r["GroundTruth_Lanes"]:
                df_res.loc[idx, "Cooldown_Blocked"] = True
                df_res.loc[idx, "Act"] = b.get("act", 0.0)
                df_res.loc[idx, "Block_Why"] = b.get("why", "")
                break
    return df_res
