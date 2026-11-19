"""diag_tools_v3: 'a' 18件の分類(A-E)を受けた、次の3実験用ツール。 依存: numpy, pandas (+ sweep だけ core)
  1) sweep_lane_threshold_halves : 小指レーンの閾値ゲイン掃引。全体 + 前半/後半の成績を出す  (対象: D 6件)
  2) lane_rank_table / summarize_lane_rank : 『正解レーンが同手の何位か』と競り具合を出す   (対象: B 3件, C 3件)
  3) landmark_finger_check : MediaPipe の指先y速度で『どの指が打ったか』を当てられるか事前検証 (対象: E 5件)
前提: acts は run_detect_loop に渡す最終値 (N,11) 内部レーン。内部レーン = 10 - 物理レーン。
"""
import ast
import numpy as np
import pandas as pd

KEYS = ["a", "s", "d", "f", "g", "h", "j", "k", "l", ";", "↵"]
LEFT_PHYS, RIGHT_PHYS = [0, 1, 2, 3, 4], [5, 6, 7, 8, 9]          # 物理レーン→手 (10 は除外レーン)
LEFT_KEYS = set("qwertasdfgzxcvb")


def _lanes(df):
    if len(df) and isinstance(df["GroundTruth_Lanes"].iloc[0], str):
        df = df.copy(); df["GroundTruth_Lanes"] = df["GroundTruth_Lanes"].apply(ast.literal_eval)
    return df


# ---------------------------------------------------------------- 1) 閾値掃引 (全体 + 前半/後半)
def sweep_lane_threshold_halves(acts, df_res, delay, params, thr, lane_phys, gains):
    """lane_phys のレーンだけ閾値を gain 倍にして再検出→DPアライメント。評価区間を GT フレーム中央値で前半/後半に割り、
    それぞれの件数ベース CER も出す(採用条件: 全体で改善 かつ 前半・後半の両方で悪化しない)。
    前提: core.run_detect_loop が閾値ベクトル対応済み。"""
    import core
    df_res = _lanes(df_res); ev = df_res[df_res.GT_Frame >= 0]
    gt_list = [dict(frame=int(r.GT_Frame), key=r.GT_Key) for _, r in ev[ev.Status.isin(["Correct", "Substitution", "Deletion"])].iterrows()]
    ign_list = [dict(frame=int(r.GT_Frame), key=r.GT_Key) for _, r in ev[ev.Status == "Ignored"].iterrows()]
    es, ee = int(ev.GT_Frame.min()), int(ev.GT_Frame.max()); split = float(np.median([g["frame"] for g in gt_list]))
    n_all = len(gt_list); n1 = sum(g["frame"] < split for g in gt_list); n2 = n_all - n1
    out = []
    for g in gains:
        tv = np.full(11, float(thr)); tv[10 - lane_phys] *= g
        raw = core.run_detect_loop(acts, tv, params["cd_same_lane"], params["cd_same_hand"], params["cd_other_hand"],
                                   params["echo_ratio"], params["hard_gap"], excluded=core.EXCLUDED_LANES,
                                   start=max(0, es - 17), end=min(ee + 1, len(acts)))
        preds = sorted([dict(frame=rp["i"] + delay, lane=rp["lane"], is_blocked=False) for rp in raw
                        if not rp["blocked"] and rp["i"] + delay >= es - core.EVAL_MARGIN], key=lambda p: p["frame"])
        _, rows = core.align_and_evaluate(gt_list, preds, ign_list, return_alignment=True)
        d = pd.DataFrame(rows); err = d[d.Status.isin(["Substitution", "Deletion", "Insertion"])].copy()
        err["ref"] = np.where(err.GT_Frame >= 0, err.GT_Frame, err.Pred_Frame)
        k = d[d.GT_Key == KEYS[lane_phys]]
        out.append(dict(gain=g, thr_lane=round(tv[10 - lane_phys]),
                        Sub=int((d.Status == "Substitution").sum()), Del=int((d.Status == "Deletion").sum()), Ins=int((d.Status == "Insertion").sum()),
                        CER_all=round(len(err) / n_all * 100, 2), CER_h1=round((err.ref < split).sum() / max(n1, 1) * 100, 2),
                        CER_h2=round((err.ref >= split).sum() / max(n2, 1) * 100, 2),
                        key_correct=int((k.Status == "Correct").sum()), key_n=int(k.Status.isin(["Correct", "Substitution", "Deletion"]).sum())))
    return pd.DataFrame(out)


def check_baseline(sweep_df, sub=13, dele=22, ins=22):
    """gain=1.0 の行が 評価結果.txt と一致するか(再現性)。一致しなければ acts_log.npz の acts/delay が最終値ではない"""
    r = sweep_df[np.isclose(sweep_df.gain, 1.0)].iloc[0]
    ok = (r.Sub, r.Del, r.Ins) == (sub, dele, ins)
    print(("OK 再現" if ok else "NG 不一致") + f": Sub{int(r.Sub)}/Del{int(r.Del)}/Ins{int(r.Ins)} (期待 {sub}/{dele}/{ins})"); return ok


# ---------------------------------------------------------------- 2) 正解レーンの順位と競り具合
def lane_rank_table(acts, df_res, delay, half=1):
    """Correct/Substitution の各イベントについて、予測フレーム±half の窓で同手の各レーンの強さを出し、
    『正解レーン(許容レーンの最大)が何位か』『正解値/勝者値』を返す。順位1=現在の argmax 方式で正解。"""
    df_res = _lanes(df_res); rows = []
    for _, r in df_res[df_res.Status.isin(["Correct", "Substitution"])].iterrows():
        hand = LEFT_PHYS if r.GT_Key in LEFT_KEYS else RIGHT_PHYS
        i = int(r.Pred_Frame) - delay; w = acts[max(0, i - half): i + half + 1]
        if not len(w): continue
        v = {p: float(w[:, 10 - p].max()) for p in hand}
        legal = [p for p in r.GroundTruth_Lanes if p in v]
        if not legal: continue
        gv = max(v[p] for p in legal); win = max(v, key=v.get)
        rank = 1 + sum(v[p] > gv for p in hand if p not in legal)
        rows.append(dict(frame=int(r.GT_Frame), key=r.GT_Key, status=r.Status, rank=rank, gt_val=round(gv), winner=KEYS[win],
                         winner_val=round(v[win]), margin=round(gv / max(v[win], 1e-9), 2)))
    return pd.DataFrame(rows)


def summarize_lane_rank(t, close=0.7):
    print(f"top-1 正解率 {(t['rank'] == 1).mean():.1%} / top-2 {(t['rank'] <= 2).mean():.1%} / top-3 {(t['rank'] <= 3).mean():.1%}  (n={len(t)})")
    s = t.groupby("key")["rank"].agg(n="count", top1=lambda x: (x == 1).mean(), top2=lambda x: (x <= 2).mean()).round(2)
    print(s.sort_values("n", ascending=False).head(12).to_string())
    c = t[(t["rank"] == 2) & (t.margin >= close)]
    print(f"\n競り負け(順位2 かつ 正解値/勝者値>={close}): {len(c)}件 → 候補2つ出力で救える上限"); print(c.to_string(index=False))


# ---------------------------------------------------------------- 3) ランドマークで『どの指が打ったか』
# build_dataset.extract_raw_features の並び: [pos|vel|acc の 21*9=189 次元] + [y_drop 5, dy_drop 5, y_acc_tips 5]
# 指 k=0..4 (親,人差,中,薬,小) の dy_drop(指先y速度 - MCP y速度) = 194+k。正規化済み(z-score, ±5 clip)
EXPECT_L = {**{k: 4 for k in "qaz"}, **{k: 3 for k in "wsx"}, **{k: 2 for k in "edc"}, **{k: 1 for k in "rtfgvb"}}
EXPECT_R = {**{k: 1 for k in "yuhjnm"}, **{k: 2 for k in "ik,"}, **{k: 3 for k in "ol."}, **{k: 4 for k in "p;/"}}
FINGER = ["thumb", "index", "middle", "ring", "pinky"]


def landmark_finger_check(X_all, df_res, hand, lo=-8, hi=2, ch0=194, bg_guard=10):
    """X_all: (N,204) その手の特徴量 (物理左手=画面右=X_all_R / 物理右手=X_all_L)。hand='L' or 'R' (物理)。
    各打鍵の窓 [f+lo, f+hi] での dy_drop 最大値から、期待指(タッチタイピング)が何位かを出す。
    あわせて小指チャネルについて『a の打鍵窓 vs 打鍵から遠い窓』の AUC を出す。"""
    df_res = _lanes(df_res); X = np.asarray(X_all); exp = EXPECT_L if hand == "L" else EXPECT_R
    ev = df_res[df_res.GT_Frame >= 0]; frames = ev.GT_Frame.astype(int).to_numpy()
    rows = []
    for _, r in ev[ev.Status.isin(["Correct", "Substitution", "Deletion"]) & ev.GT_Key.isin(list(exp))].iterrows():
        f = int(r.GT_Frame); w = X[max(0, f + lo): f + hi + 1, ch0: ch0 + 5]
        if not len(w): continue
        v = w.max(axis=0); fingers = [1, 2, 3, 4]; e = exp[r.GT_Key]
        rank = 1 + sum(v[k] > v[e] for k in fingers if k != e)
        rows.append(dict(frame=f, key=r.GT_Key, status=r.Status, expected=FINGER[e], argmax=FINGER[max(fingers, key=lambda k: v[k])],
                         exp_val=round(float(v[e]), 2), rank=rank))
    t = pd.DataFrame(rows)
    print("期待指が1位:", f"{(t['rank'] == 1).mean():.1%}", " 2位以内:", f"{(t['rank'] <= 2).mean():.1%}", f"(n={len(t)})")
    print(t.groupby("key")["rank"].agg(n="count", top1=lambda x: (x == 1).mean()).round(2).sort_values("n", ascending=False).head(10).to_string())
    if hand == "L" and "a" in set(t.key):
        pk = ch0 + 4; a = t[t.key == "a"]
        near = np.zeros(len(X), bool)
        for f in frames: near[max(0, f + lo - bg_guard): f + hi + bg_guard + 1] = True
        starts = np.flatnonzero(~near[: len(X) - (hi - lo)])[::(hi - lo + 1)]
        bg = np.array([X[s: s + hi - lo + 1, pk].max() for s in starts]) if len(starts) else np.array([])
        pos = a.exp_val.to_numpy()
        auc = float((pos[:, None] > bg[None, :]).mean() + .5 * (pos[:, None] == bg[None, :]).mean()) if len(bg) else np.nan
        print(f"\n小指チャネル(dy_drop): 'a' {len(a)}件 の窓最大値 中央値={np.median(pos):.2f} / 背景窓 {len(bg)}個 の中央値={np.median(bg) if len(bg) else np.nan:.2f} / AUC={auc:.3f}")
        print("'a' のうち Del/Sub だった打鍵:"); print(a[a.status != "Correct"].to_string(index=False))
    return t
