"""診断ツール: acts ヒートマップ(物理レーン表示) / Deletion の閾値マージン / レーン別 信号-ノイズ分離度
前提: acts は core.py の内部レーン (N,11)。内部レーン l = 10 - 物理レーン。 acts[i] は動画フレーム i+delay に対応。
df_res は evaluate.py の alignments から作った DataFrame (GroundTruth_Lanes は list のまま)。
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

KEYS = ["a", "s", "d", "f", "g", "h", "j", "k", "l", ";", "↵"]          # 物理レーン 0..10
STATUS_COLOR = {"Correct": "lime", "Substitution": "orange", "Deletion": "red"}


def plot_acts_heatmap(acts, df_res, df_blocked, thr, delay, f0, f1, out="heatmap.png"):
    """動画フレーム f0..f1 を、物理レーン(行0='a')・動画フレーム座標(=GT/Pred と同じ軸)で描く。
    枠: GT の許容レーン全体(緑=Correct, 橙=Sub, 赤=Del)/ 白丸: 採用された予測 / シアンx: ブロックされた予測 / シアン線: 閾値"""
    A = acts[f0 - delay: f1 - delay, ::-1].T                    # (11, T) 行 = 物理レーン
    fig, ax = plt.subplots(figsize=(18, 5.5))
    mesh = ax.pcolormesh(np.arange(f0, f1 + 1) - .5, np.arange(12) - .5, A, cmap="hot",
                         vmin=0, vmax=max(1.5 * thr, float(A.max())))
    if (A > thr).any():
        ax.contour(np.arange(f0, f1), np.arange(11), A, levels=[thr], colors="cyan", linewidths=.8)
    g = df_res[df_res.Status.isin(STATUS_COLOR) & df_res.GT_Frame.between(f0, f1 - 1)]
    for _, r in g.iterrows():
        lo, hi = min(r.GroundTruth_Lanes), max(r.GroundTruth_Lanes)
        ax.add_patch(Rectangle((r.GT_Frame - .5, lo - .5), 1, hi - lo + 1, fill=False, ec=STATUS_COLOR[r.Status], lw=2))
        ax.text(r.GT_Frame, hi + .55, r.GT_Key, color=STATUS_COLOR[r.Status], ha="center", va="bottom", fontsize=9)
    p = df_res[df_res.Status.isin(["Correct", "Substitution", "Insertion"]) & df_res.Pred_Frame.between(f0, f1 - 1)]
    ax.scatter(p.Pred_Frame, p.Predicted_Lane, s=80, facecolors="none", edgecolors="white", linewidths=1.5)
    for _, r in p[p.Status == "Insertion"].iterrows():
        ax.text(r.Pred_Frame, r.Predicted_Lane - .6, "INS", color="magenta", ha="center", va="top", fontsize=8)
    if df_blocked is not None and len(df_blocked):
        b = df_blocked[df_blocked.frame.between(f0, f1 - 1)]
        ax.scatter(b.frame, 10 - b.lane, marker="x", c="cyan", s=55)
    ax.set_yticks(range(11)); ax.set_yticklabels([f"{i}:{k}" for i, k in enumerate(KEYS)])
    ax.set_ylim(10.5, -0.5)                                       # 'a' を上に
    ax.set_xlabel("video frame (= acts index + delay)"); ax.set_ylabel("physical lane")
    ax.set_title(f"acts heatmap  frames {f0}-{f1}  delay={delay}F  thr={thr:.1f}")
    fig.colorbar(mesh, ax=ax, label="acts"); fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def _event_times(df_res, delay):
    """全イベント(Ignored 含む)の acts 時刻。隣接イベントの山を自分のものと取り違えないために使う"""
    return np.unique(df_res[df_res.GT_Frame >= 0].GT_Frame.astype(int).to_numpy() - delay)


def _own_slice(acts, t, times, win):
    """時刻 t ±win のうち、『他のどのイベントより t に近い』フレームだけを返す (直前キーの山の裾を除外)"""
    prev = times[times < t].max() if (times < t).any() else -10**9
    nxt = times[times > t].min() if (times > t).any() else 10**9
    lo = max(0, t - win, (t + prev) // 2 + 1)
    hi = min(len(acts) - 1, t + win, -((-(t + nxt)) // 2) - 1)
    return acts[lo: hi + 1] if hi >= lo else acts[:0]


def deletion_margin_table(df_res, acts, thr, delay, win=2):
    """各 Deletion について『許容レーンでの最大 acts ÷ 閾値』を出す。<0.7: 信号が無い / 0.7-1: 閾値直下 / >=1: 抑制ロジック由来"""
    rows, times = [], _event_times(df_res, delay)
    for _, r in df_res[df_res.Status == "Deletion"].iterrows():
        t = int(r.GT_Frame) - delay
        seg = _own_slice(acts, t, times, win)
        if seg.size == 0: continue
        own_l = [10 - p for p in r.GroundTruth_Lanes]
        own = float(seg[:, own_l].max()) if len(seg) and own_l else 0.0
        oth = float(np.delete(seg, own_l, axis=1).max()) if len(seg) else 0.0
        rows.append(dict(key=r.GT_Key, frame=int(r.GT_Frame), own_peak=round(own), other_peak=round(oth),
                         ratio_to_thr=round(own / thr, 2), own_is_top=own >= oth))
    d = pd.DataFrame(rows)
    if len(d):
        d["bin"] = pd.cut(d.ratio_to_thr, [-1, .5, .7, 1.0, 99], labels=["<0.5", "0.5-0.7", "0.7-1.0", ">=1.0(suppressed)"])
    return d


def _auc(pos, neg):                                                # Mann-Whitney AUC (sklearn 不要)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return float((pos[:, None] > neg[None, :]).mean() + .5 * (pos[:, None] == neg[None, :]).mean())


def lane_separability(acts, df_res, delay, lo, hi, guard=4):
    """物理レーンごとに『打鍵イベントのピーク』vs『イベントから guard フレーム以上離れた局所極大(=ノイズ)』を比較。
    lo, hi: 評価区間(動画フレーム)。AUC<0.9 のレーンは、閾値調整ではなく特徴量側の改善が必要。"""
    ev, times = df_res[df_res.GT_Frame >= 0], _event_times(df_res, delay)
    near = np.zeros(len(acts), bool)
    for f in ev.GT_Frame.astype(int): near[max(0, f - delay - guard): f - delay + guard + 1] = True
    inside = np.zeros(len(acts), bool); inside[max(0, lo - delay): hi - delay + 1] = True
    prev = np.vstack([np.zeros((1, 11)), acts[:-1]]); nxt = np.vstack([acts[1:], np.zeros((1, 11))])
    locmax = (acts >= prev) & (acts > nxt)
    gt = ev[ev.Status.isin(STATUS_COLOR)]
    out = []
    for p in range(11):
        l = 10 - p
        sig = []
        for _, r in gt.iterrows():
            if p not in r.GroundTruth_Lanes: continue
            seg = _own_slice(acts, int(r.GT_Frame) - delay, times, 2)
            if seg.size: sig.append(float(seg[:, l].max()))
        noise = acts[locmax[:, l] & inside & ~near, l]
        noise = noise[noise > 0]
        out.append(dict(phys_lane=p, key=KEYS[p], n_events=len(sig),
                        sig_p10=np.percentile(sig, 10) if sig else np.nan, sig_med=np.median(sig) if sig else np.nan,
                        noise_p99=np.percentile(noise, 99) if len(noise) else np.nan, n_noise_peaks=len(noise),
                        auc=_auc(sig, noise)))
    return pd.DataFrame(out).round(2)


# =====================================================================
# v2 追加分 (評価結果を受けて追加)
# =====================================================================
def _blocked_match(row, df_blocked, win=3):
    """Del 行の近傍(±win F)に、許容レーン一致のブロック予測があれば最も近いものを返す"""
    if df_blocked is None or not len(df_blocked): return None
    b = df_blocked[((df_blocked.frame - row.GT_Frame).abs() <= win) & ((10 - df_blocked.lane).isin(row.GroundTruth_Lanes))]
    return None if b.empty else b.iloc[(b.frame - row.GT_Frame).abs().argmin()]


def classify_deletions(df_res, acts, thr, delay, df_blocked, win=2):
    """Del を原因別に分類する(隣接キーの山は除外した窓で測る)。
    Blocked:<why>  : 許容レーンの予測がクールダウン/hard_gap に止められた
    Contested      : 本命ピークは閾値以上なのに、同手の別の予測が勝った(同フレーム・近接2キー等)
    NearThr/Weak/NoSignal : 本命ピーク/閾値 が 0.7-1.0 / 0.5-0.7 / <0.5"""
    times, rows = _event_times(df_res, delay), []
    for idx, r in df_res[df_res.Status == "Deletion"].iterrows():
        seg = _own_slice(acts, int(r.GT_Frame) - delay, times, win)
        own_l = [10 - p for p in r.GroundTruth_Lanes]
        own = float(seg[:, own_l].max()) if seg.size and own_l else 0.0
        rest = np.delete(seg, own_l, axis=1) if seg.size else np.zeros((1, 0))
        oth = float(rest.max()) if rest.size else 0.0
        oth_l = (10 - [l for l in range(11) if l not in own_l][int(rest.max(axis=0).argmax())]) if rest.size else -1
        blk, ratio = _blocked_match(r, df_blocked), own / thr
        if blk is not None:       cat = f"Blocked:{blk.why}"
        elif ratio >= 1.0:        cat = "Contested(同手の別予測が勝った)"
        elif ratio >= 0.7:        cat = "NearThr(0.7-1.0)"
        elif ratio >= 0.5:        cat = "Weak(0.5-0.7)"
        else:                     cat = "NoSignal(<0.5)" + ("+他レーン優勢" if oth > own else "")
        rows.append(dict(idx=idx, key=r.GT_Key, frame=int(r.GT_Frame), own_peak=round(own), ratio=round(ratio, 2),
                         other_peak=round(oth), other_phys_lane=oth_l, blocked=blk is not None, category=cat))
    return pd.DataFrame(rows)


def attach_del_reason(df_res, acts, thr, delay, df_blocked):
    """evaluate.py 用: df_res に Del_Reason(カテゴリ文字列) を書き込み、Blocked の Del は Cooldown_Blocked=True にする"""
    c = classify_deletions(df_res, acts, thr, delay, df_blocked)
    df_res = df_res.copy(); df_res["Del_Reason"] = ""
    for _, r in c.iterrows():
        df_res.loc[r.idx, "Del_Reason"] = r.category
        if r.blocked: df_res.loc[r.idx, "Cooldown_Blocked"] = True
    return df_res


def lane_operating_points(acts, df_res, thr, delay, lo, hi, guard=4):
    """運用閾値での再現率と誤検出候補数を、物理レーンごとに出す (旧 lane_separability の AUC は参考値)。
    - 打鍵イベントは『許容レーンのうち最も強いレーン』に割り当てる (許容2レーンのキーを両レーンに二重計上しない)
    - ノイズ = 評価区間[lo,hi]内で、どのイベントからも guard フレーム以上離れた局所極大
    - noise_ge_thr / noise_ge_0.7thr: そのレーンで閾値(の0.7倍)を超える非打鍵ピークの数 = Ins 予備軍"""
    ev, times = df_res[df_res.GT_Frame >= 0], _event_times(df_res, delay)
    near = np.zeros(len(acts), bool)
    for f in ev.GT_Frame.astype(int): near[max(0, f - delay - guard): f - delay + guard + 1] = True
    inside = np.zeros(len(acts), bool); inside[max(0, lo - delay): hi - delay + 1] = True
    prev = np.vstack([np.zeros((1, 11)), acts[:-1]]); nxt = np.vstack([acts[1:], np.zeros((1, 11))])
    locmax = (acts >= prev) & (acts > nxt)
    own = {p: [] for p in range(11)}
    for _, r in ev[ev.Status.isin(STATUS_COLOR)].iterrows():
        seg = _own_slice(acts, int(r.GT_Frame) - delay, times, 2)
        if not seg.size or not r.GroundTruth_Lanes: continue
        pk = {p: float(seg[:, 10 - p].max()) for p in r.GroundTruth_Lanes}
        best = max(pk, key=pk.get); own[best].append(pk[best])
    out = []
    for p in range(11):
        l, s = 10 - p, np.asarray(own[p])
        nz = acts[locmax[:, l] & inside & ~near, l]
        out.append(dict(phys_lane=p, key=KEYS[p], n_events=len(s),
                        recall_at_thr=(s >= thr).mean() if len(s) else np.nan,
                        recall_at_0p7thr=(s >= .7 * thr).mean() if len(s) else np.nan,
                        sig_median=np.median(s) if len(s) else np.nan,
                        noise_ge_thr=int((nz >= thr).sum()), noise_ge_0p7thr=int((nz >= .7 * thr).sum()),
                        noise_p99=np.percentile(nz[nz > 0], 99) if (nz > 0).any() else np.nan))
    return pd.DataFrame(out).round(2)


def blocked_cooldown_table(acts, df_res, df_blocked, delay, cd=None):
    """cooldown でブロックされた予測を『真の打鍵(=Del と対応)/偽(エコー・波及)』に分け、ブロック原因との関係と
    谷の深さ(同一レーンのみ)を出す。valley_ratio = 直前ピークとのあいだの最小値 / min(両ピーク)。
    真の打鍵の valley_ratio が低く、偽が高ければ『谷で再武装』ルールが成立する。"""
    cd = cd or dict(sl=11, sh=3, oh=4)
    hand = lambda p: "R" if p >= 5 else "L"
    acc = df_res[df_res.Pred_Frame >= 0].sort_values("Pred_Frame")
    dele = df_res[df_res.Status == "Deletion"]
    rows = []
    for _, x in df_blocked[df_blocked.why == "cooldown"].iterrows():
        ph, src = 10 - x.lane, None
        for _, p in acc[(acc.Pred_Frame < x.frame) & (acc.Pred_Frame >= x.frame - 11)].iterrows():
            dt = int(x.frame - p.Pred_Frame)
            rel = "same_lane" if p.Predicted_Lane == ph else ("same_hand" if hand(p.Predicted_Lane) == hand(ph) else "other_hand")
            if {"same_lane": cd["sl"], "same_hand": cd["sh"], "other_hand": cd["oh"]}[rel] - dt == x.cd_left: src = (rel, dt, p)
        true_ev = any(abs(x.frame - r.GT_Frame) <= 3 and ph in r.GroundTruth_Lanes for _, r in dele.iterrows())
        row = dict(frame=int(x.frame), phys_lane=ph, act=round(x.act), cd_left=int(x.cd_left), TRUE_EVENT=true_ev,
                   rel=src[0] if src else "?", dt=src[1] if src else np.nan,
                   amp_ratio=round(x.act / src[2].Act, 2) if src else np.nan, prev_key=src[2].GT_Key if src else None,
                   valley_ratio=np.nan)
        if src and src[0] == "same_lane":
            i0, i1, l = int(src[2].Pred_Frame) - delay, int(x.frame) - delay, 10 - ph
            if i1 - i0 >= 2:
                row["valley_ratio"] = round(float(acts[i0 + 1:i1, l].min() / max(min(acts[i0, l], acts[i1, l]), 1e-9)), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_lane_threshold(acts, df_res, delay, params, thr, lane_phys, gains):
    """指定した物理レーンだけ閾値を gain 倍して検出→DPアライメントをやり直し、Sub/Del/Ins と対象キーの成績を出す。
    gain=1.0 の行が評価結果.txt (Sub/Del/Ins) と一致することを必ず確認すること(再現性チェック)。
    前提: core.run_detect_loop が閾値ベクトルを受け取れるよう修正済みであること。params は core.BEST_PARAMS。"""
    import core
    ev = df_res[df_res.GT_Frame >= 0]
    gt_list = [dict(frame=int(r.GT_Frame), key=r.GT_Key) for _, r in ev[ev.Status.isin(STATUS_COLOR)].iterrows()]
    ign_list = [dict(frame=int(r.GT_Frame), key=r.GT_Key) for _, r in ev[ev.Status == "Ignored"].iterrows()]
    es, ee = int(ev.GT_Frame.min()), int(ev.GT_Frame.max())
    out = []
    for g in gains:
        tv = np.full(11, float(thr)); tv[10 - lane_phys] *= g
        raw = core.run_detect_loop(acts, tv, params["cd_same_lane"], params["cd_same_hand"], params["cd_other_hand"],
                                   params["echo_ratio"], params["hard_gap"], excluded=core.EXCLUDED_LANES,
                                   start=max(0, es - 17), end=min(ee + 1, len(acts)))
        preds = sorted([dict(frame=rp["i"] + delay, lane=rp["lane"], is_blocked=False)
                        for rp in raw if not rp["blocked"] and rp["i"] + delay >= es - core.EVAL_MARGIN], key=lambda p: p["frame"])
        _, rows = core.align_and_evaluate(gt_list, preds, ign_list, return_alignment=True)
        d = pd.DataFrame(rows); n = len(gt_list)
        k = d[d.GT_Key == KEYS[lane_phys]]
        out.append(dict(gain=g, thr_lane=round(tv[10 - lane_phys]), Sub=int((d.Status == "Substitution").sum()),
                        Del=int((d.Status == "Deletion").sum()), Ins=int((d.Status == "Insertion").sum()),
                        CER_count=round(((d.Status.isin(["Substitution", "Deletion", "Insertion"])).sum()) / n * 100, 2),
                        key_correct=int((k.Status == "Correct").sum()), key_n=int(k.Status.isin(["Correct", "Substitution", "Deletion"]).sum())))
    return pd.DataFrame(out)


# ---- CSV から読み直した df (GroundTruth_Lanes が "[0, 1]" という文字列) もそのまま渡せるようにする
import ast as _ast, functools as _ft


def _prep(df):
    if len(df) and "GroundTruth_Lanes" in df.columns and isinstance(df["GroundTruth_Lanes"].iloc[0], str):
        df = df.copy(); df["GroundTruth_Lanes"] = df["GroundTruth_Lanes"].apply(_ast.literal_eval)
    return df


def _with_prep(fn):
    @_ft.wraps(fn)
    def w(*a, **k):
        a = [_prep(x) if isinstance(x, pd.DataFrame) else x for x in a]
        k = {kk: (_prep(x) if isinstance(x, pd.DataFrame) else x) for kk, x in k.items()}
        return fn(*a, **k)
    return w


for _n in ["plot_acts_heatmap", "deletion_margin_table", "lane_separability", "classify_deletions", "attach_del_reason",
           "lane_operating_points", "blocked_cooldown_table", "sweep_lane_threshold"]:
    globals()[_n] = _with_prep(globals()[_n])
