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
