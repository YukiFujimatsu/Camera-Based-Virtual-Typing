"""見逃し(Del)の検死ツール。
Stage 1 (acts だけで動く)  : classify_misses / gap_table / plot_strips
Stage 2 (動画のフレームが要る): geometry_probe  ― 『信号なし』の打鍵でフローがどこへ逃げているか
Stage 0 (数行・即実行)      : roi_report        ― ROI がクロップ(max_alpha)に切られていないか

evaluate.py への組み込み例は末尾の docstring 参照。
"""
import math
import numpy as np
import pandas as pd

SCREEN_LEFT = list(range(0, 6))
SCREEN_RIGHT = list(range(6, 11))


def _same_hand(sl):
    return SCREEN_LEFT if sl <= 5 else SCREEN_RIGHT


def _peak_mask_1d(a):
    """core.run_detect_loop と同じ局所最大の定義 (a>=prev & a>next)。しきい値は別に掛ける。"""
    prev = np.r_[0.0, a[:-1]]
    nxt = np.r_[a[1:], 0.0]
    return (a >= prev) & (a > nxt)


def _fisher_two_sided(a, b, c, d):
    n = a + b + c + d
    r1, c1 = a + b, a + c
    pr = lambda x: comb_(c1, x) * comb_(n - c1, r1 - x) / comb_(n, r1)
    p0 = pr(a)
    return float(sum(pr(x) for x in range(max(0, r1 - (n - c1)), min(r1, c1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def comb_(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def _hand_of_row(r):
    gl = r["GroundTruth_Lanes"]
    if not isinstance(gl, list) or len(gl) == 0:
        return None
    return 10 - gl[0] <= 5          # True: 画面左手(=物理右手)


def _prev_same_hand(df_res, row_idx, r):
    """同じ手で直前に打たれた GT (Ignored は手が不定なので除く) までのフレーム差とキー。"""
    h = _hand_of_row(r)
    if h is None:
        return 999, "-"
    hist = df_res[df_res["Status"].isin(["Correct", "Substitution", "Deletion"]) & (df_res["GT_Frame"] < r["GT_Frame"])]
    best_f, best_k = None, "-"
    for _, q in hist.iterrows():
        if _hand_of_row(q) == h and (best_f is None or q["GT_Frame"] > best_f):
            best_f, best_k = q["GT_Frame"], q["GT_Key"]
    return (int(r["GT_Frame"] - best_f), best_k) if best_f is not None else (999, "-")


# ----------------------------------------------------------------------------------------------
# Stage 1
# ----------------------------------------------------------------------------------------------
def classify_misses(acts, df_res, delay, thresh, win=3, flat_ratio=0.25, excluded=(0,)):
    """Deletion 行を原因別に分類する(同じ手のレーンだけを競合相手として見る)。
    cls:
      blocked:<why>            検出ピークはあったが floor/cooldown/lane_loser で落とされた (Block_Why が必要)
      flat                     GTレーンの ±win 窓の最大が flat_ratio×thresh 未満 = 信号が(ほぼ)出ていない
      sub_threshold            flat_ratio×thresh 以上 thresh 未満 = 信号はあるが閾値未満
      peak_exists_unmatched    thresh を超える局所最大が窓内にあるのに対応づかなかった (1つのピークを2打鍵で奪い合い / タイミングずれ)
      above_thr_no_local_max   thresh を超えるが局所最大でない (前の指の裾に埋もれた肩/台地)
    ratio = own_max/thresh, rival_ratio = 同じ手の他レーン最大/own_max (>1 なら他の指の方が強い)
    戻り値の index は df_res と同じ。 df_res["Del_Reason"] = out["cls"].reindex(df_res.index).fillna("") で戻せる。
    """
    N = acts.shape[0]
    rows = {}
    for idx, r in df_res[df_res["Status"] == "Deletion"].iterrows():
        gl = r["GroundTruth_Lanes"]
        if not isinstance(gl, list) or not gl:
            continue
        sls = [10 - l for l in gl]
        p = int(r["GT_Frame"]) - delay
        lo, hi = max(0, p - win), min(N, p + win + 1)
        gap, pk = _prev_same_hand(df_res, idx, r)
        base = dict(GT_Frame=int(r["GT_Frame"]), GT_Key=r["GT_Key"], gap_prev_same_hand=gap, prev_key=pk)
        if hi <= lo:
            rows[idx] = dict(base, cls="out_of_range", lane_used=sls[0], own_max=0.0, ratio=0.0, rival_lane=-1, rival_ratio=0.0)
            continue
        seg = acts[lo:hi, sls]
        k = int(np.argmax(seg.max(axis=0)))
        sl = sls[k]
        own = acts[:, sl].astype(float)
        own_max = float(own[lo:hi].max())
        riv = [l for l in _same_hand(sl) if l != sl and l not in excluded]
        if riv:
            rm = acts[lo:hi, riv].max(axis=0)
            rival_lane, rival_max = riv[int(np.argmax(rm))], float(rm.max())
        else:
            rival_lane, rival_max = -1, 0.0
        has_peak = bool(((_peak_mask_1d(own) & (own > thresh))[lo:hi]).any())
        why = r.get("Block_Why", "") if hasattr(r, "get") else ""
        if isinstance(why, str) and why:
            cls = f"blocked:{why}"
        elif own_max < flat_ratio * thresh:
            cls = "flat"
        elif own_max < thresh:
            cls = "sub_threshold"
        elif has_peak:
            cls = "peak_exists_unmatched"
        else:
            cls = "above_thr_no_local_max"
        rows[idx] = dict(base, cls=cls, lane_used=sl, own_max=round(own_max, 1), ratio=round(own_max / thresh, 2),
                         rival_lane=rival_lane, rival_ratio=round(rival_max / max(own_max, 1e-9), 2) if own_max > 0 else np.inf)
    cols = ["GT_Frame", "GT_Key", "gap_prev_same_hand", "prev_key", "cls", "lane_used", "own_max", "ratio", "rival_lane", "rival_ratio"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols) if rows else pd.DataFrame(columns=cols)


def summarize_misses(miss, title="見逃し(Del)の検死"):
    if miss.empty:
        print(f"=== {title}: Deletion なし ===")
        return
    print(f"\n=== {title} ===")
    print(pd.crosstab(miss["cls"], miss["GT_Key"], margins=True).to_string())
    near = miss["gap_prev_same_hand"] <= 8
    print(f"\n直前8F以内に同じ手の別キー: {int(near.sum())}/{len(miss)} 件 "
          f"(prev_key={miss.loc[near, 'prev_key'].tolist()})")
    print("===")


def gap_table(df_res, key, near=8):
    """『直前に同じ手のキーがあると見逃しやすいか』。指定キーの全打鍵(Correct/Sub/Del)を near 以内か否かで集計し Fisher 検定。"""
    sub = df_res[(df_res["GT_Key"] == key) & df_res["Status"].isin(["Correct", "Substitution", "Deletion"])]
    gaps = [_prev_same_hand(df_res, i, r)[0] for i, r in sub.iterrows()]
    t = pd.DataFrame(dict(near=[g <= near for g in gaps], dele=(sub["Status"] == "Deletion").values))
    tab = pd.crosstab(t["near"].map({True: f"gap<={near}F", False: f"gap>{near}F"}), t["dele"].map({True: "Del", False: "検出(Correct/Sub)"}))
    for c in ("Del", "検出(Correct/Sub)"):
        if c not in tab.columns:
            tab[c] = 0
    a = int(t[(t.near) & (t.dele)].shape[0]); b = int(t[(t.near) & (~t.dele)].shape[0])
    c = int(t[(~t.near) & (t.dele)].shape[0]); d = int(t[(~t.near) & (~t.dele)].shape[0])
    p = _fisher_two_sided(a, b, c, d) if (a + b) and (c + d) else float("nan")
    return tab, p


def plot_strips(acts, df_res, delay, thresh, key, path, half=12, max_panels=24):
    """key の全打鍵について、GTレーン(太線)・同じ手の他レーン(細線)・閾値・GT時刻を並べた PNG。
    Del(赤)が『平ら』『閾値未満の小山』『前の指の裾』『他の指に負け』のどれに見えるかを目視する。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sub = df_res[(df_res["GT_Key"] == key) & df_res["Status"].isin(["Correct", "Substitution", "Deletion"])]
    sub = sub.assign(_rk=sub["Status"].map({"Deletion": 0, "Substitution": 1, "Correct": 2})).sort_values(["_rk", "GT_Frame"]).head(max_panels)
    n = len(sub)
    if n == 0:
        return None
    cols = 4
    rows_ = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(4.0 * cols, 2.3 * rows_), squeeze=False)
    colr = {"Deletion": "tab:red", "Substitution": "tab:orange", "Correct": "tab:green"}
    N = acts.shape[0]
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), sub.iterrows()):
        ax.axis("on")
        sl = 10 - r["GroundTruth_Lanes"][0]
        p = int(r["GT_Frame"]) - delay
        xs = np.arange(max(0, p - half), min(N, p + half + 1))
        for l in _same_hand(sl):
            if l != sl and l != 0:
                ax.plot(xs - p, acts[xs, l], lw=0.8, color="0.7")
        ax.plot(xs - p, acts[xs, sl], lw=2.0, color=colr[r["Status"]])
        ax.axhline(thresh, color="k", ls="--", lw=0.8)
        ax.axvline(0, color="b", lw=0.8)
        ax.set_title(f"{r['Status'][:3]} f={int(r['GT_Frame'])} lane{sl}", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle(f"key '{key}': thick=GT lane, gray=other lanes of same hand, dashed=thresh, blue=GT time", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------
# Stage 0: ROI がクロップに切られていないか
# ----------------------------------------------------------------------------------------------
def roi_report(eng, lane_alphas_ratio):
    """Optuna が出した top/bottom (key_pitch 倍) が、実際に読み込んだクロップ(anchor±max_alpha)に収まっているか。
    収まっていないと top/bottom の探索は『効かない次元』になる。"""
    pitch = eng.key_pitch
    top_avail = eng.anchor_y - eng.base_y_min
    bot_avail = eng.base_y_max - eng.anchor_y
    rows = []
    for j, a in enumerate(lane_alphas_ratio):
        t, b = int(a["top"] * pitch), int(a["bottom"] * pitch)
        rows.append(dict(lane=j, top_req_px=t, top_avail_px=top_avail, top_clipped=t > top_avail,
                         bot_req_px=b, bot_avail_px=bot_avail, bot_clipped=b > bot_avail,
                         eff_top_ratio=round(min(t, top_avail) / pitch, 2), eff_bot_ratio=round(min(b, bot_avail) / pitch, 2)))
    df = pd.DataFrame(rows)
    print(f"[ROI report] key_pitch={pitch:.1f}px  max_alpha={eng.max_alpha}px  "
          f"→ アンカー上 {top_avail}px = {top_avail / pitch:.2f}ピッチ, 下 {bot_avail}px = {bot_avail / pitch:.2f}ピッチ しか読み込んでいない")
    return df


# ----------------------------------------------------------------------------------------------
# Stage 2
# ----------------------------------------------------------------------------------------------
def geometry_probe(eng, miss, delay, winsize, poly_n, poly_sigma, lane_weights, lane_alphas_ratio, thresh,
                   win=2, margin_pitch=0.75):
    """miss(classify_misses の戻り値の一部)の打鍵ごとに、生フローを再計算して『質量』を領域別に測る。
    単位は acts と同じ(sum/sqrt(n)×正規化後の重み) なので thresh と直接比べられる。
      roi          : 現在の検出領域 (acts を再現するはず)
      above/below  : 同じ列で ROI の上/下 1ピッチ
      col_all      : 同じ列・読み込み済みの全行
      left/right_m : 同じ行で左右に margin_pitch ピッチはみ出した帯 (lane10 の右は『どのレーンにも属さない領域』)
      roi_noskin   : 肌色マスクを外した ROI
    verdict: 最大の領域を『何が起きているか』に翻訳する。
    """
    import cv2
    pitch = eng.key_pitch
    cutoff = max(1.0, 0.05 * pitch)
    w = np.array(lane_weights, float)
    w = w / w.mean() if w.mean() > 0 else w
    H, W = eng.frames[0].shape[:2]
    lb = eng.lane_boundaries
    out = []
    for idx, r in miss.iterrows():
        j = int(r["lane_used"])
        p = int(r["GT_Frame"]) - delay
        a_top, a_bot = int(lane_alphas_ratio[j]["top"] * pitch), int(lane_alphas_ratio[j]["bottom"] * pitch)
        r0 = max(0, eng.anchor_y - a_top - eng.base_y_min)
        r1 = min(H, eng.anchor_y + a_bot - eng.base_y_min)
        xs, xe = lb[j], lb[j + 1]
        m, pp = int(margin_pitch * pitch), int(pitch)
        regs = {"roi": (r0, r1, xs, xe),
                "above": (max(0, r0 - pp), r0, xs, xe), "below": (r1, min(H, r1 + pp), xs, xe),
                "col_all": (0, H, xs, xe),
                "left_m": (r0, r1, max(0, xs - m), xs), "right_m": (r0, r1, xe, min(W, xe + m))}
        best = {k: 0.0 for k in list(regs) + ["roi_noskin"]}
        for i in range(max(0, p - win), min(len(eng.frames) - 1, p + win + 1)):
            fy = cv2.calcOpticalFlowFarneback(eng.frames[i], eng.frames[i + 1], None, 0.5, 3, winsize, 3, poly_n, poly_sigma, 0)[..., 1]
            fy = np.where(fy < cutoff, 0, fy)
            fm = np.where(eng.skin_masks[i + 1] > 0, fy, 0)

            def mass(a, ya, yb, xa, xb):
                if yb <= ya or xb <= xa:
                    return 0.0
                blk = a[ya:yb, xa:xb]
                n = int((blk > 0).sum())
                return float(blk.sum() / math.sqrt(n) * w[j]) if n > 0 else 0.0
            for k, g in regs.items():
                best[k] = max(best[k], mass(fm, *g))
            best["roi_noskin"] = max(best["roi_noskin"], mass(fy, *regs["roi"]))
        roi = best["roi"]
        cand = {"flow_above_roi": best["above"], "flow_below_roi": best["below"],
                "flow_right_of_lane" if j == 10 else "flow_leaks_right": best["right_m"],
                "flow_left_of_lane" if j == 1 else "flow_leaks_left": best["left_m"],
                "skin_mask_loss": best["roi_noskin"] if best["roi_noskin"] > 2 * max(roi, 1e-9) else 0.0}
        top_k = max(cand, key=cand.get)
        if roi >= 0.5 * thresh:
            verdict = "roi_has_signal"
        elif cand[top_k] >= 0.5 * thresh and cand[top_k] >= 2 * max(roi, 1e-9):
            verdict = top_k
        elif best["col_all"] >= 0.5 * thresh and best["col_all"] >= 2 * max(roi, 1e-9):
            verdict = "flow_elsewhere_in_column"
        else:
            verdict = "no_flow_anywhere"
        out.append(dict(index=idx, GT_Frame=int(r["GT_Frame"]), GT_Key=r["GT_Key"], lane=j,
                        **{k: round(v, 1) for k, v in best.items()}, thresh=round(thresh, 1), verdict=verdict))
    return pd.DataFrame(out).set_index("index") if out else pd.DataFrame()


"""
--- evaluate.py への組み込み (analyze_deletion_reasons の呼び出し2か所を置き換え) ---------------------
from autopsy import classify_misses, summarize_misses, gap_table, plot_strips, roi_report, geometry_probe
...
        if hasattr(self.opt, "last_acts"):
            thr = self.opt.last_flow_thresh
            miss = classify_misses(self.opt.last_acts, df_res, delay, thr)
            df_res["Del_Reason"] = miss["cls"].reindex(df_res.index).fillna("")
            summarize_misses(miss); miss.to_csv("log_miss_autopsy.csv")
            tab, pval = gap_table(df_res, "a"); print(tab, f"\nFisher p={pval:.3f}")
            plot_strips(self.opt.last_acts, df_res, delay, thr, "a", "autopsy_a.png")
            print(roi_report(self.opt, self.p["flow"]["lane_alphas_ratio"]).to_string())
            f = self.p["flow"]
            gp = geometry_probe(self.opt, miss[miss["cls"].isin(["flat", "sub_threshold"])], delay, f["fb_winsize"],
                                f["fb_poly_n"], f["fb_poly_sigma"], f["lane_weights"], f["lane_alphas_ratio"], thr)
            print(gp.to_string()); gp.to_csv("log_geometry_probe.csv")
(これは _run_ablations より前に置くこと。_run_ablations は opt.last_* を上書きするため)
"""
