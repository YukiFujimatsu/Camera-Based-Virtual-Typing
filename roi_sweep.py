"""あるレーン(既定: 画面レーン10 = 小指 'a')の信号が『ROI/クロップの設計で取りこぼされているか』を、
クロップ(max_alpha)の外まで含めて調べる実験ツール。

 1. 動画を直接ストリーム読みして、そのレーンの列だけ『全行』の行プロファイル(累積和)を作る (メモリ増なし・max_alpha 不要)
 2. ROI (top, bottom) を格子で振り、各 ROI の act について
      recall@FP≤k : 『評価区間内の偽ピークを k 本以下に抑える閾値』での GT 検出率   (閾値に依らず ROI を公平に比べる指標)
 3. 上位候補を『実パイプライン(simulate_detection + align_and_evaluate)』で Sub/Del/Ins に換算して確認
 4. 同じ実パイプラインで『現 ROI のままレーン閾値だけ下げる』場合 (lane_thresh_mult) も測る
使い方は末尾の docstring。 core_patched.py (lane_thresh_mult / acts_override) が必要。
"""
import math
import numpy as np
import pandas as pd
import cv2
from diagnostics import _local_max_mask


# ------------------------------------------------------------------ 動画 → 全行の行プロファイル
def read_frames(video_path, f_lo, f_hi):
    """f_lo..f_hi (両端含む) のフレームを (index, BGR) で返す。 先頭は grab() で読み飛ばす。"""
    cap = cv2.VideoCapture(video_path)
    try:
        i = 0
        while i < f_lo:
            if not cap.grab():
                return
            i += 1
        while i <= f_hi:
            ok, fr = cap.read()
            if not ok:
                return
            yield i, fr
            i += 1
    finally:
        cap.release()


def build_lane_rowprofile(frame_iter, n_flow, x0_lane, x1_lane, lower_skin, upper_skin,
                          winsize, poly_n, poly_sigma, cutoff, pad_px):
    """core.get_or_build_profiles と同じ処理(Farneback → y流れ → cutoff → 肌色マスク)を、
    クロップせず全行で行い、レーン列 [x0_lane, x1_lane) だけ行方向の累積和 (S1, C1: n_flow x (H+1)) にする。
    index i は『フレーム i → i+1 のフロー』 (core の acts と同じ添字)。 読み込んでいない i は 0。
    フロー計算は『レーン ± pad_px 列』の帯だけで行う (速度のため。 pad は 1 ピッチ以上を推奨)。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    S1 = C1 = None
    prev_gray, prev_i = None, None
    for i, bgr in frame_iter:
        H, W = bgr.shape[:2]
        xs0, xs1 = max(0, x0_lane - pad_px), min(W, x1_lane + pad_px)
        a, b = x0_lane - xs0, x1_lane - xs0
        slab = bgr[:, xs0:xs1]
        gray = cv2.cvtColor(slab, cv2.COLOR_BGR2GRAY)
        mask = cv2.inRange(cv2.cvtColor(slab, cv2.COLOR_BGR2HSV), lower_skin, upper_skin)
        mask = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), kernel, iterations=1)
        if S1 is None:
            S1 = np.zeros((n_flow, H + 1), np.float32)
            C1 = np.zeros((n_flow, H + 1), np.float32)
        if prev_gray is not None and 0 <= prev_i < n_flow:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, winsize, 3, poly_n, poly_sigma, 0)
            fy = flow[..., 1]
            fy[fy < cutoff] = 0
            fm = np.where(mask > 0, fy, 0).astype(np.float32)
            cm = (fm > 0).astype(np.float32)
            S1[prev_i, 1:] = np.cumsum(fm[:, a:b].sum(axis=1))
            C1[prev_i, 1:] = np.cumsum(cm[:, a:b].sum(axis=1))
        prev_gray, prev_i = gray, i
    return S1, C1


def act_from_rowprofile(S1, C1, y0, y1, w):
    """core._compute_lane_acts_fast と同じ式 (sum / sqrt(n) × 正規化重み)。 y は絶対行 [y0, y1)。"""
    H1 = S1.shape[1]
    y0, y1 = int(max(0, y0)), int(min(H1 - 1, y1))
    if y1 <= y0:
        return np.zeros(S1.shape[0], np.float32)
    s = S1[:, y1] - S1[:, y0]
    n = C1[:, y1] - C1[:, y0]
    return np.where(n > 0, s / np.sqrt(np.maximum(n, 1)) * w, 0).astype(np.float32)


def eng_effective_roi(eng, alpha):
    """エンジンが実際に使う絶対行 [y0, y1) (クロップに切られた後の値)。"""
    pitch = eng.key_pitch
    y0 = max(eng.base_y_min, eng.anchor_y - int(alpha["top"] * pitch))
    y1 = min(eng.base_y_max, eng.anchor_y + int(alpha["bottom"] * pitch))
    return y0, y1


# ------------------------------------------------------------------ 指標
def lane_pos_idle(col, gt_list, ignored_list, delay, lane_map, lane, eval_range, win=3, lane_margin=4, ign_margin=3):
    """pos : 当該レーンの GT 打鍵ごとの ±win 窓の最大値 (許容レーンの先頭が当該レーンのキー)。
    idle: 評価区間内の局所最大のうち、『当該レーンで打たれた打鍵(許容レーンを含む) ±lane_margin』と『無視キー ±ign_margin』の外にあるもの。
          他のキーの打鍵中に出る共動も偽ピークとして数える (連打区間でも陰性が残り、実パイプラインで Ins になる動きに近い)。"""
    N = len(col)
    phys_lane = 10 - lane
    pos, near = [], np.zeros(N, bool)
    for g in gt_list:
        phys = lane_map.get(g["key"], [])
        if phys_lane in phys:
            f = g["frame"] - delay
            near[max(0, f - lane_margin): min(N, f + lane_margin + 1)] = True
        if phys and phys[0] == phys_lane:
            p = g["frame"] - delay
            lo, hi = max(0, p - win), min(N, p + win + 1)
            pos.append(float(col[lo:hi].max()) if hi > lo else 0.0)
    for g in ignored_list:
        f = g["frame"] - delay
        near[max(0, f - ign_margin): min(N, f + ign_margin + 1)] = True
    near[:max(0, eval_range[0])] = True
    near[min(N, eval_range[1]):] = True
    lm = _local_max_mask(col[:, None])[:, 0]
    return np.asarray(pos), col[lm & ~near]


def thr_for_budget(idle, k):
    """『この値より厳密に大きい偽ピーク』が k 本以下になる最小の閾値 (検出ループの acts > thresh と同じ向き)。"""
    idle = np.sort(np.asarray(idle))[::-1]
    return float(idle[k]) if k < len(idle) else 0.0


def recall_at_budget(pos, idle, k):
    thr = thr_for_budget(idle, k)
    return float((pos > thr).mean()) if len(pos) else float("nan"), thr


# ------------------------------------------------------------------ ROI 格子探索
def sweep_roi(S1, C1, anchor_y, pitch, w, gt_list, ignored_list, delay, lane_map, lane, eval_range,
              tops=(0.2, 0.4, 0.6, 0.84, 1.2, 1.6, 2.0, 2.4, 3.0), bots=(0.1, 0.26, 0.4, 0.6, 0.84, 1.2, 1.5),
              budgets=(1, 2, 4)):
    H = S1.shape[1] - 1
    rows = []
    for T in tops:
        for B in bots:
            y0, y1 = max(0, anchor_y - int(T * pitch)), min(H, anchor_y + int(B * pitch))
            col = act_from_rowprofile(S1, C1, y0, y1, w)
            pos, idle = lane_pos_idle(col, gt_list, ignored_list, delay, lane_map, lane, eval_range)
            r = dict(top=T, bottom=B, rows=y1 - y0, n_pos=len(pos))
            for k in budgets:
                rc, thr = recall_at_budget(pos, idle, k)
                r[f"recall@FP<={k}"] = round(rc, 3)
                r[f"thr@FP<={k}"] = round(thr, 1)
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 実パイプライン
def sim_kwargs(p):
    f = p["flow"]
    return dict(winsize=f["fb_winsize"], poly_n=f["fb_poly_n"], poly_sigma=f["fb_poly_sigma"], flow_thresh=f["flow_thresh"],
                cd_same_lane=p.get("cd_same_lane", 0), cd_same_hand=p.get("cd_same_hand", 0), cd_other_hand=p.get("cd_other_hand", 0),
                hard_gap=p.get("hard_gap", 1), lane_weights=f["lane_weights"], lane_alphas_ratio=f["lane_alphas_ratio"],
                echo_ratio=p.get("echo_ratio", 0), k_median=p.get("k_median", 0))


def score_preds(eng, core, preds, lane):
    valid = [q for q in preds if not q.get("is_blocked", False)]
    score, rows = core.align_and_evaluate(eng.gt_list, valid, eng.ignored_list, return_alignment=True)
    n = max(len(eng.gt_list), 1)
    st = pd.Series([r["Status"] for r in rows]).value_counts()
    sub, dele, ins = int(st.get("Substitution", 0)), int(st.get("Deletion", 0)), int(st.get("Insertion", 0))
    lane_keys = {g["key"] for g in eng.gt_list if core.TOLERANT_LANE_MAP.get(g["key"]) and 10 - core.TOLERANT_LANE_MAP[g["key"]][0] == lane}
    return dict(Sub=sub, Del=dele, Ins=ins, CER_count=round((sub + dele + ins) / n * 100, 2), CER_dp=round(score * 100, 2),
                Del_lane=sum(1 for r in rows if r["Status"] == "Deletion" and r["GT_Key"] in lane_keys),
                Ins_lane=sum(1 for r in rows if r["Status"] == "Insertion" and 10 - r["Predicted_Lane"] == lane))


def lane_mult_sweep(eng, core, p, lane=10, mults=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5), acts_override=None, thr_global=None):
    """現 ROI(または acts_override)のまま、レーン閾値だけを mult 倍して実パイプラインで評価する。"""
    kw = sim_kwargs(p)
    if thr_global is not None:
        kw["flow_thresh"] = thr_global
    out = []
    for m in mults:
        vec = np.ones(11)
        vec[lane] = m
        preds = eng.simulate_detection(**kw, lane_thresh_mult=vec, acts_override=acts_override)
        out.append(dict(mult=m, **score_preds(eng, core, preds, lane)))
    return pd.DataFrame(out)


def run_experiment(eng, core, p, lane=10, tops=(0.2, 0.4, 0.6, 0.84, 1.2, 1.6, 2.0, 2.4, 3.0),
                   bots=(0.1, 0.26, 0.4, 0.6, 0.84, 1.2, 1.5), fp_ref=2, budgets=(1, 2, 4), topn=3,
                   pad_ratio=1.0, frame_source=None, verbose=True, cache_path=None):
    f = p["flow"]
    kw = sim_kwargs(p)
    eng.simulate_detection(**kw)
    delay, thr0 = eng.last_delay, eng.last_flow_thresh
    S, C = eng.get_or_build_profiles(f["fb_winsize"], f["fb_poly_n"], f["fb_poly_sigma"])
    base = eng._compute_lane_acts_fast(S, C, f["lane_weights"], f["lane_alphas_ratio"])      # k_median 適用前
    N = base.shape[0]
    w = np.array(f["lane_weights"], float)
    w = (w / w.mean())[lane]
    lane_map = core.TOLERANT_LANE_MAP
    eval_range = (max(0, eng.eval_start - 17), min(eng.eval_end + 1, N))

    # 1) 全行の行プロファイル
    x0, x1 = eng.lane_boundaries[lane], eng.lane_boundaries[lane + 1]
    f_lo, f_hi = max(0, eng.eval_start - 22), min(N - 1, eng.eval_end + 3)
    import os
    key = np.array([N, lane, x0, x1, f_lo, f_hi, f["fb_winsize"], f["fb_poly_n"], int(round(f["fb_poly_sigma"] * 1000)), int(pad_ratio * eng.key_pitch)])
    if cache_path and os.path.exists(cache_path) and np.array_equal(np.load(cache_path)["key"], key):
        z = np.load(cache_path)
        S1, C1 = z["S1"], z["C1"]                                   # 動画の再読込(数分)を省く。 パラメータが変わっていればキャッシュは使わない
        if verbose: print(f"[キャッシュ] {cache_path} から行プロファイルを読み込み")
    else:
        src = frame_source(f_lo, f_hi + 1) if frame_source else read_frames(eng.video_path, f_lo, f_hi + 1)
        S1, C1 = build_lane_rowprofile(src, N, x0, x1, eng.lower_skin, eng.upper_skin, f["fb_winsize"], f["fb_poly_n"],
                                       f["fb_poly_sigma"], max(1.0, 0.05 * eng.key_pitch), int(pad_ratio * eng.key_pitch))
        if cache_path: np.savez_compressed(cache_path, S1=S1, C1=C1, key=key)

    # 2) 再現性チェック: 現 ROI を全行プロファイルで測り直した act が、エンジンの act と合うか
    y0c, y1c = eng_effective_roi(eng, f["lane_alphas_ratio"][lane])
    col_cur = act_from_rowprofile(S1, C1, y0c, y1c, w)
    sel = np.zeros(N, bool)
    sel[eval_range[0]:eval_range[1]] = True
    sel &= base[:, lane] > 0.3 * thr0
    rel = float(np.median(np.abs(col_cur[sel] - base[sel, lane]) / base[sel, lane])) if sel.any() else float("nan")
    repro = dict(median_rel_err=round(rel, 3), n=int(sel.sum()), roi_rows=(int(y0c), int(y1c)))
    if verbose:
        print(f"[再現性] 現ROI(絶対行 {y0c}..{y1c}) を全行プロファイルで測り直した act と、エンジンの act の中央相対誤差 = {rel:.1%} (n={int(sel.sum())})"
              + ("  ← 15% 超: 帯の端/クロップ端の影響が大きい。結果は目安として読む" if rel > 0.15 else ""))

    # 3) ROI 格子探索
    pitch = eng.key_pitch
    tab = sweep_roi(S1, C1, eng.anchor_y, pitch, w, eng.gt_list, eng.ignored_list, delay, lane_map, lane, eval_range, tops, bots, budgets)
    pos0, idle0 = lane_pos_idle(base[:, lane], eng.gt_list, eng.ignored_list, delay, lane_map, lane, eval_range)
    ref = {f"recall@FP<={k}": round(recall_at_budget(pos0, idle0, k)[0], 3) for k in budgets}
    key = f"recall@FP<={fp_ref}"
    tab["area"] = tab["top"] + tab["bottom"]
    best = tab.sort_values([key] + [f"recall@FP<={k}" for k in budgets if k != fp_ref] + ["area"],
                           ascending=[False] + [False] * (len(budgets) - 1) + [True]).head(max(topn, 8))
    if verbose:
        print(f"\n[現在の ROI] top={f['lane_alphas_ratio'][lane]['top']:.2f}/bottom={f['lane_alphas_ratio'][lane]['bottom']:.2f} (要求) → "
              f"クロップ後の実効 {(eng.anchor_y - y0c) / pitch:.2f}/{(y1c - eng.anchor_y) / pitch:.2f} ピッチ  n_pos={len(pos0)}  "
              + "  ".join(f"{k}={v}" for k, v in ref.items()))
        print(f"[評価区間内の偽ピーク(現ROI; このレーンの打鍵の近く以外の局所最大)] 本数={len(idle0)}  上位5本の高さ={np.sort(idle0)[::-1][:5].round(0).tolist()}  (global thr={thr0:.0f})")
        print(f"\n=== ROI 探索 上位 (recall@FP<={fp_ref} 順。 n_pos が小さいので ±1〜2件は誤差) ===")
        print(best.drop(columns="area").to_string(index=False))
        pv = tab.pivot(index="top", columns="bottom", values=key)
        print(f"\n=== {key} (行=top ピッチ, 列=bottom ピッチ) ===")
        print(pv.to_string())

    # 4) 実パイプライン: 現ROI / 上位ROI(+FP予算の閾値)
    e2e = []
    base_sc = score_preds(eng, core, eng.simulate_detection(**kw), lane)
    e2e.append(dict(label="現状 (ROI/閾値とも従来)", top=np.nan, bottom=np.nan, mult=1.0, **base_sc))
    cands = [("現ROI + FP予算閾値", None, None)] + [(f"ROI#{i + 1}", r.top, r.bottom) for i, r in enumerate(best.head(topn).itertuples())]
    for label, T, B in cands:
        if T is None:
            col, thr_k = base[:, lane], recall_at_budget(pos0, idle0, fp_ref)[1]
            ov = None
        else:
            col = act_from_rowprofile(S1, C1, max(0, eng.anchor_y - int(T * pitch)), min(S1.shape[1] - 1, eng.anchor_y + int(B * pitch)), w)
            pos, idle = lane_pos_idle(col, eng.gt_list, eng.ignored_list, delay, lane_map, lane, eval_range)
            thr_k = thr_for_budget(idle, fp_ref)
            ov = base.copy()
            ov[:, lane] = col
        vec = np.ones(11)
        vec[lane] = max(thr_k * (1 + 1e-5), 1e-6) / thr0      # 同値の山が丸めで閾値を超えないよう微小マージン
        sc = score_preds(eng, core, eng.simulate_detection(**kw, lane_thresh_mult=vec, acts_override=ov), lane)
        e2e.append(dict(label=label, top=T if T is not None else np.nan, bottom=B if B is not None else np.nan, mult=round(float(vec[lane]), 3), **sc))
    e2e = pd.DataFrame(e2e)
    mult = lane_mult_sweep(eng, core, p, lane)
    if verbose:
        print(f"\n=== 実パイプライン評価 (レーン{lane}の閾値 = 『偽ピーク≤{fp_ref}本』の閾値。 全て評価と同じ195件での in-sample) ===")
        print(e2e.to_string(index=False))
        print(f"\n=== 現ROIのまま レーン{lane}の閾値だけを mult 倍 (実パイプライン) ===")
        print(mult.to_string(index=False))
    return dict(sweep=tab, best=best, e2e=e2e, mult=mult, repro=repro, delay=delay, S1=S1, C1=C1)


def repro_table(eng, core, p, S1, C1, lane=10, rois=((0.84, 0.26), (0.6, 0.4), (0.4, 0.4), (0.3, 0.5), (0.2, 0.6))):
    """『全行プロファイルで測った act』と『エンジン(クロップ経由)の act』のずれを、ROI ごとに出す。
    ずれが ROI のクロップ端からの距離(margin_*_px)と共に小さくなる → クロップ境界(Farneback の端の影響)が原因。
    端から離れても大きいまま → 帯の切り出し(pad)や前処理の差が原因 (この場合 roi_sweep の絶対値は目安)。"""
    import copy
    f = p["flow"]
    kw = sim_kwargs(p)
    eng.simulate_detection(**kw)
    thr0 = eng.last_flow_thresh
    S, C = eng.get_or_build_profiles(f["fb_winsize"], f["fb_poly_n"], f["fb_poly_sigma"])
    N = S.shape[0]
    w = np.array(f["lane_weights"], float)
    w = (w / w.mean())[lane]
    rng_ = np.zeros(N, bool)
    rng_[max(0, eng.eval_start - 17): min(eng.eval_end + 1, N)] = True
    rows = []
    for T, B in rois:
        al = copy.deepcopy(f["lane_alphas_ratio"])
        al[lane] = dict(top=T, bottom=B)
        base = eng._compute_lane_acts_fast(S, C, f["lane_weights"], al)[:, lane]
        y0, y1 = eng_effective_roi(eng, al[lane])
        col = act_from_rowprofile(S1, C1, y0, y1, w)
        sel = rng_ & ((base > 0.3 * thr0) | (col > 0.3 * thr0))
        if sel.sum() < 3:
            rows.append(dict(top=T, bottom=B, margin_top_px=int(y0 - eng.base_y_min), margin_bot_px=int(eng.base_y_max - y1), rel_err_median=np.nan, corr=np.nan, n=int(sel.sum())))
            continue
        a, b = base[sel], col[sel]
        rows.append(dict(top=T, bottom=B, margin_top_px=int(y0 - eng.base_y_min), margin_bot_px=int(eng.base_y_max - y1),
                         rel_err_median=round(float(np.median(np.abs(a - b) / np.maximum(np.maximum(a, b), 1e-9))), 3),
                         corr=(round(float(np.corrcoef(a, b)[0, 1]), 3) if a.std() > 0 and b.std() > 0 else np.nan), n=int(sel.sum())))
    return pd.DataFrame(rows)


"""
使い方 (evaluate を 1 回走らせた後でも、単独でも可。 core_patched.py を core.py として置く / diagnostics は v2):
    import core, evaluate_patched as ev, roi_sweep as R
    E = ev.FlowEvaluator("999")
    res = R.run_experiment(E.opt, core, E.p, lane=10)          # 'a' = 画面レーン10
    res["sweep"].to_csv("log_roi_sweep.csv"); res["e2e"].to_csv("log_roi_e2e.csv"); res["mult"].to_csv("log_lane_mult.csv")
    # 再現性 43.6% の原因切り分け (cache_path を渡せば動画の再読込は不要):
    print(R.repro_table(E.opt, core, E.p, res["S1"], res["C1"], lane=10).to_string(index=False))
"""
