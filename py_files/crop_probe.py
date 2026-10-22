"""crop_probe.py — クロップ(max_alpha)が act に与える影響を、実エンジン(クロップ経由の通常経路)で切り分ける。
roi_sweep.py (全行プロファイル) は使わない。 roi_grid.py の結果と矛盾したため、実パイプラインの数字だけを根拠にする。

 Part 1 『境界の影響』 : 同じ絶対行の ROI を、基準クロップ(小)と大きいクロップで測り、act がどれだけ変わるかを見る。
        ROI の族 = interior (どの境界からも離れる) / top_edge (上端に接する) / bottom_edge (下端に接する)。
        edge の族だけが大きくずれるなら、Farneback のクロップ境界が act を歪めている (= 大きいクロップで測り直す価値がある)。
 Part 2 『クロップより上の行』 : 大きいクロップで lane の top だけを伸ばす。 他のレーンは基準クロップと同じ行に固定する。
        top を伸ばして誤り・Del_lane が減るなら、信号は基準クロップの外にある。 減らないなら 'a' はクロップ側の問題ではない。
クロップを変えるたびにエンジンを作り直す (同時に 1 台分のメモリ)。 p は変更しない。
"""
import gc
import copy
import numpy as np
import pandas as pd
from roi_sweep import sim_kwargs
from roi_grid import score_halves

BORDER_DELTA = 0.10     # edge 族の中央相対誤差が interior 族より 0.10 以上大きい → 『境界の影響あり』
MIN_MARGIN_PX = 30      # ROI の端をクロップ端からこれ以上離す
ADOPT_GAIN = 5          # 誤りの減少がこれ以上
ADOPT_HELDOUT = 2       # 前後半CV (見ていない半分での改善の合計) がこれ以上
FAMILIES = ("interior", "top_edge", "bottom_edge")


def clip_alphas(alphas, key_pitch, crop_px):
    """ROI(ピッチ比)を『基準クロップ crop_px の中』に収める。 大きいクロップでも同じ絶対行だけを測らせるため。"""
    lim = (crop_px + 0.5) / key_pitch          # int(lim*pitch) == crop_px になるよう +0.5
    return [dict(top=min(a["top"], lim), bottom=min(a["bottom"], lim)) for a in alphas]


def _compare(a, b, lo, hi, min_n=5):
    """同じレーンの act 列 a, b の食い違い。 そのレーン自身の大きい側(最大値の 30% 以上)のフレームだけで比べる(尺度に依存しない)。"""
    a, b = np.asarray(a[lo:hi], float), np.asarray(b[lo:hi], float)
    if a.size == 0:
        return np.nan, np.nan, 0
    m = np.maximum(a, b)
    if m.max() <= 0:
        return np.nan, np.nan, 0
    sel = m >= 0.3 * m.max()
    n = int(sel.sum())
    if n < min_n:
        return np.nan, np.nan, n
    rel = float(np.median(np.abs(a[sel] - b[sel]) / m[sel]))
    corr = float(np.corrcoef(a[sel], b[sel])[0, 1]) if a[sel].std() > 0 and b[sel].std() > 0 else np.nan
    return rel, corr, n


def border_verdict(tab, delta=BORDER_DELTA):
    """tab: columns lane, family, rel_err。 lane 0 (除外レーン) は含めない。"""
    t = tab[(tab.lane != 0) & tab.rel_err.notna()]
    med = t.groupby("family").rel_err.median() if len(t) else pd.Series(dtype=float)
    inter = float(med.get("interior", np.nan))
    edge = np.nanmax([float(med.get("top_edge", np.nan)), float(med.get("bottom_edge", np.nan))]) if len(med) else np.nan
    d = edge - inter
    return dict(median=med, interior=inter, edge=float(edge), delta=float(d), border_effect=bool(d >= delta) if np.isfinite(d) else None)


def ext_analysis(g):
    """g: top 伸長グリッド (is_base 列あり)。 前後半CV つきで採用可否を返す。"""
    base = g[g.is_base].iloc[(g[g.is_base].mult - 1.0).abs().argmin()]
    g = g.assign(_dev=(g.mult - 1.0).abs())
    # 同点なら『top の伸ばし方が小さい(余白が大きい)』→『mult が 1.0 に近い』を優先する (保守的な側)
    best = g.sort_values(["err", "top", "_dev"]).iloc[0]
    pickA = g.sort_values(["errA", "err", "top", "_dev"]).iloc[0]
    pickB = g.sort_values(["errB", "err", "top", "_dev"]).iloc[0]
    held = int(base.errB - pickA.errB) + int(base.errA - pickB.errA)
    gain = int(base.err - best.err)
    ok = (gain >= ADOPT_GAIN) and (held >= ADOPT_HELDOUT) and (float(best.margin_top_px) >= MIN_MARGIN_PX)
    return dict(base=base, best=best, pickA=pickA, pickB=pickB, heldout_gain=held, gain=gain, adopt=bool(ok))


def crop_probe(make_engine, core, p, lane=10, crops=(80, 150), tops=None, mults=(0.8, 1.0, 1.2), verbose=True):
    """make_engine(max_alpha) -> エンジン (キャリブレーション・肌色マスク込み)。 crops[0] = 基準クロップ(現行), crops[-1] = 大きいクロップ。"""
    ref, big = crops[0], crops[-1]
    f = p["flow"]
    kw0 = sim_kwargs(p)
    acts, same_rows, info, ext_rows = {}, {}, {}, []
    pitch0 = None
    rng = None
    base_top = None

    for crop in crops:
        eng = make_engine(crop)
        pitch, anchor = float(eng.key_pitch), int(eng.anchor_y)
        if pitch0 is None:
            pitch0 = pitch
        elif abs(pitch - pitch0) > 1e-6 and verbose:
            print(f"  ! クロップ {crop}: key_pitch が {pitch0:.3f} → {pitch:.3f} と変わった (キャリブレーションの揺れ)。 結果は目安")
        mem = (sum(x.nbytes for x in eng.frames) + sum(x.nbytes for x in eng.skin_masks)) / 1e9
        info[crop] = dict(anchor=anchor, pitch=pitch, rows=(int(eng.base_y_min), int(eng.base_y_max)), mem_gb=round(mem, 2))
        if verbose:
            print(f"[クロップ {crop}px] 行 {eng.base_y_min}..{eng.base_y_max}  フレーム+マスク ≈ {mem:.1f} GB")
        mid = float(np.median([g["frame"] for g in eng.gt_list]))
        rng = (max(0, int(eng.eval_start) - 17), int(eng.eval_end) + 1)
        S, C = eng.get_or_build_profiles(f["fb_winsize"], f["fb_poly_n"], f["fb_poly_sigma"])
        lim = (ref + 0.5) / pitch                                  # 基準クロップの端 (ピッチ比)
        fam = {"interior": (0.3, 0.3), "top_edge": (lim, 0.3), "bottom_edge": (0.3, lim)}
        w1 = [1.0] * 11                                            # 比較用。 相対誤差は尺度に依存しない
        acts[crop] = {k: eng._compute_lane_acts_fast(S, C, w1, [dict(top=T, bottom=B) for _ in range(11)]) for k, (T, B) in fam.items()}

        al_clip = clip_alphas(f["lane_alphas_ratio"], pitch, ref)  # 現行パラメータを『基準クロップと同じ行』に収めたもの
        preds = eng.simulate_detection(**dict(kw0, lane_alphas_ratio=al_clip))
        same_rows[crop] = score_halves(eng, core, preds, lane, mid)

        if crop == big and big != ref:
            base_top = al_clip[lane]["top"]
            if tops is None:
                tops = [round(base_top, 3)] + [t for t in (1.0, 1.15, 1.3, 1.45) if t > base_top + 1e-9 and int(t * pitch) <= big]
            for t in tops:
                top_px = int(t * pitch)
                if top_px > big:
                    continue
                for m in mults:
                    al = copy.deepcopy(al_clip)
                    al[lane]["top"] = t
                    vec = np.ones(11)
                    vec[lane] = m
                    pr = eng.simulate_detection(**dict(kw0, lane_alphas_ratio=al), lane_thresh_mult=vec)
                    ext_rows.append(dict(top=float(t), mult=float(m), margin_top_px=int(big - top_px), is_base=bool(abs(t - base_top) < 1e-6),
                                         **score_halves(eng, core, pr, lane, mid)))
        del eng, S, C
        gc.collect()

    out = dict(info=info, same_rows=same_rows)

    # ---- Part 1 ----
    if big != ref:
        rows = []
        for j in range(11):
            for k in FAMILIES:
                rel, corr, n = _compare(acts[ref][k][:, j], acts[big][k][:, j], rng[0], rng[1])
                rows.append(dict(lane=j, family=k, rel_err=round(rel, 3) if np.isfinite(rel) else np.nan,
                                 corr=round(corr, 3) if np.isfinite(corr) else np.nan, n=n))
        tab = pd.DataFrame(rows)
        bv = border_verdict(tab)
        out.update(border=tab, border_verdict=bv)
        if verbose:
            print(f"\n=== Part 1: 同じ絶対行を クロップ {ref}px と {big}px で測った act の食い違い (中央相対誤差, 小さいほど一致) ===")
            print(tab.pivot(index="lane", columns="family", values="rel_err")[list(FAMILIES)].to_string())
            print(f"\n中央値(lane 0 を除く): interior {bv['interior']:.3f} / 端に接する族 {bv['edge']:.3f} / 差 {bv['delta']:+.3f}")
            if bv["border_effect"] is None:
                print("判定: 比較できるフレームが足りない")
            elif bv["border_effect"]:
                print(f"判定: 端に接する ROI だけ {BORDER_DELTA:.2f} 以上ずれる → クロップ境界が act を歪めている。 大きいクロップ + 再最適化(C)の根拠になる")
            else:
                print(f"判定: 端に接する族と interior の差が {BORDER_DELTA:.2f} 未満 → 境界の歪みは主因ではない (C の根拠にしない)")
            print("\n=== 現行パラメータ(基準クロップと同じ行に収めたもの)での誤り: クロップだけを変えた場合 ===")
            for c in crops:
                s = same_rows[c]
                print(f" クロップ {c:>3}px: 誤り {s['err']} (Sub {s['Sub']}/Del {s['Del']}/Ins {s['Ins']}; Del_lane {s['Del_lane']}, Ins_lane {s['Ins_lane']})  CER_count {s['CER_count']}%")

    # ---- Part 2 ----
    if ext_rows:
        g = pd.DataFrame(ext_rows)
        a = ext_analysis(g)
        out.update(ext=g, ext_analysis=a)
        if verbose:
            print(f"\n=== Part 2: クロップ {big}px で lane{lane} の top だけを伸ばす (行 = top ピッチ, 列 = mult, 値 = 誤り件数) ===")
            print(g.pivot(index="top", columns="mult", values="err").to_string())
            m1 = g[g.mult == 1.0].set_index("top")
            print("\nmult=1.0 の top ごと: " + "  ".join(f"top={t}: 誤り{int(r.err)}/Del_lane{int(r.Del_lane)}/余白{int(r.margin_top_px)}px" for t, r in m1.iterrows()))
            b, bs = a["base"], a["best"]
            print(f"\n基準(top={b.top}, mult=1.0): 誤り {int(b.err)} (前半 {int(b.errA)}, 後半 {int(b.errB)}; Del_lane {int(b.Del_lane)})")
            print(f"最良(top={bs.top}, mult={bs.mult}): 誤り {int(bs.err)} (Del_lane {int(bs.Del_lane)}, 余白 {int(bs.margin_top_px)}px)  → 減少 {a['gain']} 件")
            print(f"前後半CV: 前半で選択 (top={a['pickA'].top}, mult={a['pickA'].mult}) → 後半 {int(b.errB)}→{int(a['pickA'].errB)} / "
                  f"後半で選択 (top={a['pickB'].top}, mult={a['pickB'].mult}) → 前半 {int(b.errA)}→{int(a['pickB'].errA)}  合計 {a['heldout_gain']:+d} 件")
            if a["adopt"]:
                print(f"判定: 採用候補 (減少 ≥{ADOPT_GAIN}, CV ≥{ADOPT_HELDOUT:+d}, 余白 ≥{MIN_MARGIN_PX}px)。 クロップを {big}px にして Stage 1 から再最適化する根拠になる")
            else:
                why = []
                if a["gain"] < ADOPT_GAIN: why.append(f"減少 {a['gain']} < {ADOPT_GAIN}")
                if a["heldout_gain"] < ADOPT_HELDOUT: why.append(f"CV {a['heldout_gain']:+d} < {ADOPT_HELDOUT:+d}")
                if float(bs.margin_top_px) < MIN_MARGIN_PX: why.append(f"最良セルの余白 {int(bs.margin_top_px)}px < {MIN_MARGIN_PX}px")
                print("判定: 採用しない (" + ", ".join(why) + ")。 クロップより上の行に 'a' の信号は見つからない")
    return out
