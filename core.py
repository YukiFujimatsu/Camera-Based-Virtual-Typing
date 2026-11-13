"""core.py: 光学フローによる打鍵検出と、後段 (テキスト補正デコーダ) へ渡すイベント仕様。

処理の流れ
  動画 -> 手のランドマークで空間キャリブレーション (key_pitch・レーン境界・肌色)
       -> Farneback オプティカルフロー -> レーン別の活動量 acts
       -> ピーク検出 (クールダウン / hard_gap) -> KeyEvent (採用 / 遮断 / Tier-2 の弱ピーク)
       -> 列確率 p_col と存在確率 p_exist を付与

パラメータは BEST_PARAMS で一元管理する。各ブロックの調整先:
  flow / cd_* / hard_gap / echo_ratio / k_median : optimize.ipynb
  emission (列確率)                              : calibrate_emission.ipynb
  exist (存在確率)                               : calibrate_exist.ipynb
"""
import gc
import json
import math
import os
from dataclasses import dataclass, fields
from typing import List, Optional, Tuple, TypedDict

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# 共通パラメータ (ここで一元管理)
# ==========================================
BEST_PARAMS = {
    "delay_fixed": 4,            # 検出遅延 [F]: 推定打鍵フレーム = ピークのフレーム + delay_fixed
    "cd_same_lane": 11,
    "cd_same_hand": 3,
    "cd_other_hand": 4,
    "hard_gap": 3,
    "echo_ratio": 0.934,
    "k_median": 0.105,
    "flow": {
        "fb_winsize": 7, "fb_poly_n": 7, "fb_poly_sigma": 1.8,
        # 打鍵検知閾値は絶対値(px)ではなく key_pitch 比で持つ。実際の閾値 = thresh_from_ratio(ratio, key_pitch)
        # 001: 686.2 / key_pitch 94.74 = 7.243 (従来値 686.2 を再現)
        "flow_thresh_ratio": 7.243,
        "lane_weights": [1.537, 1.392, 1.314, 1.451, 2.318, 1.677, 2.318, 1.451, 1.314, 1.392, 1.537],
        "lane_alphas_ratio": [
            {"top": 2.392, "bottom": 0.267},
            {"top": 0.762, "bottom": 1.204},
            {"top": 2.671, "bottom": 1.423},
            {"top": 0.277, "bottom": 1.407},
            {"top": 0.221, "bottom": 1.284},
            {"top": 0.937, "bottom": 0.456},
            {"top": 0.221, "bottom": 1.284},
            {"top": 0.277, "bottom": 1.407},
            {"top": 2.671, "bottom": 1.423},
            {"top": 0.762, "bottom": 1.204},
            {"top": 2.392, "bottom": 0.267},
        ],
    },
    "emission": {"alpha": 1.5091, "beta": 1.7922, "beta_pk": 0.0, "beta_cd": 0.0,
                 "delta": 0.05, "eps_k": 0.01, "lam": 1.0, "eps_u": 0.005},
    "exist": {"tier1": {"b0": -3.2671, "rehit_s": 2.6434, "rehit_l": 1.0355,
                        "logstr": -0.8398, "adj_prev": 0.7138, "coincide": 2.0429},
              "tier2": {"b0": -1.55, "c0": 1.7}},
}

HAND_MODEL_PATH = "hand_landmarker.task"   # MediaPipe の手ランドマークモデル (作業フォルダ直下に置く)

# ==========================================
# 打鍵検知の閾値 = key_pitch 比
#   レーン幅・集計領域の高さは key_pitch 比で決まるので、閾値も key_pitch 比で持つ
#   (カメラ距離・手の大きさへの適応)。
#     閾値 (acts と同じ単位) = ratio * key_pitch ** THRESH_PITCH_EXP
#   EXP=1.0 : key_pitch に比例 (既定)
#   EXP=2.0 : 映像全体が s 倍になると acts ∝ s^2 とみなす場合
#             (下向きフロー総和 ∝ s^3 を、sqrt(動いた画素数 ∝ s^2) ∝ s で割る)
#   EXP を変えたら BEST_PARAMS["flow"]["flow_thresh_ratio"] も ratio_from_thresh で換算し直すこと。
# ==========================================
THRESH_PITCH_EXP = 1.0
THRESH_RATIO_MAX = 300.0     # これを超える ratio は『絶対値(px)を渡した』誤用とみなして止める (旧 flow_thresh=686.2 など)


def thresh_from_ratio(ratio, key_pitch):
    """key_pitch 比 -> 閾値 (acts と同じ単位)。ratio はスカラーでもレーン別配列でもよい。"""
    kp = float(key_pitch)
    if not (kp > 0):
        raise ValueError(f"key_pitch が不正: {key_pitch!r}")
    r = np.asarray(ratio, dtype=float)
    if np.any(r > THRESH_RATIO_MAX):
        raise ValueError(f"thresh_ratio={ratio!r} が大きすぎます。key_pitch 比 (EXP=1 なら 001 で約 7.2) を渡してください。"
                         "絶対値(px)を渡していませんか?")
    t = r * kp ** THRESH_PITCH_EXP
    return float(t) if t.ndim == 0 else t


def ratio_from_thresh(thresh, key_pitch):
    """閾値 (acts と同じ単位) -> key_pitch 比。thresh_from_ratio の逆変換。"""
    t = np.asarray(thresh, dtype=float) / float(key_pitch) ** THRESH_PITCH_EXP
    return float(t) if t.ndim == 0 else t


# ==========================================
# キー名・レーン定義
# ==========================================
ALIAS = {
    "semicolon": ";", "slash": "/", "comma": ",", "period": ".",
    "shiftleft": "shift", "shiftright": "shift",
}


def normalize_key(raw):
    """'KeyA' -> 'a' / 'Semicolon' -> ';' / 'ShiftLeft' -> 'shift' など。"""
    k = str(raw).lower().strip()
    if k.startswith("key"):
        k = k[3:]
    return ALIAS.get(k, k)


def lane_is_screen_left(j):
    return j <= 5


IGNORE_KEYS = {"enter", "backspace", "space", "shift", "capslock", "tab", "ctrl", "alt", "minus"}

# キー -> 許容する物理キー列 (上段・下段のキーは隣り合う 2 列のどちらでも正解とみなす)
TOLERANT_LANE_MAP = {
    "q": [0], "w": [0, 1], "e": [1, 2], "r": [2, 3], "t": [3, 4], "y": [4, 5], "u": [5, 6], "i": [6, 7], "o": [7, 8], "p": [8, 9], "backspace": [10],
    "a": [0], "s": [1], "d": [2], "f": [3], "g": [4], "h": [5], "j": [6], "k": [7], "l": [8], ";": [9], "enter": [10],
    "z": [0, 1], "x": [1, 2], "c": [2, 3], "v": [3, 4], "b": [4, 5], "n": [5, 6], "m": [6, 7], ",": [7, 8], "comma": [7, 8], ".": [8, 9], "period": [8, 9], "/": [9, 10], "shift": [10],
}

EXCLUDED_LANES = {0}      # 画面レーン 0 (= 物理列 10: Backspace / Enter / Shift 側) は検出対象外
EVAL_MARGIN = 5           # 評価開始より EVAL_MARGIN フレーム以上前の予測は捨てる
SCREEN_LEFT_LANES = list(range(0, 6))
SCREEN_RIGHT_LANES = list(range(6, 11))


# ==========================================
# 後段(テキスト補正)向けイベント仕様
#   lane = 画面レーン(内部表現) / col = 物理キー列 = 10 - lane (後段は col だけ見ればよい)
# ==========================================
def to_col(lane):
    """画面レーン <-> 物理キー列の変換 (自己逆変換: to_col(to_col(x)) == x)"""
    return 10 - lane


class KeyEvent(TypedDict, total=False):
    # ---- 識別 ----
    eid: int                # 連番ID。採用/遮断/Tier-2 を問わず一意 (評価ログとの突合キー)
    i: int                  # ピークを検出した生フレーム (acts の添字)
    frame: int              # 推定打鍵フレーム = i + delay (後段が時間軸として使う値)
    hand: str               # 物理的な手 "R"/"L" (画面左レーン=右手)
    tier: int               # 1=閾値以上のピーク(採用・遮断とも) / 2=閾値未満の弱ピーク(オンデマンド)
    status: str             # "ok"=採用 / "floor"=hard_gap遮断 / "cooldown"=クールダウン遮断 / "weak"=Tier-2
    # ---- 列候補 (識別の不確実さ -> 後段の emission) ----
    cands: List[Tuple[int, float]]  # [(col, score), ...] 長さ1..top_k。cands[0] は検出ロジックが選んだ Top-1。
                                    # cands[1:] は同手の残りレーンをスコア降順 (score が Top-1 を上回ることもある)
    lane_conf: float        # 列の確信度 = score1 / (score1 + score2)。第2候補なしなら 1.0。0.5前後=僅差
    # ---- 存在の確信 (Ins 補正用) ----
    strength: float         # act / thresh : 閾値の何倍か (Tier-2 では < 1.0)。※ Ins 判別力は弱いので単独で使わない
    cd_left: int            # Top-1 レーンのクールダウン残りフレーム (>0 なら echo 経由で採用/遮断された)
    echo: Optional[float]   # act / (クールダウン発動時の基準act)。cd_left>0 のときのみ。echo_ratio ぎりぎりほど怪しい
    # ---- 文脈 (経過フレーム) ----
    dt_hand: Optional[int]  # 同手の直前「採用」イベントからの経過フレーム (なければ None)
    dt_lane: Optional[int]  # Top-1 と同レーンの直前「採用」イベントからの経過フレーム
    n_pk: int               # 同手・同フレームで同時にピークだったレーン数 (>=2 は競合/和音/漏れ込みの疑い)
    # ---- 旧互換 ----
    lane: int               # Top-1 の画面レーン (= 10 - cands[0][0])
    act: float              # Top-1 の acts[i, lane]
    is_blocked: bool        # status != "ok"
    why: str                # "" / "floor" / "cooldown"
    # ---- 列確率 (simulate_detection / query_weak_peaks に emission を渡したときだけ付く) ----
    p_col: List[float]      # 長さ10 = P(col=0..9)。総和1。col は物理キー列 (to_col 済み)
    p_entropy: float        # p_col のエントロピー [nats]。大きいほど「どの列か分からない」
    # ---- 存在確率 (simulate_detection / query_weak_peaks に exist を渡したときだけ付く) ----
    p_exist: float          # Tier-1: 本物の打鍵 (Ignored を含む) である確率 / Tier-2: 欠落打鍵に当たる確率
    p_spur: float           # Tier-1 のみ: 偽イベント (Ins) である確率 = 1 - p_exist


def _win_max(a, w):
    """各行を前後 w フレームの最大値に置換 (w=0 はコピー)。w=1 は既存のピーク判定と同じ先読み1フレームで済む。"""
    out = a.copy()
    for s in range(1, w + 1):
        out[s:] = np.maximum(out[s:], a[:-s])
        out[:-s] = np.maximum(out[:-s], a[s:])
    return out


def _top_cands(score_row, l1, lanes, excluded, top_k):
    """Top-1 は検出ロジックが確定した l1。残りは同手の(除外レーン以外の)レーンをスコア降順で top_k-1 件。"""
    rest = sorted((l for l in lanes if l != l1 and l not in excluded), key=lambda l: -score_row[l])
    return [(l1, float(score_row[l1]))] + [(l, float(score_row[l])) for l in rest[:max(0, top_k - 1)]]


def _lane_conf(cands):
    if len(cands) < 2:
        return 1.0
    a1, a2 = cands[0][1], cands[1][1]
    return float(a1 / (a1 + a2)) if (a1 + a2) > 0 else 1.0


# ==========================================
# 列確率 (Emission Probability): 後段へ渡す P(col=0..9)
#   検出ロジック (採用/遮断/Top-1/Del) には一切触れない = Col CER は不変。cands・閾値・n_pk・cd_left から
#   「同手の候補列の softmax」+「Top-1 近傍カーネル」+「全10列の一様床」の混合分布を作る。
#     u_c = alpha*log(s_c/thr + delta) + (beta + beta_pk*[n_pk>=2] + beta_cd*[cd_left>0]) * [c == Top-1]
#     P   = (1-eps_k-eps_u)*softmax(u; 同手の候補列) + eps_k*Kern(|c-Top1|; lam) + eps_u/10
#   パラメータは calibrate_emission.ipynb が校正し、BEST_PARAMS["emission"] に反映する。
# ==========================================
N_COLS = 10          # col 0..9 (col 10 = 除外レーンは確率を持たない)
N_HAND_COLS = 5      # 1 本の手の候補列数 (除外レーン考慮後)


@dataclass(frozen=True)
class EmissionParams:
    alpha: float = 0.9      # スコア比の指数 (1.0 = 生スコア比そのまま)
    beta: float = 2.0       # 検出ロジックが選んだ Top-1 列へのボーナス [logit]
    beta_pk: float = 0.0    # n_pk>=2 (同手同フレームに複数ピーク) のときの beta 加算 (通常 <0)
    beta_cd: float = 0.0    # cd_left>0 (クールダウン中の採用) のときの beta 加算
    delta: float = 0.05     # スコア床 (thr 比)。固定
    eps_k: float = 0.01     # Top-1 近傍の列へ回す質量 (距離カーネル)
    lam: float = 1.0        # 近傍カーネルの減衰長 [列]
    eps_u: float = 0.005    # 全10列へ一様に回す質量 (手またぎ誤り・DP 併合ノイズの保険)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in d.items() if k in names})


def get_emission_params(path=None):
    """path (JSON) があればそれを、無ければ BEST_PARAMS["emission"] を返す。JSON は {"params": {...}} でも {...} でもよい"""
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return EmissionParams.from_dict(d.get("params", d))
    return EmissionParams.from_dict(BEST_PARAMS.get("emission", {}))


def _resolve_emission(emission):
    """None/False -> None (列確率なし) / EmissionParams -> そのまま / True など -> BEST_PARAMS["emission"]"""
    if emission is None or emission is False:
        return None
    return emission if isinstance(emission, EmissionParams) else get_emission_params()


def event_thr(ev, default=1.0):
    """イベントの検出閾値 = act / strength (スカラー閾値でもレーン別閾値でも成り立つ)。strength が不正なら default"""
    s, a = ev.get("strength"), ev.get("act")
    if s is None or a is None or not np.isfinite(s) or s <= 0:
        return float(default)
    return float(a) / float(s)


def col_probs_batch(cols, scores, thr, n_pk, cd_left, p=None, n_cols=N_COLS):
    """候補列(物理列)・スコア -> P(col) (N, n_cols)。校正 (calibrate_emission.ipynb) と実行時で同じ関数を使う。
      cols   (N,K) int   : cands の列。cols[:,0] が検出ロジックの Top-1。無効は -1
      scores (N,K) float : cands のスコア (cs = 前後1フレームの最大値)
      thr    (N,)        : そのイベントの検出閾値 = act/strength (acts と同じ単位)
      n_pk, cd_left (N,) : 同手同フレームのピーク数 / Top-1 レーンのクールダウン残り"""
    p = p if p is not None else get_emission_params()
    cols, scores = np.asarray(cols, dtype=int), np.asarray(scores, dtype=float)
    N, K = cols.shape
    thr = np.maximum(np.asarray(thr, dtype=float), 1e-9)
    valid = (cols >= 0) & (cols < n_cols)
    if not valid[:, 0].all():
        raise ValueError("cands[0] (Top-1) が col0-9 の範囲外のイベントがあります")
    b = p.beta + p.beta_pk * (np.asarray(n_pk) >= 2) + p.beta_cd * (np.asarray(cd_left) > 0)       # (N,)
    u = p.alpha * np.log(np.maximum(scores, 0.0) / thr[:, None] + p.delta)                          # (N,K)
    u[:, 0] += b                                                                                    # Top-1 にピークボーナス
    U = np.full((N, n_cols), -np.inf)                                                               # 候補にない列は softmax から除外
    rows = np.broadcast_to(np.arange(N)[:, None], (N, K))
    U[rows[valid], cols[valid]] = u[valid]
    q = np.exp(U - U.max(axis=1, keepdims=True))
    q /= q.sum(axis=1, keepdims=True)
    d = np.abs(np.arange(n_cols)[None, :] - cols[:, :1])                                            # Top-1 からの列距離
    k = np.where(d > 0, np.exp(-d / max(p.lam, 1e-6)), 0.0)
    k /= k.sum(axis=1, keepdims=True)
    return (1.0 - p.eps_k - p.eps_u) * q + p.eps_k * k + p.eps_u / n_cols


def _pack_events(events, thr_default=1.0):
    """KeyEvent のリスト -> col_probs_batch の入力配列"""
    K = max((len(e["cands"]) for e in events), default=1)
    N = len(events)
    cols, scores = np.full((N, K), -1, dtype=int), np.zeros((N, K))
    thr, n_pk, cd = np.empty(N), np.ones(N, dtype=int), np.zeros(N, dtype=int)
    for i, e in enumerate(events):
        for j, (c, s) in enumerate(e["cands"]):
            cols[i, j], scores[i, j] = c, s
        thr[i], n_pk[i], cd[i] = event_thr(e, thr_default), e.get("n_pk", 1), e.get("cd_left", 0)
    return cols, scores, thr, n_pk, cd


def col_probs(ev, params=None, thr_default=1.0):
    """1 イベント -> P(col) (長さ10 の ndarray)。cands は to_col 済みの物理列であること"""
    return col_probs_batch(*_pack_events([ev], thr_default), p=params)[0]


def attach_col_probs(events, params=None, thr_default=1.0):
    """各 KeyEvent に p_col (list[10]) と p_entropy を付与して返す (in-place)"""
    if not events:
        return events
    P = col_probs_batch(*_pack_events(events, thr_default), p=params)
    H = -(P * np.log(np.maximum(P, 1e-12))).sum(axis=1)
    for e, pr, h in zip(events, P, H):
        e["p_col"], e["p_entropy"] = pr.tolist(), float(h)
    return events


def key_col_matrix(lane_map=TOLERANT_LANE_MAP, n_cols=N_COLS, extra=None):
    """M[x,c] = P(col c | key x)。許容列に均等配分。col10 のみのキー (enter/backspace/shift) は除外。
    extra={"minus": [8, 9]} のように足せる (日本語の長音 '-' など。現状 IGNORE_KEYS で評価対象外)"""
    m = {normalize_key(k): v for k, v in lane_map.items()}
    if extra:
        m.update(extra)
    keys = sorted(k for k, cs in m.items() if any(c < n_cols for c in cs))
    M = np.zeros((len(keys), n_cols))
    for i, k in enumerate(keys):
        cs = [c for c in m[k] if c < n_cols]
        M[i, cs] = 1.0 / len(cs)
    return keys, M


def char_emission(q, M):
    """文字ごとのエミッション尤度 E(x) = Σ_c M[x,c]·q(c)。q: (10,) -> (n_keys,) / (T,10) -> (T,n_keys)"""
    return np.asarray(q) @ M.T


# ==========================================
# 存在確率 p_exist: 「このイベントは本物の打鍵か」 (検出・採用・遮断には触れない)
#   Tier-1 (採用イベント) : p_spur = σ(b0 + Σ w_k f_k), p_exist = 1 - p_spur  (本物 = Correct/Sub/Ignored)
#   Tier-2 (弱ピーク候補) : p_exist = σ(b0 + Σ w_k f_k) = 欠落打鍵 (Del) に当たる確率
#   単独の足切りには使えない (P(偽) は高くても 4 割弱)。後段が文脈と合わせて使う。
#   重みは calibrate_exist.ipynb が校正し、BEST_PARAMS["exist"] に反映する。
# ==========================================
EXIST_T1_FEATS = ("rehit_s", "rehit_l", "logstr", "adj_prev", "coincide")
EXIST_T2_FEATS = ("c0", "str2", "near_blk", "adj_acc")
REHIT_S, REHIT_L = 5, 11     # 同レーン再打鍵の区切り [F] (evaluate の 0-5F / 6-11F と同じ)
ADJ_DT = 6                   # 隣の指の共動を疑う: 同手の直前打鍵からの最大フレーム差
COINC_DT = 1                 # 両手の採用イベントが同時とみなすフレーム差
STR_CAP = 2.5                # strength の飽和値


def _num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def _top_col(e):
    """KeyEvent (cands あり) でも CSV 行 (col1 のみ) でも Top-1 列を返す"""
    return int(e["cands"][0][0]) if e.get("cands") else int(e["col1"])


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def exist_logit(F, w):
    """z = b0 + Σ w_k f_k (w に無い特徴量は 0 扱い)。F: {名前: (n,) 配列}"""
    n = len(next(iter(F.values()))) if F else 0
    z = np.full(n, float(w.get("b0", 0.0)))
    for k, v in F.items():
        z += float(w.get(k, 0.0)) * v
    return z


def exist_feats_t1(events):
    """採用イベント (tier 1, status "ok") の特徴量。events は frame 昇順 (KeyEvent でも CSV 行 dict でもよい)。
    返り値: (events 内の添字のリスト, {特徴量名: (n,) 配列})"""
    acc = [i for i, e in enumerate(events) if e.get("status", "ok") == "ok" and e.get("tier", 1) == 1]
    F = {k: np.zeros(len(acc)) for k in EXIST_T1_FEATS}
    frames = {h: np.array([events[i]["frame"] for i in acc if events[i]["hand"] == h], dtype=float) for h in ("R", "L")}
    last_col = {}                                         # 手ごとの直前の採用列
    for j, i in enumerate(acc):
        e = events[i]
        h = e["hand"]
        c = _top_col(e)
        dl, dh, st = _num(e.get("dt_lane")), _num(e.get("dt_hand")), _num(e.get("strength"))
        if dl is not None:
            F["rehit_s"][j] = dl <= REHIT_S
            F["rehit_l"][j] = REHIT_S < dl <= REHIT_L
        if st is not None and np.isfinite(st) and st > 0:
            F["logstr"][j] = np.log(min(float(st), STR_CAP) / 1.5)
        if dh is not None and dh <= ADJ_DT and h in last_col and abs(c - last_col[h]) == 1:
            F["adj_prev"][j] = 1.0
        other = frames["L" if h == "R" else "R"]
        if len(other) and np.min(np.abs(other - e["frame"])) <= COINC_DT:
            F["coincide"][j] = 1.0
        last_col[h] = c
    return acc, F


def tier2_context(cands, events, indep_tol=3):
    """Tier-2 候補の文脈。evaluate の _cand_context と同じ定義 (校正に使う CSV と実行時で同じ特徴量にする)"""
    blk = {h: [int(e["frame"]) for e in events if e.get("is_blocked", False) and e["hand"] == h] for h in ("R", "L")}
    acc = {h: [(int(e["frame"]), _top_col(e)) for e in events if not e.get("is_blocked", False) and e["hand"] == h]
           for h in ("R", "L")}
    out = []
    for c in cands:
        h, f = c["hand"], int(c["frame"])
        d_blk = min((abs(f - x) for x in blk[h]), default=None)
        near = min(acc[h], key=lambda t: (abs(f - t[0]), t[0]), default=None)
        out.append(dict(near_blocked=d_blk is not None and d_blk <= indep_tol,
                        d_same=abs(f - near[0]) if near else None,
                        dcol_acc=abs(_top_col(c) - near[1]) if near else None))
    return out


def exist_feats_t2(cands, ctx):
    """Tier-2 候補の特徴量。cands と ctx は同じ長さ (校正時は同じ CSV 行を両方に渡してよい)"""
    F = {k: np.zeros(len(cands)) for k in EXIST_T2_FEATS}
    for j, (c, x) in enumerate(zip(cands, ctx)):
        F["c0"][j] = _top_col(c) == 0
        F["str2"][j] = (float(c["strength"]) - 0.7) / 0.3
        F["near_blk"][j] = bool(x["near_blocked"])
        ds, dc = _num(x.get("d_same")), _num(x.get("dcol_acc"))
        F["adj_acc"][j] = ds is not None and dc is not None and ds <= ADJ_DT and dc <= 1
    return F


def get_exist_params(path=None):
    """{"tier1": {...}, "tier2": {...}} を返す。path (JSON) があればそれを、無ければ BEST_PARAMS["exist"]"""
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d.get("params", d)
    return BEST_PARAMS.get("exist", {"tier1": {"b0": -3.0}, "tier2": {"b0": -1.0}})


def _resolve_exist(exist):
    """None/False -> None (存在確率なし) / dict -> そのまま / True など -> BEST_PARAMS["exist"]"""
    if exist is None or exist is False:
        return None
    return exist if isinstance(exist, dict) else get_exist_params()


def attach_exist_probs(events, params=None):
    """採用イベントに p_exist / p_spur を付与 (in-place)。遮断・弱ピークには付けない"""
    params = params if params is not None else get_exist_params()
    acc, F = exist_feats_t1(events)
    if not acc:
        return events
    ps = _sigmoid(exist_logit(F, params.get("tier1", {})))
    for i, p in zip(acc, ps):
        events[i]["p_spur"], events[i]["p_exist"] = float(p), float(1.0 - p)
    return events


def attach_exist_probs_t2(cands, events, params=None, indep_tol=3):
    """Tier-2 候補に p_exist を付与 (in-place)。events = 直近の simulate_detection の全イベント (採用+遮断)"""
    params = params if params is not None else get_exist_params()
    if not cands:
        return cands
    F = exist_feats_t2(cands, tier2_context(cands, events, indep_tol))
    for c, p in zip(cands, _sigmoid(exist_logit(F, params.get("tier2", {})))):
        c["p_exist"] = float(p)
    return cands


# ==========================================
# 正解とのDPアライメント・スコア
# ==========================================
def calc_smooth_time_penalty(frame_diff, margin=3.0, scale=0.5, steepness=1.5):
    f = lambda x: math.log(1.0 + math.exp(steepness * (x - margin)))
    return scale * (f(frame_diff) - f(0.0))


def align_and_evaluate(gt_list, pred_list, ignored_list, lane_map=TOLERANT_LANE_MAP,
                       max_shift=5, penalty_margin=3, return_alignment=False):
    """正解 (gt_list) と予測 (pred_list) を DP で対応づける。ignored_list は評価対象外のキー (Shift など) で、
    近いフレームの予測があればコストほぼ 0 で吸収する。
    返り値: score (= 総コスト / 正解数) / return_alignment=True なら (score, 対応表の行リスト)"""
    INF = float("inf")
    ev = ([dict(frame=g["frame"], key=g["key"], ign=False) for g in gt_list] +
          [dict(frame=g["frame"], key=g["key"], ign=True) for g in ignored_list])
    ev.sort(key=lambda e: (e["frame"], e["ign"]))  # 同フレームは文字キーを先に

    n, m = len(ev), len(pred_list)
    dp = np.full((n + 1, m + 1), INF)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0][0] = 0

    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + (0 if ev[i - 1]["ign"] else 1)
        ptr[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        ptr[0][j] = 2

    for i in range(1, n + 1):
        e = ev[i - 1]
        for j in range(1, m + 1):
            p = pred_list[j - 1]
            d = abs(e["frame"] - p["frame"])
            sub = INF
            if e["ign"]:
                if d <= 3:
                    sub = dp[i - 1][j - 1] + 1e-3 * d  # 無視キーはコストほぼ0で吸収
            elif d <= max_shift:
                col = 0 if (10 - p["lane"]) in lane_map.get(e["key"], []) else 1
                sub = dp[i - 1][j - 1] + col + calc_smooth_time_penalty(d, penalty_margin)

            dele = dp[i - 1][j] + (0 if e["ign"] else 1)
            ins = dp[i][j - 1] + 1
            best = min(sub, dele, ins)
            dp[i][j] = best
            ptr[i][j] = 0 if best == sub else (1 if best == dele else 2)

    score = float(dp[n][m] / max(len(gt_list), 1))
    if not return_alignment:
        return score

    rows, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ptr[i][j] == 0:
            e, p = ev[i - 1], pred_list[j - 1]
            phys = 10 - p["lane"]
            gt_lanes = lane_map.get(e["key"], [])
            if e["ign"]:
                st = "Ignored"
            else:
                st = "Correct" if phys in gt_lanes else "Substitution"
            rows.append(dict(Status=st, GT_Key=e["key"], GroundTruth_Lanes=gt_lanes, Predicted_Lane=phys,
                             GT_Frame=e["frame"], Pred_Frame=p["frame"], Frame_Diff=p["frame"] - e["frame"],
                             Cooldown_Blocked=p.get("is_blocked", False), Act=p.get("act", 0.0), CD_Left=p.get("cd_left", 0),
                             Pred_ID=p.get("eid", -1)))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or ptr[i][j] == 1):
            e = ev[i - 1]
            if not e["ign"]:
                rows.append(dict(Status="Deletion", GT_Key=e["key"], GroundTruth_Lanes=lane_map.get(e["key"], []), Predicted_Lane=-1,
                                 GT_Frame=e["frame"], Pred_Frame=-1, Frame_Diff=0,
                                 Cooldown_Blocked=False, Act=0.0, CD_Left=0, Pred_ID=-1))
            i -= 1
        else:
            p = pred_list[j - 1]
            rows.append(dict(Status="Insertion", GT_Key="NONE", GroundTruth_Lanes=[], Predicted_Lane=10 - p["lane"],
                             GT_Frame=-1, Pred_Frame=p["frame"], Frame_Diff=0,
                             Cooldown_Blocked=p.get("is_blocked", False), Act=p.get("act", 0.0), CD_Left=p.get("cd_left", 0),
                             Pred_ID=p.get("eid", -1)))
            j -= 1
    return score, rows[::-1]


def estimate_delay(peak_frames, gt_frames, lo=-2, hi=15):
    """検出ピークと正解フレームのずれのヒストグラムから検出遅延を推定する (評価専用: 正解が必要)。"""
    pf, gf = np.asarray(peak_frames), np.asarray(gt_frames)
    if len(pf) == 0 or len(gf) == 0:
        return 0
    off = (gf[:, None] - pf[None, :]).ravel()
    off = off[(off >= lo) & (off <= hi)]
    if len(off) == 0:
        return 0
    h = np.bincount(off - lo, minlength=hi - lo + 1).astype(float)
    return int(np.argmax(np.convolve(h, [1, 1, 1], mode="same")) + lo)


# ==========================================
# ピーク検出 (クールダウン / hard_gap) と Tier-2 の弱ピーク
# ==========================================
def run_detect_loop(acts, thresh, cd_sl, cd_sh, cd_oh, echo_ratio, hard_gap=1,
                    excluded=(0,), start=0, end=None, top_k=2, cand_win=1):
    """ピーク検出 + クールダウン / hard_gap。各イベントに Top-K 候補 (画面レーン)・確信度・経過フレームを付ける。
      thresh     : 閾値 (スカラーまたは長さ L の配列。acts と同じ単位)
      cd_sl / cd_sh / cd_oh : クールダウン [F] (打鍵したレーン自身 / 同手の他レーン / 反対の手)
      echo_ratio : クールダウン中でも act >= echo_ratio * (クールダウン発動時の基準 act) なら再打鍵として採用
      hard_gap   : 同手で直前の採用から hard_gap フレーム未満のピークは無条件で遮断 ("floor")
      top_k      : 保持する列候補数 (1 なら Top-1 のみ。同手の全レーンなら 5)
      cand_win   : 候補ランキング用スコアを「前後 cand_win フレームの最大値」にする (0 なら同フレームの act)。
                   1 は peak 判定が既に使っている先読み(i+1)の範囲内なので追加遅延なし
    """
    n, L = acts.shape
    end = n if end is None else end
    prev = np.vstack([np.zeros((1, L), acts.dtype), acts[:-1]])
    nxt = np.vstack([acts[1:], np.zeros((1, L), acts.dtype)])
    thresh = np.broadcast_to(np.asarray(thresh, dtype=float), (L,))
    peak = (acts > thresh[None, :]) & (acts >= prev) & (acts > nxt)
    for l in excluded:
        peak[:, l] = False

    cs = _win_max(acts, cand_win)            # 候補ランキング用スコア (ピークなら cs[i,l1] == acts[i,l1])
    NONE = -10**9
    cooldown, cd_ref = np.zeros(L, int), np.zeros(L)
    last_hit = {True: NONE, False: NONE}     # 手ごとの直前「採用」フレーム (True = 画面左レーン側)
    last_lane = np.full(L, NONE)             # レーンごとの直前「採用」フレーム
    out = []

    for i in range(start, end):
        cooldown = np.maximum(0, cooldown - 1)
        hits = []
        for is_left, lanes in ((True, SCREEN_LEFT_LANES), (False, SCREEN_RIGHT_LANES)):
            pk = [l for l in lanes if peak[i, l]]
            if not pk:
                continue
            if i - last_hit[is_left] < hard_gap:     # 直前の採用から hard_gap 未満 -> 遮断
                hits.append((max(pk, key=lambda x: acts[i, x]), True, "floor", lanes, len(pk)))
                continue
            free = [l for l in pk if cooldown[l] == 0 or acts[i, l] >= echo_ratio * cd_ref[l]]
            if free:
                hits.append((max(free, key=lambda x: acts[i, x]), False, "", lanes, len(pk)))
            else:
                hits.append((max(pk, key=lambda x: acts[i, x]), True, "cooldown", lanes, len(pk)))

        cd_before = cooldown.copy()
        for l, blocked, why, lanes, n_pk in hits:
            cands = _top_cands(cs[i], l, lanes, excluded, top_k)   # 画面レーンのまま保持 (列変換は公開境界で)
            is_left = l <= 5
            out.append(dict(
                i=i, lane=l, blocked=blocked, why=why, act=float(acts[i, l]), cd_left=int(cd_before[l]),
                cands=cands, lane_conf=_lane_conf(cands), n_pk=n_pk,
                strength=float(acts[i, l] / thresh[l]) if thresh[l] > 0 else float("inf"),
                echo=float(acts[i, l] / cd_ref[l]) if (cd_before[l] > 0 and cd_ref[l] > 0) else None,
                dt_hand=None if last_hit[is_left] == NONE else int(i - last_hit[is_left]),
                dt_lane=None if last_lane[l] == NONE else int(i - last_lane[l]),
            ))

        for l_hit, blocked, *_ in hits:
            if blocked:
                continue
            last_hit[l_hit <= 5] = i
            last_lane[l_hit] = i
            hl = l_hit <= 5
            for l in range(L):
                cd = cd_sl if l == l_hit else (cd_sh if (l <= 5) == hl else cd_oh)
                if cd > cooldown[l]:
                    cd_ref[l] = acts[i, l_hit]
                cooldown[l] = max(cooldown[l], cd)
    return out


def find_weak_peaks(acts, thresh, lo, hi, frac=0.4, hand=None, cols=None, excluded=(0,),
                    accepted=(), min_gap=0, top_k=2, cand_win=1):
    """Tier-2: 区間 [lo, hi] (acts の添字, 両端含む) から「frac*thresh <= act < thresh」の局所ピークを返す。
    常時出力ではなく、後段が『文字欠落(Del)』を疑った窓だけに対するオンデマンド問い合わせ用。
    状態を持たない純関数: 実時間版では直近 ~2秒分の acts リングバッファ (60x11 float) を渡せばよい。
      hand     : "R"(画面左レーン) / "L"(画面右レーン) / None(両手)
      cols     : 物理キー列で絞る (例: [3, 4])。None なら全列
      accepted : 採用済み Tier-1 イベントの [(i, lane), ...]。同手で min_gap フレーム未満の弱ピークは
                 hard_gap と同じ理由(余韻/二重山)で除外する
    返り値: KeyEvent 互換の dict のリスト (tier=2, status="weak", frame は呼び出し側で i+delay を付与)
    """
    n, L = acts.shape
    lo, hi = max(1, int(lo)), min(n - 2, int(hi))          # peak 判定に i-1, i+1 が必要
    if hi < lo:
        return []
    thr = np.broadcast_to(np.asarray(thresh, dtype=float), (L,))
    cur, prv, nxt = acts[lo:hi + 1], acts[lo - 1:hi], acts[lo + 1:hi + 2]
    peak = (cur >= frac * thr[None, :]) & (cur < thr[None, :]) & (cur >= prv) & (cur > nxt)
    for l in excluded:
        peak[:, l] = False
    if cols is not None:
        keep = np.zeros(L, bool)
        keep[[to_col(c) for c in cols]] = True
        peak &= keep[None, :]
    cs = _win_max(acts, cand_win)
    groups = [(True, "R", SCREEN_LEFT_LANES), (False, "L", SCREEN_RIGHT_LANES)]
    out = []
    for k in range(hi - lo + 1):
        i = lo + k
        for is_left, h, lanes in groups:
            if hand is not None and hand != h:
                continue
            pk = [l for l in lanes if peak[k, l]]
            if not pk:
                continue
            if any(abs(i - ai) < min_gap and (al <= 5) == is_left for ai, al in accepted):
                continue
            l1 = max(pk, key=lambda x: cur[k, x])
            cands = _top_cands(cs[i], l1, lanes, excluded, top_k)
            out.append(dict(i=i, lane=l1, hand=h, tier=2, status="weak", act=float(cur[k, l1]),
                            strength=float(cur[k, l1] / thr[l1]), cands=cands, lane_conf=_lane_conf(cands), n_pk=len(pk)))
    return out


# ==========================================
# 空間キャリブレーション (手のランドマーク -> key_pitch・レーン境界・肌色)
# ==========================================
def get_skin_hsv_thresholds(image_bgr, landmarks, width, height):
    """手首・指の付け根・指先 10 点 (周囲 3x3 画素) の HSV 分布から肌色の下限・上限を決める。"""
    hsv_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h_vals, s_vals, v_vals = [], [], []
    sample_indices = [0, 5, 9, 13, 17, 4, 8, 12, 16, 20]
    for hl in landmarks:
        for idx in sample_indices:
            x = int(hl[idx].x * width)
            y = int(hl[idx].y * height)
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        h, s, v = hsv_image[ny, nx]
                        if s > 10 and v > 10:
                            h_vals.append(h)
                            s_vals.append(s)
                            v_vals.append(v)
    if not h_vals:
        return np.array([0, 20, 20]), np.array([20, 255, 255])

    h_vals = np.array(h_vals)
    h_vals_adj = np.where(h_vals > 160, h_vals - 180, h_vals)      # 赤の折り返し (色相 160 超は負側へ)
    h_med, h_spread = np.median(h_vals_adj), max(15, np.std(h_vals_adj) * 2)
    h_min, h_max = int(max(0, h_med - h_spread)), int(min(179, h_med + h_spread))

    s_vals, v_vals = np.array(s_vals), np.array(v_vals)
    s_min, s_max = int(max(10, np.mean(s_vals) - np.std(s_vals) * 3)), int(min(255, np.mean(s_vals) + np.std(s_vals) * 2.5))
    v_min, v_max = int(max(10, np.mean(v_vals) - np.std(v_vals) * 3.5)), int(min(255, np.mean(v_vals) + np.std(v_vals) * 2.5))

    return np.array([h_min, s_min, v_min], dtype=np.uint8), np.array([h_max, s_max, v_max], dtype=np.uint8)


def calibrate_system(video_path, csv_path, task_model_path=HAND_MODEL_PATH):
    """ホーム位置の静止区間 (csv の is_home_calibration=1) から空間キャリブレーションを行う。
    返り値: (anchor_y, lane_boundaries, key_pitch, 代表フレーム画像, そのランドマーク, 肌色の下限, 上限)。
    静止区間で両手 8 指 (人差し指〜小指) が一度も検出できなければ 7 要素すべて None。"""
    if not os.path.exists(task_model_path):
        raise FileNotFoundError(f"手のランドマークモデルが見つかりません: {task_model_path} "
                                "(MediaPipe の hand_landmarker.task を作業フォルダに置いてください)")
    df_gt = pd.read_csv(csv_path)
    base_options = python.BaseOptions(model_asset_path=task_model_path)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2,
                                           min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(video_path)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    calib_frames = df_gt[df_gt["is_home_calibration"] == 1]["frame_id"].tolist()
    if len(calib_frames) > 10:
        calib_frames = calib_frames[5:-5]                  # 区間の両端 5 フレームを除く
    all_points = []
    best_frame_image, best_frame_landmarks = None, None

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for frame_id in calib_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if not ret:
                continue
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect(mp_image)
            fps_points = []
            if res.hand_landmarks:
                for hl in res.hand_landmarks:
                    for idx in [8, 12, 16, 20]:            # 人差し指〜小指の指先
                        fps_points.append([hl[idx].x * width, hl[idx].y * height])
            if len(fps_points) == 8:
                all_points.append(fps_points)
                if best_frame_image is None:
                    best_frame_image, best_frame_landmarks = frame.copy(), res.hand_landmarks
    cap.release()
    if not all_points:
        return None, None, None, None, None, None, None

    lower_skin, upper_skin = get_skin_hsv_thresholds(best_frame_image, best_frame_landmarks, width, height)
    all_points = np.array(all_points)
    for i in range(len(all_points)):
        all_points[i] = all_points[i][all_points[i][:, 0].argsort()]
    mean_points = all_points.mean(axis=0)
    anchor_y = int(mean_points[:, 1].mean())
    sx = np.sort(mean_points[:, 0])
    # 両手の指先 8 点 (x 昇順) を、列番号 [0,1,2,3,6,7,8,9] の等間隔格子に直線近似 -> 列ピッチと基準 x
    key_pitch, base_x = np.polyfit(np.array([0, 1, 2, 3, 6, 7, 8, 9]), sx, 1)

    bounds = [base_x - 3.5 * key_pitch]
    for i in range(10):
        bounds.append(base_x + (i - 0.5) * key_pitch)
    bounds.append(base_x + 9.5 * key_pitch)
    lane_boundaries = [max(0, min(width, int(b))) for b in bounds]

    return anchor_y, lane_boundaries, key_pitch, best_frame_image, best_frame_landmarks, lower_skin, upper_skin


# ==========================================
# 検出エンジン (動画 1 本分)
# ==========================================
class OpticalFlowInferenceEngine:
    """動画をメモリに展開し、フロー・活動量・イベント検出を行う。
    simulate_detection() が主入口。フローの重い計算 (get_or_build_profiles) はパラメータ組ごとにキャッシュする。"""

    def __init__(self, video_path, csv_path, max_alpha=80):
        self.video_path = video_path
        self.max_alpha = max_alpha

        calib = calibrate_system(video_path, csv_path, HAND_MODEL_PATH)
        if calib[0] is None:
            raise RuntimeError("空間キャリブレーションに失敗しました (ホーム位置の静止区間で両手 8 指を検出できません)")
        self.anchor_y, self.lane_boundaries, self.key_pitch, _, _, self.lower_skin, self.upper_skin = calib
        print(f"  -> キャリブレーション完了: キーピッチ={self.key_pitch:.2f}px")
        _r = BEST_PARAMS["flow"]["flow_thresh_ratio"]
        print(f"  -> 既定の検出閾値: {_r} × キーピッチ = {thresh_from_ratio(_r, self.key_pitch):.1f}")

        self.gt_df = pd.read_csv(csv_path)
        impact_df = self.gt_df[self.gt_df["is_impact"] == 1]
        all_gt_frames = impact_df["frame_id"].tolist()
        self.eval_start, self.eval_end = (min(all_gt_frames), max(all_gt_frames)) if all_gt_frames else (0, 0)

        self.gt_list, self.ignored_list = [], []
        eval_df = self.gt_df[(self.gt_df["frame_id"] >= self.eval_start) & (self.gt_df["frame_id"] <= self.eval_end)]
        for _, r in eval_df[eval_df["is_impact"] == 1].iterrows():
            k_str = str(r["pressed_key"])
            if k_str == "None" or k_str.lower() == "nan":
                continue
            for raw_k in k_str.split("|"):
                k = normalize_key(raw_k)
                if not k:
                    continue
                (self.ignored_list if k in IGNORE_KEYS else self.gt_list).append({"frame": int(r["frame_id"]), "key": k})

        self.profile_caches = {}
        self.MAX_CACHE_SIZE = 4

        print("\n動画データをメモリに展開し、肌色マスクを生成中...")
        cap = cv2.VideoCapture(self.video_path)
        self.frames, self.skin_masks = [], []
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.base_y_min = max(0, self.anchor_y - self.max_alpha)
        self.base_y_max = min(self.frame_height, self.anchor_y + self.max_alpha)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cropped = frame[self.base_y_min:self.base_y_max, :]
            self.frames.append(cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY))
            mask = cv2.inRange(cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV), self.lower_skin, self.upper_skin)
            self.skin_masks.append(cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), kernel, iterations=1))
        cap.release()

    def get_or_build_profiles(self, winsize, poly_n, poly_sigma):
        """Farneback フロー (下向き成分) を肌色マスクで絞り、レーンごとに縦方向の累積和を作る。
        S: 下向きフローの総和 / C: 動いた画素数。どちらも (フレーム, レーン, 行+1)。"""
        cache_key = (winsize, poly_n, poly_sigma)
        if cache_key in self.profile_caches:
            return self.profile_caches[cache_key]
        if len(self.profile_caches) >= self.MAX_CACHE_SIZE:
            self.profile_caches.pop(next(iter(self.profile_caches)))
            gc.collect()

        N = len(self.frames) - 1
        height = self.frames[0].shape[0]
        nl = len(self.lane_boundaries) - 1

        S, C = np.zeros((N, nl, height + 1), dtype=np.float32), np.zeros((N, nl, height + 1), dtype=np.float32)
        cutoff = max(1.0, 0.05 * self.key_pitch)

        prev_gray = self.frames[0]
        for i in range(N):
            curr_gray = self.frames[i + 1]
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, winsize, 3, poly_n, poly_sigma, 0)
            f_y = flow[..., 1]
            f_y[f_y < cutoff] = 0

            f_masked = np.where(self.skin_masks[i + 1] > 0, f_y, 0).astype(np.float32)
            c_masked = (f_masked > 0).astype(np.float32)

            for j in range(nl):
                xs, xe = self.lane_boundaries[j], self.lane_boundaries[j + 1]
                S[i, j, 1:] = np.cumsum(f_masked[:, xs:xe].sum(axis=1))
                C[i, j, 1:] = np.cumsum(c_masked[:, xs:xe].sum(axis=1))
            prev_gray = curr_gray

        self.profile_caches[cache_key] = (S, C)
        return S, C

    def _compute_lane_acts_fast(self, S, C, lane_weights, lane_alphas_ratio):
        """活動量 acts = 領域 [anchor_y - top, anchor_y + bottom] の下向きフロー総和 / sqrt(動いた画素数) × レーン重み"""
        N, nl, H1 = S.shape
        acts = np.zeros((N, nl), np.float32)

        weights = np.array(lane_weights)
        if np.mean(weights) > 0:
            weights = weights / np.mean(weights)           # 平均 1 に正規化 (縮退防止)

        for j in range(nl):
            a_top = int(lane_alphas_ratio[j]["top"] * self.key_pitch)
            a_bot = int(lane_alphas_ratio[j]["bottom"] * self.key_pitch)

            r0 = max(0, self.anchor_y - a_top - self.base_y_min)
            r1 = min(H1 - 1, self.anchor_y + a_bot - self.base_y_min)

            if r1 > r0:
                s = S[:, j, r1] - S[:, j, r0]
                n = C[:, j, r1] - C[:, j, r0]
                acts[:, j] = np.where(n > 0, s / np.sqrt(np.maximum(n, 1)) * weights[j], 0)
        return acts

    def simulate_detection(self, winsize, poly_n, poly_sigma, thresh_ratio,
                           cd_same_lane, cd_same_hand, cd_other_hand, hard_gap,
                           lane_weights, lane_alphas_ratio, echo_ratio=float("inf"), k_median=0.0,
                           top_k=2, cand_win=1, emission=None, exist=None, delay_fixed=None):
        """返り値: KeyEvent (dict) のリスト。採用(status="ok")も遮断(floor/cooldown)も含み frame 昇順。
        従来の `lane`/`is_blocked`/`act`/`cd_left`/`why` はそのまま読める。最適化(optuna)から呼ぶ場合は
        top_k=1 を渡すと追加コストはほぼゼロ。

        thresh_ratio: 打鍵検知閾値の key_pitch 比 (スカラー、またはレーン別の長さ11配列)。
          実際の閾値 flow_thresh = thresh_from_ratio(thresh_ratio, self.key_pitch) を検出ループ・Tier-2 に使う。
          絶対値(px)ではない点に注意 (旧 flow_thresh=686.2 のような値を渡すと ValueError)。

        delay_fixed: None=正解との対応から検出遅延を推定 (評価・最適化専用。正解が要る) / 整数=その値に固定
          (実運用の設計値は BEST_PARAMS["delay_fixed"])。

        emission: None=列確率なし (従来どおり。optuna からはこれ。追加コストなし) / True=BEST_PARAMS["emission"] を使用 /
          EmissionParams=その値を使用。指定すると top_k は 5 以上に引き上げられ、各イベントに p_col (長さ10) と
          p_entropy が付く。検出・採用・遮断の判定は一切変わらない。

        exist: None=存在確率なし (従来どおり。optuna からはこれ) / True=BEST_PARAMS["exist"] を使用 / dict=その重みを使用。
          指定すると採用イベントに p_exist / p_spur が付く。直近のイベント列は self.last_events に保持される
          (Tier-2 の文脈用)。
        """
        flow_thresh = thresh_from_ratio(thresh_ratio, self.key_pitch)       # acts と同じ単位の絶対値
        em = _resolve_emission(emission)
        ex = _resolve_exist(exist)
        if em is not None:
            top_k = max(top_k, N_HAND_COLS)
        S, C = self.get_or_build_profiles(winsize, poly_n, poly_sigma)
        acts = self._compute_lane_acts_fast(S, C, lane_weights, lane_alphas_ratio)

        if k_median > 0:
            for lanes in (SCREEN_LEFT_LANES, SCREEN_RIGHT_LANES):
                pool = [l for l in lanes if l not in EXCLUDED_LANES]
                if pool:
                    med = np.median(acts[:, pool], axis=1, keepdims=True)
                    acts[:, pool] = np.maximum(0, acts[:, pool] - k_median * med)

        start = max(0, self.eval_start - 17)                 # 評価区間の少し手前から検出する
        end = min(self.eval_end + 1, acts.shape[0])

        raw_preds = run_detect_loop(acts, flow_thresh, cd_same_lane, cd_same_hand, cd_other_hand, echo_ratio, hard_gap,
                                    excluded=EXCLUDED_LANES, start=start, end=end, top_k=top_k, cand_win=cand_win)

        if delay_fixed is not None:
            delay = int(delay_fixed)
        else:
            delay = estimate_delay([p["i"] for p in raw_preds if not p["blocked"]],
                                   [g["frame"] for g in self.gt_list])

        self.last_acts = acts.copy()
        self.last_delay = delay
        self.last_flow_thresh = flow_thresh                  # 絶対値 (Tier-2 はこちらを使う)
        self.last_thresh_ratio, self.last_key_pitch = thresh_ratio, self.key_pitch
        self.last_raw_preds = raw_preds
        self.last_hard_gap, self.last_cand_win = hard_gap, cand_win   # Tier-2 問い合わせ用に保持

        preds = []
        for rp in raw_preds:
            out_frame = rp["i"] + delay
            if out_frame < self.eval_start - EVAL_MARGIN:
                continue
            preds.append({
                "eid": len(preds), "i": rp["i"], "frame": out_frame, "tier": 1,
                "hand": "R" if rp["lane"] <= 5 else "L",           # 画面左レーン = 物理右手
                "status": rp["why"] or "ok",
                "cands": [(to_col(l), s) for l, s in rp["cands"]],  # 画面レーン -> 物理列
                "lane_conf": rp["lane_conf"], "strength": rp["strength"], "echo": rp["echo"],
                "dt_hand": rp["dt_hand"], "dt_lane": rp["dt_lane"], "n_pk": rp["n_pk"],
                # ---- 旧互換 ----
                "lane": rp["lane"], "is_blocked": rp["blocked"], "act": rp["act"],
                "cd_left": rp["cd_left"], "why": rp["why"],
            })
        preds = sorted(preds, key=lambda p: p["frame"])
        if em is not None:
            attach_col_probs(preds, em, thr_default=float(np.mean(flow_thresh)))
        if ex is not None:
            attach_exist_probs(preds, ex)
        self.last_events = preds            # Tier-2 の文脈特徴量 (遮断イベントの肩・直近の採用イベント) 用
        return preds

    def query_weak_peaks(self, f_lo, f_hi, hand=None, cols=None, frac=0.4, top_k=2, emission=None, exist=None):
        """Tier-2 オンデマンド問い合わせ。f_lo/f_hi は『推定打鍵フレーム(イベントの frame と同じ座標)』。
        直近の simulate_detection の acts/閾値/遅延/採用済みイベントを使い、閾値未満の弱ピークを返す。
        ※ simulate_detection を別パラメータで再実行すると last_* が上書きされるので、問い合わせは先に行うこと。"""
        em = _resolve_emission(emission)
        ex = _resolve_exist(exist)
        if em is not None:
            top_k = max(top_k, N_HAND_COLS)
        d = self.last_delay
        accepted = [(e["i"], e["lane"]) for e in self.last_raw_preds if not e["blocked"]]
        evs = find_weak_peaks(self.last_acts, self.last_flow_thresh, f_lo - d, f_hi - d, frac=frac, hand=hand, cols=cols,
                              excluded=EXCLUDED_LANES, accepted=accepted, min_gap=self.last_hard_gap,
                              top_k=top_k, cand_win=self.last_cand_win)
        for e in evs:
            e["frame"] = e["i"] + d
            e["cands"] = [(to_col(l), s) for l, s in e["cands"]]    # 画面レーン -> 物理列 (lane は旧互換のまま画面レーン)
        if em is not None:
            attach_col_probs(evs, em, thr_default=float(np.mean(self.last_flow_thresh)))
        if ex is not None:
            attach_exist_probs_t2(evs, self.last_events, ex)
        return evs