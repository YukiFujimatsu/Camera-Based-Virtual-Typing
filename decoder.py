"""
decoder.py：打鍵イベント（列確率 + 存在確率 + 時刻）-> かな文字列 のビーム探索デコーダ

構成
  DecoderConfig    全パラメータ。既定値 = 凍結設定（dev 2 動画 377 打鍵で選んだ値。test では変更しない）
  EventObs         1 イベント（from_row で log_events_*.csv / log_tier2_gap_queries_*.csv の行から作る）
  BeamCore         1 イベント分の探索（採用 / スキップ / ゴースト挿入）と確定判定の部品
  BeamDecoder      オフライン一括デコード decode(events) -> DecodeResult（参考。目的関数の最適解は脱落に崩壊する）
  RealtimeDecoder  表示（release）と確定（commit）の制御つき。push_events / tick / finalize -> Update（本番の経路）
  run_stream       イベントを到着時刻順に流して Update 列を返す（評価用）

依存：numpy、romaji.py、KanaLM（kana_lm.py）。core.py は import しない（cv2 / mediapipe 不要）
時間軸：t = i + delay（推定打鍵フレーム）/ u = i + detect_lag（イベントが使える最早フレーム）。delay=4 固定
列 col は物理キー列 0..9（core.to_col 済み）。M[x, c] は core.TOLERANT_LANE_MAP の許容列に均等配分
近似：手別の最終採用時刻はゴーストでは更新しない / 確定済み時刻より古い遅延イベントは捨てる
"""
from __future__ import annotations

import bisect
import json
import math
import time
from collections import defaultdict, namedtuple
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import romaji
from romaji import B_STATE, L2I, KeyAutomaton

# --- 1. 定数と列の対応行列 M ---
N_COLS = 10
NEG = -10 ** 9
_HI = {"R": 0, "L": 1}

_LETTER_COLS = {
    "q": (0,), "w": (0, 1), "e": (1, 2), "r": (2, 3), "t": (3, 4), "y": (4, 5), "u": (5, 6), "i": (6, 7), "o": (7, 8), "p": (8, 9),
    "a": (0,), "s": (1,), "d": (2,), "f": (3,), "g": (4,), "h": (5,), "j": (6,), "k": (7,), "l": (8,),
    "z": (0, 1), "x": (1, 2), "c": (2, 3), "v": (3, 4), "b": (4, 5), "n": (5, 6), "m": (6, 7),
}


def default_M() -> np.ndarray:
    """M[x, c] = P(col c | key x)。許容列に均等配分（a-z の 26 行）"""
    M = np.zeros((26, N_COLS))
    for ch, cs in _LETTER_COLS.items():
        M[L2I[ch], list(cs)] = 1.0 / len(cs)
    return M


def load_M(path: str) -> np.ndarray:
    """JSON（{"a": [10 個の数値], ...} か 26x10 の配列）。行は和 1 に正規化する"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    M = np.zeros((26, N_COLS))
    if isinstance(d, dict):
        for ch, row in d.items():
            M[L2I[ch]] = row
    else:
        M[:] = np.asarray(d, float)
    return M / np.maximum(M.sum(axis=1, keepdims=True), 1e-12)


# --- 2. 設定 ---
@dataclass
class DecoderConfig:
    """デコーダの全パラメータ。既定値は凍結した設定（dev で選んだ値）で、test では変えない"""
    # ---- 時間軸 [frame] ----
    delay: int = 4 # t = i + delay（推定打鍵フレーム。上流で固定）
    detect_lag: int = 2 # u = i + detect_lag（ピーク判定に acts[i+1] が必要 = フレーム i+2 で使える）
    csv_delay: int = 4 # log_tier2 に i 列が無いため、frame - csv_delay で逆算する
    # ---- 統合重み（全項が対数確率なので 1.0 が基準。w_l だけ dev で選んだ：0.75） ----
    w_l: float = 0.75 # LM + 綴り + オートマトン
    w_e: float = 1.0 # 列確率 -> 文字尤度
    w_x: float = 1.0 # 存在確率
    w_t: float = 1.0 # 打鍵間隔
    w_g: float = 1.0 # ゴースト (検出漏れ率)
    gamma_e: float = 1.0 # logE の指数
    kappa_p: float = 1.0 # 列確率を列の事前確率で割る強さ（1.0 = 尤度比。0 だと全スキップに崩壊する）
    col_prior_floor: float = 0.02 # 列の事前確率の下限（まれな列で尤度比が暴れないように）
    # ---- 探索 ----
    beam_width: int = 24
    beam_delta: float = 12.0 # 最良からこの nats 以内だけ残す
    char_prune_nats: float = 6.5 # イベントの logE 最大値からこれ以上低い文字は採用候補にしない
    hard_gap: int = 3 # 同じ手の 2 打鍵の最小間隔 [F]（上流の hard_gap と同じ）
    incomplete_penalty: float = 6.0 # 終端でモーラが途中の仮説への罰
    cache_size: int = 50000
    # ---- 欠落（ゴースト）。既定は無効（m_max=0）：有効にすると誤りが +42 件増える（ablation） ----
    m_max: int = 0
    k_ghost: int = 4 # ゴーストに使う文字数（LM 上位）
    ghost_min_gap: float = 8.0 # m 個のゴーストを許す最小間隔 = max(ghost_min_gap, ghost_gap_per*(m+1))
    ghost_gap_per: float = 4.0
    ghost_max_gap: float = 40.0 # これ以上の間隔は『休止』とみなしゴーストを入れない
    ghost_delta: float = 6.0 # 最良仮説からこの nats 以内の仮説だけゴーストを展開する
    ghost_keep: int = 8 # 各 m で残すゴースト列の候補数（スコア上位）
    miss_col0: float = 0.25 # col0（a/q/z）の検出漏れ率
    miss_other: float = 0.10
    # ---- 存在確率（イベント種別ごとの π = 本物の打鍵である確率） ----
    pi_floor: float = 0.03 # 仮置き（実測していない）
    pi_cd: float = 0.15 # 仮置き（実測していない）
    rho_t2: float = 0.88 # Tier-2 の p_exist = 欠落かつ Top-1 列が正しい確率 -> ÷ρ で存在確率に
    pi_ok_default: float = 0.96
    pi_weak_default: float = 0.20
    pi_min: float = 1e-3
    pi_max: float = 0.999
    # ---- 打鍵間隔：Gamma(kappa_gap, tempo0/kappa_gap) + 休止（指数）+ 短間隔（一様）。dev の GT 間隔から最尤推定 ----
    kappa_gap: float = 7.65
    tempo0: float = 6.05
    eps_pause: float = 0.232
    lam_pause: float = 0.0475
    eps_burst: float = 0.02 # 両手がほぼ同時の打鍵（間隔が 0〜burst_len）用の一様成分
    burst_len: float = 4.0
    gap_ref: bool = True # True: 間隔の密度を基準密度 1/tempo0（偽イベントが任意の時刻に出る密度）で割る
    # ---- 表示・確定 ----
    tau_show: float = 0.85 # 事後確率がこれ以上なら即表示
    wait_max: int = 4 # 即表示できないとき、最大でこれだけ待つ [F]
    r_max: int = 6 # 訂正できるキー数
    a_max: int = 45 # これより古い打鍵は確定 [F]
    p_flush: int = 40 # この無入力で全確定 [F]
    conv_margin: float = 8.0 # 収束判定に使う仮説の範囲（最良からの nats）

    def to_dict(self) -> dict:
        """全パラメータを辞書にする（JSON 保存用）"""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "DecoderConfig":
        """未知のキーは無視する（旧版の JSON を読めるようにするため）"""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def worst_latency(self, compute: int = 1) -> int:
        """打鍵フレーム t から見た ok イベントの最悪の表示遅延 [F]（負なら先出し）。目標は 5F 未満"""
        return self.wait_max + compute - (self.delay - self.detect_lag)

    def warnings(self) -> List[str]:
        """設定の矛盾を警告文のリストで返す（最悪表示遅延が 5F 以上、ghost_min_gap が小さい、eps の和が 1 以上）"""
        w = []
        if self.worst_latency() >= 5:
            w.append(f"最悪表示遅延 {self.worst_latency()}F >= 5F: wait_max を下げてください")
        if self.ghost_min_gap < 2 * self.hard_gap + 2:
            w.append("ghost_min_gap が小さく、ゴーストが hard_gap と干渉する可能性があります")
        if self.eps_pause + self.eps_burst >= 1.0:
            w.append("eps_pause + eps_burst >= 1")
        return w


# --- 3. データ構造 ---
KeyOut = namedtuple("KeyOut", ["key", "eid", "t", "ghost"]) # eid=-1 はゴースト（映像に無い打鍵）


def _fin(x):
    """x を有限の float にする。変換できない値・nan・inf は None"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


@dataclass(eq=False)
class EventObs:
    """1 イベント。デコーダが見る観測（時刻・手・種別・列確率 q・存在確率 π）をまとめたもの"""
    eid: int
    t: int # 推定打鍵フレーム（= i + delay）
    u: int # 使える最早フレーム（= i + detect_lag）
    hand: str # "R" / "L"
    kind: str # ok / floor / cooldown / weak
    q: np.ndarray # P(col 0..9)
    pi: float # 本物の打鍵である確率
    arrive: Optional[int] = None # デコーダへ渡す frame（None なら u）。Tier-2 の弱ピークは窓の後ろ側の採用イベントの u
    strength: float = float("nan")
    cache: object = field(default=None, repr=False)

    @classmethod
    def from_row(cls, row, cfg: DecoderConfig, eid=None, kind=None) -> "EventObs":
        """log_events_*.csv の行（kind=None なら status 列を使う）/ log_tier2_gap_queries_*.csv の行（kind='weak', eid を渡す）"""
        kind = kind or str(row.get("status", "ok"))
        if kind not in ("ok", "floor", "cooldown", "weak"):
            raise ValueError(f"未知の kind: {kind!r}")
        i = _fin(row.get("i"))
        if i is None:
            fr = _fin(row.get("frame"))
            if fr is None:
                raise ValueError("行に i も frame もありません")
            i = fr - cfg.csv_delay
        i = int(round(i))
        vals = [_fin(row.get(f"p{c}")) for c in range(N_COLS)]
        if any(v is None for v in vals):
            raise ValueError("p0..p9 がありません (emission を付けて evaluate を実行したログか確認してください)")
        q = np.asarray(vals, float)
        q = q / q.sum()
        if kind == "ok":
            ps = _fin(row.get("p_spur"))
            pi = cfg.pi_ok_default if ps is None else 1.0 - ps
        elif kind == "weak":
            pe = _fin(row.get("p_exist"))
            pi = cfg.pi_weak_default if pe is None else pe / cfg.rho_t2
        elif kind == "floor":
            pi = cfg.pi_floor
        else:
            pi = cfg.pi_cd
        e = _fin(row.get("eid")) if eid is None else eid
        if e is None:
            raise ValueError("eid がありません")
        hand = str(row["hand"])
        if hand not in _HI:
            raise ValueError(f"hand が R/L ではありません: {hand!r}")
        st = _fin(row.get("strength"))
        return cls(eid=int(e), t=i + cfg.delay, u=i + cfg.detect_lag, hand=hand, kind=kind, q=q,
                   pi=float(min(max(pi, cfg.pi_min), cfg.pi_max)), strength=float("nan") if st is None else st)


class Node:
    """採用した打鍵（またはゴースト）1 つ。親へのポインタで仮説の履歴を共有する"""
    __slots__ = ("parent", "key", "eid", "t", "pos", "ghost", "emit", "state", "ctx", "depth", "done")

    def __init__(self, parent, key, eid, t, pos, ghost, emit, state, ctx):
        self.parent, self.key, self.eid, self.t, self.pos = parent, key, eid, t, pos
        self.ghost, self.emit, self.state, self.ctx = ghost, emit, state, ctx
        self.depth = 0 if parent is None else parent.depth + 1
        self.done = False # 確定済み（chain() はここで止まる）


class Hyp:
    """ビーム上の 1 仮説。score = 累積スコア、state / ctx = オートマトンの状態と LM の文脈、
    th = 手別の最終採用時刻、node = 履歴の末尾"""
    __slots__ = ("score", "state", "ctx", "th", "node")

    def __init__(self, score, state, ctx, th, node):
        self.score, self.state, self.ctx, self.th, self.node = score, state, ctx, th, node # th = (R の最終採用 t, L の最終採用 t)

    def key(self):
        """仮説の同一性を決めるキー（状態, 文脈, 手別の最終採用時刻）"""
        return (self.state, self.ctx, self.th)


@dataclass
class DecodeResult:
    """BeamDecoder.decode の結果。keys = 採用したキー列、text = かな、score = 終端込みのスコア"""
    keys: List[KeyOut]
    text: str # かな（終端でモーラが途中ならローマ字のまま末尾に付く）
    score: float
    valid: bool # 終端でモーラが完結しているか

    @property
    def key_string(self) -> str:
        """採用したキーを連結した文字列"""
        return "".join(k.key for k in self.keys)


@dataclass
class Update:
    """RealtimeDecoder の 1 回の更新。確定済みの部分と、未確定（表示中）の部分を持つ"""
    now: int
    committed_text: str
    tentative_text: str
    committed_keys: List[KeyOut]
    tentative_keys: List[KeyOut]
    released: List[int] # この更新で初めて表示対象になったイベントの eid
    corrected: int # 前回の表示（かな部分）から書き換わった末尾の文字数（モーラ完成による置換は数えない）

    @property
    def text(self) -> str:
        """確定済み + 未確定の全文"""
        return self.committed_text + self.tentative_text


# --- 4. 探索の中核 ---
class BeamCore:
    """1 イベント分のビーム探索と、確定判定に使う部品。
    score = w_l*log P_LM(キー | 状態, ctx) + w_e*log E(キー) + w_x*[log π（採用）| log(1-π)（スキップ）]
            + w_t*log f_gap(採用間隔) + w_g*log μ(ゴースト)
    E(x) = Σ_c M[x,c] * q(c) / prior(c)^kappa_p（列確率 q を尤度比にして文字尤度へ）"""
    def __init__(self, lm, cfg: DecoderConfig, automaton: Optional[KeyAutomaton] = None, M=None, letter_prior=None,
                 expand_cache: Optional[dict] = None):
        """expand_cache: (状態, ctx) -> 遷移 のキャッシュ。同じ（lm, 綴り表）のデコーダ間で共有してよい"""
        self.lm, self.cfg = lm, cfg
        self.A = automaton if automaton is not None else KeyAutomaton()
        self.row_fn = lm.row_stream
        self.M = default_M() if M is None else np.asarray(M, dtype=float)
        if self.M.shape != (26, N_COLS):
            raise ValueError(f"M は (26, {N_COLS}) が必要: {self.M.shape}")
        Mn = self.M / np.maximum(self.M.sum(axis=1, keepdims=True), 1e-12)
        miss_col = np.full(N_COLS, cfg.miss_other)
        miss_col[0] = cfg.miss_col0
        self.log_miss = [float(x) for x in np.log(np.clip(Mn @ miss_col, 1e-6, 1.0))]
        if cfg.kappa_p > 0:
            lp = np.full(26, 1.0 / 26) if letter_prior is None else np.asarray(letter_prior, float)
            cp = (lp / lp.sum()) @ Mn
            self.col_prior = np.maximum(cp / cp.sum(), cfg.col_prior_floor)
        else:
            self.col_prior = None
        self._tag = object()
        self._xc: Dict = expand_cache if expand_cache is not None else {}
        self._n_idx, self._n_w = self.A.ent[self.A.n_node] # 'n' で始まるモーラ（終端の「ん」の確率用）

    # ---- 基本部品 ----
    def init_hyp(self) -> Hyp:
        """空の初期仮説（文頭の文脈、オートマトンはモーラ境界、手別の最終採用時刻は未設定）"""
        return Hyp(0.0, B_STATE, self.lm.start_ctx, (NEG, NEG), None)

    def logE(self, ev: EventObs) -> List[float]:
        """イベントの列確率 q から、26 文字それぞれの対数尤度 log E(x) を求める（イベントごとにキャッシュ）"""
        c = ev.cache
        if c is not None and c[0] is self._tag:
            return c[1]
        q = np.asarray(ev.q, float)
        if self.col_prior is not None:
            q = q / self.col_prior ** self.cfg.kappa_p
        E = self.M @ q
        arr = (self.cfg.gamma_e * np.log(np.maximum(E, 1e-12))).tolist()
        ev.cache = (self._tag, arr)
        return arr

    def expand(self, state, ctx):
        """(キー, 添字, 次状態, emit, 次 ctx, log prob) のリスト。(状態, ctx) ごとにキャッシュ"""
        key = (state, ctx)
        v = self._xc.get(key)
        if v is None:
            if len(self._xc) >= self.cfg.cache_size:
                self._xc.clear()
            v = []
            for t in self.A.expand(state, ctx, self.row_fn):
                v.append((t.key, L2I[t.key], t.state, t.emit,
                          self.lm.norm_ctx(ctx + t.emit) if t.emit else ctx,
                          math.log(max(t.prob, 1e-12))))
            self._xc[key] = v
        return v

    def log_gap(self, g, n=1) -> float:
        """採用間隔 g [F] の対数密度。n = 間に挟むゴースト数 + 1（Gamma の和は形状を n 倍にするだけ）"""
        cfg = self.cfg
        gg = max(float(g), 0.5)
        theta = cfg.tempo0 / cfg.kappa_gap
        shape = n * cfg.kappa_gap
        eps, lam = cfg.eps_pause, cfg.lam_pause
        lg = (shape - 1.0) * math.log(gg) - gg / theta - shape * math.log(theta) - math.lgamma(shape)
        terms = [math.log(max(1.0 - eps - cfg.eps_burst, 1e-6)) + lg,
                 math.log(max(eps, 1e-6)) + math.log(lam) - lam * gg]
        if n == 1 and gg <= cfg.burst_len:
            terms.append(math.log(cfg.eps_burst) - math.log(cfg.burst_len))
        mx = max(terms)
        lse = mx + math.log(sum(math.exp(x - mx) for x in terms))
        return lse + math.log(cfg.tempo0) if cfg.gap_ref else lse

    # ---- 1 イベント分の探索 ----
    def step(self, beam: List[Hyp], ev: EventObs, pos: int) -> List[Hyp]:
        """ビーム beam を、位置 pos のイベント ev で 1 つ進める。各仮説をスキップ / 採用（ゴースト m 個 + 文字）に展開し、
        上位 beam_width 件のうち、最良から beam_delta 以内のものだけ残す"""
        cfg = self.cfg
        if not beam:
            beam = [self.init_hyp()]
        lE = self.logE(ev)
        thr = max(lE) - cfg.char_prune_nats
        pi = min(max(float(ev.pi), cfg.pi_min), cfg.pi_max)
        l_skip = cfg.w_x * math.log(1.0 - pi)
        l_take = cfg.w_x * math.log(pi)
        hi, t = _HI[ev.hand], ev.t
        wl, we, wg, wt = cfg.w_l, cfg.w_e, cfg.w_g, cfg.w_t
        out: Dict = {}
        gap_cache: Dict = {}
        best0 = max(h.score for h in beam)

        for h in beam:
            # (1) スキップ
            s0 = h.score + l_skip
            k0 = (h.state, h.ctx, h.th)
            o = out.get(k0)
            if o is None or s0 > o.score:
                out[k0] = Hyp(s0, h.state, h.ctx, h.th, h.node)
            # (2) 採用（ゴースト m 個 + 文字）
            if t - h.th[hi] < cfg.hard_gap:
                continue
            t_last = max(h.th)
            g = None if t_last <= NEG // 2 else t - t_last
            th2 = (t, h.th[1]) if hi == 0 else (h.th[0], t)
            by_m = [[(h.score, h.state, h.ctx, ())]]
            if g is not None and g < cfg.ghost_max_gap and h.score >= best0 - cfg.ghost_delta:
                for m in range(1, cfg.m_max + 1):
                    if g < max(cfg.ghost_min_gap, cfg.ghost_gap_per * (m + 1)):
                        break
                    nxt = []
                    for sc, st, cx, gl in by_m[m - 1]:
                        trs = self.expand(st, cx)
                        top = trs if len(trs) <= cfg.k_ghost else sorted(trs, key=lambda r: -r[5])[:cfg.k_ghost]
                        for key, ki, st2, em, cx2, lp in top:
                            nxt.append((sc + wl * lp + wg * self.log_miss[ki], st2, cx2, gl + ((key, st2, em, cx2),)))
                    if len(nxt) > cfg.ghost_keep:
                        nxt.sort(key=lambda r: -r[0])
                        del nxt[cfg.ghost_keep:]
                    by_m.append(nxt)
            for m, prefs in enumerate(by_m):
                if g is None:
                    tm = 0.0
                else:
                    tm = gap_cache.get((g, m))
                    if tm is None:
                        tm = gap_cache[(g, m)] = wt * self.log_gap(g, m + 1)
                base = tm + l_take
                for sc, st, cx, gl in prefs:
                    for key, ki, st2, em, cx2, lp in self.expand(st, cx):
                        le = lE[ki]
                        if le < thr:
                            continue
                        s = sc + base + wl * lp + we * le
                        k2 = (st2, cx2, th2)
                        o = out.get(k2)
                        if o is not None and o.score >= s:
                            continue
                        node = h.node
                        for j, (gk, gst, gem, gcx) in enumerate(gl, 1):
                            node = Node(node, gk, ev.eid, int(round(t_last + j * g / (m + 1.0))), pos, True, gem, gst, gcx)
                        node = Node(node, key, ev.eid, t, pos, False, em, st2, cx2)
                        out[k2] = Hyp(s, st2, cx2, th2, node)

        new = sorted(out.values(), key=lambda x: -x.score)[:cfg.beam_width]
        top = new[0].score
        return [x for x in new if x.score >= top - cfg.beam_delta]

    # ---- 終端 ----
    def finish(self, h: Hyp) -> Tuple[float, tuple, bool]:
        """終端で仮説を確定したときの (スコア, 追加トークン, モーラが完結しているか)"""
        cfg = self.cfg
        tail = self.A.flush(h.state)
        if tail is None:
            return h.score - cfg.incomplete_penalty, (), False
        sc = h.score
        if tail: # n ノードの「ん」
            p = self.row_fn(h.ctx)
            pn = float(p[romaji.HATSUON_ID])
            nm = float((p[self._n_idx] * self._n_w).sum())
            sc += cfg.w_l * math.log(max(pn / max(pn + nm, 1e-12), 1e-6))
        return sc, tail, True

    # ---- 履歴の操作 ----
    @staticmethod
    def chain(node) -> List[Node]:
        """確定済みでない祖先を古い順に返す"""
        out = []
        n = node
        while n is not None and not n.done:
            out.append(n)
            n = n.parent
        out.reverse()
        return out

    @staticmethod
    def descends(node, anc: Node) -> bool:
        """node が anc の子孫（anc 自身を含む）か"""
        n = node
        while n is not None and n.depth > anc.depth:
            n = n.parent
        return n is anc

    def common_prefix(self, hyps: Sequence[Hyp]) -> List[Node]:
        """仮説 hyps の履歴（chain）が全員で共有している先頭部分を、古い順に返す"""
        chains = [self.chain(h.node) for h in hyps]
        if not chains:
            return []
        L = min(len(c) for c in chains)
        i = 0
        while i < L and all(c[i] is chains[0][i] for c in chains):
            i += 1
        return chains[0][:i]

    @staticmethod
    def role(node, pos: int) -> tuple:
        """位置 pos のイベントで、この仮説が打ったキー列（ゴースト + 文字）。空ならスキップ"""
        ks = []
        n = node
        while n is not None and not n.done and n.pos >= pos:
            if n.pos == pos:
                ks.append(n.key)
            n = n.parent
        ks.reverse()
        return tuple(ks)

    def role_posteriors(self, beam: List[Hyp], pos: int) -> Dict[tuple, float]:
        """ビームの各仮説のスコアから事後確率を作り、位置 pos のイベントでの役割（打ったキー列）ごとに足し合わせる"""
        top = beam[0].score
        ws = [math.exp(h.score - top) for h in beam]
        z = sum(ws)
        d: Dict[tuple, float] = {}
        for h, w in zip(beam, ws):
            r = self.role(h.node, pos)
            d[r] = d.get(r, 0.0) + w / z
        return d

    def pending_text(self, state) -> str:
        """状態が綴りの途中（NODE）なら、そこまでに打った未確定のローマ字。それ以外は空文字"""
        return self.A.prefix[state[1]] if state[0] == romaji.S_NODE else ""

    @staticmethod
    def text_of(nodes: Sequence[Node]) -> str:
        """ノード列のかな表記を連結する"""
        return "".join(romaji.ids_to_text(n.emit) for n in nodes)

    @staticmethod
    def keys_of(nodes: Sequence[Node]) -> List[KeyOut]:
        """ノード列を KeyOut のリストにする（ゴーストは eid=-1）"""
        return [KeyOut(n.key, -1 if n.ghost else n.eid, n.t, n.ghost) for n in nodes]


# --- 5. オフライン（一括） ---
class BeamDecoder:
    """ビーム探索でイベント列を一括デコードする（オフライン。参考用）"""
    def __init__(self, lm, cfg: Optional[DecoderConfig] = None, automaton=None, M=None, letter_prior=None,
                 expand_cache=None):
        self.cfg = cfg or DecoderConfig()
        self.core = BeamCore(lm, self.cfg, automaton, M, letter_prior, expand_cache)

    def decode(self, events: Sequence[EventObs]) -> DecodeResult:
        """全イベントを時刻順に処理し、終端コスト込みで最良の仮説を結果にする"""
        core = self.core
        evs = sorted(events, key=lambda e: (e.t, e.eid))
        beam = [core.init_hyp()]
        for pos, ev in enumerate(evs):
            beam = core.step(beam, ev, pos)
        best = None
        for h in beam:
            sc, tail, ok = core.finish(h)
            if best is None or sc > best[0]:
                best = (sc, tail, ok, h)
        sc, tail, ok, h = best
        nodes = core.chain(h.node)
        text = core.text_of(nodes) + romaji.ids_to_text(tail) + ("" if ok else core.pending_text(h.state))
        return DecodeResult(keys=core.keys_of(nodes), text=text, score=sc, valid=ok)


# --- 6. リアルタイム（表示と確定の制御） ---
class _Slot:
    """未確定のイベント 1 つ。到着フレーム arrive、表示済みか released、処理後のビーム snap を持つ"""
    __slots__ = ("ev", "arrive", "released", "snap")

    def __init__(self, ev, arrive, released):
        self.ev, self.arrive, self.released, self.snap = ev, arrive, released, None


class RealtimeDecoder:
    """表示（release）と確定（commit）を制御するリアルタイムデコーダ。公開 API は push_events / tick / finalize。
    release（表示）：事後確率 >= tau_show なら即表示、そうでなければ wait_max まで待つ。
    commit（確定）：ビーム内の収束 / 年齢（r_max キー・a_max フレーム）/ 休止（p_flush）で確定する。確定は表示済みの範囲まで"""
    def __init__(self, lm, cfg: Optional[DecoderConfig] = None, automaton=None, M=None, letter_prior=None,
                 expand_cache=None):
        self.cfg = cfg or DecoderConfig()
        self.core = BeamCore(lm, self.cfg, automaton, M, letter_prior, expand_cache)
        self.reset()

    def reset(self):
        """内部状態を初期化する"""
        self.base: List[Hyp] = [self.core.init_hyp()] # 確定済み位置のビーム
        self.slots: List[_Slot] = [] # 未確定のイベント（時刻順）と、処理後のビームのスナップショット
        self.offset = 0 # slots[0] の絶対位置（Node.pos と同じ座標）
        self.c_keys: List[KeyOut] = []
        self.c_text = ""
        self.c_state = B_STATE
        self.commit_t = NEG
        self.last_u: Optional[int] = None
        self.n_late = 0
        self._newly: List[int] = []
        self._prev_kana = ""
        self._sig = ("", 0, "")

    # ---- 公開 API ----
    def push_events(self, events: Sequence[EventObs], now: int) -> Optional[Update]:
        """時刻 now に届いたイベントを加える。遅れて届いたものは時刻順の位置に差し込み、そこから先のビームを作り直す。更新があれば Update を返す"""
        have = {s.ev.eid for s in self.slots}
        new = []
        for ev in events or []:
            if ev.t <= self.commit_t:
                self.n_late += 1
                continue
            if ev.eid in have:
                continue
            have.add(ev.eid)
            new.append(ev)
        if new:
            self.last_u = now
            new.sort(key=lambda e: (e.t, e.eid))
            p0 = None
            for ev in new:
                keys = [(s.ev.t, s.ev.eid) for s in self.slots]
                idx = bisect.bisect_right(keys, (ev.t, ev.eid))
                self.slots.insert(idx, _Slot(ev, now, idx < self._n_rel())) # 表示済みの区間に遅れて入るものは即表示
                if p0 is None:
                    p0 = idx
            beam = self.base if p0 == 0 else self.slots[p0 - 1].snap
            for k in range(p0, len(self.slots)):
                s = self.slots[k]
                beam = self.core.step(beam, s.ev, self.offset + k)
                s.snap = beam
        return self._after(now)

    def tick(self, now: int) -> Optional[Update]:
        """イベントが無いフレームの処理。p_flush フレーム入力が無ければ全確定し、そうでなければ表示・確定の判定だけ行う"""
        if self.slots and self.last_u is not None and now - self.last_u >= self.cfg.p_flush:
            self._flush(now)
            return self._make_update(now)
        return self._after(now)

    def finalize(self, now: int) -> Update:
        """入力の終わり。残りを全て表示・確定して、最後の Update を返す"""
        self._flush(now)
        return self._make_update(now, force=True)

    # ---- 内部 ----
    def beam(self) -> List[Hyp]:
        """現在のビーム（最後のスロットのスナップショット。スロットが無ければ確定位置のビーム）"""
        return self.slots[-1].snap if self.slots else self.base

    def _n_rel(self) -> int:
        """先頭から連続して表示済み（released）のスロット数"""
        n = 0
        for s in self.slots:
            if not s.released:
                break
            n += 1
        return n

    def _after(self, now: int) -> Optional[Update]:
        """表示判定 -> 確定（できる限り繰り返す）-> Update の作成"""
        self._release(now)
        while self._commit_once(now):
            pass
        return self._make_update(now)

    def _release(self, now: int):
        """表示してよいイベントを先頭から順に表示済みにする。事後確率が tau_show 以上、または到着から wait_max フレーム経過したら表示"""
        if not self.slots:
            return
        beam = self.beam()
        for k, s in enumerate(self.slots):
            if s.released:
                continue
            if now >= s.arrive + self.cfg.wait_max:
                ok = True
            else:
                ok = max(self.core.role_posteriors(beam, self.offset + k).values()) >= self.cfg.tau_show
            if not ok:
                break
            s.released = True
            self._newly.append(s.ev.eid)

    def _commit_once(self, now: int) -> bool:
        """確定できる位置があれば 1 回確定して True を返す。収束した共通の接頭と、年齢（r_max キー・a_max フレーム）で決める。確定は表示済みの範囲まで"""
        n_rel = self._n_rel()
        if n_rel == 0:
            return False
        cfg, core = self.cfg, self.core
        max_pos = self.offset + n_rel - 1 # 確定してよいのは表示済みの範囲まで
        beam = self.beam()
        best = beam[0]
        cut = None
        # (a) 収束：最良に近い全仮説が共有する接頭
        group = [h for h in beam if h.score >= best.score - cfg.conv_margin]
        for nd in reversed(core.common_prefix(group)):
            if not nd.ghost and nd.pos <= max_pos:
                cut = nd
                break
        # (b) 年齢：末尾 r_max キーより古い / a_max フレームより古い
        chain = core.chain(best.node)
        n_old = max(0, len(chain) - cfg.r_max)
        for idx, nd in enumerate(chain):
            if (idx < n_old or nd.t < now - cfg.a_max) and nd.pos <= max_pos and not nd.ghost:
                if cut is None or nd.depth > cut.depth:
                    cut = nd
        if cut is None:
            return False
        self._do_commit(cut)
        return True

    def _append_chain(self, nodes: Sequence[Node]):
        """ノード列を、確定済みの c_keys / c_text に追加する"""
        for nd in nodes:
            self.c_keys.append(KeyOut(nd.key, -1 if nd.ghost else nd.eid, nd.t, nd.ghost))
            self.c_text += romaji.ids_to_text(nd.emit)

    def _do_commit(self, cut: Node):
        """ノード cut までを確定する。cut の子孫でない仮説をビームから除き、確定済みのスロットを捨てる"""
        core = self.core
        self._append_chain(core.chain(cut))
        self.c_state = cut.state
        self.commit_t = max(self.commit_t, cut.t)
        n_rm = max(1, min(cut.pos - self.offset + 1, len(self.slots)))
        base = [h for h in self.slots[n_rm - 1].snap if core.descends(h.node, cut)]
        for s in self.slots[n_rm:]:
            s.snap = [h for h in s.snap if core.descends(h.node, cut)]
        if not base: # 通常は起きない（保険）：確定位置から作り直す
            base = [Hyp(0.0, cut.state, cut.ctx, (NEG, NEG), cut)]
        del self.slots[:n_rm]
        self.offset += n_rm
        cut.done = True
        cut.parent = None
        self.base = base

    def _flush(self, now: int):
        """全イベントを表示し、終端コスト込みの最良仮説で全て確定する。ctx は残し、状態とタイミングだけ初期化"""
        core = self.core
        for s in self.slots:
            if not s.released:
                s.released = True
                self._newly.append(s.ev.eid)
        best = None
        for h in self.beam():
            sc, tail, ok = core.finish(h)
            if best is None or sc > best[0]:
                best = (sc, tail, ok, h)
        sc, tail, ok, h = best
        self._append_chain(core.chain(h.node))
        self.c_text += romaji.ids_to_text(tail)
        ctx = h.ctx
        if ok:
            ctx = core.lm.norm_ctx(h.ctx + tail)
        else:
            self.c_text += core.pending_text(h.state)
        if self.slots:
            self.commit_t = max(self.commit_t, self.slots[-1].ev.t)
        self.offset += len(self.slots)
        self.slots = []
        self.c_state = B_STATE
        self.base = [Hyp(0.0, B_STATE, ctx, (NEG, NEG), None)]

    def _make_update(self, now: int, force: bool = False) -> Optional[Update]:
        """現在の表示（確定済み + 未確定）から Update を作る。前回の表示から書き換わった末尾の文字数 corrected も数える。表示が変わっていなければ None（force=True なら必ず返す）"""
        core = self.core
        best = self.beam()[0]
        upto = self.offset + self._n_rel() - 1
        nodes = [nd for nd in core.chain(best.node) if nd.pos <= upto]
        t_kana = core.text_of(nodes)
        state = nodes[-1].state if nodes else self.c_state
        t_text = t_kana + core.pending_text(state)
        t_keys = core.keys_of(nodes)
        kana = self.c_text + t_kana
        cp, m = 0, min(len(kana), len(self._prev_kana))
        while cp < m and kana[cp] == self._prev_kana[cp]:
            cp += 1
        corrected = len(self._prev_kana) - cp
        released, self._newly = self._newly, []
        sig = (self.c_text + t_text, len(self.c_keys), "".join(k.key for k in t_keys))
        if not force and not released and sig == self._sig:
            return None
        self._prev_kana, self._sig = kana, sig
        return Update(now=now, committed_text=self.c_text, tentative_text=t_text, committed_keys=list(self.c_keys),
                      tentative_keys=t_keys, released=released, corrected=corrected)


def run_stream(dec: RealtimeDecoder, events: Sequence[EventObs], timings: Optional[Dict[str, list]] = None) -> List[Update]:
    """イベントを到着フレーム（arrive、無ければ u）の順に 1 フレームずつ流し、更新のあったフレームの Update を集める。最後に finalize。
    timings = {"push": [], "tick": []} を渡すと、push_events / tick の 1 回ごとの所要時間 [秒] を追記する"""
    dec.reset()
    sched = defaultdict(list)
    for ev in events:
        sched[ev.arrive if ev.arrive is not None else ev.u].append(ev)
    if not sched:
        return [dec.finalize(0)]
    t0 = min(sched)
    t1 = max(sched) + dec.cfg.p_flush + dec.cfg.wait_max + 2
    ups: List[Update] = []
    for now in range(t0, t1 + 1):
        evs = sched.get(now)
        c0 = time.perf_counter()
        up = dec.push_events(evs, now) if evs else dec.tick(now)
        if timings is not None:
            timings["push" if evs else "tick"].append(time.perf_counter() - c0)
        if up is not None:
            ups.append(up)
    ups.append(dec.finalize(t1 + 1))
    return ups