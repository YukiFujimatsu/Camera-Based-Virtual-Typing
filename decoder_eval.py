#!/usr/bin/env python
# coding: utf-8
"""
decoder_eval.py : デコーダ (decoder.py) の評価モジュール。実行は evaluate_decoder.ipynb から行う

入力 (EvalOptions.dir 内、動画ごと。evaluate.py の出力を _001 / _002 付きで保存し直したもの)
    log_events_{vid}.csv              全イベント (ok / floor / cooldown。p0..p9, p_spur 付き)
    log_main_evaluation_{vid}.csv     DP アライメント (GT の文字列・letter-only 化・非文字 GT の位置)
    log_tier2_gap_queries_{vid}.csv   (任意) 間隔窓の弱ピーク候補 (p0..p9, p_exist 付き)
出力
    log_decoder_keys_{vid}.csv / log_decoder_updates_{vid}.csv  (EvalOptions.dump_dir)
    decoder_params.json (run_tune のとき) / レポート txt (save_report)

流れ: load_session -> report_header -> [run_cv / run_tune] -> evaluate_all -> [run_ablation] -> [run_timing] -> save_report
依存: numpy / pandas / tabulate、romaji.py / kana_lm.py / decoder.py (core.py は不要)
注意: 001 は flow の最適化に、002 は列確率・存在確率の校正に使われている。真の汎化は test 動画 (新規撮影) で見る
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from collections import Counter, defaultdict
from typing import Dict, List
from scipy.optimize import minimize
from scipy.special import gammaln, gammainc

import numpy as np
import pandas as pd

import romaji
from romaji import L2I, LETTERS, B_STATE, S_B, KeyAutomaton, SpellTable
from decoder import BeamDecoder, DecoderConfig, EventObs, RealtimeDecoder, Hyp, NEG, _HI, default_M, load_M
from kana_lm import KanaLM, MixLM, evaluate_lm, build_model, make_reader, line_to_tokens, shingles

WEAK_EID0 = 100000
ALL_KINDS = ("ok", "floor", "cooldown", "weak")
GT_ST = ("Correct", "Substitution", "Deletion")
L_B0 = "B0 列内で最頻の文字 (ok のみ, LM なし)"
L_B1 = "B1 列確率 x 文字 unigram (ok のみ)"
L_B2 = "B2 文字 4-gram (ok のみ, オートマトンなし)"
L_OFF = "デコーダ offline"
L_RT = "デコーダ realtime (表示・確定制御つき)"


# ============================================================
# 設定・レポート・セッション
# ============================================================
@dataclasses.dataclass
class EvalOptions:
    dir: str = "."                  # ログ CSV のあるフォルダ
    letter_only: bool = True        # 非文字キー (Space/Enter/Backspace/. など) に対応するイベントを除く
    no_weak: bool = False           # True なら Tier-2 の弱ピークを使わない
    no_baselines: bool = False      # True なら B0〜B2 を省く
    nl_tol: int = 3                 # 非文字 GT の何フレーム以内のイベント (遮断・弱ピーク含む) を除くか
    chunk_gap: int = 45             # 参照かなのチャンクを切る無打鍵フレーム数
    compute_frames: int = 1         # 表示遅延に足す計算時間 [F]
    fit_spell: bool = False         # run_cv で、綴り重みを学習側の動画だけで EM 学習する
    dump_dir: str = "."             # log_decoder_*.csv の出力先
    b2_max_lines: int = 200000      # B2 (文字 n-gram) の学習に使うコーパス行数の上限


class Report:
    def __init__(self):
        self.lines: List[str] = []

    def say(self, s=""):
        print(s)
        self.lines.append(str(s))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


@dataclasses.dataclass
class Session:
    opt: EvalOptions
    dev: List[str]
    test: List[str]
    lm: object
    M: np.ndarray
    table: SpellTable
    cfg0: DecoderConfig             # 既定 (または --config で渡した) 設定
    cfg: DecoderConfig              # 評価に使う設定 (run_tune すると調整後になる)
    vds: Dict[str, "VideoData"]
    fac: "Factory"
    ng: object
    rep: Report = dataclasses.field(default_factory=Report)
    per: Dict = dataclasses.field(default_factory=dict)
    lat_all: Dict = dataclasses.field(default_factory=lambda: defaultdict(list))

    @property
    def vids(self) -> List[str]:
        return self.dev + self.test

    def say(self, s=""):
        self.rep.say(s)


# ============================================================
# 小道具
# ============================================================
def sweep(S: Session, overrides, vids=None, kinds=ALL_KINDS, mode="offline"):
    """DecoderConfig の差分ごとにデコードし、出力キー数と S/D/I を表にする。overrides = [(名前, {設定名: 値}), ...]。mode = 'offline' / 'realtime'"""
    vids = list(vids or S.vids)
    rows = []
    for name, ov in overrides:
        c = dataclasses.replace(S.cfg, **ov)
        scs, nout = [], 0
        for v in vids:
            evs = select(S.vds[v].events, kinds)
            d = decode_realtime(S.fac, c, evs) if mode == "realtime" else decode_offline(S.fac, c, evs)
            scs.append(score(S.vds[v], d["key_string"], d["text"], S.fac.A))
            nout += len(d["key_string"])
        p = pooled(scs)
        rows.append({"条件": name, "出力キー数": f"{nout} / GT {p['n']}", "letter CER": f"{p['cer']:.2%}",
                     "S/D/I": f"{p['S']}/{p['D']}/{p['I']}", "かな CER": f"{p['kcer']:.2%}"})
        print(f"  ... {name}: 出力 {nout} / GT {p['n']}, CER {p['cer']:.2%}")
    S.say(f"\n(mode={mode})")
    S.say(tbl(rows))

def tbl(rows) -> str:
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True)


def _is_letter(k) -> bool:
    return isinstance(k, str) and len(k) == 1 and "a" <= k <= "z"


def select(events, kinds):
    return [e for e in events if e.kind in kinds]


def edit_dist(ref, hyp) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            a = prev[j - 1] + (ri != hyp[j - 1])
            b = prev[j] + 1
            c = cur[j - 1] + 1
            cur[j] = a if (a <= b and a <= c) else (b if b <= c else c)
        prev = cur
    return prev[m]


def edit_align(ref, hyp):
    """Levenshtein の対応づけ。[(op, ref 添字, hyp 添字)], op = M(一致) / S(置換) / D(脱落) / I(挿入)。無い側は -1"""
    n, m = len(ref), len(hyp)
    D = [list(range(m + 1))]
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        prev, ri = D[-1], ref[i - 1]
        for j in range(1, m + 1):
            a = prev[j - 1] + (ri != hyp[j - 1])
            b = prev[j] + 1
            c = cur[j - 1] + 1
            cur[j] = a if (a <= b and a <= c) else (b if b <= c else c)
        D.append(cur)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("M" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("D", i - 1, -1))
            i -= 1
        else:
            ops.append(("I", -1, j - 1))
            j -= 1
    ops.reverse()
    return ops


def counts_of(ops):
    c = Counter(op for op, _, _ in ops)
    return c["S"], c["D"], c["I"], c["M"]


_MORAS = set(romaji.MORAS)


def mora_tokens(s: str) -> List[str]:
    out, i = [], 0
    while i < len(s):
        two = s[i:i + 2]
        if len(two) == 2 and two in _MORAS:
            out.append(two)
            i += 2
        else:
            out.append(s[i])
            i += 1
    return out


def lenient_kana(A: KeyAutomaton, chunks) -> str:
    """打鍵列 -> かな (LM なしの Viterbi)。構文に当てはまらない文字は文字のまま残す (None にならない)"""
    out = []
    for ks in chunks:
        ks = "".join(c for c in ks.lower() if c in L2I)
        n = len(ks)
        if n == 0:
            continue
        arcs = A._arcs(ks)
        best = [-math.inf] * (n + 1)
        back = [None] * (n + 1)
        best[0] = 0.0
        for i in range(n):
            if best[i] == -math.inf:
                continue
            cand = [(j, tok, w) for (j, tok, _sp, w) in arcs[i]] + [(i + 1, None, 1e-6)]
            for j, tok, w in cand:
                s = best[i] + math.log(max(w, 1e-12))
                if s > best[j]:
                    best[j], back[j] = s, (i, tok)
        pieces, j = [], n
        while j > 0:
            i, tok = back[j]
            pieces.append(romaji.VOCAB[tok] if tok is not None else ks[i:j])
            j = i
        out.append("".join(reversed(pieces)))
    return "".join(out)


def letter_unigram(lm, table: SpellTable) -> np.ndarray:
    """LM のモーラ unigram から文字 (a-z) の出現頻度を作る (B0 / B1 / kappa_p 用)"""
    p = np.asarray(lm.uni, float)
    f = np.zeros(26)
    for m in romaji.MORAS:
        pm = float(p[romaji.TID[m]])
        for keys, w in table.spell[m]:
            for ch in keys:
                f[L2I[ch]] += pm * w
    f[L2I["n"]] += float(p[romaji.HATSUON_ID]) * (table.w_bare + 2.0 * (1.0 - table.w_bare))
    f = f + 1e-4 * max(f.sum(), 1e-9)
    return f / f.sum()


# ============================================================
# 文字 n-gram (B2: オートマトンを使わない基準)
# ============================================================
def kana_to_keys(toks, table: SpellTable) -> str:
    first = lambda m: max(table.spell[m], key=lambda kw: kw[1])[0]
    out, n = [], len(toks)
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < n else None
        nk = first(nxt) if nxt in table.spell else ""
        if t == romaji.HATSUON:
            out.append("nn" if (nk == "" or nk[0] in "aiueoyn") else "n")
        elif t == romaji.SOKUON:
            if nk and nk[0] not in "aiueon":
                out.append(nk[0])
        else:
            out.append(first(t))
    return "".join(out)


class LetterNgram:
    """Witten-Bell 補間の文字 n-gram"""

    def __init__(self, order=4):
        self.order = order
        self.cnt = [defaultdict(Counter) for _ in range(order)]
        self._cache = {}

    def fit(self, strings):
        o = self.order
        for s in strings:
            seq = "^" * (o - 1) + s
            for i in range(o - 1, len(seq)):
                for k in range(o):
                    self.cnt[k][seq[i - k:i]][seq[i]] += 1

    def row(self, ctx: str) -> np.ndarray:
        ctx = ("^" * (self.order - 1) + ctx)[len(ctx):] if len(ctx) < self.order - 1 else ctx[len(ctx) - (self.order - 1):]
        r = self._cache.get(ctx)
        if r is not None:
            return r
        p = np.full(26, 1.0 / 26)
        for k in range(self.order):
            c = ctx[len(ctx) - k:] if k else ""
            d = self.cnt[k].get(c)
            if not d:
                continue
            q = np.zeros(26)
            for ch, v in d.items():
                if ch in L2I:
                    q[L2I[ch]] = v
            p = (q + len(d) * p) / (sum(d.values()) + len(d))
        self._cache[ctx] = p
        return p


def build_letter_ngram(path, table, max_lines, order=4):
    ng = LetterNgram(order)
    strs = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if max_lines and ln > max_lines:
                break
            toks = romaji.kana_to_tokens(line.strip())
            if toks:
                strs.append(kana_to_keys(toks, table))
    ng.fit(strs)
    print(f"[B2] 文字 {order}-gram: {len(strs):,d} 文")
    return ng


# ============================================================
# データ読み込み / letter-only 化
# ============================================================
@dataclasses.dataclass
class VideoData:
    vid: str
    events: List[EventObs]
    gt_keys: str
    gt_frames: List[int]
    gt_chunks: List[str]
    info: Dict
    gt_pid: List[int] = dataclasses.field(default_factory=list)  # ← ここに追加！


def _read(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} がありません (evaluate.py の出力を動画ごとに _001 のように保存し直してください)")
    return pd.read_csv(path)


def load_video(vid: str, cfg: DecoderConfig, opt: EvalOptions) -> VideoData:
    d = opt.dir
    ev_df = _read(os.path.join(d, f"log_events_{vid}.csv"))
    me = _read(os.path.join(d, f"log_main_evaluation_{vid}.csv"))
    events = [EventObs.from_row(r, cfg) for r in ev_df.to_dict("records")]
    ok_pairs = sorted((e.t, e.u) for e in events if e.kind == "ok")
    ok_t = np.array([p[0] for p in ok_pairs])
    ok_u = np.array([p[1] for p in ok_pairs])

    # --- Tier-2 弱ピーク: 窓の後ろ側の採用イベントが届いた時点で問い合わせ結果が届く ---
    p_t2 = os.path.join(d, f"log_tier2_gap_queries_{vid}.csv")
    if not opt.no_weak and os.path.exists(p_t2):
        q = pd.read_csv(p_t2)
        for n, r in enumerate(q.to_dict("records")):
            ev = EventObs.from_row(r, cfg, eid=WEAK_EID0 + n, kind="weak")
            try:
                wh = float(r.get("win_hi"))
            except (TypeError, ValueError):
                wh = float("nan")
            arrive = ev.u
            if math.isfinite(wh) and len(ok_t):
                k = int(np.searchsorted(ok_t, wh, side="left"))
                if k < len(ok_t):
                    arrive = max(ev.u, int(ok_u[k]))
            ev.arrive = arrive
            events.append(ev)
    elif not opt.no_weak:
        print(f"[{vid}] 警告: {p_t2} がありません → Tier-2 弱ピークなしで評価します")

    # --- GT (文字キーのみ) / 非文字キーの位置 / 対応づけ済みイベント ---
    st = me["Status"].astype(str)
    key = me["GT_Key"].astype(str).str.lower()
    fr = pd.to_numeric(me["GT_Frame"], errors="coerce").fillna(-1).astype(int)
    pid = pd.to_numeric(me["Pred_ID"], errors="coerce").fillna(-1).astype(int)
    let = key.map(_is_letter)
    is_gt = st.isin(GT_ST)
    L = pd.DataFrame({"key": key[is_gt & let], "fr": fr[is_gt & let], "pid": pid[is_gt & let]}).sort_values("fr", kind="mergesort")
    if L.empty:
        raise RuntimeError(f"[{vid}] GT の文字キーがありません")
    nl_frames = np.sort(fr[((st == "Ignored") | (is_gt & ~let)) & (fr >= 0)].to_numpy())
    pair = st.isin(["Correct", "Substitution"])
    m_let = set(pid[pair & let & (pid >= 0)])
    m_nl = set(pid[((st == "Ignored") | (pair & ~let)) & (pid >= 0)])

    removed = Counter()
    if opt.letter_only:
        keep = []
        for e in events:
            if e.eid in m_let:
                keep.append(e)
            elif e.eid in m_nl or (len(nl_frames) and int(np.min(np.abs(nl_frames - e.t))) <= opt.nl_tol):
                removed[e.kind] += 1
            else:
                keep.append(e)
        events = keep

    gt_keys, frames = "".join(L["key"]), L["fr"].tolist()
    chunks, cur = [], ""
    for idx, (k, f) in enumerate(zip(L["key"], frames)):
        if idx > 0:
            pf = frames[idx - 1]
            cut = (f - pf >= opt.chunk_gap) or bool(len(nl_frames) and np.any((nl_frames > pf) & (nl_frames < f)))
            if cut and cur:
                chunks.append(cur)
                cur = ""
        cur += k
    if cur:
        chunks.append(cur)
    kc = Counter(e.kind for e in events)
    info = dict(kinds={k: kc.get(k, 0) for k in ALL_KINDS}, removed=dict(removed), n_nl=int(len(nl_frames)),
                n_chunks=len(chunks))
    return VideoData(vid, events, gt_keys, frames, chunks, info, L["pid"].tolist())     # 最後の return を差し替え


def pool_recall(vd: VideoData, M: np.ndarray, tol=3):
    """GT の文字打鍵ごとに ±tol F にイベントがあり、その Top-1 / Top-2 列に正解があるか (プール別の到達上限)"""
    evs = sorted(vd.events, key=lambda e: (e.t, e.eid))
    ts = np.array([e.t for e in evs])
    tops = [np.argsort(-e.q)[:2] for e in evs]
    n = len(vd.gt_keys)
    rows = []
    for name, kinds in (("ok", {"ok"}), ("ok+遮断", {"ok", "floor", "cooldown"}), ("ok+遮断+Tier-2", set(ALL_KINDS))):
        h1 = h2 = 0
        for k, f in zip(vd.gt_keys, vd.gt_frames):
            g = set(np.flatnonzero(M[L2I[k]] > 0).tolist())
            lo, hi = int(np.searchsorted(ts, f - tol, "left")), int(np.searchsorted(ts, f + tol, "right"))
            c1 = c2 = False
            for idx in range(lo, hi):
                if evs[idx].kind not in kinds:
                    continue
                c1 = c1 or int(tops[idx][0]) in g
                c2 = c2 or any(int(c) in g for c in tops[idx])
            h1 += c1
            h2 += c2
        ne = sum(1 for e in evs if e.kind in kinds)
        rows.append({"プール": name, "イベント数": ne, "/100 GT": f"{100 * ne / max(n, 1):.0f}",
                     "GT を Top-1 列で捕捉": f"{h1 / max(n, 1):.1%}", "Top-2 列で捕捉": f"{h2 / max(n, 1):.1%}"})
    return rows


# ============================================================
# デコーダの組み立て・実行
# ============================================================
class Factory:
    """lm / 綴り表 / M を固定し、DecoderConfig だけ差し替えてデコーダを作る。(状態, ctx) の展開キャッシュは共有する"""

    def __init__(self, lm, table: SpellTable, M, cfg0: DecoderConfig):
        self.lm, self.table, self.M = lm, table, M
        self.A = KeyAutomaton(table)
        self.prior = letter_unigram(lm, table)
        self._xc: Dict = {}
        self.base = self.offline(cfg0).core

    def _wire(self, dec):
        dec.core._xc = self._xc
        return dec

    def offline(self, cfg):
        return self._wire(BeamDecoder(self.lm, cfg, self.A, self.M, self.prior))

    def realtime(self, cfg):
        return self._wire(RealtimeDecoder(self.lm, cfg, self.A, self.M, self.prior))

    def clear(self):
        self._xc.clear()
        self.lm.clear_cache()


def decode_offline(fac, cfg, events):
    r = fac.offline(cfg).decode(events)
    return dict(key_string=r.key_string, text=r.text, keys=r.keys)


def run_stream_timed(dec, events):
    """decoder.run_stream と同じ流し方 + 1 呼び出しごとの所要時間。返り値: (Update 列, push の秒, tick の秒)"""
    dec.reset()
    sched = defaultdict(list)
    for ev in events:
        sched[ev.arrive if ev.arrive is not None else ev.u].append(ev)
    ups, push_t, tick_t = [], [], []
    if not sched:
        ups.append(dec.finalize(0))
        return ups, push_t, tick_t
    t0 = min(sched)
    t1 = max(sched) + dec.cfg.p_flush + dec.cfg.wait_max + 2
    for now in range(t0, t1 + 1):
        evs = sched.get(now)
        c0 = time.perf_counter()
        up = dec.push_events(evs, now) if evs else dec.tick(now)
        dt = time.perf_counter() - c0
        (push_t if evs else tick_t).append(dt)
        if up is not None:
            ups.append(up)
    ups.append(dec.finalize(t1 + 1))
    return ups, push_t, tick_t


def decode_realtime(fac, cfg, events):
    dec = fac.realtime(cfg)
    ups, push_t, tick_t = run_stream_timed(dec, events)
    last = ups[-1]
    return dict(key_string="".join(k.key for k in last.committed_keys), text=last.committed_text,
                keys=list(last.committed_keys), ups=ups, push_t=push_t, tick_t=tick_t, n_late=dec.n_late)


def decode_b0(ok_events, M, prior):
    out = []
    for ev in sorted(ok_events, key=lambda e: (e.t, e.eid)):
        c = int(np.argmax(ev.q))
        out.append(LETTERS[int(np.argmax(np.where(M[:, c] > 0, prior, -1.0)))])
    return "".join(out)


def decode_b1(ok_events, core, prior):
    lp = np.log(prior)
    out = []
    for ev in sorted(ok_events, key=lambda e: (e.t, e.eid)):
        out.append(LETTERS[int(np.argmax(np.asarray(core.logE(ev)) + lp))])
    return "".join(out)


def decode_b2(ok_events, core, ng: LetterNgram, beam=24, lam=1.0):
    hyps = [(0.0, "")]
    for ev in sorted(ok_events, key=lambda e: (e.t, e.eid)):
        lE = core.logE(ev)
        thr = max(lE) - 6.5
        new = {}
        for sc, s in hyps:
            r = ng.row(s)
            for x in range(26):
                if lE[x] < thr:
                    continue
                s2 = s + LETTERS[x]
                v = sc + lE[x] + lam * math.log(max(float(r[x]), 1e-9))
                k = s2[-(ng.order - 1):]
                if k not in new or v > new[k][0]:
                    new[k] = (v, s2)
        hyps = sorted(new.values(), key=lambda h: -h[0])[:beam]
    return hyps[0][1] if hyps else ""


# ============================================================
# 採点
# ============================================================
def score(vd: VideoData, key_string: str, text: str, A: KeyAutomaton) -> dict:
    ops = edit_align(vd.gt_keys, key_string)
    s, d, i, _ = counts_of(ops)
    n = len(vd.gt_keys)
    rt, ht = mora_tokens(lenient_kana(A, vd.gt_chunks)), mora_tokens(text)
    ks, kd, ki, _ = counts_of(edit_align(rt, ht))
    return dict(n=n, S=s, D=d, I=i, err=s + d + i, cer=(s + d + i) / max(n, 1),
                kn=len(rt), kerr=ks + kd + ki, kcer=(ks + kd + ki) / max(len(rt), 1), ops=ops)


def pooled(scs) -> dict:
    n, err = sum(s["n"] for s in scs), sum(s["err"] for s in scs)
    kn, kerr = sum(s["kn"] for s in scs), sum(s["kerr"] for s in scs)
    return dict(n=n, S=sum(s["S"] for s in scs), D=sum(s["D"] for s in scs), I=sum(s["I"] for s in scs),
                err=err, cer=err / max(n, 1), kn=kn, kerr=kerr, kcer=kerr / max(kn, 1))


def row_of(label, sc):
    return {"方式": label, "letter CER": f"{sc['cer']:.2%}", "S/D/I": f"{sc['S']}/{sc['D']}/{sc['I']}",
            "N": sc["n"], "かな CER": f"{sc['kcer']:.2%}"}


def adoption_rows(ops, keys, kind_of):
    st = defaultdict(lambda: [0, 0])
    for op, _gi, hj in ops:
        if hj < 0:
            continue
        k = keys[hj]
        kind = "ghost" if k.ghost else kind_of.get(k.eid, "?")
        st[kind][0] += 1
        st[kind][1] += (op == "M")
    return [{"採用の種別": kd, "採用": st[kd][0], "文字一致": st[kd][1], "適合率": f"{st[kd][1] / st[kd][0]:.0%}"}
            for kd in ("ok", "floor", "cooldown", "weak", "ghost") if kd in st]


def latency_by_kind(ups, events, compute):
    """表示 (release) の遅延 [F] = release した frame - 打鍵フレーム t + 計算 compute。ゴーストは次の実イベントの表示時刻で測る"""
    kind_of = {e.eid: e.kind for e in events}
    rel = {}
    for u in ups:
        for e in u.released:
            rel.setdefault(e, u.now)
    ks = ups[-1].committed_keys
    out = defaultdict(list)
    for j, k in enumerate(ks):
        if not k.ghost:
            if k.eid in rel:
                out[kind_of.get(k.eid, "?")].append(rel[k.eid] - k.t + compute)
        else:
            nx = next((x for x in ks[j + 1:] if not x.ghost), None)
            if nx is not None and nx.eid in rel:
                out["ghost"].append(rel[nx.eid] - k.t + compute)
    return out


def latency_rows(lat_by):
    rows = []
    for kd in ("ok", "floor", "cooldown", "weak", "ghost"):
        v = np.asarray(lat_by.get(kd, []), float)
        if len(v):
            rows.append({"種別": kd, "n": len(v), "平均": f"{v.mean():.1f}", "中央値": f"{np.median(v):.0f}",
                         "p95": f"{np.percentile(v, 95):.0f}", "最大": f"{v.max():.0f}",
                         "5F 以上": f"{(v >= 5).mean():.1%}"})
    return rows


def display_stats(ups):
    """表示した文字が後で変わったか / 撤回されたか (ゴーストは eid=-1 なので対象外)"""
    first, last, nchg, seen = {}, {}, defaultdict(int), 0
    for u in ups:
        cur = list(u.committed_keys[seen:]) + list(u.tentative_keys)
        seen = len(u.committed_keys)
        for k in cur:
            if k.eid < 0:
                continue
            if k.eid not in first:
                first[k.eid] = last[k.eid] = k.key
            elif last[k.eid] != k.key:
                nchg[k.eid] += 1
                last[k.eid] = k.key
    final = {k.eid: k.key for k in ups[-1].committed_keys if k.eid >= 0}
    n = max(len(final), 1)
    return dict(n=len(final), first_ok=sum(1 for e, c in final.items() if first.get(e) == c) / n,
                changed=sum(1 for e in final if e in first and nchg[e] > 0) / n,
                retracted=sum(1 for e in first if e not in final))


def corrected_rows(ups):
    c = np.asarray([u.corrected for u in ups], int)
    rows = [{"訂正した末尾の文字数": lab, "更新数": int(m.sum()), "割合": f"{m.mean():.1%}"}
            for lab, m in (("0 (追記・無変化)", c == 0), ("1", c == 1), ("2", c == 2), ("3", c == 3), ("4 以上", c >= 4))]
    return rows, int(c.max()) if len(c) else 0


def ms_row(label, arr, budget_ms):
    v = np.asarray(arr, float) * 1000.0
    if not len(v):
        return {"区分": label, "n": 0}
    return {"区分": label, "n": len(v), "平均 ms": f"{v.mean():.2f}", "p50": f"{np.percentile(v, 50):.2f}",
            "p95": f"{np.percentile(v, 95):.2f}", "p99": f"{np.percentile(v, 99):.2f}", "最大": f"{v.max():.2f}",
            f"> {budget_ms:.0f}ms": f"{(v > budget_ms).mean():.1%}"}


def dump_keys(path, vd, ops, keys):
    kind_of = {e.eid: e.kind for e in vd.events}
    rows = []
    for op, gi, hj in ops:
        r = {"op": op, "gt_idx": gi if gi >= 0 else "", "gt_key": vd.gt_keys[gi] if gi >= 0 else "",
             "gt_frame": vd.gt_frames[gi] if gi >= 0 else ""}
        if hj >= 0:
            k = keys[hj]
            r.update(hyp_idx=hj, hyp_key=k.key, eid=k.eid, t=k.t, ghost=int(k.ghost),
                     kind="ghost" if k.ghost else kind_of.get(k.eid, "?"))
        rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)


def dump_updates(path, ups):
    pd.DataFrame([dict(now=u.now, committed=u.committed_text, tentative=u.tentative_text, corrected=u.corrected,
                       released=" ".join(map(str, u.released)), n_committed_keys=len(u.committed_keys))
                  for u in ups]).to_csv(path, index=False)


# ============================================================
# セッションの作成
# ============================================================
def load_config(path) -> DecoderConfig:
    """DecoderConfig の JSON (run_tune の出力か、平坦な dict)"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return DecoderConfig.from_dict(d.get("config", d))


def load_session(dev, test, lm_path, opt=None, spell_path=None, M_path=None, config_path=None, corpus_kana=None) -> Session:
    """dev = 調整・評価に使う動画 / test = 調整に使わない評価専用の動画 (新規撮影分)"""
    opt = opt or EvalOptions()
    cfg0 = load_config(config_path) if config_path else DecoderConfig()
    for w in cfg0.warnings():
        print("警告:", w)
    lm = KanaLM.load(lm_path)
    M = load_M(M_path) if M_path else default_M()
    table = SpellTable.load(spell_path) if spell_path and os.path.exists(spell_path) else SpellTable()
    dev = list(dev)
    test = [t for t in (test or []) if t not in dev]
    vds = {v: load_video(v, cfg0, opt) for v in dev + test}
    fac = Factory(lm, table, M, cfg0)
    ng = None
    if corpus_kana:
        if os.path.exists(corpus_kana):
            ng = build_letter_ngram(corpus_kana, table, opt.b2_max_lines)
        else:
            print(f"[B2] {corpus_kana} がないため B2 を省略します")
    return Session(opt=opt, dev=dev, test=test, lm=lm, M=M, table=table, cfg0=cfg0, cfg=cfg0, vds=vds, fac=fac, ng=ng)


def report_header(S: Session):
    say = S.say
    say("=" * 72)
    say(f" デコーダ評価   dev {S.dev} / test {S.test or '-'}   letter-only={S.opt.letter_only}   Tier-2={'なし' if S.opt.no_weak else 'あり'}")
    say("=" * 72)
    say(f"最悪表示遅延 (設計値) {S.cfg.worst_latency(S.opt.compute_frames)}F (目標 5F 未満)   delay={S.cfg.delay} detect_lag={S.cfg.detect_lag}")
    say("※ 001 は flow の最適化に、002 は列確率・存在確率の校正に使われているため完全な未知データではない。真の汎化は test 動画で見る")


# ============================================================
# 動画 1 本の評価
# ============================================================
def evaluate_video(S: Session, vid: str):
    vd, fac, cfg, ng, opt, say = S.vds[vid], S.fac, S.cfg, S.ng, S.opt, S.say
    A, events = fac.A, vd.events
    ok_ev = select(events, {"ok"})
    kind_of = {e.eid: e.kind for e in events}
    res = {}
    if not opt.no_baselines:
        ks = decode_b0(ok_ev, fac.M, fac.prior)
        res[L_B0] = score(vd, ks, lenient_kana(A, [ks]), A)
        ks = decode_b1(ok_ev, fac.base, fac.prior)
        res[L_B1] = score(vd, ks, lenient_kana(A, [ks]), A)
        if ng is not None:
            ks = decode_b2(ok_ev, fac.base, ng)
            res[L_B2] = score(vd, ks, lenient_kana(A, [ks]), A)
    off = decode_offline(fac, cfg, events)
    res[L_OFF] = score(vd, off["key_string"], off["text"], A)
    rt = decode_realtime(fac, cfg, events)
    res[L_RT] = score(vd, rt["key_string"], rt["text"], A)

    say(f"\n{'=' * 72}\n 動画 {vd.vid}   GT 文字打鍵 {len(vd.gt_keys)} 件   かな {res[L_OFF]['kn']} モーラ\n{'=' * 72}")
    say(f"イベント数 {vd.info['kinds']}   letter-only 除去 {vd.info['removed'] or '-'}   非文字 GT {vd.info['n_nl']} 件   参照チャンク {vd.info['n_chunks']}")
    say("\n■ プール別の到達上限 (GT 打鍵を ±3F のイベントの列で捕捉できる割合)")
    say(tbl(pool_recall(vd, fac.M)))
    say("\n■ 文章復元精度")
    say(tbl([row_of(k, v) for k, v in res.items()]))
    say("  ※ B0〜B2 は ok のみで、存在判定・欠落補完・遮断/Tier-2 を使わない。かな CER は LM を通した text と、キー列の寛容パース (B0〜B2) の比較")
    say("\n■ 採用イベントの種別ごとの適合率 (realtime の最終出力。ゴースト = 欠落補完)")
    say(tbl(adoption_rows(res[L_RT]["ops"], rt["keys"], kind_of)))

    lat = latency_by_kind(rt["ups"], events, opt.compute_frames)
    say(f"\n■ 表示遅延 [F] (= release した frame - 打鍵フレーム t + 計算 {opt.compute_frames}F。カメラ取り込み遅延は含まない)")
    say(tbl(latency_rows(lat)) or "(なし)")
    ds = display_stats(rt["ups"])
    say(f"\n■ 表示の安定性: 最終文字 {ds['n']} 件 / 初回表示が最終と一致 {ds['first_ok']:.1%} / 表示後に変化 {ds['changed']:.1%} / 撤回された表示 {ds['retracted']} 件")
    crow, cmax = corrected_rows(rt["ups"])
    say(f"\n■ 訂正深さ (更新 {len(rt['ups'])} 回、最大 {cmax} 文字、期限超過で捨てた遅延イベント {rt['n_late']} 件)")
    say(tbl(crow))
    st = list(rt["push_t"])
    say("\n■ 1 回の push_events の処理時間 (この 1 回の実行): "
        + (f"平均 {1000 * np.mean(st):.2f} ms / 最大 {1000 * max(st):.2f} ms" if st else "-"))

    os.makedirs(opt.dump_dir, exist_ok=True)
    dump_keys(os.path.join(opt.dump_dir, f"log_decoder_keys_{vd.vid}.csv"), vd, res[L_RT]["ops"], rt["keys"])
    dump_updates(os.path.join(opt.dump_dir, f"log_decoder_updates_{vd.vid}.csv"), rt["ups"])
    return res, lat


def evaluate_all(S: Session):
    """全動画 (dev + test) を評価し、方式別の合算表と自動所見まで出す。結果は S.per / S.lat_all に残る"""
    S.per, S.lat_all = {}, defaultdict(list)
    for v in S.vids:
        S.per[v], lat = evaluate_video(S, v)
        for k, x in lat.items():
            S.lat_all[k] += x
    summarize(S)


def summarize(S: Session):
    say, per, vids, dev, test = S.say, S.per, S.vids, S.dev, S.test
    say(f"\n{'=' * 72}\n 方式別の letter CER (動画別と合算)\n{'=' * 72}")
    rows = []
    for lab in per[vids[0]].keys():
        r = {"方式": lab}
        for v in vids:
            r[v] = f"{per[v][lab]['cer']:.2%}"
        for name, grp in (("dev 合算", dev), ("test 合算", test)):
            if grp:
                p = pooled([per[v][lab] for v in grp])
                r[name] = f"{p['cer']:.2%} ({p['S']}/{p['D']}/{p['I']})"
        rows.append(r)
    say(tbl(rows))
    say("  (括弧内は S/D/I)")
    say("\n■ 表示遅延の全動画合算 [F]")
    say(tbl(latency_rows(S.lat_all)) or "(なし)")

    off = pooled([per[v][L_OFF] for v in vids])
    rt = pooled([per[v][L_RT] for v in vids])
    notes = []
    if off["D"] > 0.5 * off["n"]:
        notes.append(f"★ offline の出力が GT の半分未満 (脱落 {off['D']}/{off['n']}): 全スキップ側に崩壊。"
                    "存在項・列尤度・間隔項のバランスを sweep で切り分ける")
    if L_B1 in per[vids[0]]:
        b1 = pooled([per[v][L_B1] for v in vids])
        if off["cer"] >= b1["cer"]:
            notes.append("offline が B1 (列確率 + unigram) 以下: LM / オートマトン / 重みが効いていない。リーク除外・綴り重み・w_x を確認")
    if rt["cer"] - off["cer"] > 0.01:
        notes.append("realtime が offline より 1pt 以上悪い: 確定制御 (r_max / a_max / tau_show / wait_max) のコストが大きい")
    if off["D"] > 1.5 * max(off["I"], 1):
        notes.append("脱落 (D) が挿入 (I) の 1.5 倍超: 採用側に不利な偏り。w_x を上げる / m_max・k_ghost を見直す")
    if off["I"] > 1.5 * max(off["D"], 1):
        notes.append("挿入 (I) が脱落 (D) の 1.5 倍超: 採用側に甘い。w_x を下げる / 遮断・Tier-2 のプールを絞る")
    okl = np.asarray(S.lat_all.get("ok", []), float)
    if len(okl) and (okl >= 5).mean() > 0.05:
        notes.append("ok の表示遅延が 5F 以上の割合が 5% 超: wait_max / tau_show を下げる")
    say("\n■ 自動所見 (目安)\n" + ("\n".join("  - " + n for n in notes) if notes else "  - 特記事項なし"))


# ============================================================
# 重みの調整 (座標探索) と交差検証
# ============================================================
GRID = {"w_l": (0.6, 0.8, 1.0, 1.25, 1.6), "w_e": (0.6, 0.8, 1.0, 1.25, 1.6), "w_x": (0.75, 1.0, 1.5, 2.0, 3.0),
        "w_t": (0.0, 0.5, 1.0, 1.5), "w_g": (0.5, 1.0, 1.5), "kappa_p": (0.0, 0.5, 1.0, 1.5)}


def tune(fac, cfg0, vds, passes=2, say=None):
    """座標探索 (目的 = 動画群の letter 誤り数の合計)。同点なら既定値に近い方を選ぶ"""
    memo = {}

    def obj(cfg):
        k = tuple(getattr(cfg, n) for n in GRID)
        if k not in memo:
            memo[k] = sum(edit_dist(vd.gt_keys, decode_offline(fac, cfg, vd.events)["key_string"]) for vd in vds)
        return memo[k]

    cfg, best = cfg0, obj(cfg0)
    if say:
        say(f"    開始: 誤り {best}")
    for _ in range(passes):
        improved = False
        for name, vals in GRID.items():
            ref, cur = getattr(cfg0, name), getattr(cfg, name)
            e, _d, v = min((obj(dataclasses.replace(cfg, **{name: x})), abs(x - ref), x) for x in vals)
            if e < best or (e == best and abs(v - ref) < abs(cur - ref)):
                improved = improved or e < best
                cfg, best = dataclasses.replace(cfg, **{name: v}), e
            if say:
                say(f"    {name}: {getattr(cfg, name)}  (誤り {best})")
        if not improved:
            break
    return cfg, best


def run_cv(S: Session):
    """dev の動画で leave-one-video-out。動画が 1 本だけなら in-sample (参考値)"""
    say = S.say
    say(f"\n{'=' * 72}\n 重みの交差検証 (leave-one-video-out, 目的 = letter 誤り数)\n{'=' * 72}")
    rows = []
    for test in S.dev:
        train = [v for v in S.dev if v != test] or [test]
        in_sample = train == [test]
        f = S.fac
        if S.opt.fit_spell:
            tb = romaji.fit_spelling_weights([c for v in train for c in S.vds[v].gt_chunks], SpellTable(), iters=8, verbose=False)
            f = Factory(S.lm, tb, S.M, S.cfg0)
        say(f"\n  学習 {train} -> 評価 {test}" + ("  (※ 動画が 1 本のため in-sample)" if in_sample else ""))
        cfg_t, _ = tune(f, S.cfg0, [S.vds[v] for v in train], say=say)
        vd = S.vds[test]
        sc = []
        for c in (S.cfg0, cfg_t):
            r = decode_offline(f, c, vd.events)
            sc.append(score(vd, r["key_string"], r["text"], f.A))
        s0, s1 = sc
        rows.append({"評価動画": test, "学習": "+".join(train),
                     "既定重み letter CER": f"{s0['cer']:.2%} ({s0['S']}/{s0['D']}/{s0['I']})",
                     "調整後 letter CER": f"{s1['cer']:.2%} ({s1['S']}/{s1['D']}/{s1['I']})",
                     "調整した重み": ", ".join(f"{n}={getattr(cfg_t, n)}" for n in GRID if getattr(cfg_t, n) != getattr(S.cfg0, n)) or "(変化なし)"})
    say("\n" + tbl(rows))


def run_tune(S: Session, out_json="decoder_params.json"):
    """dev 全体で重みを調整して S.cfg を更新し JSON に保存する (test 動画は使わない)"""
    S.say("\n■ dev 全体で重みを調整 (test 動画は使わない)")
    cfg, _ = tune(S.fac, S.cfg0, [S.vds[v] for v in S.dev], say=S.say)
    S.cfg = cfg
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"config": cfg.to_dict(), "meta": {"tuned_on": S.dev, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}},
                  f, ensure_ascii=False, indent=2)
    S.say(f"保存: {out_json}  (dev は調整済みなので以降の dev の数字は in-sample)")


# ============================================================
# ablation / 処理時間
# ============================================================
def _flat(events, v):
    return [dataclasses.replace(e, pi=v, cache=None) if e.kind == "ok" else e for e in events]


ABLATIONS = [
    ("基準 (全イベント・全項)", {}, ALL_KINDS, None),
    ("プール: ok のみ", {}, ("ok",), None),
    ("プール: ok + Tier-2 (遮断なし)", {}, ("ok", "weak"), None),
    ("プール: ok + 遮断 (Tier-2 なし)", {}, ("ok", "floor", "cooldown"), None),
    ("p_spur を使わない (ok の π を一定)", {}, ALL_KINDS, "flat"),
    ("存在項を弱める w_x=0.5", {"w_x": 0.5}, ALL_KINDS, None),
    ("存在項を強める w_x=2.0", {"w_x": 2.0}, ALL_KINDS, None),
    ("間隔モデルなし w_t=0", {"w_t": 0.0}, ALL_KINDS, None),
    ("ゴースト有り m_max=2", {"m_max": 2}, ALL_KINDS, None),
    ("LM なし w_l=0 (オートマトンだけ)", {"w_l": 0.0}, ALL_KINDS, None),
    ("列確率なし w_e=0 (LM + タイミングだけ)", {"w_e": 0.0}, ALL_KINDS, None),
    ("列の事前補正なし kappa_p=0", {"kappa_p": 0.0}, ALL_KINDS, None),     # ABLATIONS の kappa_p=0.5 の行と差し替え 
    ("ビーム幅 8", {"beam_width": 8}, ALL_KINDS, None),
    ("ビーム幅 48", {"beam_width": 48}, ALL_KINDS, None),
]


def run_ablation(S: Session, vids=None, mode="realtime"):
    vids = list(vids or S.vids)
    say, cfg = S.say, S.cfg
    say(f"\n{'=' * 72}\n アブレーション {mode} デコード, letter CER。動画 {vids})\n{'=' * 72}")
    rows, base_cer = [], None
    for label, ov, kinds, tr in ABLATIONS:
        c = dataclasses.replace(cfg, **ov)
        scs, r = [], {"条件": label}
        for v in vids:
            evs = select(S.vds[v].events, kinds)
            if tr == "flat":
                evs = _flat(evs, cfg.pi_ok_default)
            d = decode_realtime(S.fac, c, evs) if mode == "realtime" else decode_offline(S.fac, c, evs)
            sc = score(S.vds[v], d["key_string"], d["text"], S.fac.A)
            scs.append(sc)
            r[v] = f"{sc['cer']:.2%}"
        p = pooled(scs)
        base_cer = p["cer"] if base_cer is None else base_cer
        r.update({"合算": f"{p['cer']:.2%}", "S/D/I": f"{p['S']}/{p['D']}/{p['I']}",
                  "基準比": f"{100 * (p['cer'] - base_cer):+.1f}pt", "かな CER": f"{p['kcer']:.2%}"})
        rows.append(r)
        print(f"  ... {label}: {p['cer']:.2%}")
    say(tbl(rows))
    say("  ※ 基準比が正 = その要素を外す (または変える) と悪化 = その要素が効いている")


def run_timing(S: Session, vids=None):
    vids = list(vids or S.vids)
    say, fac, cfg = S.say, S.fac, S.cfg
    budget = 1000.0 / 30.0
    say(f"\n{'=' * 72}\n ステップ時間 (1 フレームの予算 {budget:.1f} ms @30fps。冷 = キャッシュを空にして最初の 1 回 / 温 = 2 回目)\n{'=' * 72}")
    rows = []
    for v in vids:
        fac.clear()
        _, p1, _t1 = run_stream_timed(fac.realtime(cfg), S.vds[v].events)
        _, p2, t2 = run_stream_timed(fac.realtime(cfg), S.vds[v].events)
        rows += [ms_row(f"{v} push_events 冷", p1, budget), ms_row(f"{v} push_events 温", p2, budget),
                 ms_row(f"{v} tick 温 (イベントなしのフレーム)", t2, budget)]
    say(tbl(rows))
    say("  ※ push_events は遅れて届いた弱ピークの再計算を含む。p99 が予算を超える場合は beam_width / k_ghost / m_max を下げる")


def save_report(S: Session, path="評価結果_decoder.txt"):
    S.rep.save(path)
    print(f"✅ レポートを '{path}' に保存しました。")

# ============================================================
# 診断: GT どおりの経路 / offline 最良 / realtime 最終 を同じ式で採点する
# ============================================================
def _take(core, st, cx, key):
    for k, ki, st2, _em, cx2, lp in core.expand(st, cx):
        if k == key:
            return st2, cx2, lp, ki
    return None


class PathTracker:
    """1 本の経路 (plan = {eid: (ゴーストのキー列, 採用キー)}) を、BeamCore.step と同じ式で 1 イベントずつ採点する。
    plan に無いイベントはスキップ。綴りとして遷移が無ければ状態を B に戻して再試行し、それでも無ければ罰 10 nats。
    テンポは tempo0 固定 (tempo_alpha=0 の設定と一致)"""

    def __init__(self, core, plan):
        self.core, self.plan, self.cfg = core, plan, core.cfg
        core.tempo = self.cfg.tempo0
        self.st, self.cx, self.th = B_STATE, core.lm.start_ctx, [NEG, NEG]
        self.T = {"存在": 0.0, "LM": 0.0, "列尤度": 0.0, "間隔": 0.0, "ゴースト": 0.0, "無効罰": 0.0}
        self.cnt = {"採用": 0, "ゴースト": 0, "状態戻し": 0, "無効": 0}
        self.det = []

    def key(self):
        return (self.st, self.cx, tuple(self.th))

    def total(self):
        return sum(self.T.values())

    def advance(self, ev):
        core, cfg, T, cnt = self.core, self.cfg, self.T, self.cnt
        pi = min(max(float(ev.pi), cfg.pi_min), cfg.pi_max)
        if ev.eid not in self.plan:
            T["存在"] += cfg.w_x * math.log(1.0 - pi)
            return
        ghosts, key = self.plan[ev.eid]
        d = dict(eid=ev.eid, kind=ev.kind, key=key, x=cfg.w_x * (math.log(pi) - math.log(1.0 - pi)),
                 lm=0.0, e=0.0, t=0.0, g=0.0, col_ok=bool(core.M[L2I[key], int(np.argmax(ev.q))] > 0))
        T["存在"] += cfg.w_x * math.log(pi)
        tl = max(self.th)
        types = [self.st[0] == S_B]
        lE = core.logE(ev)
        for ch, is_ghost in [(g, True) for g in ghosts] + [(key, False)]:
            r = _take(core, self.st, self.cx, ch)
            if r is None and self.st != B_STATE:
                self.st = B_STATE
                cnt["状態戻し"] += 1
                r = _take(core, self.st, self.cx, ch)
            if r is None:
                T["無効罰"] -= 10.0
                cnt["無効"] += 1
                continue
            self.st, self.cx, lp, ki = r
            d["lm"] += cfg.w_l * lp
            T["LM"] += cfg.w_l * lp
            if is_ghost:
                gg = cfg.w_g * core.log_miss[ki]
                d["g"] += gg
                T["ゴースト"] += gg
                cnt["ゴースト"] += 1
                types.append(self.st[0] == S_B)
            else:
                ee = cfg.w_e * lE[ki]
                d["e"] += ee
                T["列尤度"] += ee
                cnt["採用"] += 1
        if tl > NEG // 2:
            d["t"] = cfg.w_t * core.log_gap(ev.t - tl, tuple(types))
            T["間隔"] += d["t"]
        self.th[_HI[ev.hand]] = ev.t
        self.det.append(d)


def replay(core, events, plan):
    pt = PathTracker(core, plan)
    for ev in sorted(events, key=lambda e: (e.t, e.eid)):
        pt.advance(ev)
    pt.T["終端"] = core.finish(Hyp(0.0, pt.st, pt.cx, tuple(pt.th), None))[0]
    return pt.T, pt.cnt, pt.det


def plan_from_keys(keys):
    plan, gh = {}, []
    for k in keys:
        if k.ghost:
            gh.append(k.key)
        else:
            plan[k.eid] = (tuple(gh), k.key)
            gh = []
    return plan


def plan_oracle(vd, eids):
    """GT の文字を順に並べ、対応づいたイベントがある文字はそのイベントで採用、欠落した文字は次の採用にゴーストとして付ける"""
    plan, gh = {}, []
    for key, pid in zip(vd.gt_keys, vd.gt_pid):
        if pid >= 0 and pid in eids and pid not in plan:
            plan[pid] = (tuple(gh), key)
            gh = []
        else:
            gh.append(key)
    return plan


def diagnose(S: Session, vid=None):
    vid = vid or S.dev[0]
    vd, cfg, say = S.vds[vid], S.cfg, S.say
    dec = S.fac.offline(cfg)
    core = dec.core
    r = dec.decode(vd.events)
    rt = decode_realtime(S.fac, cfg, vd.events)
    eids = {e.eid for e in vd.events}
    paths = [("GT どおり (oracle)", plan_oracle(vd, eids)), ("offline 最良", plan_from_keys(r.keys)),
             ("realtime 最終", plan_from_keys(rt["keys"]))]
    say(f"\n{'=' * 72}\n 診断 動画 {vid}   (経路を探索と同じ式で再採点。テンポは固定なので探索スコアとは少しずれる)\n{'=' * 72}")
    rows, tot, det = [], {}, {}
    for name, plan in paths:
        T, n, d = replay(core, vd.events, plan)
        tot[name], det[name] = sum(T.values()), d
        rows.append({"経路": name, "合計": f"{tot[name]:.1f}", **{k: f"{v:.1f}" for k, v in T.items()},
                     "採用": n["採用"], "ゴースト数": n["ゴースト"], "状態戻し": n["状態戻し"], "無効": n["無効"]})
    say(tbl(rows))
    say(f"  (参考) offline の探索スコア {r.score:.1f}")
    o, b, rr = tot["GT どおり (oracle)"], tot["offline 最良"], tot["realtime 最終"]
    say(f"  oracle - offline = {o - b:+.1f} / oracle - realtime = {o - rr:+.1f} / offline - realtime = {b - rr:+.1f}")
    say("  → oracle が他の経路より低い = モデル誤り (目的関数が誤った経路を好む)")
    say("  → offline が realtime より低い = offline の探索誤り (beam_delta / beam_width を上げて確認)")

    df = pd.DataFrame(det["GT どおり (oracle)"])
    if df.empty:
        return
    df["合計"] = df[["x", "lm", "e", "t", "g"]].sum(axis=1)
    cls = [("列が正しく、採用が有利", df["col_ok"] & (df["合計"] >= 0)),
           ("列が正しいのに、採用がスキップより不利", df["col_ok"] & (df["合計"] < 0)),
           ("列が外れている (上流の誤り)", ~df["col_ok"])]
    out = []
    for lab, m in cls:
        s = df[m]
        out.append({"GT どおりの採用イベント": lab, "件数": len(s),
                    **{nm: (f"{s[c].mean():+.2f}" if len(s) else "-") for nm, c in
                       (("存在(採用-スキップ)", "x"), ("LM", "lm"), ("列尤度", "e"), ("間隔", "t"), ("ゴースト", "g"), ("合計", "合計"))}})
    say("\n■ GT どおりの経路上で、イベントごとの『採用 - スキップ』の平均 (負 = スキップの方が高スコア)")
    say(tbl(out))
    bad = df[cls[1][1]]
    if len(bad):
        worst = min(("lm", "e", "t", "g"), key=lambda c: bad[c].mean())
        nm = {"lm": "LM", "e": "列尤度", "t": "間隔", "g": "ゴースト"}[worst]
        say(f"  → 採用が不利なイベントで最も負が大きい項: {nm} (平均 {bad[worst].mean():+.2f})。ここが崩壊の主因の候補")

# ============================================================
# 打鍵間隔モデルの当てはめ (GT の連続する文字打鍵の間隔。dev 全体で 1 組)
#   decoder.BeamCore.log_gap と同じ族: Gamma(κ, θ) の m+1 個の和 = Gamma((m+1)κ, θ) + 休止 (指数) + 短間隔
#   注意: 間隔は GT フレーム (イベントの検出時刻ではない)。検出の揺れ (平均 0.5F) ぶん、実際の分布よりわずかに狭い
# ============================================================
def gt_intervals(vd, max_gap=45):
    """GT の連続する文字打鍵の間隔 [F]。max_gap より長い間隔 (休止・非文字キーをまたぐもの) は除く"""
    d = np.diff(np.asarray(sorted(vd.gt_frames), float))
    return d[(d >= 1) & (d <= max_gap)]


def fit_gap(intervals, max_gap=45.0):
    """Gamma + 指数 (休止) の混合を、max_gap で切った分布として最尤推定する。返り値は DecoderConfig のフィールド名"""
    g = np.asarray(intervals, float)

    def nll(x):
        kap, th, lam = 1.0 + np.exp(x[0]), np.exp(x[1]), np.exp(x[3])      # κ > 1 に制約
        eps = 1.0 / (1.0 + np.exp(-x[2]))
        lg = (kap - 1) * np.log(g) - g / th - kap * np.log(th) - gammaln(kap)
        ll = np.logaddexp(np.log1p(-eps) + lg, np.log(eps) + np.log(lam) - lam * g)
        Z = (1 - eps) * gammainc(kap, max_gap / th) + eps * (1 - np.exp(-lam * max_gap))
        return -(ll.sum() - len(g) * np.log(max(Z, 1e-12)))

    best = None
    for k0 in (2.0, 4.0, 8.0):
        x0 = np.array([np.log(k0 - 1.0), np.log(max(g.mean(), 1.0) / k0), -2.0, np.log(0.05)])
        r = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4, fatol=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    kap, th = 1.0 + np.exp(best.x[0]), np.exp(best.x[1])
    return dict(kappa_gap=float(kap), tempo0=float(kap * th),
                eps_pause=float(1.0 / (1.0 + np.exp(-best.x[2]))), lam_pause=float(np.exp(best.x[3])))


def _mean_logdens(S, g, over):
    """単一 Gamma モデル (gap_typed=False) の、間隔 1 件あたりの平均対数密度 (gap_ref なし = 純粋な密度)"""
    cfg = dataclasses.replace(S.cfg, gap_ref=False, gap_typed=False, **over)
    core = S.fac.offline(cfg).core
    core.tempo = cfg.tempo0
    return float(np.mean([core.log_gap(x, (True,)) for x in g]))


def gap_report(S, vids=None, max_gap=45):
    """実測の間隔分布と、現在モデルの当てはまりを出す。返り値: dev 全体で当てはめた値"""
    vids = list(vids or S.dev)
    ints = {v: gt_intervals(S.vds[v], max_gap) for v in vids}
    cur = dict(kappa_gap=S.cfg.kappa_gap, tempo0=S.cfg.tempo0, eps_pause=S.cfg.eps_pause, lam_pause=S.cfg.lam_pause)
    rows = []
    for v, g in ints.items():
        qs = np.percentile(g, [10, 25, 50, 75, 90])
        rows.append({"動画": v, "間隔数": len(g), "平均 F": f"{g.mean():.1f}", "CV": f"{g.std() / g.mean():.2f}",
                     "p10/25/50/75/90": "/".join(f"{x:.0f}" for x in qs),
                     "モデル平均 F": f"{S.cfg.tempo0:.1f}", "モデル CV": f"{1 / math.sqrt(S.cfg.kappa_gap):.2f}"})
    S.say(f"\n■ GT の連続打鍵の間隔 (≦{max_gap}F)。モデル = 現在の DecoderConfig の Gamma 成分 (CV = 1/√κ)")
    S.say(tbl(rows))
    fit_all = fit_gap(np.concatenate(list(ints.values())), max_gap)
    rows = []
    for name, getp in (("現在の設定", lambda v: cur),
                       ("他の動画で当てはめ (leave-one-out)",
                        lambda v: fit_gap(np.concatenate([ints[w] for w in vids if w != v] or [ints[v]]), max_gap)),
                       ("dev 全体で当てはめ (in-sample)", lambda v: fit_all)):
        r = {"モデル": name}
        for v in vids:
            r[v] = f"{_mean_logdens(S, ints[v], getp(v)):.3f}"
        rows.append(r)
    S.say("\n■ 間隔 1 件あたりの平均対数密度 [nats] (大きいほどよく当てはまる。leave-one-out が汎化の目安)")
    S.say(tbl(rows))
    S.say("  当てはめ結果: " + ", ".join(f"{k}={v:.3g}" for k, v in fit_all.items()))
    return fit_all


def apply_gap_fit(S, vids=None, max_gap=45, tempo_hi_mult=2.5):
    """dev の GT 間隔から κ・T̂₀・休止成分を当てはめて S.cfg に反映する (test 動画は使わない)。
    tempo_hi_mult も 1.6 -> 2.5 に上げる: 1.6 倍を超える間隔をテンポ更新から外すと、遅い打鍵が見えず T̂ が低く偏る"""
    fit = gap_report(S, vids, max_gap)
    S.cfg = dataclasses.replace(S.cfg, tempo_hi_mult=tempo_hi_mult, **fit)
    S.say(f"S.cfg を更新: {fit}, tempo_hi_mult={tempo_hi_mult}")
    return fit

# ============================================================
# 診断: 探索誤り / LM のドメイン / 打鍵間隔のモーラ内位置
# ============================================================
def search_check(S: Session, vid=None, widths=((24, 12.0), (48, 24.0), (96, 40.0))):
    """ビーム幅と窓を広げたとき、offline の経路スコア (同じ式で再採点) がどこまで上がるか。oracle / realtime と並べる"""
    vid = vid or S.dev[0]
    vd = S.vds[vid]
    eids = {e.eid for e in vd.events}
    core0 = S.fac.offline(S.cfg).core

    def total(core, plan):
        return sum(replay(core, vd.events, plan)[0].values())

    n = max(len(vd.gt_keys), 1)
    rt = decode_realtime(S.fac, S.cfg, vd.events)
    rows = [{"経路": "realtime 最終", "出力キー数": len(rt["key_string"]),
             "CER": f"{edit_dist(vd.gt_keys, rt['key_string']) / n:.1%}",
             "再採点スコア": f"{total(core0, plan_from_keys(rt['keys'])):.1f}", "秒": "-"},
            {"経路": "GT どおり (oracle)", "出力キー数": len(vd.gt_keys), "CER": "0.0%",
             "再採点スコア": f"{total(core0, plan_oracle(vd, eids)):.1f}", "秒": "-"}]
    for bw, bd in widths:
        c = dataclasses.replace(S.cfg, beam_width=bw, beam_delta=bd, ghost_delta=bd / 2)
        dec = S.fac.offline(c)
        t0 = time.perf_counter()
        r = dec.decode(vd.events)
        sec = time.perf_counter() - t0
        rows.append({"経路": f"offline 幅 {bw} / 窓 {bd:g}", "出力キー数": len(r.key_string),
                     "CER": f"{edit_dist(vd.gt_keys, r.key_string) / n:.1%}",
                     "再採点スコア": f"{total(dec.core, plan_from_keys(r.keys)):.1f}", "秒": f"{sec:.1f}"})
        print(f"  ... 幅 {bw}: {sec:.1f}s")
    S.say(f"\n■ 探索の確認 動画 {vid} (再採点スコアは高いほど良い。幅を広げて realtime の値に届けば探索誤り)")
    S.say(tbl(rows))


def gt_lm_nll(S: Session):
    """打鍵した文章 (GT を寛容パースしたかな) の LM 上の NLL。build_lm.ipynb セル 6 の開発セットの値と比べる。
    チャンクは文ではなく無打鍵区間で切っているので、EOS の分だけ少し悲観側に出る"""
    rows = []
    for v in S.vids:
        seqs, skipped = [], 0
        for ch in S.vds[v].gt_chunks:
            toks = romaji.kana_to_tokens(lenient_kana(S.fac.A, [ch]))
            if toks:
                seqs.append(romaji.tokens_to_ids(toks))
            else:
                skipped += 1
        if not seqs:
            continue
        nll, nll_u = evaluate_lm(S.lm, seqs)
        rows.append({"動画": v, "チャンク": f"{len(seqs)} (読めず {skipped})", "モーラ": sum(len(s) for s in seqs),
                     "NLL/トークン": f"{nll:.2f}", "困惑度": f"{math.exp(nll):.1f}",
                     "unigram 困惑度": f"{math.exp(nll_u):.1f}"})
    S.say("\n■ 打鍵した文章の LM 困惑度 (GT には誤打鍵も含まれる)")
    S.say(tbl(rows))


def gap_by_position(S: Session, vids=None):
    """GT の打鍵間隔を、モーラの先頭キー / 途中のキーで分けて統計する (チャンク内の間隔のみ)"""
    A, rows = S.fac.A, []
    for v in (vids or S.dev):
        vd = S.vds[v]
        grp, n0 = defaultdict(list), 0
        for ch in vd.gt_chunks:
            spans = A.parse_spans(ch)
            starts = {sp[1] for sp in spans} if spans else set(range(len(ch)))
            for k in range(1, len(ch)):
                lab = "モーラ先頭のキー" if k in starts else "モーラ途中のキー"
                grp[lab].append(vd.gt_frames[n0 + k] - vd.gt_frames[n0 + k - 1])
            n0 += len(ch)
        for lab, g in grp.items():
            g = np.asarray(g, float)
            rows.append({"動画": v, "区分": lab, "n": len(g), "平均 F": f"{g.mean():.1f}", "中央値": f"{np.median(g):.0f}",
                         "p90": f"{np.percentile(g, 90):.0f}", "CV": f"{g.std() / g.mean():.2f}"})
    S.say("\n■ 打鍵間隔 (チャンク内の連続する文字打鍵) のモーラ内位置による違い")
    S.say(tbl(rows))

# ============================================================
# 種別別の打鍵間隔 (decoder が見る状態と同じ定義: 直前のキーでモーラが完結したか)
# ============================================================
def gt_intervals_typed(S, vids=None, max_gap=45):
    """GT の連続する文字打鍵の間隔 [F] を {'start': モーラ先頭のキー, 'cont': モーラ途中のキー} に分ける。
    直前のキーが mora 完結 (促音の 1 つ目・素の n は除く) なら start"""
    A, out = S.fac.A, {"start": [], "cont": []}
    for v in (vids or S.dev):
        vd, n0 = S.vds[v], 0
        for ch in vd.gt_chunks:
            spans = A.parse_spans(ch)
            if spans:
                done = {j - 1 for tok, i, j, sp in spans
                        if tok != romaji.SOKUON_ID and not (tok == romaji.HATSUON_ID and sp in ("n", "n$"))}
                for k in range(1, len(ch)):
                    d = vd.gt_frames[n0 + k] - vd.gt_frames[n0 + k - 1]
                    if 1 <= d <= max_gap:
                        out["start" if (k - 1) in done else "cont"].append(float(d))
            n0 += len(ch)
    return out


def fit_gap_typed(S, vids=None, max_gap=45):
    """種別ごとに Gamma + 休止を当てはめる。返り値: (DecoderConfig に渡す dict, 間隔)。tempo0 は全間隔の平均 (gap_ref の基準)"""
    ints = gt_intervals_typed(S, vids, max_gap)
    allg = np.concatenate([np.asarray(x, float) for x in ints.values()])
    out = {"gap_typed": True, "tempo0": float(allg.mean())}
    for tag, key in (("s", "start"), ("c", "cont")):
        f = fit_gap(ints[key], max_gap)
        out.update({f"kappa_{tag}": f["kappa_gap"], f"mean_{tag}": f["tempo0"],
                    f"eps_{tag}": f["eps_pause"], f"lam_{tag}": f["lam_pause"]})
    return out, ints


def _mean_logdens_typed(S, ints, over):
    cfg = dataclasses.replace(S.cfg, **{**over, "gap_ref": False, "gap_typed": True, "tempo_alpha": 0.0})
    core = S.fac.offline(cfg).core
    core.tempo = cfg.tempo0
    return float(np.mean([core.log_gap(x, (tag == "start",)) for tag, g in ints.items() for x in g]))


def apply_gap_fit_typed(S, vids=None, max_gap=45):
    """dev の GT 間隔から種別別の間隔モデルを当てはめて S.cfg に反映する (test 動画は使わない)。
    apply_gap_fit (単一 Gamma) の後継。両方を続けて実行しないこと"""
    vids = list(vids or S.dev)
    per = {v: gt_intervals_typed(S, [v], max_gap) for v in vids}
    rows = []
    for v in vids:
        for tag, lab in (("start", "モーラ先頭のキー"), ("cont", "モーラ途中のキー")):
            g = np.asarray(per[v][tag], float)
            rows.append({"動画": v, "区分": lab, "n": len(g), "平均 F": f"{g.mean():.1f}", "CV": f"{g.std() / g.mean():.2f}",
                         "p10/50/90": "/".join(f"{x:.0f}" for x in np.percentile(g, [10, 50, 90]))})
    S.say(f"\n■ GT の連続打鍵の間隔 (≦{max_gap}F) を、decoder が見る状態の定義で分けたもの")
    S.say(tbl(rows))
    fit_all, _ = fit_gap_typed(S, vids, max_gap)
    pool = lambda v: np.concatenate([np.asarray(x, float) for x in per[v].values()])
    single = fit_gap(np.concatenate([pool(v) for v in vids]), max_gap)
    single_over = dict(kappa_gap=single["kappa_gap"], tempo0=single["tempo0"],
                       eps_pause=single["eps_pause"], lam_pause=single["lam_pause"])
    rows = []
    for name, kind in (("単一 Gamma (in-sample)", "single"), ("種別別 (leave-one-out)", "loo"), ("種別別 (in-sample)", "all")):
        r = {"モデル": name}
        for v in vids:
            if kind == "single":
                val = _mean_logdens(S, pool(v), single_over)
            else:
                fit = fit_all if kind == "all" else fit_gap_typed(S, [w for w in vids if w != v] or [v], max_gap)[0]
                val = _mean_logdens_typed(S, per[v], fit)
            r[v] = f"{val:.3f}"
        rows.append(r)
    S.say("\n■ 間隔 1 件あたりの平均対数密度 [nats] (大きいほどよく当てはまる。leave-one-out が汎化の目安)")
    S.say(tbl(rows))
    S.say("  当てはめ結果: " + ", ".join(f"{k}={v if isinstance(v, bool) else round(v, 3)}" for k, v in fit_all.items()))
    S.cfg = dataclasses.replace(S.cfg, **{**fit_all, "tempo_alpha": 0.0})
    return fit_all

# ============================================================
# 診断: realtime の最終経路が offline のビームから落ちる最初の位置
# ============================================================
def trace_path(S: Session, vid=None, width=None, delta=None):
    """realtime が最終的に出した経路を offline のビームへ 1 イベントずつ通し、ビームから最初に落ちる位置と理由の手がかりを出す"""
    vid = vid or S.dev[0]
    vd, cfg = S.vds[vid], S.cfg
    if width or delta:
        d = delta or cfg.beam_delta
        cfg = dataclasses.replace(cfg, beam_width=width or cfg.beam_width, beam_delta=d, ghost_delta=d / 2)
    core = S.fac.offline(cfg).core
    plan = plan_from_keys(decode_realtime(S.fac, cfg, vd.events)["keys"])
    pt = PathTracker(core, plan)
    beam, first, n_in, worst = [core.init_hyp()], None, 0, 0.0
    evs = sorted(vd.events, key=lambda e: (e.t, e.eid))
    for pos, ev in enumerate(evs):
        th_prev = tuple(pt.th)
        beam = core.step(beam, ev, pos)
        pt.advance(ev)
        sc, key = pt.total(), pt.key()
        hit = next((h for h in beam if h.key() == key), None)
        if hit is not None:
            n_in += 1
            worst = min(worst, hit.score - sc)
            continue
        if first is not None:
            continue
        best, adopted = beam[0].score, ev.eid in plan
        if sc < beam[-1].score and len(beam) >= cfg.beam_width:
            why = "ビーム幅で押し出された"
        elif sc < best - cfg.beam_delta:
            why = "窓 (beam_delta) の外"
        else:
            why = "スコア上は残れるのに生成されていない (hard_gap / 文字の足切り / ゴースト条件などの規則による除外)"
        first = {"位置": pos, "イベント": f"{ev.kind} eid={ev.eid} t={ev.t}", "経路が採用": adopted,
                 "ゴースト数": len(plan[ev.eid][0]) if adopted else 0,
                 "経路の累積スコア": round(sc, 1), "ビーム最良": round(best, 1), "ビーム最下位": round(beam[-1].score, 1),
                 "ビーム内の仮説数": len(beam), "経路 - 最良": round(sc - best, 1),
                 "同じ手の直前採用からの間隔 F": ev.t - th_prev[_HI[ev.hand]] if th_prev[_HI[ev.hand]] > NEG // 2 else None}
        if adopted:
            lE = core.logE(ev)
            first["列尤度の不足 (最大 - 採用キー)"] = round(max(lE) - lE[L2I[plan[ev.eid][1]]], 2)
        first["落ちた理由 (推定)"] = why
    S.say(f"\n■ realtime の最終経路を offline ビーム (幅 {cfg.beam_width} / 窓 {cfg.beam_delta:g}) に通す  動画 {vid}")
    S.say(f"  経路がビーム内にいたイベント {n_in} / {len(evs)}")
    if first is None:
        S.say("  → 経路は最後までビームに残った (この条件の offline は realtime の経路を見つけられる)")
    else:
        S.say(tbl([{"項目": k, "値": v} for k, v in first.items()]))
    if worst < -0.5:
        S.say(f"  ※ ビームが記録した同一状態のスコアが経路より {-worst:.1f} 低い箇所がある: 一度落ちた経路が別の道で合流した、"
              "または採点式のずれ。報告してください")

_VOWELS = set("aiueo")


_KIND_PRI = {"ok": 0, "weak": 1, "cooldown": 2, "floor": 3}
_S_LAB = {(True, True): "イベント列は正しく、出力も同じ列内 = 行の取り違え (LM の選択)",
          (True, False): "イベント列は正しいのに、別の列のキーを出力 = LM が観測に逆らった",
          (False, True): "イベント列が正解と違い、出力はそれに従った = 上流の列誤り",
          (False, False): "イベント列も出力も正解と違う = 併合ずれ、または上流の誤り + LM"}


def error_breakdown(S: Session, vids=None, over=None, mode="realtime", kinds=ALL_KINDS, fac=None):
    """最終出力の置換 (S)・脱落 (D)・挿入 (I) を原因別に数える。fac を渡すとその Factory (別の LM など) で測る"""
    fac = fac or S.fac
    cfg = dataclasses.replace(S.cfg, **(over or {}))
    M, A = fac.M, fac.A
    cols = lambda k: set(np.flatnonzero(M[L2I[k]] > 0).tolist())
    c_s, c_pair, c_del, c_ins = Counter(), Counter(), Counter(), Counter()
    adopt, hit = Counter(), Counter()
    n_gt = n_match = 0
    for v in (vids or S.vids):
        vd = S.vds[v]
        evs = sorted(select(vd.events, kinds), key=lambda e: (e.t, e.eid))
        d = decode_realtime(fac, cfg, evs) if mode == "realtime" else decode_offline(fac, cfg, evs)
        sc = score(vd, d["key_string"], d["text"], A)
        by_eid = {e.eid: e for e in evs}
        ts = np.array([e.t for e in evs])
        top = [int(np.argmax(e.q)) for e in evs]
        used = {k.eid for k in d["keys"] if not k.ghost}
        gtf = np.asarray(vd.gt_frames)
        n_gt += len(vd.gt_keys)
        for op, gi, hj in sc["ops"]:
            hk = d["keys"][hj] if hj >= 0 else None
            if hk is not None:
                kd = "ghost" if hk.ghost else by_eid[hk.eid].kind
                adopt[kd] += 1
                hit[kd] += (op == "M")
            if op == "M":
                n_match += 1
            elif op == "S":
                g = vd.gt_keys[gi]
                c_pair[f"{g}→{hk.key}"] += 1
                if hk.ghost:
                    c_s["ghost が出したキー (観測なし)"] += 1
                else:
                    c1 = int(np.argmax(by_eid[hk.eid].q))
                    c_s[_S_LAB[(c1 in cols(g), c1 in cols(hk.key))]] += 1
            elif op == "D":
                g, f = vd.gt_keys[gi], vd.gt_frames[gi]
                lo = int(np.searchsorted(ts, f - 3, "left"))
                hi = int(np.searchsorted(ts, f + 3, "right"))
                match = [i for i in range(lo, hi) if top[i] in cols(g)]
                if hi <= lo:
                    c_del["±3F に候補なし (上流の見逃し)"] += 1
                elif not match:
                    c_del["候補はあるが Top-1 列が違う (上流の列誤り)"] += 1
                else:
                    kd = min((evs[i].kind for i in match), key=lambda k: _KIND_PRI[k])
                    st = "他のキーとして採用済み (置換と併合)" if any(evs[i].eid in used for i in match) else "未採用"
                    c_del[f"列の合う候補あり / 種別 {kd} / {st}"] += 1
            else:
                near = len(gtf) > 0 and int(np.min(np.abs(gtf - hk.t))) <= 3
                src = "ghost" if hk.ghost else by_eid[hk.eid].kind
                c_ins[f"{src} / " + ("GT 打鍵の近く (二重検出・併合ずれ)" if near else "GT から離れている")] += 1

    def tb(c, head):
        rows = [{head: k, "件数": n, "GT 比": f"{100 * n / max(n_gt, 1):.1f}%"} for k, n in c.most_common()]
        return tbl(rows) if rows else "(なし)"

    S.say(f"\n■ 誤りの内訳 mode={mode} プール={tuple(kinds)} 設定差分={over or '-'}   GT {n_gt} 件 / 一致 {n_match} 件")
    S.say("【置換 S: イベントの Top-1 列を基準にした切り分け】\n" + tb(c_s, "区分"))
    S.say("\n【置換 S: 多い組 (正解→出力) 上位 10】\n" + tb(Counter(dict(c_pair.most_common(10))), "組"))
    S.say("\n【採用の種別ごとの適合率】\n" + tbl([{"種別": k, "採用": adopt[k], "文字一致": hit[k], "適合率": f"{hit[k] / adopt[k]:.0%}"}
                                         for k in ("ok", "weak", "cooldown", "floor", "ghost") if adopt[k]]))
    S.say("\n【脱落 D】\n" + tb(c_del, "原因"))
    S.say("\n【挿入 I】\n" + tb(c_ins, "由来 / 位置"))

def oracle_lm(S: Session, N=5, vids=None):
    """【診断専用】打鍵した文章 (GT の寛容パース) だけを覚えた LM"""
    seqs = []
    for v in (vids or S.dev):
        for ch in S.vds[v].gt_chunks:
            toks = romaji.kana_to_tokens(lenient_kana(S.fac.A, [ch]))
            if toks:
                seqs.append(romaji.tokens_to_ids(toks))
    return build_model(seqs, N, [1] * N, verbose=False)

def lm_oracle_check(S: Session, orders=(3, 5), over=None, vids=None):
    """【診断専用・評価値として報告しない】LM に打鍵した文章そのものを覚えさせた場合の CER。
    LM の知識が (ほぼ) 完璧なときに、上流 (イベント・列確率・間隔) とデコーダの構造で届く限界の目安"""
    cfg = dataclasses.replace(S.cfg, **(over or {}))
    vids = list(vids or S.dev)
    seqs = []
    for v in vids:
        for ch in S.vds[v].gt_chunks:
            toks = romaji.kana_to_tokens(lenient_kana(S.fac.A, [ch]))
            if toks:
                seqs.append(romaji.tokens_to_ids(toks))
    cands = [("現在の LM (Tatoeba)", S.lm)] + [
        (f"打鍵文を覚えた LM N={N} (診断用)", build_model(seqs, N, [1] * N, verbose=False)) for N in orders]
    rows = []
    for label, lm in cands:
        fac = Factory(lm, S.table, S.M, cfg)
        scs, nout = [], 0
        for v in vids:
            d = decode_realtime(fac, cfg, S.vds[v].events)
            scs.append(score(S.vds[v], d["key_string"], d["text"], fac.A))
            nout += len(d["key_string"])
        p = pooled(scs)
        rows.append({"LM": label, "出力キー数": f"{nout} / GT {p['n']}", "letter CER": f"{p['cer']:.2%}",
                     "S/D/I": f"{p['S']}/{p['D']}/{p['I']}", "かな CER": f"{p['kcer']:.2%}"})
        print(f"  ... {label}: CER {p['cer']:.2%}")
    S.say(f"\n■ LM の知識の上限 (診断専用。動画 {vids}。設定差分 {over or '-'})")
    S.say(tbl(rows))

# ============================================================
# 再現性の確認 / M の学習 / ドメイン LM の混合 (leave-one-video-out)
# ============================================================
def repro_check(S: Session, ov=None, n=2, vids=None):
    """同じ設定で realtime を n 回回して結果が一致するかを確認し、既定値との差分を表示する"""
    cfg = dataclasses.replace(S.cfg, **(ov or {}))
    errs = []
    for _ in range(n):
        scs = []
        for v in (vids or S.vids):
            d = decode_realtime(S.fac, cfg, S.vds[v].events)
            scs.append(score(S.vds[v], d["key_string"], d["text"], S.fac.A))
        errs.append(pooled(scs)["err"])
    base = dataclasses.asdict(DecoderConfig())
    diff = {k: v for k, v in dataclasses.asdict(cfg).items() if v != base[k]}
    S.say(f"\n■ 再現性の確認: 誤り数 {errs} → " + ("一致" if len(set(errs)) == 1 else "★不一致 (実行間で状態が漏れている)"))
    S.say(f"  既定値と違う設定: {diff}")


def chunks_ids(S: Session, vids):
    """動画の GT チャンク (打鍵したキー列の寛容パース) -> トークン id 列のリスト (誤打鍵を含む)"""
    seqs = []
    for v in vids:
        for ch in S.vds[v].gt_chunks:
            toks = romaji.kana_to_tokens(lenient_kana(S.fac.A, [ch]))
            if toks:
                seqs.append(romaji.tokens_to_ids(toks))
    return seqs


def _key_col_counts(S: Session, vids):
    cnt = np.zeros_like(S.M)
    for v in vids:
        vd = S.vds[v]
        by = {e.eid: e for e in vd.events}
        for k, pid in zip(vd.gt_keys, vd.gt_pid):
            e = by.get(pid)
            if e is not None:
                cnt[L2I[k], int(np.argmax(e.q))] += 1.0
    return cnt


def m_table(S: Session, vids=None, min_n=4):
    """GT の文字キーに対応づいたイベントの Top-1 列の頻度 (M の学習データそのもの)"""
    cnt = _key_col_counts(S, list(vids or S.dev))
    rows = []
    for k in LETTERS:
        n = int(cnt[L2I[k]].sum())
        if n >= min_n:
            rows.append({"キー": k, "n": n,
                         "M の既定の列": "/".join(str(c) for c in np.flatnonzero(S.M[L2I[k]] > 0)),
                         "Top-1 列の頻度": " ".join(f"c{c}:{int(x)}" for c, x in enumerate(cnt[L2I[k]]) if x)})
    S.say("\n■ GT の文字キーに対応づいたイベントの Top-1 列の頻度 (M の学習データ)")
    S.say(tbl(rows))


def learn_M(S: Session, vids, alpha=5.0):
    """M[x,c] ∝ alpha * M0[x,c] + (キー x に対応づいたイベントの Top-1 列が c だった回数)。M0 = 許容列への均等配分"""
    M = alpha * default_M() + _key_col_counts(S, list(vids))
    return M / M.sum(axis=1, keepdims=True)


def lovo_builder(S: Session, lam=0.0, learn_m=False, alpha=5.0, n_small=3):
    """lovo_eval 用: 学習側の動画 train から (任意で) ドメイン LM と M を作り、Factory を返す"""
    def build(train):
        if lam == 0 and not learn_m:
            return S.fac
        lm = S.lm
        if lam > 0:
            small = build_model(chunks_ids(S, train), n_small, [1] * n_small, verbose=False)
            lm = MixLM([S.lm, small], [1.0 - lam, lam])
        M = learn_M(S, train, alpha) if learn_m else S.M
        return Factory(lm, S.table, M, S.cfg)
    return build


def lovo_eval(S: Session, variants, mode="realtime"):
    """各 dev 動画を『他の dev 動画だけから作った LM / M』で評価する。
    variants = [(ラベル, build(train_vids) -> Factory, 設定の差分 dict), ...]"""
    if len(S.dev) < 2:
        S.say("※ dev が 1 本だけのため、学習と評価が同じ動画 (in-sample)")
    rows = []
    for label, build, ov in variants:
        cfg = dataclasses.replace(S.cfg, **ov)
        scs, nout = [], 0
        for v in S.dev:
            train = [w for w in S.dev if w != v] or [v]
            fac = build(train)
            evs = S.vds[v].events
            d = decode_realtime(fac, cfg, evs) if mode == "realtime" else decode_offline(fac, cfg, evs)
            scs.append(score(S.vds[v], d["key_string"], d["text"], fac.A))
            nout += len(d["key_string"])
        p = pooled(scs)
        rows.append({"条件": label, "出力キー数": f"{nout} / GT {p['n']}", "letter CER": f"{p['cer']:.2%}", "誤り数": p["err"],
                     **{v: f"{sc['cer']:.2%}" for v, sc in zip(S.dev, scs)},
                     "S/D/I": f"{p['S']}/{p['D']}/{p['I']}", "かな CER": f"{p['kcer']:.2%}"})
        print(f"  ... {label}: CER {p['cer']:.2%}")
    S.say(f"\n■ leave-one-video-out (mode={mode})。各動画は、他の dev 動画だけから作った LM / M で評価")
    S.say(tbl(rows))

def assign_typed(S: Session, typed_path="typed_sentences.txt", k=3, min_share=0.5):
    """typed_sentences.txt の各行を、GT の打鍵 (寛容パースしたかな) と k-gram が最も重なる動画に割り当てる。
    ひらがな行と漢字行が同じ読みで並んでいても 1 つにまとめる。長音は『繰り返し』『無視』の両方で照合する
    (Minus で打っていれば GT に無いため)。返り値: ({動画: [トークン id 列]}, 割り当て表の行)"""
    read = make_reader("auto")
    gt = {v: shingles(mora_tokens(lenient_kana(S.fac.A, S.vds[v].gt_chunks)), k) for v in S.vds}
    with open(typed_path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    seen, out, rows = set(), {v: [] for v in S.vds}, []
    for n, text in enumerate(lines, 1):
        rep = line_to_tokens(text, read, "repeat")
        drp = line_to_tokens(text, read, "drop")
        if rep is None or drp is None:
            rows.append({"行": n, "モーラ": "-", "割り当て": "読めず (数字を含む行など)", "重なり": "-"})
            continue
        if tuple(rep) in seen:
            rows.append({"行": n, "モーラ": len(rep), "割り当て": "(同じ読みの行と重複)", "重なり": "-"})
            continue
        seen.add(tuple(rep))
        share = {v: max(len(shingles(t, k) & gt[v]) / max(len(shingles(t, k)), 1) for t in (rep, drp)) for v in gt}
        best = max(share, key=share.get)
        ok = share[best] >= min_share
        if ok:
            out[best].append(romaji.tokens_to_ids(rep))
        rows.append({"行": n, "モーラ": len(rep), "割り当て": best if ok else "不明",
                     "重なり": " / ".join(f"{v}:{share[v]:.0%}" for v in gt)})
    return out, rows


def lovo_builder_typed(S: Session, typed_by_vid, lam, n_small=3, learn_m=False, alpha=8.0):
    """lovo_eval 用: 評価動画以外の動画で打った文章 (きれいなかな。assign_typed の結果) から小 LM を作って混ぜる"""
    def build(train):
        seqs = [s for v in train for s in typed_by_vid.get(v, [])]
        lm = S.lm
        if lam > 0 and seqs:
            lm = MixLM([S.lm, build_model(seqs, n_small, [1] * n_small, verbose=False)], [1.0 - lam, lam])
        M = learn_M(S, train, alpha) if learn_m else S.M
        return Factory(lm, S.table, M, S.cfg)
    return build

_POS = {   # 標準配列のキー中心の x 位置 (単位 = キー幅、a = 0。上段は -0.25、下段は +0.5 ずれる)
    **{k: i - 0.25 for i, k in enumerate("qwertyuiop")},
    **{k: float(i) for i, k in enumerate("asdfghjkl")},
    **{k: i + 0.5 for i, k in enumerate("zxcvbnm")},
}

def geometry_M(M0, sigma=0.5):
    """M0 と同じ許容列だけを残し、その中の重みをキーの物理位置からの距離 exp(-d^2/2σ^2) にする (学習しない事前分布)"""
    M = np.zeros_like(M0)
    for k, pos in _POS.items():
        i = L2I[k]
        for c in np.flatnonzero(M0[i] > 0):
            M[i, c] = math.exp(-((pos - c) ** 2) / (2 * sigma ** 2))
    return M / M.sum(axis=1, keepdims=True)

def chunk_errors(vd, ops):
    """edit_align の ops を GT チャンク (≒ 1 文) ごとの (GT 数, 誤り数) に集計する。挿入は直前の GT 打鍵のチャンクに数える"""
    sizes = np.array([len(c) for c in vd.gt_chunks])
    ends = np.cumsum(sizes)
    errs = np.zeros(len(sizes))
    last = 0
    for op, gi, _hj in ops:
        if gi >= 0:
            last = gi
        if op != "M":
            errs[min(int(np.searchsorted(ends, last, side="right")), len(sizes) - 1)] += 1
    return sizes.astype(float), errs


def bootstrap_cer(S, vids=None, labels=None, B=2000, seed=0):
    """文 (GT チャンク) を単位にしたブートストラップ。方式ごとの CER の 95% 区間と、realtime との差の区間"""
    vids = list(vids or S.test or S.dev)
    labels = list(labels or [l for l in S.per[vids[0]] if l != L_OFF])
    n = np.concatenate([chunk_errors(S.vds[v], S.per[v][labels[0]]["ops"])[0] for v in vids])
    E = {l: np.concatenate([chunk_errors(S.vds[v], S.per[v][l]["ops"])[1] for v in vids]) for l in labels}
    idx = np.random.default_rng(seed).integers(0, len(n), size=(B, len(n)))
    den = n[idx].sum(axis=1)
    cer = {l: E[l][idx].sum(axis=1) / den for l in labels}
    ref = L_RT if L_RT in cer else None
    rows = []
    for l in labels:
        lo, hi = np.percentile(cer[l], [2.5, 97.5])
        r = {"方式": l, "CER": f"{E[l].sum() / n.sum():.1%}", "95% 区間": f"{lo:.1%} – {hi:.1%}"}
        if ref and l != ref:
            d = (cer[l] - cer[ref]) * 100
            a, b = np.percentile(d, [2.5, 97.5])
            r["方式 − realtime (pt)"] = f"{d.mean():+.1f} [{a:+.1f}, {b:+.1f}]"
        rows.append(r)
    S.say(f"\n■ 文単位のブートストラップ (動画 {vids}, 文 {len(n)} 個, 打鍵 {int(n.sum())} 件, B={B})")
    S.say(tbl(rows))
    S.say("  ※ 区間は『同じ動画・同じ文の中でのばらつき』だけを反映する。動画間・使用者間のばらつきは含まない")