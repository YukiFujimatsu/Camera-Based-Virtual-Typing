"""
decoder_eval.py：デコーダ（decoder.py）の評価モジュール。実行は notebooks/08_evaluate_decoder.ipynb から行う

入力（EvalOptions.dir 内、動画ごと。上流 evaluate の出力を _001 / _002 付きで保存したもの）
    log_events_{vid}.csv              全イベント（ok / floor / cooldown。p0..p9, p_spur 付き）
    log_main_evaluation_{vid}.csv     DP アライメント（正解キー列・非文字キーの位置）
    log_tier2_gap_queries_{vid}.csv   （任意）間隔窓の弱ピーク候補（p0..p9, p_exist 付き）
出力
    log_decoder_keys_{vid}.csv / log_decoder_updates_{vid}.csv   （EvalOptions.dump_dir）

流れ：load_session -> report_header -> evaluate_all -> [bootstrap_cer / run_ablation / run_timing / error_breakdown] -> save_report
方式：B0（列だけ）/ B1（列 + 文字 unigram）/ B2（文字 4-gram）/ offline / realtime。本番の経路は realtime
注意：001 は上流 flow の最適化に、002 は列確率・存在確率の校正に使われている。dev の数字は in-sample 寄り
依存：numpy / pandas / tabulate、romaji.py / kana_lm.py / decoder.py（core.py は不要）
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd

import romaji
from romaji import L2I, LETTERS, KeyAutomaton, SpellTable
from decoder import BeamDecoder, DecoderConfig, EventObs, RealtimeDecoder, default_M, load_M, run_stream
from kana_lm import KanaLM

# --- 1. 定数 ---
WEAK_EID0 = 100000
ALL_KINDS = ("ok", "floor", "cooldown", "weak")
GT_ST = ("Correct", "Substitution", "Deletion")
L_B0 = "B0 列内で最頻の文字 (ok のみ, LM なし)"
L_B1 = "B1 列確率 x 文字 unigram (ok のみ)"
L_B2 = "B2 文字 4-gram (ok のみ, オートマトンなし)"
L_OFF = "デコーダ offline (参考)"
L_RT = "デコーダ realtime (表示・確定制御つき)"


# --- 2. 設定・レポート・セッション ---
@dataclasses.dataclass
class EvalOptions:
    """評価の設定。ログ CSV のあるフォルダ、letter-only 化の有無、Tier-2 / B0〜B2 を省くか、などを持つ"""
    dir: str = "." # ログ CSV のあるフォルダ
    letter_only: bool = True # 非文字キー（Space/Enter/Backspace/. など）に対応するイベントを除く（旧 001/002 用）
    no_weak: bool = False # True なら Tier-2 の弱ピークを使わない
    no_baselines: bool = False # True なら B0〜B2 を省く
    nl_tol: int = 3 # 非文字 GT の何フレーム以内のイベントを除くか
    chunk_gap: int = 45 # 参照かなのチャンクを切る無打鍵フレーム数
    compute_frames: int = 1 # 表示遅延に足す計算時間 [F]
    dump_dir: str = "." # log_decoder_*.csv の出力先
    b2_max_lines: int = 200000 # B2（文字 n-gram）の学習に使うコーパス行数の上限


class Report:
    """print しながら行を溜めておき、あとでテキストファイルに保存するレポート"""
    def __init__(self):
        self.lines: List[str] = []

    def say(self, s=""):
        """1 行を表示し、レポートにも溜める"""
        print(s)
        self.lines.append(str(s))

    def save(self, path):
        """溜めた行を UTF-8 のテキストファイルに書き出す"""
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


@dataclasses.dataclass
class Session:
    """評価 1 回分の状態。設定・LM・M・綴り表・動画データ・Factory・採点結果（per / lat_all）・レポートをまとめて持つ"""
    opt: EvalOptions
    dev: List[str]
    test: List[str]
    lm: object
    M: np.ndarray
    table: SpellTable
    cfg: DecoderConfig
    vds: Dict[str, "VideoData"]
    fac: "Factory"
    ng: object
    rep: Report = dataclasses.field(default_factory=Report)
    per: Dict = dataclasses.field(default_factory=dict)
    lat_all: Dict = dataclasses.field(default_factory=lambda: defaultdict(list))

    @property
    def vids(self) -> List[str]:
        """dev + test の動画 ID"""
        return self.dev + self.test

    def say(self, s=""):
        """レポートに 1 行出す（Report.say に渡す）"""
        self.rep.say(s)


# --- 3. 小道具 ---
def tbl(rows) -> str:
    """辞書のリストを Markdown の表にする（数値に見える文字列も変換せずそのまま出す）"""
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True)


def _is_letter(k) -> bool:
    """k が a-z の 1 文字か"""
    return isinstance(k, str) and len(k) == 1 and "a" <= k <= "z"


def select(events, kinds):
    """種別が kinds に入るイベントだけ残す"""
    return [e for e in events if e.kind in kinds]


def edit_dist(ref, hyp) -> int:
    """編集距離（Levenshtein 距離）。ref と hyp は文字列でもリストでもよい"""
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
    """Levenshtein の対応づけ。[(op, ref 添字, hyp 添字)], op = M（一致）/ S（置換）/ D（脱落）/ I（挿入）。無い側は -1"""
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
    """ops から（置換, 脱落, 挿入, 一致）の数を返す"""
    c = Counter(op for op, _, _ in ops)
    return c["S"], c["D"], c["I"], c["M"]


_MORAS = set(romaji.MORAS)


def mora_tokens(s: str) -> List[str]:
    """かな文字列をモーラ列に分ける。2 文字のモーラ（きゃ など）を優先し、それ以外は 1 文字ずつ"""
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


def reference_kana(A: KeyAutomaton, chunks) -> str:
    """打鍵した文（正解のキー列）の読み。LM なしの寛容パースで、構文に当てはまらない文字は文字のまま残る"""
    return "".join(A.parse_lenient(c) for c in chunks)


def letter_unigram(lm, table: SpellTable) -> np.ndarray:
    """LM のモーラ unigram から文字（a-z）の出現頻度を作る（B0 / B1 / 列の事前確率用）"""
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


# --- 4. 文字 n-gram（B2：オートマトンを使わない基準） ---
def kana_to_keys(toks, table: SpellTable) -> str:
    """モーラ列を、各モーラの主綴り（重み最大）の打鍵列にする。「ん」は nn か n、促音は次の子音の 1 文字を重ねる"""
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
        """文字列のリストから n-gram の出現数を数える（文頭は ^ で埋める）"""
        o = self.order
        for s in strings:
            seq = "^" * (o - 1) + s
            for i in range(o - 1, len(seq)):
                for k in range(o):
                    self.cnt[k][seq[i - k:i]][seq[i]] += 1

    def row(self, ctx: str) -> np.ndarray:
        """文脈 ctx の次に来る文字（a-z）の確率 26 個を、Witten-Bell 補間で求める。文脈ごとにキャッシュする"""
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
    """かなコーパス（1 文 1 行）から、B2 用の文字 n-gram を作る。使うのは max_lines 行まで"""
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


# --- 5. データ読み込み / letter-only 化 ---
@dataclasses.dataclass
class VideoData:
    """動画 1 本分の評価データ。イベント列と、正解の文字キー列・打鍵フレーム・チャンク（≒ 文）"""
    vid: str
    events: List[EventObs]
    gt_keys: str # 正解の文字キー列（a-z のみ）
    gt_frames: List[int]
    gt_chunks: List[str] # 無打鍵区間・非文字キーで区切った正解キー列（≒ 1 文）
    info: Dict


def _read(path):
    """CSV を読む。無ければ、保存し直す手順を添えた FileNotFoundError にする"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} がありません (上流 evaluate の出力を動画ごとに _001 のように保存してください)")
    return pd.read_csv(path)


def load_video(vid: str, cfg: DecoderConfig, opt: EvalOptions) -> VideoData:
    """動画 vid のログ 3 種を読み、イベント列（採用・遮断・Tier-2 の弱ピーク）と正解を VideoData にまとめる。
    letter_only なら、非文字キーに対応するイベントを除く"""
    d = opt.dir
    ev_df = _read(os.path.join(d, f"log_events_{vid}.csv"))
    me = _read(os.path.join(d, f"log_main_evaluation_{vid}.csv"))
    events = [EventObs.from_row(r, cfg) for r in ev_df.to_dict("records")]
    ok_pairs = sorted((e.t, e.u) for e in events if e.kind == "ok")
    ok_t = np.array([p[0] for p in ok_pairs])
    ok_u = np.array([p[1] for p in ok_pairs])

    # ---- Tier-2 弱ピーク：窓の後ろ側の採用イベントが届いた時点で問い合わせ結果が届く ----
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

    # ---- 正解（文字キーのみ）/ 非文字キーの位置 / 対応づけ済みイベント ----
    st = me["Status"].astype(str)
    key = me["GT_Key"].astype(str).str.lower()
    fr = pd.to_numeric(me["GT_Frame"], errors="coerce").fillna(-1).astype(int)
    pid = pd.to_numeric(me["Pred_ID"], errors="coerce").fillna(-1).astype(int)
    let = key.map(_is_letter)
    is_gt = st.isin(GT_ST)
    L = pd.DataFrame({"key": key[is_gt & let], "fr": fr[is_gt & let]}).sort_values("fr", kind="mergesort")
    if L.empty:
        raise RuntimeError(f"[{vid}] 正解の文字キーがありません")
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
    return VideoData(vid, events, gt_keys, frames, chunks, info)


def pool_recall(vd: VideoData, M: np.ndarray, tol=3):
    """正解打鍵ごとに ±tol F にイベントがあり、その Top-1 / Top-2 列に正解があるか （プール別の到達上限）"""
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


# --- 6. デコーダの組み立て・実行 ---
class Factory:
    """lm / 綴り表 / M を固定し、DecoderConfig だけ差し替えてデコーダを作る。(状態, ctx) の展開キャッシュは共有する"""

    def __init__(self, lm, table: SpellTable, M, cfg: DecoderConfig):
        self.lm, self.table, self.M = lm, table, M
        self.A = KeyAutomaton(table)
        self.prior = letter_unigram(lm, table)
        self._xc: Dict = {}
        self.base = self.offline(cfg).core # B1 / B2 が文字尤度 logE を借りる

    def offline(self, cfg):
        """オフライン（一括）デコーダを作る"""
        return BeamDecoder(self.lm, cfg, self.A, self.M, self.prior, self._xc)

    def realtime(self, cfg):
        """リアルタイムデコーダを作る"""
        return RealtimeDecoder(self.lm, cfg, self.A, self.M, self.prior, self._xc)

    def clear(self):
        """展開キャッシュと LM のキャッシュを空にする（処理時間を冷スタートで測るため）"""
        self._xc.clear()
        self.lm.clear_cache()


def decode_offline(fac, cfg, events):
    """オフラインでデコードし、キー列・かな・キーの dict にする"""
    r = fac.offline(cfg).decode(events)
    return dict(key_string=r.key_string, text=r.text, keys=r.keys)


def decode_realtime(fac, cfg, events):
    """run_stream でリアルタイムにデコードし、最終の確定結果・各更新・処理時間・期限超過で捨てた数を dict で返す"""
    dec = fac.realtime(cfg)
    timings = {"push": [], "tick": []}
    ups = run_stream(dec, events, timings)
    last = ups[-1]
    return dict(key_string="".join(k.key for k in last.committed_keys), text=last.committed_text,
                keys=list(last.committed_keys), ups=ups, push_t=timings["push"], tick_t=timings["tick"],
                n_late=dec.n_late)


def decode_b0(ok_events, M, prior):
    """B0：各イベントの Top-1 列に属する文字のうち、文字 unigram が最大のものを選ぶ（LM なし）"""
    out = []
    for ev in sorted(ok_events, key=lambda e: (e.t, e.eid)):
        c = int(np.argmax(ev.q))
        out.append(LETTERS[int(np.argmax(np.where(M[:, c] > 0, prior, -1.0)))])
    return "".join(out)


def decode_b1(ok_events, core, prior):
    """B1：各イベントで、文字尤度 logE に文字 unigram の対数を足して最大の文字を選ぶ"""
    lp = np.log(prior)
    out = []
    for ev in sorted(ok_events, key=lambda e: (e.t, e.eid)):
        out.append(LETTERS[int(np.argmax(np.asarray(core.logE(ev)) + lp))])
    return "".join(out)


def decode_b2(ok_events, core, ng: LetterNgram, beam=24, lam=1.0):
    """B2：文字尤度 logE に文字 n-gram を足したビーム探索（オートマトンは使わない）"""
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


# --- 7. 採点・集計 ---
def score(vd: VideoData, key_string: str, text: str, A: KeyAutomaton) -> dict:
    """打鍵列 key_string とかな text を、正解（打鍵列・参照かな）と比べて採点する。letter CER・かな CER・S/D/I の数・対応づけ ops を返す"""
    ops = edit_align(vd.gt_keys, key_string)
    s, d, i, _ = counts_of(ops)
    n = len(vd.gt_keys)
    ref, hyp = mora_tokens(reference_kana(A, vd.gt_chunks)), mora_tokens(text)
    ks, kd, ki, _ = counts_of(edit_align(ref, hyp))
    return dict(n=n, S=s, D=d, I=i, err=s + d + i, cer=(s + d + i) / max(n, 1),
                kn=len(ref), kerr=ks + kd + ki, kcer=(ks + kd + ki) / max(len(ref), 1), ops=ops)


def pooled(scs) -> dict:
    """動画ごとの採点結果を、誤り数と打鍵数の合計から合算する（CER は動画の平均ではなく合算値）"""
    n, err = sum(s["n"] for s in scs), sum(s["err"] for s in scs)
    kn, kerr = sum(s["kn"] for s in scs), sum(s["kerr"] for s in scs)
    return dict(n=n, S=sum(s["S"] for s in scs), D=sum(s["D"] for s in scs), I=sum(s["I"] for s in scs),
                err=err, cer=err / max(n, 1), kn=kn, kerr=kerr, kcer=kerr / max(kn, 1))


def row_of(label, sc):
    """方式ごとの採点結果を、表の 1 行（dict）にする"""
    return {"方式": label, "letter CER": f"{sc['cer']:.2%}", "S/D/I": f"{sc['S']}/{sc['D']}/{sc['I']}",
            "N": sc["n"], "かな CER": f"{sc['kcer']:.2%}"}


def adoption_rows(ops, keys, kind_of):
    """採用したキーを種別（ok / floor / cooldown / weak / ghost）ごとに数え、文字が一致した割合（適合率）を表の行にする"""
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
    """表示（release）の遅延 [F] = release した frame - 打鍵フレーム t + 計算 compute。ゴーストは次の実イベントの表示時刻で測る"""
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
    """種別ごとの表示遅延の統計（平均・中央値・p95・最大・5F 以上の割合）を表の行にする"""
    rows = []
    for kd in ("ok", "floor", "cooldown", "weak", "ghost"):
        v = np.asarray(lat_by.get(kd, []), float)
        if len(v):
            rows.append({"種別": kd, "n": len(v), "平均": f"{v.mean():.1f}", "中央値": f"{np.median(v):.0f}",
                         "p95": f"{np.percentile(v, 95):.0f}", "最大": f"{v.max():.0f}",
                         "5F 以上": f"{(v >= 5).mean():.1%}"})
    return rows


def display_stats(ups):
    """表示した文字が後で変わったか / 撤回されたか（ゴーストは eid=-1 なので対象外）"""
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
    """更新ごとに訂正した末尾の文字数の分布を、表の行と最大値で返す"""
    c = np.asarray([u.corrected for u in ups], int)
    rows = [{"訂正した末尾の文字数": lab, "更新数": int(m.sum()), "割合": f"{m.mean():.1%}"}
            for lab, m in (("0 (追記・無変化)", c == 0), ("1", c == 1), ("2", c == 2), ("3", c == 3), ("4 以上", c >= 4))]
    return rows, int(c.max()) if len(c) else 0


def ms_row(label, arr, budget_ms):
    """秒の配列を ms にして、平均・p50・p95・p99・最大・予算超過の割合を表の行にする"""
    v = np.asarray(arr, float) * 1000.0
    if not len(v):
        return {"区分": label, "n": 0}
    return {"区分": label, "n": len(v), "平均 ms": f"{v.mean():.2f}", "p50": f"{np.percentile(v, 50):.2f}",
            "p95": f"{np.percentile(v, 95):.2f}", "p99": f"{np.percentile(v, 99):.2f}", "最大": f"{v.max():.2f}",
            f"> {budget_ms:.0f}ms": f"{(v > budget_ms).mean():.1%}"}


def dump_keys(path, vd, ops, keys):
    """正解と出力のキーの対応（ops）を CSV に書き出す"""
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
    """リアルタイムデコーダの更新ごとの表示（確定済み・未確定・訂正数など）を CSV に書き出す"""
    pd.DataFrame([dict(now=u.now, committed=u.committed_text, tentative=u.tentative_text, corrected=u.corrected,
                       released=" ".join(map(str, u.released)), n_committed_keys=len(u.committed_keys))
                  for u in ups]).to_csv(path, index=False)


# --- 8. セッションの作成 ---
def load_config(path) -> DecoderConfig:
    """DecoderConfig の JSON（to_dict() の出力か、{"config": {...}}）。未知のキーは無視する"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return DecoderConfig.from_dict(d.get("config", d))


def load_session(dev, test, lm_path, opt=None, spell_path=None, M_path=None, config_path=None,
                 corpus_kana=None) -> Session:
    """dev = 重みを選ぶのに使った動画 / test = 設定を変えずに 1 回だけ評価する新規撮影分。
    config_path=None なら DecoderConfig の既定値（= 凍結した設定）を使う"""
    opt = opt or EvalOptions()
    cfg = load_config(config_path) if config_path else DecoderConfig()
    for w in cfg.warnings():
        print("警告:", w)
    lm = KanaLM.load(lm_path)
    M = load_M(M_path) if M_path else default_M()
    table = SpellTable.load(spell_path) if spell_path and os.path.exists(spell_path) else SpellTable()
    dev = list(dev)
    test = [t for t in (test or []) if t not in dev]
    vds = {v: load_video(v, cfg, opt) for v in dev + test}
    fac = Factory(lm, table, M, cfg)
    ng = None
    if corpus_kana:
        if os.path.exists(corpus_kana):
            ng = build_letter_ngram(corpus_kana, table, opt.b2_max_lines)
        else:
            print(f"[B2] {corpus_kana} がないため B2 を省略します")
    return Session(opt=opt, dev=dev, test=test, lm=lm, M=M, table=table, cfg=cfg, vds=vds, fac=fac, ng=ng)


def report_header(S: Session):
    """レポートの見出し（動画・letter-only・Tier-2 の有無・最悪表示遅延の設計値）を出す"""
    say = S.say
    say("=" * 72)
    say(f" デコーダ評価   dev {S.dev} / test {S.test or '-'}   letter-only={S.opt.letter_only}   Tier-2={'なし' if S.opt.no_weak else 'あり'}")
    say("=" * 72)
    say(f"最悪表示遅延 (設計値) {S.cfg.worst_latency(S.opt.compute_frames)}F (目標 5F 未満)   delay={S.cfg.delay} detect_lag={S.cfg.detect_lag}")
    say("※ 001 は flow の最適化に、002 は列確率・存在確率の校正に使われているため、dev の数字は in-sample 寄り。真の汎化は test 動画で見る")


# --- 9. 評価 ---
def evaluate_video(S: Session, vid: str):
    """動画 vid を B0〜B2・offline・realtime の各方式で採点し、表示遅延・安定性・訂正深さなどをレポートに出す。
    方式別の採点結果と、種別ごとの表示遅延を返す"""
    vd, fac, cfg, ng, opt, say = S.vds[vid], S.fac, S.cfg, S.ng, S.opt, S.say
    A, events = fac.A, vd.events
    ok_ev = select(events, {"ok"})
    kind_of = {e.eid: e.kind for e in events}
    res = {}
    if not opt.no_baselines:
        ks = decode_b0(ok_ev, fac.M, fac.prior)
        res[L_B0] = score(vd, ks, A.parse_lenient(ks), A)
        ks = decode_b1(ok_ev, fac.base, fac.prior)
        res[L_B1] = score(vd, ks, A.parse_lenient(ks), A)
        if ng is not None:
            ks = decode_b2(ok_ev, fac.base, ng)
            res[L_B2] = score(vd, ks, A.parse_lenient(ks), A)
    off = decode_offline(fac, cfg, events)
    res[L_OFF] = score(vd, off["key_string"], off["text"], A)
    rt = decode_realtime(fac, cfg, events)
    res[L_RT] = score(vd, rt["key_string"], rt["text"], A)

    say(f"\n{'=' * 72}\n 動画 {vd.vid}   正解の文字打鍵 {len(vd.gt_keys)} 件   かな {res[L_OFF]['kn']} モーラ\n{'=' * 72}")
    say(f"イベント数 {vd.info['kinds']}   letter-only 除去 {vd.info['removed'] or '-'}   非文字キー {vd.info['n_nl']} 件   参照チャンク {vd.info['n_chunks']}")
    say("\n■ プール別の到達上限 (正解打鍵を ±3F のイベントの列で捕捉できる割合)")
    say(tbl(pool_recall(vd, fac.M)))
    say("\n■ 文章復元精度")
    say(tbl([row_of(k, v) for k, v in res.items()]))
    say("  ※ B0〜B2 は ok のみで、存在判定・遮断/Tier-2 を使わない。かな CER は、LM を通した text と正解キー列の読みの比較")
    say("\n■ 採用イベントの種別ごとの適合率 (realtime の最終出力。ghost = 欠落補完)")
    say(tbl(adoption_rows(res[L_RT]["ops"], rt["keys"], kind_of)))

    lat = latency_by_kind(rt["ups"], events, opt.compute_frames)
    say(f"\n■ 表示遅延 [F] (= release した frame - 打鍵フレーム t + 計算 {opt.compute_frames}F。カメラ取り込み・画面描画の遅延は含まない)")
    say(tbl(latency_rows(lat)) or "(なし)")
    ds = display_stats(rt["ups"])
    say(f"\n■ 表示の安定性: 最終文字 {ds['n']} 件 / 初回表示が最終と一致 {ds['first_ok']:.1%} / 表示後に変化 {ds['changed']:.1%} / 撤回された表示 {ds['retracted']} 件")
    crow, cmax = corrected_rows(rt["ups"])
    say(f"\n■ 訂正深さ (更新 {len(rt['ups'])} 回、最大 {cmax} 文字、期限超過で捨てた遅延イベント {rt['n_late']} 件)")
    say(tbl(crow))
    st = rt["push_t"]
    say("\n■ push_events の処理時間 (この 1 回の実行): "
        + (f"平均 {1000 * np.mean(st):.2f} ms / 最大 {1000 * max(st):.2f} ms" if st else "-"))

    os.makedirs(opt.dump_dir, exist_ok=True)
    dump_keys(os.path.join(opt.dump_dir, f"log_decoder_keys_{vd.vid}.csv"), vd, res[L_RT]["ops"], rt["keys"])
    dump_updates(os.path.join(opt.dump_dir, f"log_decoder_updates_{vd.vid}.csv"), rt["ups"])
    return res, lat


def evaluate_all(S: Session):
    """全動画（dev + test）を評価し、方式別の合算表と所見まで出す。結果は S.per / S.lat_all に残る"""
    S.per, S.lat_all = {}, defaultdict(list)
    for v in S.vids:
        S.per[v], lat = evaluate_video(S, v)
        for k, x in lat.items():
            S.lat_all[k] += x
    summarize(S)


def summarize(S: Session):
    """方式別の letter CER（動画別・dev 合算・test 合算）と全動画の表示遅延を出し、目安の所見を付ける"""
    say, per, vids = S.say, S.per, S.vids
    say(f"\n{'=' * 72}\n 方式別の letter CER (動画別と合算)\n{'=' * 72}")
    rows = []
    for lab in per[vids[0]].keys():
        r = {"方式": lab}
        for v in vids:
            r[v] = f"{per[v][lab]['cer']:.2%}"
        for name, grp in (("dev 合算", S.dev), ("test 合算", S.test)):
            if grp:
                p = pooled([per[v][lab] for v in grp])
                r[name] = f"{p['cer']:.2%} ({p['S']}/{p['D']}/{p['I']})"
        rows.append(r)
    say(tbl(rows))
    say("  (括弧内は S/D/I。offline は目的関数の最適解をそのまま出す参考値で、脱落側に偏る。本番の経路は realtime)")
    say("\n■ 表示遅延の全動画合算 [F]")
    say(tbl(latency_rows(S.lat_all)) or "(なし)")

    rt = pooled([per[v][L_RT] for v in vids])
    notes = []
    if L_B2 in per[vids[0]]:
        b2 = pooled([per[v][L_B2] for v in vids])
        if rt["cer"] >= b2["cer"]:
            notes.append("realtime が B2 (文字 4-gram) 以下: LM・存在確率・間隔の項が効いていない。リーク除外と設定を確認")
    if rt["D"] > 1.5 * max(rt["I"], 1):
        notes.append("脱落 (D) が挿入 (I) の 1.5 倍超: 採用側に不利な偏り")
    if rt["I"] > 1.5 * max(rt["D"], 1):
        notes.append("挿入 (I) が脱落 (D) の 1.5 倍超: 採用側に甘い偏り")
    okl = np.asarray(S.lat_all.get("ok", []), float)
    if len(okl) and (okl >= 5).mean() > 0.05:
        notes.append("ok の表示遅延が 5F 以上の割合が 5% 超: wait_max / tau_show を下げる")
    say("\n■ 所見 (目安)\n" + ("\n".join("  - " + n for n in notes) if notes else "  - 特記事項なし"))


# --- 10. 設定の影響を見る：sweep / ablation / 処理時間 ---
def _flat(events, v):
    """ok イベントの存在確率 π を一定値 v に置き換える（p_spur を使わない場合の比較用）"""
    return [dataclasses.replace(e, pi=v, cache=None) if e.kind == "ok" else e for e in events]


def _run_variant(S: Session, cfg: DecoderConfig, vids, kinds=ALL_KINDS, flat_pi=None):
    """cfg で realtime デコードして、動画ごとの採点結果と出力キー数の合計を返す"""
    scs, nout = [], 0
    for v in vids:
        evs = select(S.vds[v].events, kinds)
        if flat_pi is not None:
            evs = _flat(evs, flat_pi)
        d = decode_realtime(S.fac, cfg, evs)
        scs.append(score(S.vds[v], d["key_string"], d["text"], S.fac.A))
        nout += len(d["key_string"])
    return scs, nout


def sweep(S: Session, overrides, vids=None, kinds=ALL_KINDS):
    """DecoderConfig の差分ごとに realtime デコードし、出力キー数と S/D/I を表にする。overrides = [(名前, {設定名: 値}), ...]"""
    vids = list(vids or S.vids)
    rows = []
    for name, ov in overrides:
        scs, nout = _run_variant(S, dataclasses.replace(S.cfg, **ov), vids, kinds)
        p = pooled(scs)
        rows.append({"条件": name, "出力キー数": f"{nout} / 正解 {p['n']}", "letter CER": f"{p['cer']:.2%}", "誤り数": p["err"],
                     "S/D/I": f"{p['S']}/{p['D']}/{p['I']}", "かな CER": f"{p['kcer']:.2%}"})
        print(f"  ... {name}: CER {p['cer']:.2%}")
    S.say(tbl(rows))


ABLATIONS = [ # (ラベル, 設定の差分, 使うイベント種別, p_spur を一定にするか)
    ("基準 (全イベント・全項)", {}, ALL_KINDS, False),
    ("プール: ok のみ", {}, ("ok",), False),
    ("プール: ok + Tier-2 (遮断なし)", {}, ("ok", "weak"), False),
    ("プール: ok + 遮断 (Tier-2 なし)", {}, ("ok", "floor", "cooldown"), False),
    ("p_spur を使わない (ok の π を一定)", {}, ALL_KINDS, True),
    ("存在項を弱める w_x=0.5", {"w_x": 0.5}, ALL_KINDS, False),
    ("存在項を強める w_x=2.0", {"w_x": 2.0}, ALL_KINDS, False),
    ("間隔モデルなし w_t=0", {"w_t": 0.0}, ALL_KINDS, False),
    ("ゴースト有り m_max=2", {"m_max": 2}, ALL_KINDS, False),
    ("LM なし w_l=0 (オートマトンだけ)", {"w_l": 0.0}, ALL_KINDS, False),
    ("列確率なし w_e=0 (LM + タイミングだけ)", {"w_e": 0.0}, ALL_KINDS, False),
    ("列の事前補正なし kappa_p=0", {"kappa_p": 0.0}, ALL_KINDS, False),
    ("ビーム幅 8", {"beam_width": 8}, ALL_KINDS, False),
    ("ビーム幅 48", {"beam_width": 48}, ALL_KINDS, False),
]


def run_ablation(S: Session, vids=None):
    """ABLATIONS の各条件で realtime デコードし、letter CER と基準との差を表にする"""
    vids = list(vids or S.vids)
    S.say(f"\n{'=' * 72}\n アブレーション (realtime デコード, letter CER。動画 {vids})\n{'=' * 72}")
    rows, base_cer = [], None
    for label, ov, kinds, flat in ABLATIONS:
        scs, _ = _run_variant(S, dataclasses.replace(S.cfg, **ov), vids, kinds, S.cfg.pi_ok_default if flat else None)
        p = pooled(scs)
        base_cer = p["cer"] if base_cer is None else base_cer
        r = {"条件": label, **{v: f"{sc['cer']:.2%}" for v, sc in zip(vids, scs)}}
        r.update({"合算": f"{p['cer']:.2%}", "S/D/I": f"{p['S']}/{p['D']}/{p['I']}", "誤り数": p["err"],
                  "基準比": f"{100 * (p['cer'] - base_cer):+.1f}pt", "かな CER": f"{p['kcer']:.2%}"})
        rows.append(r)
        print(f"  ... {label}: {p['cer']:.2%}")
    S.say(tbl(rows))
    S.say("  ※ 基準比が正 = その要素を外す (または変える) と悪化 = その要素が効いている。差が数 pt 以内なら区別できない (377 打鍵では ±10 件ほど動く)")


def run_timing(S: Session, vids=None):
    """動画ごとに、キャッシュを空にした 1 回目（冷）と 2 回目（温）で、push_events と tick の処理時間を測る"""
    vids = list(vids or S.vids)
    budget = 1000.0 / 30.0
    S.say(f"\n{'=' * 72}\n ステップ時間 (1 フレームの予算 {budget:.1f} ms @30fps。冷 = キャッシュを空にした 1 回目 / 温 = 2 回目)\n{'=' * 72}")
    rows = []
    for v in vids:
        S.fac.clear()
        cold = decode_realtime(S.fac, S.cfg, S.vds[v].events)
        warm = decode_realtime(S.fac, S.cfg, S.vds[v].events)
        rows += [ms_row(f"{v} push_events 冷", cold["push_t"], budget), ms_row(f"{v} push_events 温", warm["push_t"], budget),
                 ms_row(f"{v} tick 温 (イベントなしのフレーム)", warm["tick_t"], budget)]
    S.say(tbl(rows))
    S.say("  ※ PC 上のデコーダ単体の時間で、光学フローの計算は含まない。p99 が予算を超える場合は beam_width を下げる")


# --- 11. 誤り分析 / 信頼区間 / デモ表示 ---
_KIND_PRI = {"ok": 0, "weak": 1, "cooldown": 2, "floor": 3}
_S_LAB = {(True, True): "イベント列は正しく、出力も同じ列内 = 行の取り違え (LM の選択)",
          (True, False): "イベント列は正しいのに、別の列のキーを出力 = LM が観測に逆らった",
          (False, True): "イベント列が正解と違い、出力はそれに従った = 上流の列誤り",
          (False, False): "イベント列も出力も正解と違う = 併合ずれ、または上流の誤り + LM"}


def error_breakdown(S: Session, vids=None, over=None, kinds=ALL_KINDS):
    """realtime の最終出力の置換（S）・脱落（D）・挿入（I）を原因別に数える（上流の限界とデコーダ側の誤りの切り分け）"""
    fac = S.fac
    cfg = dataclasses.replace(S.cfg, **(over or {}))
    M, A = fac.M, fac.A
    cols = lambda k: set(np.flatnonzero(M[L2I[k]] > 0).tolist())
    c_s, c_pair, c_del, c_ins = Counter(), Counter(), Counter(), Counter()
    adopt, hit = Counter(), Counter()
    n_gt = n_match = 0
    for v in (vids or S.vids):
        vd = S.vds[v]
        evs = sorted(select(vd.events, kinds), key=lambda e: (e.t, e.eid))
        d = decode_realtime(fac, cfg, evs)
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
                c_ins[f"{src} / " + ("正解打鍵の近く (二重検出・併合ずれ)" if near else "正解打鍵から離れている")] += 1

    def tb(c, head):
        rows = [{head: k, "件数": n, "正解打鍵比": f"{100 * n / max(n_gt, 1):.1f}%"} for k, n in c.most_common()]
        return tbl(rows) if rows else "(なし)"

    S.say(f"\n■ 誤りの内訳 プール={tuple(kinds)} 設定差分={over or '-'}   正解 {n_gt} 件 / 一致 {n_match} 件")
    S.say("【置換 S: イベントの Top-1 列を基準にした切り分け】\n" + tb(c_s, "区分"))
    S.say("\n【置換 S: 多い組 (正解→出力) 上位 10】\n" + tb(Counter(dict(c_pair.most_common(10))), "組"))
    S.say("\n【採用の種別ごとの適合率】\n" + tbl([{"種別": k, "採用": adopt[k], "文字一致": hit[k], "適合率": f"{hit[k] / adopt[k]:.0%}"}
                                         for k in ("ok", "weak", "cooldown", "floor", "ghost") if adopt[k]]))
    S.say("\n【脱落 D】\n" + tb(c_del, "原因"))
    S.say("\n【挿入 I】\n" + tb(c_ins, "由来 / 位置"))


def chunk_errors(vd, ops):
    """edit_align の ops を正解チャンク（≒ 1 文）ごとの (打鍵数, 誤り数) に集計する。挿入は直前の正解打鍵のチャンクに数える"""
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


def bootstrap_cer(S: Session, vids=None, labels=None, B=2000, seed=0):
    """文（正解チャンク）を単位にしたブートストラップ。方式ごとの CER の 95% 区間と、realtime との差の区間。evaluate_all の後に呼ぶ"""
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


def show_timeline(S: Session, vid: str, start_s: float = 0.0, max_rows: int = 60, fps: float = 30.0):
    """realtime デコーダの表示が時間とともに移り変わる様子を出す （デモ用）。✎N = 直前の表示の末尾 N 文字を書き換えた"""
    d = decode_realtime(S.fac, S.cfg, S.vds[vid].events)
    ups = [u for u in d["ups"] if u.now / fps >= start_s][:max_rows]
    print(f"■ 動画 {vid}: 表示の移り変わり ({start_s:.1f}s 以降の先頭 {len(ups)} 更新。未確定の子音はローマ字のまま表示)")
    for u in ups:
        print(f"{u.now / fps:7.2f}s  {u.text}" + (f"   ✎{u.corrected}" if u.corrected else ""))
    print(f"\n最終出力    : {d['text']}\n打鍵した読み: {reference_kana(S.fac.A, S.vds[vid].gt_chunks)}")


def save_report(S: Session, path="評価結果_decoder.txt"):
    """溜めたレポートをテキストファイルに保存する"""
    S.rep.save(path)
    print(f"✅ レポートを '{path}' に保存しました。")