"""
romaji.py：ローマ字入力（a-z のみ）の音節オートマトンと綴り表

構成
  SpellTable            モーラ -> [(キー列, 重み)]。訓令式寄りの初期値（事前分布）
  KeyAutomaton          状態 B（モーラ境界）/ NODE（綴りの途中。n 行ノードは「ん」の保留を兼ねる）/ T（促音の 1 つ目の子音）
    expand(state, ctx, row_fn) -> [Trans(key, state, emit, prob)]
        row_fn(ctx) = KanaLM.row_stream。prob は「そのキーを打つ確率」= 接頭辞質量の比（子の総和で正規化）
    flush(state)        入力終端で確定するトークン（n ノードなら「ん」）。確定できない状態は None
    parse_lenient(keys) 打鍵列 -> かな（LM なしの Viterbi。失敗しない）。評価の参照かな用
  fit_spelling_weights  打鍵列から綴り重みを EM 学習（事前分布は初期値に固定）
  kana_to_tokens        かな -> モーラ列（長音符は直前の母音を繰り返す）

近似：「ん」「っ」の直後にさらに「ん」「っ」が続く連鎖は先読み質量から除く。促音は「tti」形式のみ（「tchi」は非対応）
"""
from __future__ import annotations

import json
import math
from collections import defaultdict, namedtuple
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --- 1. 定数と綴りの定義 ---
BOS, EOS = "<s>", "</s>"
HATSUON, SOKUON = "ん", "っ"
VOWELS = "aiueo"
LETTERS = "abcdefghijklmnopqrstuvwxyz"
L2I = {c: i for i, c in enumerate(LETTERS)}

# 先頭の綴りが主（訓令式寄り）。「かな:綴り1,綴り2」を空白区切りで並べる
_SPEC = """
あ:a い:i う:u え:e お:o
か:ka き:ki く:ku け:ke こ:ko
が:ga ぎ:gi ぐ:gu げ:ge ご:go
さ:sa し:si,shi す:su せ:se そ:so
ざ:za じ:zi,ji ず:zu ぜ:ze ぞ:zo
た:ta ち:ti,chi つ:tu,tsu て:te と:to
だ:da ぢ:di づ:du で:de ど:do
な:na に:ni ぬ:nu ね:ne の:no
は:ha ひ:hi ふ:hu,fu へ:he ほ:ho
ば:ba び:bi ぶ:bu べ:be ぼ:bo
ぱ:pa ぴ:pi ぷ:pu ぺ:pe ぽ:po
ま:ma み:mi む:mu め:me も:mo
や:ya ゆ:yu よ:yo
ら:ra り:ri る:ru れ:re ろ:ro
わ:wa を:wo
きゃ:kya きゅ:kyu きょ:kyo
ぎゃ:gya ぎゅ:gyu ぎょ:gyo
しゃ:sya,sha しゅ:syu,shu しょ:syo,sho
じゃ:zya,ja,jya じゅ:zyu,ju,jyu じょ:zyo,jo,jyo
ちゃ:tya,cha,cya ちゅ:tyu,chu,cyu ちょ:tyo,cho,cyo
ぢゃ:dya ぢゅ:dyu ぢょ:dyo
にゃ:nya にゅ:nyu にょ:nyo
ひゃ:hya ひゅ:hyu ひょ:hyo
びゃ:bya びゅ:byu びょ:byo
ぴゃ:pya ぴゅ:pyu ぴょ:pyo
みゃ:mya みゅ:myu みょ:myo
りゃ:rya りゅ:ryu りょ:ryo
しぇ:sye,she ちぇ:tye,che じぇ:zye,je
ふぁ:fa ふぃ:fi ふぇ:fe ふぉ:fo
てぃ:thi でぃ:dhi とぅ:twu どぅ:dwu
うぃ:wi うぇ:we うぉ:who
いぇ:ye ゔ:vu
"""


def _parse_spec(spec: str) -> Dict[str, Tuple[str, ...]]:
    """「かな:綴り1,綴り2」を空白区切りで並べた定義文字列を、モーラ -> 綴りのタプルの辞書にする。モーラの重複定義は AssertionError"""
    items = spec.split()
    d = {}
    for it in items:
        mora, sps = it.split(":")
        d[mora] = tuple(sps.split(","))
    assert len(d) == len(items), "モーラの重複定義があります"
    return d


SPELL_KEYS = _parse_spec(_SPEC) # モーラ -> 綴りのタプル（先頭が主綴り）
MORAS: List[str] = list(SPELL_KEYS)
VOCAB: List[str] = [BOS, EOS] + MORAS + [HATSUON, SOKUON]
TID: Dict[str, int] = {t: i for i, t in enumerate(VOCAB)}
V = len(VOCAB)
BOS_ID, EOS_ID = TID[BOS], TID[EOS]
HATSUON_ID, SOKUON_ID = TID[HATSUON], TID[SOKUON]
_DEFAULT_W = {1: (1.0,), 2: (0.6, 0.4), 3: (0.5, 0.3, 0.2)}


def tokens_to_ids(tokens: Sequence[str]) -> List[int]:
    """モーラ列（トークン文字列のリスト）を、語彙 VOCAB の id 列に変換する"""
    return [TID[t] for t in tokens]


def ids_to_text(ids: Sequence[int]) -> str:
    """id 列をかな文字列に戻す（BOS / EOS は <s> / </s> のまま入る）"""
    return "".join(VOCAB[i] for i in ids)


# --- 2. 綴り表 ---
class SpellTable:
    """モーラごとの綴り重み（合計 1）と、「ん」を素の n で打つ比率 w_bare"""

    def __init__(self, w_bare: float = 0.7):
        self.w_bare = float(w_bare)
        self.spell: Dict[str, List[Tuple[str, float]]] = {
            m: list(zip(sps, _DEFAULT_W[len(sps)])) for m, sps in SPELL_KEYS.items()}

    def to_dict(self) -> dict:
        """JSON 保存用の辞書にする。綴りが 2 つ以上あるモーラだけを書き出す"""
        return {"w_bare": self.w_bare,
                "spell": {m: {k: round(w, 5) for k, w in sps} for m, sps in self.spell.items() if len(sps) > 1}}

    @classmethod
    def from_dict(cls, d: dict) -> "SpellTable":
        """to_dict の逆変換。辞書に無いモーラは初期値のまま。各綴りの重みは下限 1e-3 を付けて正規化する（どの綴りも到達可能に保つ）"""
        t = cls(d.get("w_bare", 0.7))
        for m, ws in d.get("spell", {}).items():
            if m not in t.spell:
                continue
            keys = [k for k, _ in t.spell[m]]
            raw = [max(float(ws.get(k, 0.0)), 1e-3) for k in keys] # どの綴りも到達可能に保つ
            s = sum(raw)
            t.spell[m] = [(k, w / s) for k, w in zip(keys, raw)]
        return t

    def save(self, path: str):
        """綴り表を JSON ファイルに保存する"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "SpellTable":
        """JSON ファイルから綴り表を読み込む"""
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# --- 3. 音節オートマトン ---
S_B, S_NODE, S_T = 0, 1, 2
B_STATE = (S_B, 0) # 状態 = (種別, 引数)：NODE は trie ノード番号、T は子音の LETTERS 添字
Trans = namedtuple("Trans", ["key", "state", "emit", "prob"])


class KeyAutomaton:
    """綴りの trie から作る、キー 1 つずつ進む音節オートマトン。
    状態は (種別, 引数) の組で、B（モーラ境界）/ NODE（綴りの途中）/ T（促音の 1 つ目の子音）の 3 種類"""
    def __init__(self, table: Optional[SpellTable] = None):
        self.table = table or SpellTable()
        self._build()

    def _build(self):
        """綴り表から trie（ch / leaf / prefix / ent）と、先頭キーごとの重み表 R などを作る。綴りの重複や、他の綴りの接頭辞になる綴りは ValueError"""
        ch: List[Dict[str, int]] = [{}]
        ent: List[List[Tuple[int, float]]] = [[]]
        leaf: List[Optional[int]] = [None]
        prefix = [""]
        self.wmap: Dict[Tuple[int, str], float] = {}
        for m in MORAS:
            mid = TID[m]
            for keys, w in self.table.spell[m]:
                self.wmap[(mid, keys)] = w
                node = 0
                ent[0].append((mid, w))
                for c in keys:
                    nxt = ch[node].get(c)
                    if nxt is None:
                        nxt = len(ch)
                        ch[node][c] = nxt
                        ch.append({})
                        ent.append([])
                        leaf.append(None)
                        prefix.append(prefix[node] + c)
                    node = nxt
                    ent[node].append((mid, w))
                if leaf[node] is not None:
                    raise ValueError(f"綴り '{prefix[node]}' が重複しています")
                leaf[node] = mid
        for n, l in enumerate(leaf):
            if l is not None and ch[n]:
                raise ValueError(f"綴り '{prefix[n]}' が他の綴りの接頭辞になっています")
        self.ch, self.leaf, self.prefix = ch, leaf, prefix
        self.ent = [(np.array([e[0] for e in es], dtype=np.int64), np.array([e[1] for e in es], dtype=float))
                    for es in ent]
        self.n_node = ch[0]["n"]
        self.DOUBLE = frozenset(c for c in ch[0] if c not in VOWELS and c != "n") # 促音で二重化できる子音
        R = np.zeros((V, 26)) # R[m, c] = モーラ m の先頭キーが c の綴り重み
        for m in MORAS:
            for keys, w in self.table.spell[m]:
                R[TID[m], L2I[keys[0]]] += w
        self.R = R
        self.bare_mask = np.array([0.0 if (c in VOWELS or c == "y") else 1.0 for c in LETTERS]) # 素の n の直後に来られる先頭キー

    # ---- LM 接頭辞質量による 1 キー遷移 ----
    @staticmethod
    def _normalize(cand):
        """候補 [(質量, キー, 次状態, emit)] を質量の総和で割って確率にし、Trans のリストにする。質量の総和が 0 以下なら空リスト"""
        tot = sum(c[0] for c in cand)
        if tot <= 0.0:
            return []
        return [Trans(k, st, em, m / tot) for m, k, st, em in cand]

    def _n_special(self, p, ctx, row_fn) -> float:
        """B で 'n' を打ったとき、「ん」（nn / 素の n + 次の子音）が占める質量"""
        pn = float(p[HATSUON_ID])
        if pn <= 0.0:
            return 0.0
        fm_n = row_fn(ctx + (HATSUON_ID,)) @ self.R
        wb = self.table.w_bare
        return pn * ((1.0 - wb) + wb * float((fm_n * self.bare_mask).sum()))

    def expand(self, state, ctx: Tuple[int, ...], row_fn: Callable[[Tuple[int, ...]], np.ndarray]) -> List[Trans]:
        """状態 state・文脈 ctx から打てるキーごとの遷移 [Trans] を返す。row_fn(ctx) は次トークンの分布（KanaLM.row_stream）"""
        kind, a = state
        if kind == S_T:
            c = LETTERS[a]
            return [Trans(c, (S_NODE, self.ch[0][c]), (), 1.0)]
        if kind == S_B:
            return self._expand_root(ctx, row_fn)
        return self._expand_node(a, ctx, row_fn)

    def _expand_root(self, ctx, row_fn):
        """モーラ境界（B）からの遷移。先頭キーごとに LM の接頭辞質量を集め、「ん」と促音（っ）の分も加える"""
        p = row_fn(ctx)
        fm = p @ self.R
        cand = []
        sok = None
        for c, child in self.ch[0].items():
            i = L2I[c]
            mass = float(fm[i])
            if c == "n":
                mass += self._n_special(p, ctx, row_fn)
            if mass > 0.0:
                m = self.leaf[child]
                cand.append((mass, c, B_STATE if m is not None else (S_NODE, child), (m,) if m is not None else ()))
            if c in self.DOUBLE and p[SOKUON_ID] > 0.0:
                if sok is None:
                    sok = row_fn(ctx + (SOKUON_ID,)) @ self.R
                ms = float(p[SOKUON_ID]) * float(sok[i])
                if ms > 0.0:
                    cand.append((ms, c, (S_T, i), (SOKUON_ID,))) # 「っ」を即 ctx に入れ、2 打目の子音は確率 1
        return self._normalize(cand)

    def _expand_node(self, node, ctx, row_fn):
        """綴りの途中（NODE）からの遷移。子ノードごとに接頭辞質量を集める。n ノードでは「ん」の確定（nn / 素の n + 次の語頭）も扱う"""
        p = row_fn(ctx)
        cand = []
        for c, child in self.ch[node].items():
            idx, w = self.ent[child]
            mass = float((p[idx] * w).sum())
            if mass <= 0.0:
                continue
            m = self.leaf[child]
            cand.append((mass, c, B_STATE if m is not None else (S_NODE, child), (m,) if m is not None else ()))
        if node == self.n_node and float(p[HATSUON_ID]) > 0.0:
            pn, wb = float(p[HATSUON_ID]), self.table.w_bare
            fm_n = row_fn(ctx + (HATSUON_ID,)) @ self.R
            for c in LETTERS:
                i = L2I[c]
                if self.bare_mask[i] == 0.0:
                    continue
                ms = pn * wb * float(fm_n[i])
                if c == "n":
                    cand.append((pn * (1.0 - wb), "n", B_STATE, (HATSUON_ID,))) # 'nn' = ん
                    if ms > 0.0:
                        cand.append((ms, "n", (S_NODE, self.n_node), (HATSUON_ID,))) # ん + な行（nni = んに）
                elif ms > 0.0:
                    cand.append((ms, c, (S_NODE, self.ch[0][c]), (HATSUON_ID,))) # 素の n = ん、c は次の語頭
        return self._normalize(cand)

    def flush(self, state) -> Optional[Tuple[int, ...]]:
        """入力終端で確定するトークン。確定できない状態（綴りの途中・T）は None"""
        kind, a = state
        if kind == S_B:
            return ()
        if kind == S_NODE and a == self.n_node:
            return (HATSUON_ID,)
        return None

    # ---- 参照用パーサ（LM なし） ----
    def _arcs(self, keys: str):
        """打鍵列 keys の各位置から出る弧 [(終点, トークン id, 綴り, 重み)] を作る（LM なし）。parse_lenient と EM 学習が共有する"""
        n, wb = len(keys), self.table.w_bare
        arcs = [[] for _ in range(n)]
        for i in range(n):
            node = 0
            for j in range(i, n):
                node = self.ch[node].get(keys[j])
                if node is None:
                    break
                m = self.leaf[node]
                if m is not None:
                    sp = keys[i:j + 1]
                    arcs[i].append((j + 1, m, sp, self.wmap[(m, sp)]))
            c = keys[i]
            if c in self.DOUBLE and i + 1 < n and keys[i + 1] == c:
                arcs[i].append((i + 1, SOKUON_ID, c, 1.0))
            if c == "n":
                nxt = keys[i + 1] if i + 1 < n else ""
                if nxt == "n":
                    arcs[i].append((i + 2, HATSUON_ID, "nn", 1.0 - wb))
                if nxt == "":
                    arcs[i].append((i + 1, HATSUON_ID, "n$", 1.0)) # 入力終端の n
                elif nxt not in VOWELS and nxt != "y":
                    if nxt != "n" or (i + 2 < n and keys[i + 2] in VOWELS + "y"): # 'n' の後の 'n' は、それが語頭のときだけ
                        arcs[i].append((i + 1, HATSUON_ID, "n", wb))
        return arcs

    def parse_lenient(self, keys: str) -> str:
        """打鍵列 -> かな（LM なしの Viterbi）。構文に当てはまらない文字は文字のまま残す（失敗しない）。評価の参照かな用"""
        keys = "".join(c for c in keys.lower() if c in L2I)
        n = len(keys)
        if n == 0:
            return ""
        arcs = self._arcs(keys)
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
            pieces.append(VOCAB[tok] if tok is not None else keys[i:j])
            j = i
        return "".join(reversed(pieces))


# --- 4. かなからトークン列への変換（長音は直前の母音を繰り返す） ---
_MORA_SET = set(MORAS)
_VOWEL_OF = {m: sps[0][-1] for m, sps in SPELL_KEYS.items()}
_V2KANA = {"a": "あ", "i": "い", "u": "う", "e": "え", "o": "お"}


def to_hiragana(s: str) -> str:
    """カタカナ（ァ〜ヶ）をひらがなにする。それ以外の文字はそのまま"""
    out = []
    for ch in s:
        o = ord(ch)
        out.append(chr(o - 0x60) if 0x30A1 <= o <= 0x30F6 else ch)
    return "".join(out)


def kana_to_tokens(s: str, long_vowel: str = "repeat") -> Optional[List[str]]:
    """かな文字列 -> モーラ列。対応できない文字があれば None。long_vowel: 'repeat'（ー を直前の母音に）/ 'drop'"""
    s = to_hiragana(s)
    out: List[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "ー":
            if long_vowel == "repeat" and out and out[-1] in _VOWEL_OF:
                out.append(_V2KANA[_VOWEL_OF[out[-1]]])
            i += 1
            continue
        two = s[i:i + 2]
        if len(two) == 2 and two in _MORA_SET:
            out.append(two)
            i += 2
        elif ch in _MORA_SET or ch in (HATSUON, SOKUON):
            out.append(ch)
            i += 1
        elif ch == "ゎ":
            out.append("わ")
            i += 1
        else:
            return None
    return out


# --- 5. 綴り重みの EM 学習（打鍵癖への適応。LM は使わず、綴りの選択だけを学ぶ） ---
def fit_spelling_weights(keystrings: Sequence[str], table: Optional[SpellTable] = None,
                         iters: int = 8, prior: float = 2.0, verbose: bool = True) -> SpellTable:
    """打鍵列（keystrings）から綴りの重みを EM で学習し、新しい SpellTable を返す。
    LM は使わず、綴りの選択（si / shi など）と、「ん」を素の n で打つ比率 w_bare だけを学ぶ。
    事前分布は初期値（SpellTable()）に固定する（反復ごとに動かすと、少数回の観測で重みが極端に偏る）。
    prior は事前分布の疑似カウント。構文に当てはまらない打鍵列は学習から除く"""
    table = table or SpellTable()
    prior_tab = SpellTable()
    for it in range(iters):
        A = KeyAutomaton(table)
        cnt = defaultdict(float)
        n_bare = n_nn = 0.0
        ll, used, skipped = 0.0, 0, 0
        # E ステップ：打鍵列ごとに前向き・後向きで、各綴りの期待回数（事後確率の和）を数える
        for ks in keystrings:
            ks = "".join(c for c in ks.lower() if c in L2I)
            n = len(ks)
            if n == 0:
                continue
            arcs = A._arcs(ks)
            alpha = [0.0] * (n + 1)
            alpha[0] = 1.0
            for i in range(n):
                if alpha[i] > 0.0:
                    for j, _, _, w in arcs[i]:
                        alpha[j] += alpha[i] * w
            if alpha[n] <= 0.0:
                skipped += 1
                continue
            beta = [0.0] * (n + 1)
            beta[n] = 1.0
            for i in range(n - 1, -1, -1):
                for j, _, _, w in arcs[i]:
                    beta[i] += w * beta[j]
            Z = alpha[n]
            ll += math.log(Z)
            used += 1
            for i in range(n):
                for j, tok, sp, w in arcs[i]:
                    post = alpha[i] * w * beta[j] / Z
                    if post <= 0.0:
                        continue
                    if tok == HATSUON_ID:
                        if sp == "n":
                            n_bare += post
                        elif sp == "nn":
                            n_nn += post
                    elif tok != SOKUON_ID:
                        cnt[(tok, sp)] += post
        # M ステップ：期待回数に事前分布の疑似カウント prior を足して、綴りの重みと w_bare を作り直す
        new = SpellTable(min(max((n_bare + prior * prior_tab.w_bare) / (n_bare + n_nn + prior), 0.05), 0.95))
        for m in MORAS:
            sps = table.spell[m]
            if len(sps) == 1:
                continue
            pw = dict(prior_tab.spell[m])
            tot = sum(cnt.get((TID[m], k), 0.0) + prior * pw[k] for k, _ in sps)
            new.spell[m] = [(k, (cnt.get((TID[m], k), 0.0) + prior * pw[k]) / tot) for k, _ in sps]
        table = new
        if verbose:
            print(f"  [EM {it + 1}/{iters}] 対数尤度 {ll:.2f} (使用 {used} / 構文不可 {skipped} 行)  w_bare={table.w_bare:.3f}")
    return table