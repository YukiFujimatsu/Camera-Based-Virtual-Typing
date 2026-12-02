"""
kana_lm.py：かな（モーラ）列の n-gram 言語モデル（補間 modified Kneser-Ney）

読み込み側（decoder.py / decoder_eval.py）
    lm = KanaLM.load("kana_lm.npz")
    lm.row_stream(ctx)  連続入力用の P(次トークン | ctx)（BOS/EOS=0、和 1）。romaji.KeyAutomaton の row_fn に渡す
    lm.row(ctx)         EOS を含む P(次トークン | ctx)
    lm.norm_ctx / lm.append / lm.start_ctx / lm.clear_cache  文脈の操作
作成側（notebooks/02_build_lm.ipynb）
    make_reader -> load_sentences -> leak_filter -> split_dev -> to_ids -> build_model -> evaluate_lm -> lm.save

import 時に実行される処理は無い。fugashi / pykakasi は make_reader() の中でだけ import する。
読み：仮名形（とう・ou は「とう」のまま）、助詞「は」は「は」のまま。長音符 ー は直前の母音を繰り返す（long_vowel='drop' で無視）。
      「お母さん」などは辞書の語ごとの読みが打鍵とずれるため、line_to_tokens で規則置換する。
依存：numpy、romaji.py
"""
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter, OrderedDict

import numpy as np

import romaji
from romaji import BOS_ID, EOS_ID, VOCAB

# --- 1. 定数 ---
BITS = 8 # 1 トークン 8 bit。次数 N <= 7 で int64 に収まる
MASK1 = (1 << BITS) - 1
assert len(VOCAB) <= (1 << BITS)

_HONORIFIC = {"はは": "かあ", "ちち": "とう", "あに": "にい", "あね": "ねえ"}
_HONORIFIC_RE = re.compile("お(はは|ちち|あに|あね)(さん|ちゃん|さま)")


# --- 2. n-gram の計数と modified Kneser-Ney ---
def _make_stream(seqs, N):
    """文ごとに先頭へ BOS を N-1 個、末尾へ EOS を 1 個付けて連結した、トークン id の 1 本の列にする"""
    pad = [BOS_ID] * (N - 1)
    buf = []
    for s in seqs:
        buf.extend(pad)
        buf.extend(s)
        buf.append(EOS_ID)
    return np.asarray(buf, dtype=np.int64)


def _count_ngrams(stream, n):
    """次数 n の n-gram を（コード昇順の一意なコード、生カウント）で返す。文境界をまたぐ窓と BOS を予測する窓は除く"""
    L = len(stream)
    if L < n:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    m = L - n + 1
    code = np.zeros(m, dtype=np.int64)
    for j in range(n):
        code = (code << BITS) | stream[j:j + m]
    ok = stream[n - 1:n - 1 + m] != BOS_ID
    for j in range(n - 1):
        ok &= stream[j:j + m] != EOS_ID
    codes, cnt = np.unique(code[ok], return_counts=True)
    return codes, cnt.astype(np.int64)


def _continuation_counts(codes_n, cnt_n, codes_hi, n):
    """次数 n（< N）の調整カウント = 左に付く相異なるトークン数（次数 n+1 の生カウントから）。<s> 始まりは生カウント"""
    a = cnt_n.astype(np.float64)
    if len(codes_n) == 0 or len(codes_hi) == 0:
        return a
    lower = codes_hi & ((1 << (BITS * n)) - 1)
    u, c = np.unique(lower, return_counts=True)
    idx = np.minimum(np.searchsorted(u, codes_n), len(u) - 1)
    found = u[idx] == codes_n
    adj = np.where(found, c[idx], 0).astype(np.float64)
    first = codes_n >> (BITS * (n - 1))
    return np.where((first == BOS_ID) | ~found, a, adj)


def _discounts(a):
    """調整カウント a から modified Kneser-Ney の割引定数 (D1, D2, D3) を求める。カウント 1〜4 の個数が足りない小さいコーパスでは固定値を返す"""
    n1, n2, n3, n4 = (float((a == r).sum()) for r in (1, 2, 3, 4))
    if min(n1, n2, n3, n4) < 1:
        return (0.5, 0.9, 1.2) # 小さいコーパス用の保険
    Y = n1 / (n1 + 2.0 * n2)
    D1 = 1.0 - 2.0 * Y * n2 / n1
    D2 = 2.0 - 3.0 * Y * n3 / n2
    D3 = 3.0 - 4.0 * Y * n4 / n3
    return (min(max(D1, 0.05), 0.95), min(max(D2, 0.05), 1.95), min(max(D3, 0.05), 2.95))


def _empty_order():
    """n-gram が 1 つも無い次数用の、空の CSR 表（keys / ptr / tok / val / gamma）"""
    return dict(keys=np.zeros(0, np.int64), ptr=np.zeros(1, np.int64), tok=np.zeros(0, np.uint8),
                val=np.zeros(0, np.float32), gamma=np.zeros(0, np.float64))


def _make_order(codes, a, min_a):
    """割引後確率 val=(a-D)/T を文脈ごとの CSR で持つ。gamma = 1 - Σ保持した val（枝刈りした分も下位へ回す）"""
    if len(codes) == 0:
        return _empty_order(), (0.5, 0.9, 1.2)
    D = _discounts(a)
    d = np.where(a <= 1, D[0], np.where(a <= 2, D[1], D[2]))
    ctx = codes >> BITS
    uc, st, cn = np.unique(ctx, return_index=True, return_counts=True)
    T = np.add.reduceat(a, st)
    val = (a - d) / np.repeat(T, cn)
    cid = np.repeat(np.arange(len(uc)), cn)
    keep = a >= min_a
    if not keep.any():
        return _empty_order(), D
    kept_sum = np.bincount(cid[keep], weights=val[keep], minlength=len(uc))
    ids, _, cnts = np.unique(cid[keep], return_index=True, return_counts=True)
    out = dict(keys=uc[ids].astype(np.int64),
               ptr=np.concatenate([[0], np.cumsum(cnts)]).astype(np.int64),
               tok=(codes[keep] & MASK1).astype(np.uint8),
               val=val[keep].astype(np.float32),
               gamma=(1.0 - kept_sum[ids]).astype(np.float64))
    return out, D


def _fit_len(lst, N):
    """リストを長さ N にそろえる。長ければ切り詰め、短ければ最後の値で埋める"""
    lst = list(lst)[:N]
    return lst + [lst[-1]] * (N - len(lst))


def build_model(seqs, N=5, min_counts=None, verbose=True):
    """seqs: トークン id 列のリスト （BOS/EOS なし。to_ids() で作る） -> KanaLM"""
    if not 1 <= N <= 7:
        raise ValueError("N は 1..7")
    mc = _fit_len(min_counts or [1] * N, N)
    stream = _make_stream(seqs, N)
    raw = {n: _count_ngrams(stream, n) for n in range(1, N + 1)}
    orders, disc = {}, {}
    for n in range(1, N + 1):
        codes, cnt = raw[n]
        a = cnt.astype(np.float64) if n == N else _continuation_counts(codes, cnt, raw[n + 1][0], n)
        orders[n], disc[n] = _make_order(codes, a, mc[n - 1])
        if verbose:
            o = orders[n]
            print(f"  order {n}: 生 n-gram {len(codes):>9,d} -> 保持 {len(o['tok']):>9,d} / 文脈 {len(o['keys']):>8,d}"
                  f"  D=({disc[n][0]:.2f},{disc[n][1]:.2f},{disc[n][2]:.2f})  min={mc[n - 1]}")
    meta = dict(vocab=VOCAB, N=N, min_counts=[int(x) for x in mc],
                discounts={str(n): [float(x) for x in disc[n]] for n in disc},
                n_sentences=len(seqs), n_tokens=int(sum(len(s) for s in seqs)),
                created=time.strftime("%Y-%m-%dT%H:%M:%S"))
    return KanaLM(orders, N, meta)


# --- 3. 言語モデル（クエリ側） ---
class KanaLM:
    """補間 modified Kneser-Ney の n-gram 言語モデル（クエリ側）。
    orders[n] は次数 n の CSR 表（文脈 -> 次トークンと割引後確率）。build_model で作り、save / load で出し入れする。
    確率行は直近 N-1 トークンの文脈ごとに LRU キャッシュに持つ"""
    def __init__(self, orders, N, meta, cache_size=200000):
        self.o, self.N, self.meta, self.V = orders, N, meta, len(VOCAB)
        self.start_ctx = (BOS_ID,) * (N - 1)
        self._c_row, self._c_str = OrderedDict(), OrderedDict()
        self._cache_size = cache_size
        self._start = None
        o1 = orders[1]
        base = np.full(self.V, 1.0 / (self.V - 1)) # 未観測トークン用の一様分布（BOS は予測しない）
        base[BOS_ID] = 0.0
        if len(o1["keys"]):
            a, b = int(o1["ptr"][0]), int(o1["ptr"][1])
            base = base * o1["gamma"][0]
            base[o1["tok"][a:b]] += o1["val"][a:b]
        self.uni = base / base.sum()

    # ---- 入出力 ----
    def save(self, path):
        """メタ情報と各次数の表を、1 つの .npz（圧縮）に保存する"""
        d = {"meta": np.array(json.dumps(self.meta, ensure_ascii=False))}
        for n, o in self.o.items():
            for k, v in o.items():
                d[f"o{n}_{k}"] = v
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path):
        """save で書いた .npz を読み込む。語彙が romaji.VOCAB と違えば ValueError"""
        z = np.load(path, allow_pickle=False)
        meta = json.loads(z["meta"].item())
        if meta["vocab"] != VOCAB:
            raise ValueError("モデルの語彙が romaji.VOCAB と違います (romaji.py の綴り表を変えた後に作り直してください)")
        N = meta["N"]
        orders = {n: {k: z[f"o{n}_{k}"] for k in ("keys", "ptr", "tok", "val", "gamma")} for n in range(1, N + 1)}
        return cls(orders, N, meta)

    def clear_cache(self):
        """row / row_stream のキャッシュを空にする"""
        self._c_row.clear()
        self._c_str.clear()

    # ---- クエリ ----
    def norm_ctx(self, ctx):
        """直近 N-1 トークンに切り詰め。短ければ左を BOS で埋める（= 文頭扱い）"""
        ctx = tuple(ctx)
        n1 = self.N - 1
        if len(ctx) > n1:
            return ctx[len(ctx) - n1:]
        if len(ctx) < n1:
            return (BOS_ID,) * (n1 - len(ctx)) + ctx
        return ctx

    def _find(self, n, code):
        """次数 n の表から、文脈コード code の位置を二分探索で探す。無ければ -1"""
        keys = self.o[n]["keys"]
        i = int(np.searchsorted(keys, code))
        return i if i < len(keys) and int(keys[i]) == code else -1

    def _row_raw(self, ctx):
        """キャッシュなしの P(w | ctx)。unigram から始め、文脈長を 1 から N-1 まで伸ばしながら、下位の分布に gamma を掛けて割引後確率を足していく（補間）"""
        r = self.uni.copy()
        for k in range(1, self.N): # 文脈長 k = 次数 k+1
            code = 0
            for t in ctx[len(ctx) - k:]:
                code = (code << BITS) | int(t)
            i = self._find(k + 1, code)
            if i < 0:
                continue
            o = self.o[k + 1]
            a, b = int(o["ptr"][i]), int(o["ptr"][i + 1])
            r *= o["gamma"][i]
            r[o["tok"][a:b]] += o["val"][a:b]
        return r / r.sum()

    def _stream_raw(self, ctx):
        """キャッシュなしの連続入力用の分布。EOS の確率を文頭分布に回し、BOS / EOS を 0 にして正規化する"""
        r = self.row(ctx)
        if self._start is None:
            s = np.array(self.row(self.start_ctx))
            s[EOS_ID] = 0.0
            s[BOS_ID] = 0.0
            self._start = s / s.sum()
        out = np.array(r)
        e = out[EOS_ID]
        out[EOS_ID] = 0.0
        out[BOS_ID] = 0.0
        out += e * self._start # 文が終わった場合は文頭分布から続ける
        return out / out.sum()

    def _memo(self, cache, key, fn):
        """LRU キャッシュ付きで fn(key) を求める。返す配列は読み取り専用にする"""
        v = cache.get(key)
        if v is not None:
            cache.move_to_end(key)
            return v
        v = fn(key)
        v.setflags(write=False)
        cache[key] = v
        if len(cache) > self._cache_size:
            cache.popitem(last=False)
        return v

    def row(self, ctx):
        """P(w | ctx) （長さ V、BOS=0、EOS を含む）。読み取り専用配列"""
        return self._memo(self._c_row, self.norm_ctx(ctx), self._row_raw)

    def row_stream(self, ctx):
        """連続入力用。EOS を文頭分布へ折り込み、BOS/EOS=0 の確率ベクトル（和 1）。romaji.KeyAutomaton の row_fn にこれを渡す"""
        return self._memo(self._c_str, self.norm_ctx(ctx), self._stream_raw)

    def append(self, ctx, tok):
        """文脈 ctx の末尾にトークン tok を足して、直近 N-1 トークンに正規化した文脈を返す"""
        return self.norm_ctx(tuple(ctx) + (tok,))


def evaluate_lm(lm, seqs):
    """held-out の 1 トークンあたり NLL [nats]（EOS を含む）。(NLL, 一様 unigram のみの NLL) を返す。seqs は id 列のリスト"""
    tot, tot_u, n = 0.0, 0.0, 0
    for s in seqs:
        ctx = lm.start_ctx
        for t in list(s) + [EOS_ID]:
            tot += -math.log(max(float(lm.row(ctx)[t]), 1e-300))
            tot_u += -math.log(max(float(lm.uni[t]), 1e-300))
            ctx = lm.append(ctx, t)
            n += 1
    return tot / max(n, 1), tot_u / max(n, 1)


def probe(lm, kana, topn=10):
    """かな文字列の次に来るトークンの上位 [(トークン, 確率)] （連続入力用の分布）"""
    toks = romaji.kana_to_tokens(kana)
    if toks is None:
        raise ValueError(f"かなを解釈できません: {kana!r}")
    ctx = lm.start_ctx
    for t in romaji.tokens_to_ids(toks):
        ctx = lm.append(ctx, t)
    r = lm.row_stream(ctx)
    return [(VOCAB[i], float(r[i])) for i in np.argsort(-r)[:topn]]


# --- 4. コーパスからモーラ列への変換 ---
def _is_ignorable(s):
    """文字列 s が、句読点・記号・空白・制御文字だけから成るか（読みの変換で無視してよいか）"""
    return all(unicodedata.category(c)[0] in "PSZC" for c in s) # 句読点・記号・空白（'ー' は Lm なので残る）


def _is_kana_only(s):
    """文字列 s が、ひらがな・カタカナ・長音符 ー だけから成るか"""
    return all(0x3041 <= ord(c) <= 0x3096 or 0x30A1 <= ord(c) <= 0x30FA or c == "ー" for c in s)


def _fugashi_reader(tagger, field):
    """fugashi の解析結果から、各語の feature の field 列（kana / pron）を読みとして連結する read(text) を作る。読みが取れない語があれば None を返す"""
    def read(text):
        out = []
        for w in tagger(text):
            s = w.surface
            if _is_ignorable(s):
                continue
            rd = getattr(w.feature, field, None)
            if not rd or rd == "*":
                rd = s if _is_kana_only(s) else None
            if rd is None:
                return None
            out.append(rd)
        return "".join(out)
    return read


def _pykakasi_reader(kks):
    """pykakasi の変換結果（hira 列）を連結する read(text) を作る。記号・空白だけの断片は捨てる"""
    def read(text):
        out = []
        for it in kks.convert(text):
            h = it.get("hira") or it.get("orig", "")
            if not _is_ignorable(h):
                out.append(h)
        return "".join(out)
    return read


def make_reader(kind="auto"):
    """読み変換器 read(text) -> かな文字列 or None。kind: auto / fugashi / pykakasi / kana （入力がすでにかな）"""
    if kind == "kana":
        return lambda t: t
    tagger = None
    if kind in ("auto", "fugashi"):
        try:
            import fugashi
            tagger = fugashi.Tagger()
            if getattr(tagger("東京")[0].feature, "kana", None):
                print("[reader] fugashi + unidic (仮名形 kana)")
                return _fugashi_reader(tagger, "kana")
            print("[reader] fugashi の辞書に仮名形 'kana' が無い -> pykakasi を試します")
        except Exception as e:
            print(f"[reader] fugashi 使用不可: {e}")
    if kind in ("auto", "pykakasi"):
        try:
            import pykakasi
            print("[reader] pykakasi")
            return _pykakasi_reader(pykakasi.kakasi())
        except Exception as e:
            print(f"[reader] pykakasi 使用不可: {e}")
    if tagger is not None:
        print("[reader] 警告: 発音形 pron で代用 (は->わ, 長音が『ー』) -> 打鍵と食い違う可能性が高い")
        return _fugashi_reader(tagger, "pron")
    raise RuntimeError("読み変換器が使えません: pip install fugashi unidic-lite / pip install pykakasi / READER='kana'")


def line_to_tokens(text, read, long_vowel="repeat"):
    """1 文 -> モーラ列（トークン文字列のリスト）。読めない・対応外の文字を含む・空なら None"""
    text = unicodedata.normalize("NFKC", text).strip()
    if not text:
        return None
    rd = read(text)
    if rd is None:
        return None
    rd = "".join(c for c in rd if not _is_ignorable(c))
    rd = romaji.to_hiragana(rd)
    rd = _HONORIFIC_RE.sub(lambda m: "お" + _HONORIFIC[m.group(1)] + m.group(2), rd)
    return romaji.kana_to_tokens(rd, long_vowel) or None


def load_sentences(path, read, long_vowel="repeat", max_lines=0, progress=20000):
    """UTF-8 テキスト（1 文 1 行） -> (モーラ列のリスト, 変換できず除外した行数)"""
    seqs, skipped, t0 = [], 0, time.time()
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if max_lines and ln > max_lines:
                break
            toks = line_to_tokens(line, read, long_vowel)
            if toks is None:
                skipped += 1
            else:
                seqs.append(toks)
            if progress and ln % progress == 0:
                print(f"  ... {ln:,d} 行 ({time.time() - t0:.0f}s)")
    return seqs, skipped


def to_ids(seqs):
    """モーラ列（トークン文字列）のリスト -> トークン id 列のリスト（build_model / evaluate_lm の入力）"""
    return [romaji.tokens_to_ids(s) for s in seqs]


# --- 5. コーパスの整形補助 ---
def shingles(toks, k):
    """トークン列 toks の長さ k の連続部分列（k-gram）の集合。k 以下の長さなら列全体を 1 つだけ返す"""
    if len(toks) <= k:
        return {tuple(toks)}
    return {tuple(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def leak_filter(seqs, typed_seqs, k=8):
    """実験で打つ文章（typed_seqs）と k-gram が 1 つでも重なるコーパス文を除く。返り値: (残り, 除いた件数)"""
    ban = set()
    for s in typed_seqs:
        ban |= shingles(s, k)
    keep = [s for s in seqs if not (shingles(s, k) & ban)]
    return keep, len(seqs) - len(keep)


def split_dev(seqs, dev_ratio=0.01, seed=0):
    """(学習, 開発) に無作為分割"""
    rng = random.Random(seed)
    train, dev = [], []
    for s in seqs:
        (dev if dev_ratio > 0 and rng.random() < dev_ratio else train).append(s)
    return train, dev


def save_kana_text(seqs, path):
    """読み変換後のひらがなを 1 文 1 行で書き出す （次回は make_reader('kana') で高速に読み込める）"""
    with open(path, "w", encoding="utf-8") as f:
        for s in seqs:
            f.write(romaji.ids_to_text(romaji.tokens_to_ids(s)) + "\n")


def corpus_stats(seqs, topn=12):
    """コーパスの統計（文数・トークン数・文長の平均と 5 / 95 パーセンタイル・頻出トークン上位 topn の割合）を dict で返す"""
    n_tok = sum(len(s) for s in seqs)
    lens = np.array([len(s) for s in seqs]) if seqs else np.zeros(1)
    cnt = Counter(t for s in seqs for t in s)
    return dict(n_sent=len(seqs), n_tok=n_tok, mean_len=float(lens.mean()), p5=float(np.percentile(lens, 5)),
                p95=float(np.percentile(lens, 95)),
                top=[(t, round(c / max(n_tok, 1), 4)) for t, c in cnt.most_common(topn)])