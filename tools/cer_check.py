# -*- coding: utf-8 -*-
"""
cer_check.py — 音声AIの「読み」を測る道具（音声AI検証キット付属）

何をするスクリプトか
--------------------
AI音声（TTS）に読ませた音声ファイルを用意すると、
  1. faster-whisper で書き起こし
  2. 書き起こしをカタカナ読みに変換して正規化
  3. 「期待する読み」と文字単位で照合し、CER（文字誤り率）を計算
  4. 正読／誤読の本数と、割合の95%信頼区間（Wilsonスコア区間）まで出す
を一括で行います。APIキーは不要です。全部、自分のパソコンの中で動きます。

CER（文字誤り率）の定義
--------------------
  CER = (S + D + I) / N
  S = 置換（別の文字に化けた数）
  D = 削除（落ちた文字数）
  I = 挿入（余分に入った文字数）
  N = 正解テキスト（期待する読み）の総文字数
音声認識評価の標準指標です（Levenshtein距離に基づく算出。NISTの評価手法で標準化）。

使い方
------
1. 必要なものを入れる（初回のみ）:
     pip install faster-whisper pykakasi

2. 測定リストを作る（TSV形式、タブ区切り、1行 = 1原稿）:
     ファイル名: list.tsv
     書式: 音声ファイルのパス <TAB> 原稿の文章 <TAB> 期待する読み（カタカナ全文）
     例:
       001.wav	国東と杵築と別府に行きました。	クニサキトキツキトベップニイキマシタ
       002.wav	請求書の金額は466,666円です。	セイキュウショノキンガクハヨンジュウロクマンロクセンロッピャクロクジュウロクエンデス

   「原稿の文章」は記録用です（照合には使いません）。
   「期待する読み」は、あなたが正解と決めた読みをカタカナで書いてください。
   ここが検証の心臓部です。正解は、測る前に決めて固定します。

3. 実行する:
     python cer_check.py list.tsv
   オプション:
     --model small     書き起こしモデルの大きさ（tiny/base/small/medium。既定: small）
     --out result.csv  結果をCSVにも保存する
     --keep-long       長音「ー」を同一視しない（既定では「ー」の有無の差は誤りに数えません。
                       長音のクセまで厳密に測りたいときに使います）

4. 結果の読み方:
   - CER = 0 の原稿が「正読」です。本数と割合、95%信頼区間が出ます。
   - 信頼区間は「この割合は、真の値がこの範囲にあると考えてよい」という幅です。
     本数が少ないうちは幅が広く出ます。それが正直な数字です。
   - 書き起こし側にもクセがあります。読みが分かっている音声（対照）を
     同じリストに入れて一緒に測ると、書き起こし側のクセと音声AIの誤読を
     分けて見られます。検証ではこの「対照実験」を推奨します。

注意
----
- 音声ファイルは wav / mp3 など ffmpeg が読める形式なら使えます。
- 初回実行時は書き起こしモデルを自動でダウンロードします（small で約0.5GB）。
- 判定（可能／条件つきで可能／不可能）は、この道具では出しません。
  判定ラインは、測る前に自分で決めて文章に残すのが検証の作法です
  （キットの template/judgment-lines.md を使ってください）。
"""

import argparse
import csv
import math
import re
import sys


# ---------------- 正規化 ----------------

def to_kana(s, kakasi=None):
    """漢字かな交じり文をカタカナ読みに変換する。"""
    if kakasi is None:
        import pykakasi
        kakasi = pykakasi.kakasi()
    return "".join(r["kana"] for r in kakasi.convert(s))


def norm_kana(s, strip_long=True):
    """照合用の正規化。カタカナ・長音・数字・英字だけを残す。
    strip_long=True のとき長音「ー」を落とす（長音の表記ゆれを誤りに数えない）。"""
    out = []
    for c in s:
        if "ぁ" <= c <= "ん":  # ひらがな → カタカナ
            c = chr(ord(c) + 0x60)
        if "ァ" <= c <= "ヶ" or c == "ー" or c.isdigit():
            out.append(c)
        elif c.isascii() and c.isalpha():
            out.append(c.upper())
    s = "".join(out)
    if strip_long:
        s = s.replace("ー", "")
    return s


# ---------------- CER（編集距離つき） ----------------

def edit_counts(ref, hyp):
    """Levenshtein距離を数え、(S, D, I) の内訳も返す。"""
    n, m = len(ref), len(hyp)
    # dp[i][j] = (距離, S, D, I)
    dp = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = (0, 0, 0, 0)
    for i in range(1, n + 1):
        d, s_, d_, i_ = dp[i - 1][0]
        dp[i][0] = (d + 1, s_, d_ + 1, i_)          # 削除
    for j in range(1, m + 1):
        d, s_, d_, i_ = dp[0][j - 1]
        dp[0][j] = (d + 1, s_, d_, i_ + 1)          # 挿入
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]          # 一致
            else:
                cands = []
                d, s_, d_, i_ = dp[i - 1][j - 1]
                cands.append((d + 1, s_ + 1, d_, i_))  # 置換
                d, s_, d_, i_ = dp[i - 1][j]
                cands.append((d + 1, s_, d_ + 1, i_))  # 削除
                d, s_, d_, i_ = dp[i][j - 1]
                cands.append((d + 1, s_, d_, i_ + 1))  # 挿入
                dp[i][j] = min(cands)
    dist, s_, d_, i_ = dp[n][m]
    return dist, s_, d_, i_


def cer(ref, hyp):
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0
    dist, _, _, _ = edit_counts(ref, hyp)
    return dist / len(ref)


def wilson(k, n, z=1.96):
    """割合の95%信頼区間（Wilsonスコア区間）。(割合, 下限, 上限) を返す。"""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - w), min(1.0, c + w))


# ---------------- 書き起こし ----------------

def load_model(model_name):
    from faster_whisper import WhisperModel
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def transcribe(model, path):
    segs, _info = model.transcribe(path, language="ja", beam_size=5,
                                   without_timestamps=True)
    return "".join(s.text for s in segs).strip()


# ---------------- メイン ----------------

def main():
    ap = argparse.ArgumentParser(description="AI音声の読みをCERで測る")
    ap.add_argument("list_tsv", help="測定リスト（TSV: 音声パス <TAB> 原稿 <TAB> 期待する読み）")
    ap.add_argument("--model", default="small", help="whisperモデル（既定: small）")
    ap.add_argument("--out", default=None, help="結果CSVの保存先")
    ap.add_argument("--keep-long", action="store_true",
                    help="長音「ー」の差も誤りに数える（厳密モード）")
    args = ap.parse_args()
    strip_long = not args.keep_long

    rows_in = []
    with open(args.list_tsv, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                print(f"スキップ（列が足りません）: {line[:40]}", file=sys.stderr)
                continue
            rows_in.append((parts[0], parts[1], parts[2]))
    if not rows_in:
        print("測定リストが空です。", file=sys.stderr)
        sys.exit(1)

    import pykakasi
    kakasi = pykakasi.kakasi()
    model = load_model(args.model)

    results = []
    total_dist = 0
    total_n = 0
    n_ok = 0
    print(f"{'ファイル':<24} {'CER':>7}  判定  内訳(S/D/I)")
    print("-" * 64)
    for path, text, expected in rows_in:
        hyp_raw = transcribe(model, path)
        hyp = norm_kana(to_kana(hyp_raw, kakasi), strip_long)
        ref = norm_kana(expected, strip_long)
        dist, s_, d_, i_ = edit_counts(ref, hyp)
        c = dist / len(ref) if ref else (0.0 if not hyp else 1.0)
        ok = (c == 0.0)
        n_ok += 1 if ok else 0
        total_dist += dist
        total_n += len(ref)
        print(f"{path:<24} {c:>7.3f}  {'正読' if ok else '誤読'}  ({s_}/{d_}/{i_})")
        results.append({
            "file": path, "text": text, "expected": expected,
            "hyp_raw": hyp_raw, "hyp_kana": hyp, "ref_kana": ref,
            "cer": round(c, 4), "S": s_, "D": d_, "I": i_,
            "ok": "正読" if ok else "誤読",
        })

    print("-" * 64)
    total_cer = total_dist / total_n if total_n else 0.0
    p, lo, hi = wilson(n_ok, len(rows_in))
    print(f"全体CER（文字数で合算）: {total_cer:.3f}  （総文字数 {total_n}）")
    print(f"正読: {n_ok} / {len(rows_in)} 本 = {p * 100:.1f}%"
          f"  （95%信頼区間: {lo * 100:.1f}% 〜 {hi * 100:.1f}%）")
    print("※ 判定ラインと照らすのは、測る前に自分で決めたラインです。結果を見てから動かさないこと。")

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        print(f"結果を保存しました: {args.out}")


if __name__ == "__main__":
    main()
