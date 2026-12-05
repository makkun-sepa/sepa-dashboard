#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
半導体 急落リバウンドのペーパートレードを、ダッシュボード用に計算して JSON に書き出す。

判定ロジックは crash_rebound_paper.py（まっくんのMac版と同じファイル）をそのまま使う。
ルール（2026年12月5日に固定。あとから変えない）
  - 対象：東エレ・アドテスト・ディスコ・レーザーテック・SCREEN・KOKUSAI
  - 終値が前日比 -7% 以下 ＝ 急落
  - 同じ日に2銘柄以上 → 同時急落 ＝ 翌営業日の寄りで買い、急落日から5営業日目の引けで売り
  - 1銘柄だけ → 単独急落 ＝ 見送り（買っていたらどうなったかを観察用に記録）

出力
  crash/crash_data.json        … ダッシュボード（sepa_dashboard.py）が読んで「📉 急落」タブにする
  crash/crash_paper_log.csv    … ペーパートレードの正式記録（GitHubにコミットして残す）

使い方
  JQUANTS_API_KEY=... python3 crash_build.py
  python3 crash_build.py --source yfinance
  python3 crash_build.py --source csv --csv-dir prices      # テスト用
注意：検証用のツールであり、売買の推奨ではありません。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crash_rebound_paper as cr  # noqa: E402

CHART_DAYS = 260
RECENT_DAYS = 10  # 「急落シグナル」タブに出す直近の営業日数


def _f(x, n=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, n)


def _s(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)


def main():
    ap = argparse.ArgumentParser(description="急落リバウンドをダッシュボード用JSONに書き出す")
    ap.add_argument("--source", choices=["jquants", "yfinance", "csv"], default="jquants")
    ap.add_argument("--csv-dir", type=Path, default=HERE / "prices")
    ap.add_argument("--since", default="2024-01-05", help="この日以降の急落を記録（過去分も毎回計算し直す）")
    ap.add_argument("--out-dir", type=Path, default=HERE / "crash")
    ap.add_argument("--today", help="記録日を指定（テスト用）")
    a = ap.parse_args()

    tz = dt.timezone(dt.timedelta(hours=9))
    now = dt.datetime.now(tz)
    today = dt.date.fromisoformat(a.today) if a.today else now.date()
    since = dt.date.fromisoformat(a.since)
    out_dir = a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "crash_paper_log.csv"

    print("急落リバウンド：データ取得中…")
    data = cr.load_prices(a.source, since - dt.timedelta(days=420), today, a.csv_dir)
    if not data:
        sys.exit("株価が取れなかったよ")
    latest = max(df["date"].iloc[-1] for df in data.values())

    trades = cr.build_trades(data, since, 0.07, 2, 5, 0.08)
    old = pd.read_csv(ledger_path, dtype=str) if ledger_path.exists() else pd.DataFrame(columns=cr.LEDGER_COLUMNS)
    ledger = cr.merge_ledger(old, trades, today.isoformat())
    ledger.to_csv(ledger_path, index=False, encoding="utf-8-sig")
    summary = cr.summarize(ledger)

    # ---- 表の行（ダッシュボードの F7 と同じキー名にして、チャートに買値の線が出るようにする） ----
    led = ledger.copy()
    led["live"] = cr.is_live(led)
    last_close = {c: float(df["close"].iloc[-1]) for c, df in data.items()}

    def row(r):
        buy = _f(r["entry_price"], 1)
        closed = r["status"] == "決済"
        now_px = _f(r["exit_price"], 1) if closed else (_f(last_close.get(str(r["code"])), 1) if buy else None)
        pl = _f(r["return_pct"]) if closed else _f(r["unrealized_pct"])
        return dict(
            kb="★同時急落" if r["type"] == "同時急落" else "単独(見送り)",
            sd=_s(r["signal_date"]), code=str(r["code"]), name=_s(r["name"]),
            drop=_f(r["drop_pct"]), ns=_f(r["n_same_day"], 0), st=_s(r["status"]),
            buy=buy, now=now_px, pl=pl, pls=_f(r["return_with_stop_pct"]), ed=_s(r["exit_date"]),
            ma=_s(r["ma200_pos"]), yang=_s(r["next_day_yang"]), gap=_s(r["open_below_prev_low"]),
            rec=_s(r["recorded_on"]), lv="本番" if r["live"] else "過去分",
        )

    days = sorted({d for df in data.values() for d in df["date"]})
    recent_from = days[-RECENT_DAYS].isoformat() if len(days) >= RECENT_DAYS else days[0].isoformat()
    open_mask = led["status"].isin(["エントリー待ち", "保有中"])
    recent = led[open_mask | (led["signal_date"].astype(str) >= recent_from)]
    rows_recent = [row(r) for _, r in recent.iterrows()]
    rows_all = [row(r) for _, r in led.iterrows()]
    today_sig = led[led["signal_date"].astype(str) == latest.isoformat()]

    def fmt(k):
        d = dict(summary).get(k, {"n": 0})
        return cr.fmt(d)

    summ = (f"本番の記録（同時急落）：{fmt('本番の記録｜同時急落｜1件ずつ')}／"
            f"過去分も含む同時急落：{fmt('過去分も含む全期間｜同時急落｜1件ずつ')}"
            f"（日ごとに平均 {fmt('過去分も含む全期間｜同時急落｜日ごとに平均')}）／"
            f"単独急落（見送った分）：{fmt('過去分も含む全期間｜単独急落｜1件ずつ')}")
    rules = ("ルール：6銘柄（東エレ・アドテスト・ディスコ・レーザーテック・SCREEN・KOKUSAI）のうち2銘柄以上が同じ日に終値−7%以下"
             "→翌営業日の寄りで買い、急落日から5営業日目の引けで売り。1銘柄だけの急落は見送り（結果は観察用に記録）。"
             "「逆指値あり%」は8%の損切りを置いた場合の参考。「本番」＝買う日より前に見つけて記録できた分、"
             "「過去分」＝2024年からさかのぼって計算した分。チャートの緑の点線＝買値、縦の点線＝急落日。")

    cols = [["kb", "区分", "l"], ["sd", "急落日", "l"], ["code", "コード", "l"], ["name", "銘柄", "l"],
            ["drop", "下落%", "", 2, 1], ["ns", "同日の急落数", "", 0], ["st", "状態", "l"],
            ["buy", "買値(翌日寄り)", "", 1], ["now", "現在値/決済値", "", 1], ["pl", "損益%", "", 2, 1],
            ["pls", "逆指値あり%", "", 2, 1], ["ed", "決済日", "l"], ["ma", "200日線", "l"],
            ["yang", "翌日", "l"], ["gap", "寄り/前日安値", "l"], ["lv", "記録", "l"], ["rec", "検出日", "l"]]

    n_open = int(open_mask.sum())
    lists = [
        dict(id="crash", title="📉 急落シグナル", kind="crash", n=len(rows_recent), rows=rows_recent, cols=cols,
             desc=f"直近{RECENT_DAYS}営業日の急落と、エントリー待ち・保有中のペーパートレード。"
                  f"★同時急落＝翌営業日の寄りで買う想定。{summ}。{rules}"),
        dict(id="crashlog", title="📒 急落記録", kind="crash", n=len(rows_all), rows=rows_all, cols=cols,
             desc=f"2024年からの全記録。{summ}。{rules}"),
    ]

    # ---- チャート（日経225にない銘柄＝KOKUSAIのため。225銘柄はダッシュボード側のチャートが優先） ----
    charts = {}
    for code, df in data.items():
        d = df.tail(CHART_DAYS + 200).reset_index(drop=True)
        c = d["close"]
        mas = {n: c.rolling(n).mean() for n in (10, 25, 50, 150, 200)}
        sl = slice(-CHART_DAYS, None)
        r1 = lambda s: [None if pd.isna(x) else round(float(x), 1) for x in s]  # noqa: E731
        charts[code] = dict(
            d=[x.isoformat() for x in d["date"].iloc[sl]],
            o=r1(d["open"].iloc[sl]), h=r1(d["high"].iloc[sl]), l=r1(d["low"].iloc[sl]), c=r1(c.iloc[sl]),
            v=[int(x) if pd.notna(x) else 0 for x in d["volume"].iloc[sl]],
            **{f"m{n}": r1(s.iloc[sl]) for n, s in mas.items()},
            piv=None, hi52=_f(d["high"].tail(252).max(), 1))

    payload = dict(
        date=latest.isoformat(), generated=now.strftime("%Y-%m-%d %H:%M"), demo=a.source == "csv",
        n_today=int((today_sig["type"] == "同時急落").sum()), n_open=n_open, summary=summ,
        lists=lists, charts=charts)
    (out_dir / "crash_data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                                             encoding="utf-8")

    print(f"\n=== 急落リバウンド（データ最終日 {latest}） ===")
    if today_sig.empty:
        print("今日の急落：なし")
    for _, r in today_sig.iterrows():
        print(f"  {r['name']}({r['code']}) {float(r['drop_pct']):+.2f}%  同日{r['n_same_day']}銘柄 → {r['type']}：{r['action']}")
    print(f"エントリー待ち・保有中：{n_open}件")
    print(summ)


if __name__ == "__main__":
    main()
