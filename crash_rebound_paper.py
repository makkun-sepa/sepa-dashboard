#!/usr/bin/env python3
"""
半導体 急落リバウンド ペーパートレード記録

ルール（2026年12月5日の検証に合わせて固定。あとから変えない）
  - 対象: 東エレ(8035) アドテスト(6857) ディスコ(6146) レーザーテック(6920) SCREEN(7735) KOKUSAI(6525)
  - シグナル: 終値が前日終値から -7% 以下
  - 同じ日に2銘柄以上がシグナル → 「同時急落」= 買い（翌営業日の寄りで買う）
  - 1銘柄だけ → 「単独急落」= 見送り。ただし見送りルールの検証のため、買っていたらどうなったかも記録する
  - 手仕舞い: 急落日から5営業日目の引け
  - 参考: 8%逆指値を置いた場合の損益も別の列に記録する（ルール本体ではない）
  - 観察用: 急落日に200日線より上か、翌日が陽線か、翌日の寄りが前日安値を割ったか

使い方
  python crash_rebound_paper.py                       # 直近の急落をチェックして台帳を更新
  python crash_rebound_paper.py --since 2024-01-01    # 過去分もまとめて記録（バックテストの再現）
  python crash_rebound_paper.py --source yfinance     # J-Quantsの代わりにyfinanceで取得
  python crash_rebound_paper.py --source csv --csv-dir ./prices   # CSV（date,open,high,low,close）から読む

  J-Quantsを使うときは環境変数 JQUANTS_API_KEY にAPIキーを入れておく。

出力
  paper_crash_ledger.csv  … 台帳（1行 = 1銘柄の1回の急落）。初めて検出した日を recorded_on に残す。
                            買う日より前に検出できていた分だけを「本番の記録」として別に集計する
  paper_crash_report.html … 成績まとめと台帳の表
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import os
import sys
import time
from pathlib import Path

import pandas as pd

UNIVERSE = {
    "8035": "東京エレクトロン",
    "6857": "アドバンテスト",
    "6146": "ディスコ",
    "6920": "レーザーテック",
    "7735": "SCREEN",
    "6525": "KOKUSAI",
}

LEDGER_COLUMNS = [
    "signal_date", "code", "name", "drop_pct", "n_same_day", "type", "action",
    "entry_date", "entry_price", "exit_date", "exit_price", "return_pct",
    "return_with_stop_pct", "stop_hit_date", "status", "unrealized_pct",
    "ma200_pos", "next_day_yang", "open_below_prev_low", "recorded_on",
]


# ---------------------------------------------------------------- データ取得

def load_jquants(code: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    import requests

    key = os.environ.get("JQUANTS_API_KEY", "").strip()
    if not key:
        sys.exit("JQUANTS_API_KEY が設定されていません（--source yfinance でも動きます）")
    url = "https://api.jquants.com/v2/equities/bars/daily"
    params = {"code": code, "from": start.strftime("%Y%m%d"), "to": end.strftime("%Y%m%d")}
    rows: list[dict] = []
    while True:
        for attempt in range(3):
            r = requests.get(url, headers={"x-api-key": key}, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2 + attempt * 3)
                continue
            r.raise_for_status()
            break
        js = r.json()
        rows += js.get("data", [])
        pk = js.get("pagination_key")
        if not pk:
            break
        params["pagination_key"] = pk
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.rename(columns={"Date": "date", "AdjO": "open", "AdjH": "high", "AdjL": "low", "AdjC": "close",
                            "AdjVo": "volume"})
    return df[["date", "open", "high", "low", "close", "volume"]]


def load_yfinance(code: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(f"{code}.T", start=start.isoformat(), end=(end + dt.timedelta(days=1)).isoformat(),
                     auto_adjust=False, progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close",
                                          "Volume": "volume"})
    return df[["date", "open", "high", "low", "close", "volume"]]


def load_csv(code: str, start: dt.date, end: dt.date, csv_dir: Path) -> pd.DataFrame:
    path = csv_dir / f"{code}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_prices(source: str, start: dt.date, end: dt.date, csv_dir: Path | None) -> dict[str, pd.DataFrame]:
    data = {}
    for code in UNIVERSE:
        if source == "jquants":
            df = load_jquants(code, start, end)
        elif source == "yfinance":
            df = load_yfinance(code, start, end)
        else:
            df = load_csv(code, start, end, csv_dir)
        if df.empty:
            print(f"  ! {code} のデータが取れませんでした", file=sys.stderr)
            continue
        df["date"] = pd.to_datetime(df["date"].astype(str)).dt.date
        if "volume" not in df:
            df["volume"] = 0
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["open", "high", "low", "close"])
        df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
        df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        df["ret"] = df["close"] / df["close"].shift(1) - 1
        df["ma200"] = df["close"].rolling(200).mean()
        data[code] = df
    return data


# ---------------------------------------------------------------- シグナルと損益

def build_trades(data: dict[str, pd.DataFrame], since: dt.date, threshold: float, min_names: int,
                 hold: int, stop: float) -> pd.DataFrame:
    drops = []
    for code, df in data.items():
        hit = df[(df["ret"] <= -threshold) & (df["date"] >= since)]
        for i in hit.index:
            drops.append((code, i))
    if not drops:
        return pd.DataFrame(columns=LEDGER_COLUMNS)

    same_day = pd.Series([data[c].at[i, "date"] for c, i in drops]).value_counts()

    out = []
    for code, i in drops:
        df = data[code]
        last = len(df) - 1
        row = df.loc[i]
        n = int(same_day[row["date"]])
        simultaneous = n >= min_names
        rec = {
            "signal_date": row["date"].isoformat(),
            "code": code,
            "name": UNIVERSE[code],
            "drop_pct": round(row["ret"] * 100, 2),
            "n_same_day": n,
            "type": "同時急落" if simultaneous else "単独急落",
            "action": "買い" if simultaneous else "見送り(観察)",
            "ma200_pos": "" if pd.isna(row["ma200"]) else ("上" if row["close"] > row["ma200"] else "下"),
        }

        if i + 1 > last:
            rec["status"] = "エントリー待ち"
            out.append(rec)
            continue

        nxt = df.loc[i + 1]
        entry = float(nxt["open"])
        rec.update({
            "entry_date": nxt["date"].isoformat(),
            "entry_price": round(entry, 2),
            "next_day_yang": "陽線" if nxt["close"] > nxt["open"] else "陰線",
            "open_below_prev_low": "割れ" if nxt["open"] < row["low"] else "割れず",
        })

        # 逆指値（参考）
        if stop > 0:
            stop_px = entry * (1 - stop)
            for k in range(i + 1, min(i + hold, last) + 1):
                d = df.loc[k]
                if k > i + 1 and d["open"] <= stop_px:
                    fill = d["open"]
                elif d["low"] <= stop_px:
                    fill = stop_px
                else:
                    continue
                rec["return_with_stop_pct"] = round((fill / entry - 1) * 100, 2)
                rec["stop_hit_date"] = d["date"].isoformat()
                break

        if i + hold <= last:
            ex = df.loc[i + hold]
            ret = ex["close"] / entry - 1
            rec.update({
                "exit_date": ex["date"].isoformat(),
                "exit_price": round(float(ex["close"]), 2),
                "return_pct": round(ret * 100, 2),
                "status": "決済",
            })
            if stop > 0 and "return_with_stop_pct" not in rec:
                rec["return_with_stop_pct"] = rec["return_pct"]
        else:
            rec["status"] = "保有中"
            rec["unrealized_pct"] = round((df.at[last, "close"] / entry - 1) * 100, 2)
        out.append(rec)

    return pd.DataFrame(out).reindex(columns=LEDGER_COLUMNS)


def merge_ledger(old: pd.DataFrame, new: pd.DataFrame, today: str) -> pd.DataFrame:
    """新しい計算結果で上書きしつつ、初めて検出した日（recorded_on）は残す。"""
    key = ["signal_date", "code"]
    new = new.copy()
    new["code"] = new["code"].astype(str)
    if old.empty:
        new["recorded_on"] = today
        return new.sort_values(key, ascending=[False, True]).reset_index(drop=True)[LEDGER_COLUMNS]
    old = old.copy()
    old["code"] = old["code"].astype(str)
    first_seen = old.set_index(key)["recorded_on"].to_dict()
    new["recorded_on"] = [first_seen.get((d, c), today) for d, c in zip(new["signal_date"], new["code"])]
    kept = old[~old.set_index(key).index.isin(new.set_index(key).index)]
    merged = pd.concat([kept, new], ignore_index=True)
    return merged.sort_values(key, ascending=[False, True]).reset_index(drop=True)[LEDGER_COLUMNS]


# ---------------------------------------------------------------- 集計と出力

def stats(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return {"n": 0}
    return {"n": len(x), "win": int((x > 0).sum()), "win_rate": round((x > 0).mean() * 100),
            "mean": round(x.mean(), 2), "median": round(x.median(), 2)}


def is_live(df: pd.DataFrame) -> pd.Series:
    """本番の記録 = 買う日（翌営業日の寄り）より前に検出できていた分。過去分をまとめて記録した行は含まない。"""
    entry = df["entry_date"].fillna("9999-12-31").astype(str).replace("", "9999-12-31")
    return df["recorded_on"].astype(str) < entry


def summarize(ledger: pd.DataFrame) -> list[tuple[str, dict]]:
    done = ledger[ledger["status"] == "決済"].copy()
    for c in ["return_pct", "return_with_stop_pct"]:
        done[c] = pd.to_numeric(done[c], errors="coerce")
    live = done[is_live(done)]
    rows = []
    scopes = [("本番の記録", live), ("過去分も含む全期間", done)]
    for scope, d in scopes:
        for t in ["同時急落", "単独急落"]:
            sub = d[d["type"] == t]
            rows.append((f"{scope}｜{t}｜1件ずつ", stats(sub["return_pct"])))
            day = sub.groupby("signal_date")["return_pct"].mean()
            rows.append((f"{scope}｜{t}｜日ごとに平均", stats(day)))
            if sub["return_with_stop_pct"].notna().any():
                rows.append((f"{scope}｜{t}｜8%逆指値あり", stats(sub["return_with_stop_pct"])))
    return rows


def fmt(s: dict) -> str:
    if s.get("n", 0) == 0:
        return "まだなし"
    return f"{s['n']}件 勝率{s['win_rate']}%（{s['win']}勝） 平均{s['mean']:+.2f}% 中央値{s['median']:+.2f}%"


def write_html(path: Path, ledger: pd.DataFrame, summary, latest_date: str, generated: str) -> None:
    def cell(v):
        if pd.isna(v) or v == "":
            return ""
        return html.escape(str(v))

    def color(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return ""
        return ' class="pos"' if f > 0 else (' class="neg"' if f < 0 else "")

    today_rows = ledger[ledger["signal_date"] == latest_date]
    open_rows = ledger[ledger["status"].isin(["エントリー待ち", "保有中"])]

    sum_html = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(fmt(v))}</td></tr>" for k, v in summary)
    cols = ["signal_date", "name", "drop_pct", "n_same_day", "type", "action", "status", "entry_date",
            "entry_price", "exit_date", "return_pct", "unrealized_pct", "return_with_stop_pct",
            "ma200_pos", "next_day_yang", "open_below_prev_low", "recorded_on"]
    head = {"signal_date": "急落日", "name": "銘柄", "drop_pct": "下落%", "n_same_day": "同日の急落数",
            "type": "種類", "action": "判断", "status": "状態", "entry_date": "買い日", "entry_price": "買値",
            "exit_date": "売り日", "return_pct": "損益%", "unrealized_pct": "含み%",
            "return_with_stop_pct": "逆指値あり%", "ma200_pos": "200日線", "next_day_yang": "翌日",
            "open_below_prev_low": "寄り/前日安値", "recorded_on": "検出日"}

    def table(df):
        if df.empty:
            return "<p class='muted'>なし</p>"
        th = "".join(f"<th>{head[c]}</th>" for c in cols)
        trs = "".join("<tr>" + "".join(
            f"<td{color(r[c]) if c in ('drop_pct', 'return_pct', 'unrealized_pct', 'return_with_stop_pct') else ''}>{cell(r[c])}</td>"
            for c in cols) + "</tr>" for _, r in df.iterrows())
        return f"<div class='wrap'><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>"

    doc = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>半導体 急落リバウンド ペーパートレード</title>
<style>
body{{font-family:-apple-system,"Hiragino Sans",sans-serif;margin:16px;color:#1f2328;background:#fff}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}}
.muted{{color:#656d76;font-size:13px}} .wrap{{overflow-x:auto}}
table{{border-collapse:collapse;font-size:13px;white-space:nowrap}}
th,td{{border-bottom:1px solid #d0d7de;padding:4px 8px;text-align:left}}
th{{background:#f6f8fa;position:sticky;top:0}} .pos{{color:#1a7f37}} .neg{{color:#cf222e}}
.rule{{background:#f6f8fa;padding:8px 12px;border-radius:6px;font-size:13px}}
</style></head><body>
<h1>半導体 急落リバウンド ペーパートレード</h1>
<p class="muted">最新データ: {latest_date} ／ 更新: {generated}</p>
<div class="rule">ルール: 6銘柄のうち2銘柄以上が同じ日に-7%以下 → 翌日の寄りで買い、急落日から5営業日目の引けで売り。
1銘柄だけの急落は見送り（結果は観察用に記録）。</div>
<h2>最新日の急落</h2>{table(today_rows)}
<h2>エントリー待ち・保有中</h2>{table(open_rows)}
<h2>成績</h2><table><tbody>{sum_html}</tbody></table>
<h2>台帳（全件）</h2>{table(ledger)}
</body></html>"""
    path.write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description="半導体 急落リバウンド ペーパートレード記録")
    p.add_argument("--source", choices=["jquants", "yfinance", "csv"], default="jquants")
    p.add_argument("--csv-dir", type=Path, default=Path("prices"))
    p.add_argument("--since", help="この日以降の急落を記録（YYYY-MM-DD）。省略時は約3か月前から")
    p.add_argument("--ledger", type=Path, default=Path("paper_crash_ledger.csv"))
    p.add_argument("--html", type=Path, default=Path("paper_crash_report.html"))
    p.add_argument("--threshold", type=float, default=0.07)
    p.add_argument("--min-names", type=int, default=2)
    p.add_argument("--hold", type=int, default=5)
    p.add_argument("--stop", type=float, default=0.08, help="参考の逆指値幅。0で無効")
    p.add_argument("--today", help="記録日を指定（テスト用）")
    a = p.parse_args()

    today = dt.date.fromisoformat(a.today) if a.today else dt.date.today()
    since = dt.date.fromisoformat(a.since) if a.since else today - dt.timedelta(days=90)
    fetch_from = since - dt.timedelta(days=420)   # 200日線のぶん余分に取る

    print(f"データ取得中（{a.source}）…")
    data = load_prices(a.source, fetch_from, today, a.csv_dir)
    if not data:
        sys.exit("データが取れませんでした")
    latest = max(df["date"].iloc[-1] for df in data.values()).isoformat()

    trades = build_trades(data, since, a.threshold, a.min_names, a.hold, a.stop)
    old = pd.read_csv(a.ledger, dtype=str) if a.ledger.exists() else pd.DataFrame(columns=LEDGER_COLUMNS)
    ledger = merge_ledger(old, trades, today.isoformat())
    ledger.to_csv(a.ledger, index=False, encoding="utf-8-sig")

    summary = summarize(ledger)
    write_html(a.html, ledger, summary, latest, dt.datetime.now().strftime("%Y-%m-%d %H:%M"))

    print(f"\n最新データ: {latest}")
    todays = ledger[ledger["signal_date"] == latest]
    if todays.empty:
        print("最新日の急落: なし")
    else:
        print("最新日の急落:")
        for _, r in todays.iterrows():
            print(f"  {r['name']}({r['code']}) {float(r['drop_pct']):+.2f}%  同日{r['n_same_day']}銘柄 → {r['type']}：{r['action']}")
    for _, r in ledger[ledger["status"] == "保有中"].iterrows():
        print(f"  保有中 {r['name']} 買い{r['entry_date']} 含み{float(r['unrealized_pct']):+.2f}%")
    print("\n成績:")
    for k, v in summary:
        print(f"  {k}: {fmt(v)}")
    print(f"\n台帳: {a.ledger}\nレポート: {a.html}")


if __name__ == "__main__":
    main()
