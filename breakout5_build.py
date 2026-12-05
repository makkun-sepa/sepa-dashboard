#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日経225 強ブレイク（20日高値を+5%以上で抜けた）のペーパートレードを記録して、ダッシュボード用 JSON に書き出す。

ルール（2026年12月5日に固定。あとから変えない）
  - 対象：日経225の構成銘柄（nikkei225.csv）
  - シグナル：終値が「前日までの20営業日の高値」を5%以上上回った日
  - 買い：シグナル日の翌営業日の寄り
  - 売り：シグナル日から10営業日目の引け
  - 同じ銘柄を持っている間（買い待ち・保有中）に出た次のシグナルは記録しない
  - 参考：8%の逆指値を置いた場合の損益も別の列に記録する（ルール本体ではない）
  - 観察用（2026-12-05追加、売買ルールには使わない）：シグナル日に
      相場↑ … TOPIXが200日線より上で、200日線が20営業日前より上
      銘柄↑ … 終値＞50日線＞200日線で、200日線が20営業日前より上
    検証では「相場↑・銘柄↑」の強ブレイクが一番強かった（20日で+3.27%、同じ条件で毎日買うと+1.06%）
  - 観察用（2026-12-06追加）：シグナル日の25日線からの乖離率（終値÷25日線−1）
    全銘柄10年の検証では、25日線から+15%以上離れた株は20日後の成績がはっきり悪かった（〜2024 −0.83%、2025〜 −0.71%）

根拠（2015〜2026年、Yahoo Financeの日足で検証）：+5%以上の強ブレイクを10日持つと平均+1.16%、
同じ期間に毎日ただ買った場合は+0.48%。12年中8年で上回った。普通の20日高値ブレイクには優位性なし。

出力
  breakout5/breakout5_data.json      … ダッシュボードが読んで「🚀 強ブレイク」タブにする
  breakout5/breakout5_paper_log.csv  … 正式な記録（GitHubにコミットして残す）

使い方
  JQUANTS_API_KEY=... python3 breakout5_build.py          # jq_cache の日足を使う（足りない日だけAPIで取る）
  python3 breakout5_build.py --demo                       # 合成データで動作確認（結果に意味なし）
注意：検証用のツールであり、売買の推奨ではありません。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jq_sepa_margin_study_v2 as base  # noqa: E402

LOOKBACK = 20      # 何日分の高値を見るか
MARGIN = 0.05      # 高値を何%以上抜けたらシグナルか
HOLD = 10          # シグナル日から何営業日目の引けで売るか
STOP = 0.08        # 参考の逆指値
RECENT_DAYS = 10   # 「強ブレイク」タブに出す直近の営業日数

COLUMNS = ["signal_date", "code", "name", "margin_pct", "n_same_day", "mkt_up", "stock_up", "dev25_pct", "entry_date",
           "entry_price", "exit_date", "exit_price", "return_pct", "return_with_stop_pct", "stop_hit_date",
           "status", "unrealized_pct", "recorded_on"]


def uptrend(close: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """終値＞50日線＞200日線、かつ200日線が20営業日前より上。データ不足はNaN。"""
    m50 = close.rolling(50, min_periods=50).mean()
    m200 = close.rolling(200, min_periods=200).mean()
    ok = (close > m50) & (m50 > m200) & (m200 > m200.shift(20))
    return ok.where(m200.shift(20).notna())


def market_uptrend(index_close: pd.Series) -> pd.Series:
    """指数が200日線より上、かつ200日線が20営業日前より上。"""
    m200 = index_close.rolling(200, min_periods=200).mean()
    ok = (index_close > m200) & (m200 > m200.shift(20))
    return ok.where(m200.shift(20).notna())


def _f(x, n=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, n)


def _s(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)


def _mark(v) -> str:
    return "" if v is None or pd.isna(v) else ("↑" if bool(v) else "×")


def build_trades(p: dict, codes: list[str], names: dict, since: pd.Timestamp, mkt: pd.Series) -> pd.DataFrame:
    O, H, L, C = (p[k][codes] for k in ("O", "H", "L", "C"))
    st_up = uptrend(C)
    dev25 = C / C.rolling(25, min_periods=25).mean() - 1
    mkt = mkt.reindex(C.index) if mkt is not None else pd.Series(np.nan, index=C.index)
    hi = H.shift(1).rolling(LOOKBACK, min_periods=LOOKBACK).max()
    mg = C / hi - 1
    sig = mg >= MARGIN
    sig.loc[sig.index < since] = False
    n_same = sig.sum(axis=1)
    td = C.index
    last = len(td) - 1
    rows = []
    for code in codes:
        busy_until = -1  # この銘柄の保有が終わる位置（売りの日）
        for i in np.flatnonzero(sig[code].values):
            if i <= busy_until:
                continue
            busy_until = i + HOLD
            rec = dict(signal_date=td[i].date().isoformat(), code=code[:4], name=names.get(code, code[:4]),
                       margin_pct=round(float(mg[code].iat[i]) * 100, 2), n_same_day=int(n_same.iat[i]),
                       mkt_up=_mark(mkt.iat[i]), stock_up=_mark(st_up[code].iat[i]),
                       dev25_pct=None if pd.isna(dev25[code].iat[i]) else round(float(dev25[code].iat[i]) * 100, 2))
            if i + 1 > last:
                rec["status"] = "エントリー待ち"
                rows.append(rec)
                continue
            entry = float(O[code].iat[i + 1])
            if not entry > 0:
                continue
            rec.update(entry_date=td[i + 1].date().isoformat(), entry_price=round(entry, 2))
            stop_px = entry * (1 - STOP)
            for k in range(i + 1, min(i + HOLD, last) + 1):
                o, lo = float(O[code].iat[k]), float(L[code].iat[k])
                fill = o if (k > i + 1 and o <= stop_px) else (stop_px if lo <= stop_px else None)
                if fill is not None:
                    rec.update(return_with_stop_pct=round((fill / entry - 1) * 100, 2),
                               stop_hit_date=td[k].date().isoformat())
                    break
            if i + HOLD <= last:
                ex = float(C[code].iat[i + HOLD])
                rec.update(exit_date=td[i + HOLD].date().isoformat(), exit_price=round(ex, 2),
                           return_pct=round((ex / entry - 1) * 100, 2), status="決済")
                rec.setdefault("return_with_stop_pct", rec["return_pct"])
            else:
                rec.update(status="保有中", unrealized_pct=round((float(C[code].iat[last]) / entry - 1) * 100, 2))
            rows.append(rec)
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def merge(old: pd.DataFrame, new: pd.DataFrame, today: str) -> pd.DataFrame:
    """計算し直した結果で上書きしつつ、初めて見つけた日（recorded_on）は残す。"""
    key = ["signal_date", "code"]
    new = new.copy()
    new["code"] = new["code"].astype(str)
    seen = {}
    if not old.empty:
        old = old.copy()
        old["code"] = old["code"].astype(str)
        seen = old.set_index(key)["recorded_on"].to_dict()
    new["recorded_on"] = [seen.get((d, c), today) for d, c in zip(new["signal_date"], new["code"])]
    if not old.empty:
        kept = old[~old.set_index(key).index.isin(new.set_index(key).index)]
        new = pd.concat([kept, new], ignore_index=True)
    return new.sort_values(key, ascending=[False, True]).reset_index(drop=True)[COLUMNS]


def is_live(df: pd.DataFrame) -> pd.Series:
    """本番＝買う日（翌営業日の寄り）より前に見つけて記録できた分。"""
    entry = df["entry_date"].fillna("9999-12-31").astype(str).replace("", "9999-12-31")
    return df["recorded_on"].astype(str) < entry


def stats(x) -> str:
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    if x.empty:
        return "まだなし"
    return (f"{len(x)}件 勝率{round((x > 0).mean() * 100)}%（{int((x > 0).sum())}勝） "
            f"平均{x.mean():+.2f}% 中央値{x.median():+.2f}%")


def main():
    ap = argparse.ArgumentParser(description="日経225 強ブレイク（+5%）のペーパートレード")
    ap.add_argument("--cache", default=str(HERE / "jq_cache"))
    ap.add_argument("--since", default="2026-10-01", help="この日以降のシグナルを記録（毎回計算し直す）")
    ap.add_argument("--out-dir", default=str(HERE / "breakout5"))
    ap.add_argument("--universe", default=str(HERE / "nikkei225.csv"))
    ap.add_argument("--demo", action="store_true", help="合成データで動作確認")
    ap.add_argument("--today", help="記録日を指定（テスト用）")
    a = ap.parse_args()

    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    today = dt.date.fromisoformat(a.today) if a.today else now.date()
    since = pd.Timestamp(a.since)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "breakout5_paper_log.csv"

    if a.demo:
        client = base.FakeClient(n_codes=225, n_days=400)
        cache = Path(a.cache) / "_demo_breakout5"
        weekdays = client.all_weekdays
        codes = list(client.codes)
        names = {c: f"デモ{c[:4]}" for c in codes}
        since = pd.Timestamp(weekdays[-60])
        topix = None
        print("*** デモモード（合成データ）: 結果に意味はありません ***")
    else:
        key = base._clean_key(os.environ.get("JQUANTS_API_KEY"))
        if not key or base._key_problem(key):
            sys.exit("JQUANTS_API_KEY が設定されていないか、形がおかしいよ（GitHubのSecretsを確認してね）")
        client = base.JQClient(key)
        cache = Path(a.cache)
        weekdays = list(pd.bdate_range(since - pd.DateOffset(days=430), pd.Timestamp(today)))
        uni = pd.read_csv(a.universe, dtype=str)
        uni["code"] = uni["code"].str.strip()
        codes = [c + "0" for c in uni["code"]]
        names = dict(zip(codes, uni["name"].str.strip()))
        import sepa_dashboard as dash
        topix = dash.fetch_topix(key, days=int((pd.Timestamp(today) - since).days) + 460)

    bars = base.fetch_by_date(client, cache, "bars", base.EP_BARS, weekdays, base.BAR_COLS, "日足", refresh_last=1)
    p = base.build_panels(bars)
    codes = [c for c in codes if c in p["C"].columns]
    td = p["C"].index
    latest = td[-1].date().isoformat()
    print(f"強ブレイク：{len(codes)}銘柄、データ最終日 {latest}")

    if topix is not None and len(topix):
        mkt = market_uptrend(topix["Close"])
        print(f"相場の判定：TOPIX（最新 {topix.index[-1].date()}）")
    else:  # 取れなければ（デモも）対象銘柄の平均で代用
        mkt = market_uptrend((p["C"][codes] / p["C"][codes].iloc[0]).mean(axis=1))
        print("相場の判定：TOPIXが取れなかったので、対象銘柄の平均で代用")
    trades = build_trades(p, codes, names, since, mkt)
    old = pd.read_csv(ledger_path, dtype=str) if ledger_path.exists() else pd.DataFrame(columns=COLUMNS)
    led = merge(old, trades, today.isoformat())
    led.to_csv(ledger_path, index=False, encoding="utf-8-sig")

    led["live"] = is_live(led)
    done = led[led["status"] == "決済"]
    live_done = done[done["live"]]
    both = done[(done["mkt_up"] == "↑") & (done["stock_up"] == "↑")]
    d25 = pd.to_numeric(done["dev25_pct"], errors="coerce")
    summ = (f"本番の記録：{stats(live_done['return_pct'])}／"
            f"うち相場↑・銘柄↑：{stats(live_done[(live_done['mkt_up'] == '↑') & (live_done['stock_up'] == '↑')]['return_pct'])}／"
            f"{since.date().isoformat()}以降の全シグナル：{stats(done['return_pct'])}"
            f"（8%逆指値ありなら {stats(done['return_with_stop_pct'])}）、うち相場↑・銘柄↑：{stats(both['return_pct'])}"
            f"、25日線から+15%以上：{stats(done[d25 >= 15]['return_pct'])}、+15%未満：{stats(done[d25 < 15]['return_pct'])}")
    rules = ("ルール：日経225の銘柄が、終値で前日までの20営業日の高値を5%以上上回った日にシグナル→翌営業日の寄りで買い、"
             "シグナル日から10営業日目の引けで売り。同じ銘柄を持っている間の次のシグナルは記録しない。"
             "「逆指値あり%」は8%の損切りを置いた場合の参考。「本番」＝買う日より前に見つけて記録できた分。"
             "根拠：2015〜2026年の検証で、この形は10日で平均+1.16%（毎日ただ買うと+0.48%）、12年中8年で上回った。"
             "「トレンド」は観察用の印（売買ルールには使わない）：相場↑＝TOPIXが上向きの200日線より上、"
             "銘柄↑＝終値＞50日線＞200日線で200日線が上向き。検証では相場↑・銘柄↑の強ブレイクが一番強かった。"
             "「25日線乖離%」も観察用：全銘柄10年の検証で、25日線から+15%以上離れた株はその後20日の成績が悪かった。")

    close = p["C"]

    def row(r):
        closed = r["status"] == "決済"
        buy = _f(r["entry_price"], 1)
        c5 = str(r["code"]) + "0"
        now_px = _f(r["exit_price"], 1) if closed else (_f(close[c5].iat[-1], 1) if buy and c5 in close else None)
        return dict(kb="★本番" if r["live"] else "過去分", sd=_s(r["signal_date"]), code=str(r["code"]),
                    name=_s(r["name"]), mg=_f(r["margin_pct"]), ns=_f(r["n_same_day"], 0), st=_s(r["status"]),
                    tr=f"{_s(r['mkt_up']) or '－'}/{_s(r['stock_up']) or '－'}", d25=_f(r["dev25_pct"], 1),
                    buy=buy, now=now_px, pl=_f(r["return_pct"]) if closed else _f(r["unrealized_pct"]),
                    pls=_f(r["return_with_stop_pct"]), ed=_s(r["exit_date"]), rec=_s(r["recorded_on"]))

    recent_from = td[-RECENT_DAYS].date().isoformat() if len(td) >= RECENT_DAYS else td[0].date().isoformat()
    open_mask = led["status"].isin(["エントリー待ち", "保有中"])
    recent = led[open_mask | (led["signal_date"].astype(str) >= recent_from)]
    cols = [["kb", "記録", "l"], ["sd", "シグナル日", "l"], ["code", "コード", "l"], ["name", "銘柄", "l"],
            ["mg", "高値からの抜け幅%", "", 2, 1], ["tr", "トレンド(相場/銘柄)", "l"], ["d25", "25日線乖離%", "", 1, 1], ["st", "状態", "l"], ["buy", "買値(翌日寄り)", "", 1],
            ["now", "現在値/決済値", "", 1], ["pl", "損益%", "", 2, 1], ["pls", "逆指値あり%", "", 2, 1],
            ["ed", "決済日", "l"], ["ns", "同日のシグナル数", "", 0], ["rec", "検出日", "l"]]
    today_sig = led[led["signal_date"].astype(str) == latest]
    payload = dict(
        date=latest, generated=now.strftime("%Y-%m-%d %H:%M"), demo=bool(a.demo),
        n_today=int(len(today_sig)), n_open=int(open_mask.sum()), summary=summ,
        lists=[
            dict(id="bo5", title="🚀 強ブレイク(+5%)", kind="bo5", n=len(recent),
                 rows=[row(r) for _, r in recent.iterrows()], cols=cols,
                 desc=f"直近{RECENT_DAYS}営業日のシグナルと、買い待ち・保有中のペーパートレード。{summ}。{rules}"),
            dict(id="bo5log", title="📒 強ブレイク記録", kind="bo5", n=len(led),
                 rows=[row(r) for _, r in led.iterrows()], cols=cols,
                 desc=f"{since.date().isoformat()}からの全記録。{summ}。{rules}"),
        ])
    (out_dir / "breakout5_data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                                                 encoding="utf-8")

    print(f"\n=== 強ブレイク（データ最終日 {latest}） ===")
    if today_sig.empty:
        print("今日のシグナル：なし")
    for _, r in today_sig.iterrows():
        print(f"  {r['name']}({r['code']}) 20日高値から+{float(r['margin_pct']):.2f}% "
              f"（相場{r['mkt_up'] or '－'}・銘柄{r['stock_up'] or '－'}・25日線から{pd.to_numeric(r['dev25_pct'], errors='coerce'):+.1f}%） → 翌営業日の寄りで買い")
    print(f"買い待ち・保有中：{int(open_mask.sum())}件")
    print(summ)


if __name__ == "__main__":
    main()
