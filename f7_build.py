#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
F7（上方修正7日以内 × SEPAブレイク × 信用OK）をダッシュボード用に計算して JSON に書き出す。

判定ロジックは jq_f7_screener.py（まっくんのMac版）の関数をそのまま使う：
  indicators / add_margin_and_rev / simulate
ここでは main() の流れを同じ順番でなぞって、HTMLの代わりに JSON（＋チャート用データ）を出すだけ。

出力
  f7/f7_data.json       … ダッシュボードが読む（候補・監視リスト・ペーパートレード・チャート）
  f7/f7_paper_log.csv   … ペーパートレードの正式記録（GitHubにコミットして残す）

使い方
  JQUANTS_API_KEY=... python3 f7_build.py           # 本番（初回は全銘柄3年分の取得で20〜30分）
  python3 f7_build.py --demo                         # 合成データで動作確認
注意：検証用のツールであり、売買の推奨ではありません。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jq_sepa_margin_study_v2 as base  # noqa: E402
import jq_sepa_pead as pead  # noqa: E402
import jq_f7_screener as scr  # noqa: E402

CHART_DAYS = 260


def _f(x, n=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, n)


def _s(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    if isinstance(x, pd.Timestamp):
        return "" if pd.isna(x) else x.strftime("%Y-%m-%d")
    return str(x)


def main():
    ap = argparse.ArgumentParser(description="F7をダッシュボード用JSONに書き出す")
    today = pd.Timestamp.today().normalize()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--cache", default=str(HERE / "jq_cache"))
    ap.add_argument("--out-dir", default=str(HERE / "f7"))
    ap.add_argument("--api-key", default=None)
    # ↓ jq_f7_screener.py と同じ既定値
    ap.add_argument("--years", type=float, default=3.0)
    ap.add_argument("--refresh", type=int, default=5)
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--fresh-days", type=int, default=7)
    ap.add_argument("--rev-min", type=float, default=0.01)
    ap.add_argument("--lookback-days", type=int, default=90)
    ap.add_argument("--rs-min", type=float, default=0.70)
    ap.add_argument("--breakout-lookback", type=int, default=50)
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--min-turnover", type=float, default=5.0)
    ap.add_argument("--cooldown", type=int, default=20)
    ap.add_argument("--near", type=float, default=0.05)
    ap.add_argument("--stop", type=float, default=0.08)
    ap.add_argument("--max-hold", type=int, default=20)
    ap.add_argument("--cost", type=float, default=0.002)
    ap.add_argument("--margin-lag", type=int, default=3)
    ap.add_argument("--danger-hi", type=float, default=0.80)
    ap.add_argument("--window-days", type=int, default=365)
    ap.add_argument("--min-n", type=int, default=150)
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.demo:
        client = fins_client = pead.DemoClient()
        cache = Path(a.cache) / "_demo_f7"
        weekdays = client.all_weekdays
        a.min_turnover, a.window_days, a.min_n = 0.0, 200, 30
        print("*** デモモード（合成データ）: 結果に意味はありません。動作確認用です ***")
    else:
        key = base._clean_key(a.api_key) or base._clean_key(__import__("os").environ.get("JQUANTS_API_KEY"))
        if not key or base._key_problem(key):
            sys.exit("JQUANTS_API_KEY が設定されていないか、形がおかしいよ（GitHubのSecretsを確認してね）")
        client = base.JQClient(key)
        fins_client = base.JQClient(key, min_interval=1.1)
        cache = Path(a.cache)
        weekdays = list(pd.bdate_range(today - pd.DateOffset(days=int(a.years * 365)), today))

    # ---- データ（jq_f7_screener.main と同じ） ----
    bars = base.fetch_by_date(client, cache, "bars", base.EP_BARS, weekdays, base.BAR_COLS, "日足", refresh_last=a.refresh)
    p = base.build_panels(bars)
    td = p["C"].index
    last = td[-1]
    qdates = list(pd.Series(td).groupby(pd.Series(td).dt.to_period("Q")).first())
    master = base.fetch_by_date(client, cache, "master", base.EP_MASTER, qdates, base.MASTER_COLS, "銘柄一覧", refresh_last=1)
    master["Code"] = master["Code"].astype(str)
    master = master.sort_values("Date").drop_duplicates("Code", keep="last")
    stock_cols = pd.Index(master.loc[master["ProdCat"].astype(str) == "011", "Code"])
    wk = pd.Series(td)
    week_ends = list(wk.groupby(wk.dt.to_period("W-SUN")).max())
    margin = base.fetch_by_date(client, cache, "margin", base.EP_MARGIN, week_ends, base.MARGIN_COLS, "信用残", refresh_last=2)
    m = base.prepare_margin(margin, p, a, master.set_index("Code")["Mrgn"])
    fins = base.fetch_by_date(fins_client, cache, "fins", pead.EP_FINS, weekdays, pead.FINS_COLS, "決算", refresh_last=a.refresh)
    rv = pead.calc_revisions(pead.prep_fins(fins, td))
    names = master.set_index("Code")[["CoName", "S33Nm"]]

    # ---- シグナル（同じ） ----
    ind = scr.indicators(p, a, stock_cols)
    sig = ind["signal"]
    I, J = base.extract_events(sig, a.cooldown)
    hist = pd.DataFrame({"Date": td[I], "Code": sig.columns[J]})
    hist = base.attach_margin(hist, m)
    hist["lend"] = pd.to_numeric(hist.get("IssType"), errors="coerce") == 2

    recent = td[-a.days:]
    rows = []
    for d in recent:
        for c in sig.columns[sig.loc[d].values]:
            rows.append({"Date": d, "Code": c})
    cand = pd.DataFrame(rows, columns=["Date", "Code"])
    if len(cand):
        cand["Date"] = pd.to_datetime(cand["Date"])
        cand = scr.add_margin_and_rev(cand, m, rv, a, hist)
        cand["F7"] = cand["上方修正7日以内"] & ~cand["信用危険"]
        pos = {c: i for i, c in enumerate(td)}
        prev = []
        for d, c in zip(cand["Date"], cand["Code"]):
            j = sig.columns.get_loc(c)
            i = pos[d]
            prev.append(bool(sig.values[max(0, i - a.cooldown):i, j].any()))
        cand["2回目のブレイク"] = prev
    else:
        cand = pd.DataFrame(columns=["Date", "Code", "F7", "上方修正7日以内", "信用危険"])

    def notes_of(r):
        n = []
        if r.get("売残多い") == True:  # noqa: E712
            n.append("信用売残が多い")
        if r.get("買残急増") == True:  # noqa: E712
            n.append("信用買残が急増")
        if not r.get("上方修正7日以内"):
            n.append("上方修正7日以内ではない" if pd.notna(r.get("rev")) and r.get("rev") >= a.rev_min else "直近の上方修正なし")
        if pd.isna(r.get("pct_chg")):
            n.append("信用残の判定材料不足")
        if r.get("2回目のブレイク"):
            n.append("20日以内に2回目のブレイク")
        return "・".join(n)

    def cand_rows(df, kubun):
        out = []
        for _, r in df.iterrows():
            d, c = r["Date"], r["Code"]
            out.append(dict(
                kb=kubun, code=c[:4], jq=c, name=str(names["CoName"].get(c, "")), sec=str(names["S33Nm"].get(c, "")),
                sd=d.strftime("%Y-%m-%d"), last=_f(p["C"].at[d, c] / p["G"].at[d, c], 1),
                vr=_f(ind["vol_ratio"].at[d, c]), rsp=_f(ind["rs"].at[d, c] * 100, 0),
                rev=_f(r.get("rev") * 100 if pd.notna(r.get("rev")) else None, 1),
                rd=_s(r.get("rev_date")), rdays=_f(r.get("rev_days"), 0),
                sdays=_f(r.get("short_days")), chg=_f(r.get("long_chg_4w") * 100 if pd.notna(r.get("long_chg_4w")) else None, 1),
                bk=_f(ind["pivot"].at[d, c] / p["G"].at[last, c], 1),
                memo=notes_of(r)))
        return out

    if len(cand):
        today_rows = cand[cand["Date"] == last]
        f7_today = today_rows[today_rows["F7"] == True]  # noqa: E712
        f7_recent = cand[(cand["F7"] == True) & (cand["Date"] < last)].sort_values("Date", ascending=False)  # noqa: E712
        excluded = today_rows[(today_rows["上方修正7日以内"] == True) & (today_rows["信用危険"] == True)]  # noqa: E712
        other = today_rows[today_rows["上方修正7日以内"] != True]  # noqa: E712
    else:
        f7_today = f7_recent = excluded = other = cand
    f7_list = (cand_rows(f7_today, "★今日") + cand_rows(f7_recent, "★直近")
               + cand_rows(excluded, "△信用で除外") + cand_rows(other, "参考:修正なし"))

    # ---- 監視リスト（同じ） ----
    C_last = p["C"].loc[last]
    piv = ind["pivot"].loc[last]
    ok = (ind["trend"].loc[last] & (ind["rs"].loc[last] >= a.rs_min) & ind["universe"].loc[last]
          & ~sig.loc[last] & (C_last >= piv * (1 - a.near)))
    wl = pd.DataFrame({"Date": last, "Code": ok.index[ok.values]})
    if len(wl):
        wl["Date"] = pd.to_datetime(wl["Date"])
        wl = scr.add_margin_and_rev(wl, m, rv, a, hist)
        wl = wl[wl["上方修正7日以内"]]
    watch = []
    for _, r in (wl.iterrows() if len(wl) else []):
        c = r["Code"]
        g = p["G"].at[last, c]
        dist = (piv[c] / C_last[c] - 1) * 100
        watch.append(dict(
            code=c[:4], jq=c, name=str(names["CoName"].get(c, "")), sec=str(names["S33Nm"].get(c, "")),
            last=_f(C_last[c] / g, 1), bk=_f(piv[c] / g, 1), dist=_f(dist),
            rev=_f(r["rev"] * 100, 1), rd=_s(r["rev_date"]), rdays=_f(r["rev_days"], 0),
            mok="×危険サイン" if r["信用危険"] else "○", rsp=_f(ind["rs"].at[last, c] * 100, 0),
            memo="高値は超えたけど出来高不足（ブレイク未確定）" if dist <= 0 else ""))
    watch.sort(key=lambda x: (x["dist"] if x["dist"] is not None else 99))

    # ---- ペーパートレード記録（同じ。保存先だけ f7/） ----
    log_path = out_dir / "f7_paper_log.csv"
    log = pd.read_csv(log_path, dtype={"Code": str}, parse_dates=["Date"]) if log_path.exists() else \
        pd.DataFrame(columns=["Date", "Code", "銘柄名", "上方修正%", "修正日"])
    log["Date"] = pd.to_datetime(log["Date"])
    allf7 = cand[cand["F7"] == True].sort_values("Date") if len(cand) else cand  # noqa: E712
    added = 0
    for _, r in allf7.iterrows():
        if r["2回目のブレイク"]:
            continue
        if ((log["Code"] == r["Code"]) & (log["Date"] == r["Date"])).any():
            continue
        same = log[log["Code"] == r["Code"]]
        if len(same) and (r["Date"] - same["Date"].max()).days < a.cooldown * 1.4:
            continue
        log = pd.concat([log, pd.DataFrame([{"Date": r["Date"], "Code": r["Code"],
                                              "銘柄名": names["CoName"].get(r["Code"], ""),
                                              "上方修正%": round(r["rev"] * 100, 1),
                                              "修正日": r["rev_date"].strftime("%Y-%m-%d")}])], ignore_index=True)
        added += 1
    log["Date"] = pd.to_datetime(log["Date"])
    log = log.sort_values("Date").reset_index(drop=True)
    log.to_csv(log_path, index=False, encoding="utf-8-sig")

    pos = {c: i for i, c in enumerate(td)}
    track = []
    for _, r in log.iterrows():
        i, c = pos.get(r["Date"]), str(r["Code"])
        if i is None or c not in p["C"].columns:
            s = dict(状態="データなし", 買値=np.nan, 現在値=np.nan, 損益率=np.nan, 経過日数=0, 決済日=None)
        else:
            s = scr.simulate(p, i, p["C"].columns.get_loc(c), a)
            g = p["G"].at[last, c]
            for k in ("買値", "現在値"):
                if pd.notna(s[k]):
                    s[k] = s[k] / g
        track.append(dict(
            sd=r["Date"].strftime("%Y-%m-%d"), code=c[:4], jq=c, name=str(r["銘柄名"]), rev=_f(r["上方修正%"], 1),
            st=s["状態"], buy=_f(s["買値"], 1), now=_f(s["現在値"], 1),
            pl=_f(s["損益率"] * 100 if pd.notna(s["損益率"]) else None), days=int(s["経過日数"] or 0),
            ed=s["決済日"].strftime("%Y-%m-%d") if s["決済日"] is not None else ""))
    track.sort(key=lambda x: x["sd"], reverse=True)
    closed = [t for t in track if t["st"] in ("損切り", f"{a.max_hold}日経過で決済") and t["pl"] is not None]
    if closed:
        r = np.array([t["pl"] for t in closed]) / 100
        pf = r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() else float("nan")
        summary = (f"決済済み {len(closed)}回 ／ 勝率 {(r > 0).mean():.0%} ／ 平均 {r.mean():+.2%} ／ "
                   f"PF {pf:.2f}" if not math.isnan(pf) else f"決済済み {len(closed)}回 ／ 勝率 {(r > 0).mean():.0%} ／ 平均 {r.mean():+.2%} ／ PF −")
        summary += "（バックテストの目安：勝率51%・平均+1.9%・PF1.58）"
    else:
        summary = "決済済みのトレードはまだないよ（記録がたまるまで待ってね）"
    n_open = sum(1 for t in track if t["st"] in ("保有中", "明日の寄りで買い予定"))

    # ---- チャート用データ（F7タブに出てくる銘柄だけ。今の株数基準に調整済み） ----
    need = {x["jq"] for x in f7_list} | {x["jq"] for x in watch} | {x["jq"] for x in track}
    need = [c for c in need if c in p["C"].columns]
    charts = {}
    C, O, H, L, V = p["C"], p["O"], p["H"], p["L"], p["V"]
    for c in need:
        g = p["G"].at[last, c]
        cs = C[c] / g
        mas = {n: cs.rolling(n, min_periods=int(n * 0.9)).mean() for n in (10, 25, 50, 150, 200)}
        sl = slice(-CHART_DAYS, None)
        r1 = lambda s: [None if pd.isna(x) else round(float(x), 1) for x in s]  # noqa: E731
        vv = (V[c] * g).iloc[sl]
        hi52 = (H[c] / g).rolling(252, min_periods=200).max().iloc[-1]
        charts[c[:4]] = dict(
            d=[x.strftime("%Y-%m-%d") for x in C.index[sl]],
            o=r1((O[c] / g).iloc[sl]), h=r1((H[c] / g).iloc[sl]), l=r1((L[c] / g).iloc[sl]), c=r1(cs.iloc[sl]),
            v=[int(x) if pd.notna(x) else 0 for x in vv],
            **{f"m{n}": r1(s.iloc[sl]) for n, s in mas.items()},
            piv=None, hi52=_f(hi52, 1))

    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    payload = dict(
        date=last.strftime("%Y-%m-%d"), generated=now.strftime("%Y-%m-%d %H:%M"), demo=bool(a.demo),
        n_universe=int(ind["universe"].loc[last].sum()), n_today=len(f7_today), n_recent=len(f7_recent),
        candidates=f7_list, watch=watch, track=track, summary=summary, n_open=n_open, added=added,
        rules=dict(stop=a.stop, max_hold=a.max_hold, cost=a.cost), charts=charts)
    (out_dir / "f7_data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    print(f"\n=== F7（データ最終日 {last:%Y-%m-%d}、対象 {payload['n_universe']}銘柄） ===")
    print(f"今日のF7候補 {len(f7_today)}件 / 直近{a.days}日 {len(f7_recent)}件 / 信用で除外 {len(excluded)}件 / 監視 {len(watch)}件")
    for x in f7_list[:10]:
        print(f"  {x['kb']} {x['sd']} {x['code']} {x['name']} 修正{x['rev']}% {x['memo']}")
    for x in watch[:10]:
        print(f"  監視 {x['code']} {x['name']} 高値まで{x['dist']}% 修正{x['rev']}%({x['rdays']}日目) 信用{x['mok']}")
    print(f"ペーパートレード：今回 {added}件追加 ／ {summary}")


if __name__ == "__main__":
    main()
