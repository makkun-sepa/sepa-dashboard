#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
今日のF7候補スクリーナー ＋ ペーパートレード記録

F7 ＝「上方修正から7日以内」に「SEPAブレイク」して、「信用残の危険サインがない」銘柄
      （バックテストと同じルールで判定。翌日の寄り付きで買う想定）

毎日やること（引け後・夜に）
  cd ~/Desktop; python3 jq_f7_screener.py
  → 最新データを取りに行き（数分）、今日の候補・監視リスト・ペーパートレード成績を表示
  → out_f7/f7_screener.html をブラウザで開くと見やすい（open out_f7/f7_screener.html）

出力
  out_f7/f7_screener.html   … 今日の結果（候補／除外された候補／ブレイク待ちの監視リスト／記録）
  out_f7/f7_paper_log.csv   … ペーパートレードの記録（新しい候補を自動で追記。消さないでね）

前提：同じフォルダに jq_sepa_margin_study_v2.py と jq_sepa_pead.py
注意：検証用のツールであり、売買の推奨ではありません。最終判断は自己責任で。
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import jq_sepa_margin_study_v2 as base
    import jq_sepa_pead as pead
except ImportError as e:
    sys.exit(f"同じフォルダに jq_sepa_margin_study_v2.py と jq_sepa_pead.py が必要です（{e}）")


# ---------------------------------------------------------------------------
def indicators(p, a, stock_cols):
    """base.compute_signals と同じ判定。監視リスト用に途中の値も返す"""
    C, H, V, Va = p["C"], p["H"], p["V"], p["Va"]

    def sma(n):
        return C.rolling(n, min_periods=int(n * 0.9)).mean()

    s50, s150, s200 = sma(50), sma(150), sma(200)
    hi52 = C.rolling(252, min_periods=200).max()
    lo52 = C.rolling(252, min_periods=200).min()
    trend = ((C > s150) & (C > s200) & (s150 > s200) & (s200 > s200.shift(20))
             & (s50 > s150) & (C > s50) & (C >= 1.3 * lo52) & (C >= 0.75 * hi52))
    rs_raw = (0.4 * C / C.shift(63) + 0.2 * C / C.shift(126) + 0.2 * C / C.shift(189) + 0.2 * C / C.shift(252))
    rs = rs_raw.rank(axis=1, pct=True)
    pivot = H.shift(1).rolling(a.breakout_lookback, min_periods=int(a.breakout_lookback * 0.9)).max()
    vavg = V.shift(1).rolling(50, min_periods=40).mean()
    vol_ratio = V / vavg
    breakout = (C > pivot) & (vol_ratio >= a.vol_mult)
    adv = Va.rolling(20, min_periods=15).mean()
    universe = adv >= a.min_turnover * 1e8
    universe.loc[:, ~universe.columns.isin(stock_cols)] = False
    signal = trend & (rs >= a.rs_min) & breakout & universe
    return dict(signal=signal, universe=universe, trend=trend, rs=rs, pivot=pivot, vol_ratio=vol_ratio, adv=adv)


def pct_vs_history(hist, col, date, value, lend_only, window_days, min_n):
    """その日より前・過去window_days日のブレイクの中で、valueが何%点か（バックテストと同じ考え方）"""
    if pd.isna(value):
        return np.nan
    h = hist[(hist["Date"] < date) & (hist["Date"] >= date - pd.Timedelta(days=window_days))]
    if lend_only:
        h = h[h["lend"]]
    v = h[col].dropna().values
    if len(v) < min_n:
        return np.nan
    return float((v < value).mean())


def add_margin_and_rev(df, m, rv, a, hist):
    df = base.attach_margin(df, m)
    df = pead.attach_asof(df, rv, a.lookback_days, "rev_known")
    df["rev_days"] = (df["Date"] - df["rev_date"]).dt.days
    df["lend"] = pd.to_numeric(df.get("IssType"), errors="coerce") == 2
    df["pct_short"] = [pct_vs_history(hist, "short_days", d, v, True, a.window_days, a.min_n) if l else np.nan
                       for d, v, l in zip(df["Date"], df["short_days"], df["lend"])]
    df["pct_chg"] = [pct_vs_history(hist, "long_chg_4w", d, v, False, a.window_days, a.min_n)
                     for d, v in zip(df["Date"], df["long_chg_4w"])]
    df["売残多い"] = df["lend"] & (df["pct_short"] >= a.danger_hi)
    df["買残急増"] = df["pct_chg"] >= a.danger_hi
    df["信用危険"] = df["売残多い"] | df["買残急増"]
    df["上方修正7日以内"] = (df["rev"] >= a.rev_min) & (df["rev_days"] <= a.fresh_days)
    return df


def simulate(p, i, j, a):
    """ペーパートレード：シグナル日i → 翌日寄りで買い、−stopで損切り、max_hold日目の引けで決済"""
    O, L, C = p["O"].values, p["L"].values, p["C"].values
    T = O.shape[0]
    if i + 1 >= T:
        return dict(状態="明日の寄りで買い予定", 買値=np.nan, 現在値=np.nan, 損益率=np.nan, 経過日数=0, 決済日=None)
    e = O[i + 1, j]
    if np.isnan(e):
        return dict(状態="寄り値なし（要確認）", 買値=np.nan, 現在値=np.nan, 損益率=np.nan, 経過日数=0, 決済日=None)
    stop = e * (1 - a.stop)
    last_c, n = np.nan, 0
    for n, d in enumerate(range(i + 1, min(i + 1 + a.max_hold, T)), 1):
        o, l, c = O[d, j], L[d, j], C[d, j]
        if np.isnan(l):
            continue
        if l <= stop:
            px = min(o, stop) if not np.isnan(o) else stop
            return dict(状態="損切り", 買値=e, 現在値=px, 損益率=px / e - 1 - a.cost, 経過日数=n, 決済日=p["C"].index[d])
        last_c = c
    if n >= a.max_hold:
        return dict(状態=f"{a.max_hold}日経過で決済", 買値=e, 現在値=last_c, 損益率=last_c / e - 1 - a.cost,
                    経過日数=n, 決済日=p["C"].index[i + a.max_hold])
    return dict(状態="保有中", 買値=e, 現在値=last_c, 損益率=last_c / e - 1, 経過日数=n, 決済日=None)


# ---------------------------------------------------------------------------
def to_html(title, sections, path):
    css = """
    body{font-family:-apple-system,'Hiragino Sans','Yu Gothic',sans-serif;margin:24px;color:#1f2328;background:#fafafa}
    h1{font-size:22px;margin:0 0 4px} .sub{color:#666;font-size:13px;margin-bottom:18px}
    h2{font-size:17px;margin:26px 0 6px;border-left:4px solid #2f6fb0;padding-left:8px}
    p.note{color:#555;font-size:13px;margin:4px 0 8px}
    table{border-collapse:collapse;font-size:13px;background:#fff;box-shadow:0 1px 2px rgba(0,0,0,.06)}
    th{background:#eef2f7;text-align:left;padding:6px 10px;white-space:nowrap}
    td{padding:6px 10px;border-top:1px solid #eee;white-space:nowrap}
    td.num{text-align:right;font-variant-numeric:tabular-nums}
    .empty{color:#888;font-size:13px;padding:8px 0}
    .pos{color:#1a7f37} .neg{color:#cf222e}
    .warn{background:#fff8e1;border:1px solid #f2d27a;padding:8px 12px;font-size:13px;border-radius:6px;margin-top:24px}
    """
    parts = [f"<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
             f"<style>{css}</style></head><body>"]
    for kind, content in sections:
        if kind == "h1":
            parts.append(f"<h1>{html.escape(content)}</h1>")
        elif kind == "sub":
            parts.append(f"<div class='sub'>{html.escape(content)}</div>")
        elif kind == "h2":
            parts.append(f"<h2>{html.escape(content)}</h2>")
        elif kind == "note":
            parts.append(f"<p class='note'>{html.escape(content)}</p>")
        elif kind == "warn":
            parts.append(f"<div class='warn'>{html.escape(content)}</div>")
        elif kind == "table":
            df = content
            if df is None or df.empty:
                parts.append("<div class='empty'>該当なし</div>")
                continue
            rows = ["<table><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr>"]
            for _, r in df.iterrows():
                cells = []
                for c in df.columns:
                    v = r[c]
                    if isinstance(v, (float, np.floating)):
                        if np.isnan(v):
                            cells.append("<td class='num'>-</td>")
                        else:
                            cls = "num"
                            if "%" in str(c) or "損益" in str(c):
                                cls += " pos" if v > 0 else (" neg" if v < 0 else "")
                            cells.append(f"<td class='{cls}'>{v:,.1f}</td>" if abs(v) >= 100 else f"<td class='{cls}'>{v:,.2f}</td>")
                    elif isinstance(v, (int, np.integer)):
                        cells.append(f"<td class='num'>{v:,}</td>")
                    else:
                        cells.append(f"<td>{html.escape('' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))}</td>")
                rows.append("<tr>" + "".join(cells) + "</tr>")
            rows.append("</table>")
            parts.append("".join(rows))
    parts.append("</body></html>")
    path.write_text("".join(parts), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="今日のF7候補スクリーナー＋ペーパートレード記録")
    today = pd.Timestamp.today().normalize()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--cache", default="./jq_cache")
    ap.add_argument("--out", default="./out_f7")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--years", type=float, default=3.0, help="計算に使う過去データの年数（キャッシュを使う）")
    ap.add_argument("--refresh", type=int, default=5, help="直近何営業日分を毎回取り直すか（未公開→公開の取りこぼし防止）")
    ap.add_argument("--days", type=int, default=5, help="直近何営業日分のシグナルを表示するか")
    ap.add_argument("--fresh-days", type=int, default=7)
    ap.add_argument("--rev-min", type=float, default=0.01)
    ap.add_argument("--lookback-days", type=int, default=90)
    ap.add_argument("--rs-min", type=float, default=0.70)
    ap.add_argument("--breakout-lookback", type=int, default=50)
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--min-turnover", type=float, default=5.0)
    ap.add_argument("--cooldown", type=int, default=20)
    ap.add_argument("--near", type=float, default=0.05, help="監視リスト：50日高値まで何%以内か")
    ap.add_argument("--stop", type=float, default=0.08, help="ペーパートレードの損切り幅（検証の基準は8%）")
    ap.add_argument("--max-hold", type=int, default=20)
    ap.add_argument("--cost", type=float, default=0.002)
    ap.add_argument("--margin-lag", type=int, default=3)
    ap.add_argument("--danger-hi", type=float, default=0.80)
    ap.add_argument("--window-days", type=int, default=365)
    ap.add_argument("--min-n", type=int, default=150)
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.demo:
        client = fins_client = pead.DemoClient()
        cache = Path(a.cache) / "_demo_f7"
        weekdays = client.all_weekdays
        a.min_turnover, a.window_days, a.min_n = 0.0, 200, 30
        print("*** デモモード（合成データ）: 結果に意味はありません。動作確認用です ***")
    else:
        key = base.get_api_key(a.api_key)
        client = base.JQClient(key)
        fins_client = base.JQClient(key, min_interval=1.1)
        cache = Path(a.cache)
        weekdays = list(pd.bdate_range(today - pd.DateOffset(days=int(a.years * 365)), today))

    # ---- データ（キャッシュ＋直近は取り直し） ----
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

    # ---- シグナル ----
    ind = indicators(p, a, stock_cols)
    sig = ind["signal"]
    I, J = base.extract_events(sig, a.cooldown)
    hist = pd.DataFrame({"Date": td[I], "Code": sig.columns[J]})
    hist = base.attach_margin(hist, m)
    hist["lend"] = pd.to_numeric(hist.get("IssType"), errors="coerce") == 2

    recent = td[-a.days:]
    rows = []
    for d in recent:
        codes = sig.columns[sig.loc[d].values]
        for c in codes:
            rows.append({"Date": d, "Code": c})
    cand = pd.DataFrame(rows, columns=["Date", "Code"])
    if len(cand):
        cand["Date"] = pd.to_datetime(cand["Date"])
        cand = add_margin_and_rev(cand, m, rv, a, hist)
        cand["F7"] = cand["上方修正7日以内"] & ~cand["信用危険"]
        # クールダウン（バックテストと同じく、直近20営業日に同じ銘柄のブレイクがあれば“2回目”扱い）
        pos = {c: i for i, c in enumerate(td)}
        prev = []
        for d, c in zip(cand["Date"], cand["Code"]):
            j = sig.columns.get_loc(c)
            i = pos[d]
            prev.append(bool(sig.values[max(0, i - a.cooldown):i, j].any()))
        cand["2回目のブレイク"] = prev
    else:
        cand = pd.DataFrame(columns=["Date", "Code", "F7"])

    def view(df):
        if df.empty:
            return df
        out = pd.DataFrame({
            "シグナル日": df["Date"].dt.strftime("%Y-%m-%d"),
            "コード": df["Code"].str[:4],
            "銘柄名": df["Code"].map(names["CoName"]).fillna(""),
            "業種": df["Code"].map(names["S33Nm"]).fillna(""),
            "終値": [p["C"].at[d, c] / p["G"].at[d, c] for d, c in zip(df["Date"], df["Code"])],
            "出来高倍率": [ind["vol_ratio"].at[d, c] for d, c in zip(df["Date"], df["Code"])],
            "RS順位%": [ind["rs"].at[d, c] * 100 for d, c in zip(df["Date"], df["Code"])],
            "上方修正%": df["rev"] * 100,
            "修正日": df["rev_date"].dt.strftime("%Y-%m-%d"),
            "修正から日数": df["rev_days"],
            "信用売残(出来高日数)": df["short_days"],
            "信用買残4週変化%": df["long_chg_4w"] * 100,
        })
        notes = []
        for _, r in df.iterrows():
            n = []
            if r.get("売残多い"):
                n.append("信用売残が多い")
            if r.get("買残急増"):
                n.append("信用買残が急増")
            if not r.get("上方修正7日以内"):
                n.append("上方修正7日以内ではない" if pd.notna(r.get("rev")) and r.get("rev") >= a.rev_min else "直近の上方修正なし")
            if pd.isna(r.get("pct_chg")):
                n.append("信用残の判定材料不足")
            if r.get("2回目のブレイク"):
                n.append("20日以内に2回目のブレイク")
            notes.append("・".join(n))
        out["メモ"] = notes
        return out

    today_rows = cand[cand["Date"] == last] if len(cand) else cand
    f7_today = today_rows[today_rows["F7"] == True] if len(today_rows) else today_rows  # noqa: E712
    f7_recent = cand[(cand["F7"] == True) & (cand["Date"] < last)] if len(cand) else cand  # noqa: E712
    excluded = today_rows[(today_rows["上方修正7日以内"] == True) & (today_rows["信用危険"] == True)] if len(today_rows) else today_rows  # noqa: E712
    other = today_rows[today_rows["上方修正7日以内"] != True] if len(today_rows) else today_rows  # noqa: E712

    # ---- 監視リスト：上方修正7日以内＋トレンド合格＋RS＋高値まであと少し（まだブレイクしていない） ----
    C_last = p["C"].loc[last]
    piv = ind["pivot"].loc[last]
    ok = (ind["trend"].loc[last] & (ind["rs"].loc[last] >= a.rs_min) & ind["universe"].loc[last]
          & ~sig.loc[last] & (C_last >= piv * (1 - a.near)))
    wl = pd.DataFrame({"Date": last, "Code": ok.index[ok.values]})
    if len(wl):
        wl["Date"] = pd.to_datetime(wl["Date"])
        wl = add_margin_and_rev(wl, m, rv, a, hist)
        wl = wl[wl["上方修正7日以内"]]
    watch = pd.DataFrame()
    if len(wl):
        watch = pd.DataFrame({
            "コード": wl["Code"].str[:4], "銘柄名": wl["Code"].map(names["CoName"]).fillna(""),
            "業種": wl["Code"].map(names["S33Nm"]).fillna(""),
            "終値": [C_last[c] / p["G"].at[last, c] for c in wl["Code"]],
            "ブレイク水準(50日高値)": [piv[c] / p["G"].at[last, c] for c in wl["Code"]],
            "高値まで%": [(piv[c] / C_last[c] - 1) * 100 for c in wl["Code"]],
            "上方修正%": wl["rev"].values * 100, "修正日": wl["rev_date"].dt.strftime("%Y-%m-%d").values,
            "修正から日数": wl["rev_days"].values,
            "信用OK": np.where(wl["信用危険"], "×危険サイン", "○"),
        }).sort_values("高値まで%")
        watch["メモ"] = np.where(watch["高値まで%"] <= 0, "高値は超えたけど出来高不足（ブレイク未確定）", "")

    # ---- ペーパートレード記録 ----
    log_path = out_dir / "f7_paper_log.csv"
    log = pd.read_csv(log_path, dtype={"Code": str}, parse_dates=["Date"]) if log_path.exists() else \
        pd.DataFrame(columns=["Date", "Code", "銘柄名", "上方修正%", "修正日"])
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
        i, c = pos.get(r["Date"]), r["Code"]
        if i is None or c not in p["C"].columns:
            s = dict(状態="データなし", 買値=np.nan, 現在値=np.nan, 損益率=np.nan, 経過日数=0, 決済日=None)
        else:
            s = simulate(p, i, p["C"].columns.get_loc(c), a)
            g = p["G"].at[last, c]  # 今の株数基準の調整値 → 実際の株価に戻す
            for k in ("買値", "現在値"):
                if pd.notna(s[k]):
                    s[k] = s[k] / g
        track.append({"シグナル日": r["Date"].strftime("%Y-%m-%d"), "コード": c[:4], "銘柄名": r["銘柄名"],
                      "上方修正%": r["上方修正%"], "状態": s["状態"], "買値(翌日寄り)": s["買値"],
                      "現在値/決済値": s["現在値"], "損益%": s["損益率"] * 100 if pd.notna(s["損益率"]) else np.nan,
                      "経過日数": s["経過日数"],
                      "決済日": s["決済日"].strftime("%Y-%m-%d") if s["決済日"] is not None else ""})
    track = pd.DataFrame(track)
    closed = track[track["状態"].isin(["損切り", f"{a.max_hold}日経過で決済"])] if len(track) else track
    if len(closed):
        r = closed["損益%"].dropna() / 100
        pf = r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() else np.nan
        summary = (f"決済済み {len(closed)}回 ／ 勝率 {(r > 0).mean():.0%} ／ 平均 {r.mean():+.2%} ／ PF {pf:.2f}"
                   f"（バックテストの目安：勝率51%・平均+1.9%・PF1.58）")
    else:
        summary = "決済済みのトレードはまだありません（記録がたまるまで待ってね）"

    # ---- 表示 ----
    vt, vr, vx, vo = view(f7_today), view(f7_recent), view(excluded), view(other)
    stamp = f"データ最終日: {last:%Y-%m-%d}（シグナルはこの日の引けで判定 → 翌営業日の寄りで買う想定）"
    print("\n" + "=" * 100)
    print(f"今日のF7候補  {stamp}")
    print("=" * 100)
    for title, df in [("★ 今日のF7候補（上方修正7日以内＋SEPAブレイク＋信用OK）", vt),
                      (f"直近{a.days}営業日のF7候補（見逃し確認用）", vr),
                      ("△ 上方修正7日以内のブレイクだけど、信用残の危険サインで除外", vx),
                      ("監視リスト：上方修正7日以内＋トレンド合格、ブレイクまであと少し", watch)]:
        print(f"\n■ {title}")
        print("  該当なし" if df is None or df.empty else df.round(2).to_string(index=False))
    print(f"\n■ ペーパートレード記録（今回 {added}件 追加）")
    print("  記録なし" if track.empty else track.round(2).to_string(index=False))
    print(f"\n  {summary}")

    sections = [("h1", "今日のF7候補"), ("sub", stamp),
                ("h2", "★ 今日のF7候補"),
                ("note", "上方修正から7日以内に、SEPAのトレンドテンプレート＋RS70以上＋50日高値を出来高1.5倍以上でブレイク、かつ信用残の危険サインなし"),
                ("table", vt),
                ("h2", f"直近{a.days}営業日のF7候補（見逃し確認用）"), ("table", vr),
                ("h2", "△ 信用残の危険サインで除外された候補"),
                ("note", "上方修正7日以内のブレイクだけど、信用売残が多い or 信用買残が急増（過去1年のブレイクの上位20%）"),
                ("table", vx),
                ("h2", "監視リスト：ブレイク待ち"),
                ("note", f"上方修正7日以内＋トレンドテンプレート合格＋RS70以上で、50日高値まであと{a.near:.0%}以内。出来高を伴って高値を抜けたらF7候補になる"),
                ("table", watch),
                ("h2", "参考：今日のSEPAブレイクのうち、上方修正7日以内ではないもの"), ("table", vo),
                ("h2", f"ペーパートレード記録（損切り−{a.stop:.0%}・最大{a.max_hold}日・コスト往復{a.cost:.1%}）"),
                ("note", summary), ("table", track),
                ("warn", "これは過去データの検証にもとづく検証用ツールで、売買の推奨ではありません。決算内容・ニュース・流動性は自分でも確認して、最終判断は自己責任でね。")]
    html_path = out_dir / "f7_screener.html"
    to_html(f"F7候補 {last:%Y-%m-%d}", sections, html_path)
    for name, df in [("f7_today.csv", vt), ("f7_watchlist.csv", watch), ("f7_paper_track.csv", track)]:
        (df if df is not None else pd.DataFrame()).to_csv(out_dir / name, index=False, encoding="utf-8-sig")
    print(f"\n出力: {html_path.resolve()}  ← ブラウザで開くと見やすいよ（open {html_path}）")


if __name__ == "__main__":
    main()
