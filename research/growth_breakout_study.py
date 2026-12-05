#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中小型の成長株 × 上昇トレンド × 強ブレイク（20日高値を+5%以上）は効くのか？
J-Quants（全上場銘柄・上場廃止を含む）で、ずる（未来のデータ）なしに検証する。

定義（2026-12-05に決めて固定。結果を見てから変えない）
  中小型   ：時価総額 300億〜3,000億円（その日の終値 × 直近決算の発行済株式数 − 自己株式）
  大型     ：時価総額 3,000億円以上
  売買しやすさ：20日平均の売買代金が2億円以上（全グループ共通）
  成長株   ：直近の四半期（単独）で EPS が前年同期比 +25%以上、ひとつ前の四半期も +25%以上、
             かつ直近の四半期の売上が前年同期比 +15%以上（前年同期のEPSが黒字のものだけ）。
             四半期の単独値は累計値の差から出す。決算は「発表日の夜」に分かったものとして扱う。
             120日より古い決算しかない銘柄は判定しない。
  非成長株 ：判定できるが成長株ではない
  上昇トレンド（銘柄）：終値＞50日線＞200日線、かつ200日線が20営業日前より上
  上昇トレンド（相場）：TOPIXが200日線より上、かつ200日線が20営業日前より上
  強ブレイク：終値が前日までの20営業日の高値を+5%以上上回る（普通のブレイク＝0〜5%）
  売買     ：シグナル日の翌営業日の寄りで買い、シグナル日から20営業日目の引けで売り
             同じ銘柄の次のシグナルは20営業日あける。参考で−5%損切りありも計算
  コスト   ：往復0.2%を差し引く
  期間     ：開発期間＝〜2024年、封印期間＝2025年〜（封印期間の結果で合否を決める）

比べる相手
  A 本命      ：中小型・成長株・銘柄↑・強ブレイク
  B 毎日買う  ：中小型・成長株・銘柄↑の日に、毎日ただ買った場合（5営業日おきに抽出）
  C 大型      ：大型・銘柄↑・強ブレイク（成長の条件なし）
  D 非成長    ：中小型・非成長株・銘柄↑・強ブレイク
  E 普通ブレイク：中小型・成長株・銘柄↑・普通のブレイク（0〜5%）

合格ライン（事前に決める）：封印期間で A が B を上回り（コスト後）、かつ C・D も上回ること。

使い方
  JQUANTS_API_KEY=... python3 research/growth_breakout_study.py --years 10
  python3 research/growth_breakout_study.py --demo     # 合成データで動作確認（結果に意味なし）
注意：検証用のコードであり、売買の推奨ではありません。
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jq_sepa_margin_study_v2 as base  # noqa: E402

EP_FINS = "/v2/fins/summary"
FINS_COLS = ["DiscDate", "DiscTime", "Code", "DiscNo", "DocType", "CurPerType", "CurPerSt", "CurPerEn",
             "CurFYSt", "CurFYEn", "Sales", "OP", "NP", "EPS", "ShOutFY", "TrShFY"]
QMAP = {"1Q": 1, "2Q": 2, "3Q": 3, "FY": 4}


# ---------------------------------------------------------------------------
# 決算 → 四半期単独の成長率
# ---------------------------------------------------------------------------
def quarterly_growth(f: pd.DataFrame, td: pd.DatetimeIndex, a) -> pd.DataFrame:
    f = f.reindex(columns=FINS_COLS).copy()
    for c in ["Sales", "OP", "NP", "EPS", "ShOutFY", "TrShFY"]:
        f[c] = pd.to_numeric(f[c], errors="coerce")
    for c in ["DiscDate", "CurPerEn", "CurFYSt"]:
        f[c] = pd.to_datetime(f[c], errors="coerce")
    f = f.dropna(subset=["DiscDate", "Code", "CurFYSt"])
    dtp = f["DocType"].astype(str)
    f = f[dtp.str.contains("FinancialStatements") & ~dtp.str.contains("REIT")]
    f = f[f["CurPerType"].isin(QMAP.keys())].copy()
    f["Code"] = f["Code"].astype(str)
    pos = td.searchsorted(f["DiscDate"].values)       # 発表日（休日なら次の営業日）の夜に判明
    ok = pos < len(td)
    f = f.loc[ok].copy()
    f["known"] = td[pos[ok]]
    # 訂正は後から出るので、最初の発表だけを使う（未来の情報を混ぜない）
    f = f.sort_values(["DiscDate", "DiscTime", "DiscNo"]).drop_duplicates(["Code", "CurFYSt", "CurPerType"],
                                                                          keep="first")
    f["qi"] = f["CurPerType"].map(QMAP)
    f["fy"] = f["CurFYSt"].dt.to_period("M")
    f["eps_c"] = f["EPS"].where(f["EPS"].notna(), np.nan)
    cum = ["Sales", "eps_c"]
    prev = f[["Code", "fy", "qi"] + cum].copy()
    prev["qi"] += 1
    m = f.merge(prev, on=["Code", "fy", "qi"], how="left", suffixes=("", "_pc"))
    for c in cum:
        m["s_" + c] = np.where(m["qi"] == 1, m[c], m[c] - m[c + "_pc"])
    ly = m[["Code", "fy", "qi", "s_Sales", "s_eps_c"]].copy()
    ly["fy"] = ly["fy"] + 12
    m = m.merge(ly, on=["Code", "fy", "qi"], how="left", suffixes=("", "_ly"))
    with np.errstate(divide="ignore", invalid="ignore"):
        m["eps_yoy"] = np.where(m["s_eps_c_ly"] > 0, m["s_eps_c"] / m["s_eps_c_ly"] - 1, np.nan)
        m["sales_yoy"] = np.where(m["s_Sales_ly"] > 0, m["s_Sales"] / m["s_Sales_ly"] - 1, np.nan)
    m["fym"] = m["CurFYSt"].dt.year * 12 + m["CurFYSt"].dt.month   # 期首の月（通し番号）
    m = m.sort_values(["Code", "fym", "qi"])
    g = m.groupby("Code")
    pf, pq = g["fym"].shift(1), g["qi"].shift(1)
    # ひとつ前の四半期が隣り合っているか（同じ年度の前の四半期、または前年度の通期）
    adj = ((m["qi"] > 1) & (pf == m["fym"]) & (pq == m["qi"] - 1)) | \
          ((m["qi"] == 1) & (pq == 4) & (pf == m["fym"] - 12))
    m["eps_yoy_prev"] = g["eps_yoy"].shift(1).where(adj)
    m["has"] = m["eps_yoy"].notna() & m["sales_yoy"].notna() & m["eps_yoy_prev"].notna()
    m["growth"] = m["has"] & (m["eps_yoy"] >= a.eps_g) & (m["eps_yoy_prev"] >= a.eps_g) & (m["sales_yoy"] >= a.sales_g)
    m["shares"] = (m["ShOutFY"] - m["TrShFY"].fillna(0)).where(m["ShOutFY"] > 0)
    m["shares"] = m.groupby("Code")["shares"].ffill()
    out = m[["Code", "known", "has", "growth", "eps_yoy", "sales_yoy", "shares"]]
    return out.sort_values(["known", "Code"]).drop_duplicates(["Code", "known"], keep="last")


def attach(ev: pd.DataFrame, q: pd.DataFrame, stale: int) -> pd.DataFrame:
    ev = ev.sort_values("Date")
    q = q.rename(columns={"known": "Date_q"}).sort_values("Date_q")
    out = pd.merge_asof(ev, q, left_on="Date", right_on="Date_q", by="Code", direction="backward",
                        tolerance=pd.Timedelta(days=stale))
    return out


# ---------------------------------------------------------------------------
# シグナルと損益
# ---------------------------------------------------------------------------
def uptrend(C: pd.DataFrame) -> pd.DataFrame:
    m50 = C.rolling(50, min_periods=50).mean()
    m200 = C.rolling(200, min_periods=200).mean()
    return (C > m50) & (m50 > m200) & (m200 > m200.shift(20))


def market_up(idx: pd.Series) -> pd.Series:
    m200 = idx.rolling(200, min_periods=200).mean()
    return ((idx > m200) & (m200 > m200.shift(20))).fillna(False)


def path_returns(O, H, L, C, I, J, hold, stop):
    e = O[I + 1, J]
    plain = C[I + hold, J] / e - 1
    res = np.full(len(I), np.nan)
    sp = e * (1 - stop)
    done = np.zeros(len(I), dtype=bool)
    for k in range(1, hold + 1):
        o, lo = O[I + k, J], L[I + k, J]
        gap = (~done) & (k > 1) & (o <= sp)
        res[gap] = o[gap] / e[gap] - 1
        done |= gap
        hit = (~done) & (lo <= sp)
        res[hit] = -stop
        done |= hit
    res[~done] = plain[~done]
    return plain, res


def make_events(p, codes, a, mkt):
    O, H, L, C, V, G = (p[k][codes] for k in ("O", "H", "L", "C", "Va", "G"))
    td = C.index
    T = len(td)
    hi = H.shift(1).rolling(20, min_periods=20).max()
    mg = C / hi - 1
    liq = V.rolling(20, min_periods=10).mean() >= a.min_turnover
    up = uptrend(C)
    valid_t = np.zeros(T, dtype=bool)
    valid_t[220:T - a.hold] = True
    base_ok = liq.values & valid_t[:, None] & np.isfinite(O.shift(-1).values)
    mgv = mg.values
    # 強ブレイクと普通のブレイクは別々に「20営業日あける」を数える
    I1, J1 = base.extract_events(pd.DataFrame(base_ok & (mgv >= a.margin)), a.cooldown)
    I2, J2 = base.extract_events(pd.DataFrame(base_ok & (mgv >= 0) & (mgv < a.margin)), a.cooldown)
    I, J = np.concatenate([I1, I2]), np.concatenate([J1, J2])
    Ov, Hv, Lv, Cv = O.values, H.values, L.values, C.values
    ok = np.isfinite(Ov[I + 1, J]) & np.isfinite(Cv[I + a.hold, J]) & (Ov[I + 1, J] > 0)
    I, J = I[ok], J[ok]
    plain, stp = path_returns(Ov, Hv, Lv, Cv, I, J, a.hold, a.stop)
    ev = pd.DataFrame(dict(Date=td[I], Code=np.array(codes)[J], mg=mg.values[I, J], up=up.values[I, J],
                           mkt=mkt.reindex(td).fillna(False).values[I], ret=plain - a.cost, ret_stop=stp - a.cost,
                           close=Cv[I, J], G=G.values[I, J]))
    # 毎日ただ買う（5営業日おき）
    ts = np.arange(220, T - a.hold, a.base_step)
    BI, BJ = np.meshgrid(ts, np.arange(len(codes)), indexing="ij")
    BI, BJ = BI.ravel(), BJ.ravel()
    okb = liq.values[BI, BJ] & up.values[BI, BJ] & np.isfinite(Ov[BI + 1, BJ]) & np.isfinite(Cv[BI + a.hold, BJ])
    BI, BJ = BI[okb], BJ[okb]
    bret = Cv[BI + a.hold, BJ] / Ov[BI + 1, BJ] - 1 - a.cost
    bs = pd.DataFrame(dict(Date=td[BI], Code=np.array(codes)[BJ], up=True, mkt=mkt.reindex(td).fillna(False).values[BI],
                           ret=bret, close=Cv[BI, BJ], G=G.values[BI, BJ]))
    return ev, bs


def classify(d: pd.DataFrame, a, Gp: pd.DataFrame) -> pd.DataFrame:
    # 時価総額＝調整後終値 × 決算時点の株数 ÷ 決算日の調整係数（その後の株式分割も正しく反映される）
    gq = np.full(len(d), np.nan)
    has = d["Date_q"].notna() & d["Code"].isin(Gp.columns)
    if has.any():
        r = Gp.index.get_indexer(d.loc[has, "Date_q"])
        c = Gp.columns.get_indexer(d.loc[has, "Code"])
        okk = (r >= 0) & (c >= 0)
        vals = np.full(has.sum(), np.nan)
        vals[okk] = Gp.values[r[okk], c[okk]]
        gq[has.values] = vals
    d["mcap"] = d["close"] * d["shares"] / gq
    d["size"] = np.where(d["mcap"] >= a.mcap_hi, "大型",
                         np.where(d["mcap"] >= a.mcap_lo, "中小型", np.where(d["mcap"] > 0, "小型", "不明")))
    d["has"] = d["has"].fillna(False).astype(bool)
    d["growth"] = d["growth"].fillna(False).astype(bool)
    return d


def stats(d: pd.DataFrame, col="ret") -> dict:
    x = d[col].dropna()
    if len(x) == 0:
        return dict(n=0)
    day = d.groupby("Date")[col].mean()
    return dict(n=len(x), 勝率=round((x > 0).mean() * 100), 平均=round(x.mean() * 100, 2),
                中央値=round(x.median() * 100, 2), 日ごと平均=round(day.mean() * 100, 2), 日数=len(day),
                t値=round(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), 2) if len(x) > 2 else np.nan)


def main():
    ap = argparse.ArgumentParser(description="中小型成長株 × 強ブレイクの検証")
    ap.add_argument("--years", type=float, default=10)
    ap.add_argument("--cache", default=str(ROOT / "jq_cache"))
    ap.add_argument("--out", default=str(ROOT / "research_out"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--oos-start", default="2025-01-01")
    ap.add_argument("--min-turnover", type=float, default=2e8)
    ap.add_argument("--mcap-lo", type=float, default=3e10)
    ap.add_argument("--mcap-hi", type=float, default=3e11)
    ap.add_argument("--eps-g", type=float, default=0.25)
    ap.add_argument("--sales-g", type=float, default=0.15)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--hold", type=int, default=20)
    ap.add_argument("--stop", type=float, default=0.05)
    ap.add_argument("--cost", type=float, default=0.002)
    ap.add_argument("--cooldown", type=int, default=20)
    ap.add_argument("--stale", type=int, default=120)
    ap.add_argument("--base-step", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.today().normalize()

    if a.demo:
        client = base.FakeClient(n_codes=300, n_days=1100)
        cache = Path(a.cache) / "_demo_growth"
        weekdays = client.all_weekdays
        a.min_turnover, a.mcap_lo, a.mcap_hi = 0.0, 0.0, 1e30
        print("*** デモモード（合成データ）: 結果に意味はありません ***")
    else:
        key = base._clean_key(os.environ.get("JQUANTS_API_KEY"))
        if not key or base._key_problem(key):
            sys.exit("JQUANTS_API_KEY が設定されていないか、形がおかしいよ")
        client = base.JQClient(key)
        fins_client = base.JQClient(key, min_interval=1.1)  # 財務APIは別枠（60回/分）
        cache = Path(a.cache)
        start = today - pd.DateOffset(years=a.years) + pd.Timedelta(days=14)
        weekdays = list(pd.bdate_range(start, today - pd.Timedelta(days=1)))

    bars = base.fetch_by_date(client, cache, "bars", base.EP_BARS, weekdays, base.BAR_COLS, "日足", refresh_last=1)
    p = base.build_panels(bars)
    del bars
    td = p["C"].index
    print(f"日足：{td[0].date()}〜{td[-1].date()}、{p['C'].shape[1]}銘柄")

    if a.demo:
        rng = np.random.default_rng(3)
        rows = []
        for c in client.codes:
            eps, sales = 50.0, 1e10
            for y in range(2023, 2027):
                for qi, ptype in enumerate(["1Q", "2Q", "3Q", "FY"], 1):
                    disc = pd.Timestamp(f"{y}-{3 * qi:02d}-10")
                    if disc > td[-1]:
                        continue
                    gr = rng.normal(0.15, 0.3)
                    eps *= 1 + gr / 4
                    sales *= 1 + gr / 8
                    rows.append(dict(DiscDate=str(disc.date()), DiscTime="15:00", Code=c, DiscNo=f"{y}{qi}",
                                     DocType="FinancialStatements_Consolidated_JP", CurPerType=ptype,
                                     CurFYSt=f"{y}-01-01", Sales=sales * qi, EPS=eps * qi, ShOutFY=1e7, TrShFY=0))
        fins = pd.DataFrame(rows)
        mkt_idx = (p["C"] / p["C"].iloc[0]).mean(axis=1)
    else:
        fins = base.fetch_by_date(fins_client, cache, "fins_g", EP_FINS, weekdays, FINS_COLS, "決算（成長率用）",
                                  refresh_last=1)
        import sepa_dashboard as dash
        topix = dash.fetch_topix(key, days=int(a.years * 365) + 400)
        mkt_idx = topix["Close"] if topix is not None else (p["C"] / p["C"].iloc[0]).mean(axis=1)
        print("相場の判定：" + ("TOPIX" if topix is not None else "全銘柄の平均（TOPIXが取れなかった）"))
    q = quarterly_growth(fins, td, a)
    print(f"決算：{len(q)}件（成長株と判定 {int(q['growth'].sum())}件）")

    codes = list(p["C"].columns)
    mkt = market_up(mkt_idx)
    ev, bs = make_events(p, codes, a, mkt)
    ev = classify(attach(ev, q, a.stale), a, p["G"])
    bs = classify(attach(bs, q, a.stale), a, p["G"])
    strong = ev["mg"] >= a.margin
    normal = (ev["mg"] >= 0) & (ev["mg"] < a.margin)
    mid, large = ev["size"] == "中小型", ev["size"] == "大型"
    grow, nong = ev["growth"], ev["has"] & ~ev["growth"]
    up = ev["up"].astype(bool)
    sets = {
        "A 本命（中小型・成長・銘柄↑・強ブレイク）": ev[mid & grow & up & strong],
        "A' 本命＋相場↑": ev[mid & grow & up & strong & ev["mkt"]],
        "B 毎日買う（中小型・成長・銘柄↑）": bs[(bs["size"] == "中小型") & bs["growth"]],
        "C 大型・銘柄↑・強ブレイク": ev[large & up & strong],
        "D 中小型・非成長・銘柄↑・強ブレイク": ev[mid & nong & up & strong],
        "E 中小型・成長・銘柄↑・普通ブレイク(0〜5%)": ev[mid & grow & up & normal],
        "F 中小型・銘柄↑・強ブレイク（成長問わず）": ev[mid & up & strong],
    }
    oos = pd.Timestamp(a.oos_start)
    periods = {"開発期間（〜2024）": (td[0], oos), "封印期間（2025〜）": (oos, td[-1] + pd.Timedelta(days=1)),
               "全期間": (td[0], td[-1] + pd.Timedelta(days=1))}
    lines = [f"# 中小型成長株 × 強ブレイク 検証レポート（作成 {dt.datetime.now():%Y-%m-%d %H:%M}）", "",
             f"- データ：{td[0].date()}〜{td[-1].date()}、{len(codes)}銘柄（上場廃止を含む）" + ("　**デモ（合成データ）**" if a.demo else ""),
             f"- 保有：翌日寄りで買い、{a.hold}営業日目の引けで売り。損益は往復コスト{a.cost * 100:.1f}%差引後",
             f"- 定義：中小型 {a.mcap_lo / 1e8:.0f}億〜{a.mcap_hi / 1e8:.0f}億円、売買代金20日平均 {a.min_turnover / 1e8:.0f}億円以上、"
             f"成長＝四半期EPS前年比+{a.eps_g * 100:.0f}%以上が2四半期連続かつ売上+{a.sales_g * 100:.0f}%以上",
             f"- 合格ライン：封印期間で A が B・C・D をすべて上回ること", ""]
    for pn, (lo, hi_) in periods.items():
        lines += [f"## {pn}", "", "| グループ | 件数 | 勝率% | 平均% | 中央値% | 日ごと平均% | t値 | −5%損切りあり 平均% |",
                  "|---|---|---|---|---|---|---|---|"]
        for sn, d in sets.items():
            dd = d[(d["Date"] >= lo) & (d["Date"] < hi_)]
            s = stats(dd)
            st = stats(dd, "ret_stop") if "ret_stop" in dd else {}
            if s["n"] == 0:
                lines.append(f"| {sn} | 0 | | | | | | |")
                continue
            lines.append(f"| {sn} | {s['n']} | {s['勝率']} | {s['平均']} | {s['中央値']} | {s['日ごと平均']} | "
                         f"{s['t値']} | {st.get('平均', '')} |")
        lines.append("")
    # 年別：A と B
    lines += ["## 年別（A 本命 と B 毎日買う、平均%）", "", "| 年 | A件数 | A平均% | B平均% | 差 |", "|---|---|---|---|---|"]
    A, B = sets["A 本命（中小型・成長・銘柄↑・強ブレイク）"], sets["B 毎日買う（中小型・成長・銘柄↑）"]
    for y in sorted(set(A["Date"].dt.year) | set(B["Date"].dt.year)):
        ay, by = A[A["Date"].dt.year == y]["ret"], B[B["Date"].dt.year == y]["ret"]
        if len(by) == 0:
            continue
        am = ay.mean() * 100 if len(ay) else np.nan
        lines.append(f"| {y} | {len(ay)} | {am:.2f} | {by.mean() * 100:.2f} | {am - by.mean() * 100:+.2f} |")
    # 合否
    lo, hi_ = periods["封印期間（2025〜）"]
    mean = {k: sets[k][(sets[k]["Date"] >= lo) & (sets[k]["Date"] < hi_)]["ret"].mean() for k in sets}
    ka, kb, kc, kd = list(sets)[0], list(sets)[2], list(sets)[3], list(sets)[4]
    ok = all(np.isfinite([mean[ka], mean[kb], mean[kc], mean[kd]])) and mean[ka] > max(mean[kb], mean[kc], mean[kd])
    lines += ["", "## 判定（封印期間）", "",
              f"- A {mean[ka] * 100:.2f}% / B {mean[kb] * 100:.2f}% / C {mean[kc] * 100:.2f}% / D {mean[kd] * 100:.2f}%",
              f"- **{'合格' if ok else '不合格'}**（A が B・C・D をすべて上回るか）", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    keep = ["Date", "Code", "mg", "up", "mkt", "size", "mcap", "has", "growth", "eps_yoy", "sales_yoy", "ret", "ret_stop"]
    ev[keep].to_csv(out / "events.csv", index=False, encoding="utf-8-sig")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
