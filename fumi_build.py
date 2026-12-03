#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ふみ式（@fumicco「株式投資で私が買わない銘柄」）を日経225に当てはめるスクリーナー（J-Quants v2 / Standard想定）

買わない（❌）
  1. 月足高値圏の人気株        … 過去60か月の高値〜安値レンジの上から20%以内（位置80%以上）
  2. 高PER                      … 予想PER 20倍超（予想EPSが赤字・ゼロもここで❌）
  3. 営業赤字                   … 今期の営業利益予想（銀行など営業利益が無い会社は経常利益）がマイナス
  4. 無配                       … 今期の年間配当予想が0円
  5. 信用買残が多い             … 信用買残が20日平均出来高の5日分以上
  6. 直近悪決算                 … 直近決算の累計営業利益が前年同期比−10%以下、または直近90日の最新の予想修正が下方修正
  7. 下落トレンド               … 終値が75日線より下、かつ75日線が下向き（20営業日前より低い）
買う（全部✅）
  月足安値圏（位置40%以下）・低PER（15倍以下）・配当あり・好業績（前年同期比+10%以上で下方修正なし）・上昇トレンド
  （終値が75日線より上、かつ75日線が上向き）＋ 営業黒字・信用買残が多すぎない

しきい値は全部オプションで変えられるよ（python3 fumi_build.py -h）。

使い方
  JQUANTS_API_KEY=... python3 fumi_build.py        # 本番（初回だけ過去5年の日足と決算の取得で15分くらい。以後は数分）
  python3 fumi_build.py --demo                      # 合成データで動作確認
  open out_fumi/fumi_screener.html                  # Macで結果を見る

出力
  fumi/fumi_data.json          … ダッシュボード（sepa_dashboard.py）が読んで「🦔ふみ式」タブにする
  out_fumi/fumi_screener.html  … 単体で見られる結果ページ
  out_fumi/fumi_all.csv        … 225銘柄ぜんぶの判定（Excel/Numbersで見られる）

前提：同じフォルダに jq_sepa_margin_study_v2.py / jq_sepa_pead.py / jq_f7_screener.py / nikkei225.csv
      （APIクライアントとキャッシュ jq_cache をF7と共用）
注意：検証用のツールであり、売買の推奨ではありません。最終判断は自己責任で。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jq_sepa_margin_study_v2 as base  # noqa: E402
import jq_sepa_pead as pead  # noqa: E402

FINS_EXT_COLS = list(dict.fromkeys(pead.FINS_COLS + [
    "EPS", "FEPS", "NxFEPS", "DivAnn", "FDivAnn", "NxFDivAnn", "FOP", "FOdP", "NxFOP", "NxFOdP"]))
OK, MID, NG, UNK = "✅", "△", "❌", "？"
CHECKS = [("j_pos", "月足位置"), ("j_per", "PER"), ("j_op", "営業益"), ("j_div", "配当"),
          ("j_mrg", "信用買残"), ("j_ern", "決算"), ("j_trd", "トレンド")]
BUY_SIDE = ["j_pos", "j_per", "j_div", "j_ern", "j_trd"]   # ツイートの「上の逆」＝この5つが✅なら買い


# ---------------------------------------------------------------------------
# デモ用：EPS・配当も返す合成クライアント
# ---------------------------------------------------------------------------
class DemoClient(pead.DemoClient):
    def __init__(self):
        super().__init__()
        rng = np.random.default_rng(23)
        for recs in self.fins.values():
            for r in recs:
                eps = rng.uniform(-20, 400)
                div = 0.0 if rng.random() < 0.1 else rng.uniform(5, 120)
                if r["DocType"].startswith("FY"):
                    r.update(EPS=str(eps), DivAnn=str(div), NxFEPS=str(eps * rng.normal(1.05, 0.1)), NxFDivAnn=str(div))
                else:
                    r.update(FEPS=str(eps), FDivAnn=str(div))


# ---------------------------------------------------------------------------
# 取得（F7と同じキャッシュを使い、225銘柄だけ読み込んで軽くする）
# ---------------------------------------------------------------------------
def load_cached(client, cache: Path, kind: str, path: str, dates, cols, label: str, refresh: int, keep: set | None):
    dates = sorted(dates)
    missing = [d for d in dates if not base._cache_path(cache, kind, d).exists()]
    tail = dates[-refresh:] if refresh else []
    sel = sorted(set(missing) | set(tail))
    if sel:
        base.fetch_by_date(client, cache, kind, path, sel, cols, label, refresh_last=len(tail))
    frames = []
    for d in dates:
        f = base._cache_path(cache, kind, d)
        if f.exists():
            df = pd.read_pickle(f)
            if len(df):
                if keep is not None:
                    df = df[df["Code"].astype(str).isin(keep)]
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


# ---------------------------------------------------------------------------
# 決算：最新の会社予想（EPS・配当・営業利益）と実績
# ---------------------------------------------------------------------------
def latest_forecast(f: pd.DataFrame) -> pd.DataFrame:
    """銘柄ごとに「いちばん新しい事業年度」の予想を、項目ごとに最後に開示された値で拾う。
    四半期短信・修正開示 → 当期（CurFYEn）の予想、本決算短信 → 翌期（NxtFYEn）の予想。"""
    f = f.copy()
    num = ["EPS", "FEPS", "NxFEPS", "DivAnn", "FDivAnn", "NxFDivAnn", "OP", "OdP", "FOP", "FOdP", "NxFOP", "NxFOdP"]
    for c in num:
        f[c] = pd.to_numeric(f.get(c), errors="coerce")
    for c in ["DiscDate", "CurFYEn", "NxtFYEn"]:
        f[c] = pd.to_datetime(f.get(c), errors="coerce")
    dt_ = f["DocType"].astype(str)
    f = f[~dt_.str.contains("REIT")]
    dt_ = f["DocType"].astype(str)
    is_fy = dt_.str.startswith("FYFinancialStatements")
    a = f[~is_fy][["Code", "DiscDate", "DiscNo", "CurFYEn", "FEPS", "FDivAnn", "FOP", "FOdP"]]
    a.columns = ["Code", "DiscDate", "DiscNo", "E", "feps", "fdiv", "fop", "fodp"]
    b = f[is_fy][["Code", "DiscDate", "DiscNo", "NxtFYEn", "NxFEPS", "NxFDivAnn", "NxFOP", "NxFOdP"]]
    b.columns = a.columns
    g = pd.concat([a, b], ignore_index=True).dropna(subset=["E"])
    g = g.sort_values(["Code", "E", "DiscDate", "DiscNo"])
    g = g[g["E"] == g.groupby("Code")["E"].transform("max")]
    out = []
    for code, x in g.groupby("Code"):
        rec = {"Code": code, "E": x["E"].iloc[-1]}
        for c in ["feps", "fdiv", "fop", "fodp"]:
            v = x[c].dropna()
            rec[c] = v.iloc[-1] if len(v) else np.nan
            rec[c + "_date"] = x.loc[v.index[-1], "DiscDate"] if len(v) else pd.NaT
        out.append(rec)
    fc = pd.DataFrame(out)
    # 実績（直近の本決算短信）
    fy = f[is_fy].sort_values(["Code", "DiscDate", "DiscNo"]).drop_duplicates("Code", keep="last")
    act = fy[["Code", "DiscDate", "EPS", "DivAnn", "OP", "OdP"]].rename(
        columns={"DiscDate": "act_date", "EPS": "eps", "DivAnn": "div", "OP": "op", "OdP": "odp"})
    if fc.empty:
        return act
    return fc.merge(act, on="Code", how="outer")


def g_at(G: pd.DataFrame, code: str, d) -> float:
    """開示日dの1株あたり数値 × G(d) ＝ 今日の株数基準（分割・併合を調整）"""
    if pd.isna(d) or code not in G.columns:
        return 1.0
    i = G.index.searchsorted(pd.Timestamp(d))
    if i >= len(G.index):
        return 1.0
    v = G[code].iloc[i]
    return 1.0 if pd.isna(v) else float(v)


# ---------------------------------------------------------------------------
def _f(x, n=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, n)


def judge(a, code, last, p, fc, gr, rv, mg):
    """1銘柄の判定。返り値：dict（値と✅△❌）"""
    C, H, L, G = p["C"][code], p["H"][code], p["L"][code], p["G"]
    c = C.loc[last]
    r = {"jq": code}
    memo = []
    if pd.isna(c):
        return None
    r["last"] = c

    # 1) 月足の位置（過去N か月の高値〜安値レンジのどこにいるか）
    start = last - pd.DateOffset(months=a.months)
    hw, lw = H[H.index > start].dropna(), L[L.index > start].dropna()
    months = (hw.index[-1] - hw.index[0]).days / 30.4 if len(hw) else 0
    hi, lo = (hw.max(), lw.min()) if len(hw) else (np.nan, np.nan)
    pos = (c - lo) / (hi - lo) if hi > lo else np.nan
    r["pos"] = pos * 100 if pd.notna(pos) else np.nan
    r["j_pos"] = UNK if pd.isna(pos) else NG if pos >= a.pos_high else OK if pos <= a.pos_low else MID
    if months < a.months * 0.6:
        memo.append(f"月足データ{months:.0f}か月分だけ")

    # 2〜4) PER・営業利益・配当（会社予想。無ければ直近の実績）
    x = fc.get(code, {})
    eps, perk = x.get("feps", np.nan), "予"
    eps_d = x.get("feps_date")
    if pd.isna(eps):
        eps, eps_d, perk = x.get("eps", np.nan), x.get("act_date"), "実"
    eps_adj = eps * g_at(G, code, eps_d) if pd.notna(eps) else np.nan
    if pd.isna(eps_adj):
        r["per"], r["j_per"] = np.nan, UNK
        memo.append("EPSが取れない")
    elif eps_adj <= 0:
        r["per"], r["j_per"] = np.nan, NG
        memo.append("EPS予想が赤字" if perk == "予" else "EPS実績が赤字")
    else:
        r["per"] = c / eps_adj
        r["j_per"] = NG if r["per"] > a.per_high else OK if r["per"] <= a.per_low else MID
    r["perk"] = perk if pd.notna(eps) else ""
    if perk == "実" and pd.notna(eps):
        memo.append("会社予想なし→実績PER")

    op, opk = x.get("fop", np.nan), "営業益予想"
    if pd.isna(op):
        op, opk = x.get("fodp", np.nan), "経常益予想"
    if pd.isna(op):
        op, opk = x.get("op", np.nan), "営業益実績"
    if pd.isna(op):
        op, opk = x.get("odp", np.nan), "経常益実績"
    r["op"] = op / 1e8 if pd.notna(op) else np.nan
    r["j_op"] = UNK if pd.isna(op) else NG if op < 0 else OK
    if pd.notna(op) and opk != "営業益予想":
        memo.append(f"利益は{opk}で判定")

    dv, dvk, dv_d = x.get("fdiv", np.nan), "予", x.get("fdiv_date")
    if pd.isna(dv):
        dv, dvk, dv_d = x.get("div", np.nan), "実", x.get("act_date")
    dv_adj = dv * g_at(G, code, dv_d) if pd.notna(dv) else np.nan
    r["dy"] = dv_adj / c * 100 if pd.notna(dv_adj) else np.nan
    r["j_div"] = UNK if pd.isna(dv) else NG if dv <= 0 else OK
    if dvk == "実" and pd.notna(dv):
        memo.append("配当予想なし（未定）→前期実績")

    # 5) 信用買残（出来高の何日分か）
    mm = mg.get(code)
    if mm is None or pd.isna(mm.get("long_days")):
        r["ld"], r["mr"], r["j_mrg"] = np.nan, np.nan, UNK
        memo.append("信用残データなし")
    else:
        r["ld"], r["mr"] = mm["long_days"], mm.get("margin_ratio")
        r["j_mrg"] = NG if r["ld"] >= a.ld_ng else MID if r["ld"] >= a.ld_warn else OK
        r["md"] = mm["MarginDate"]

    # 6) 直近の決算（前年同期比）＋ 直近の予想修正
    g = gr.get(code)
    rv_ = rv.get(code)
    r["gr"] = g["growth"] * 100 if g is not None else np.nan
    r["grd"] = g["gr_date"] if g is not None else pd.NaT
    r["rvp"] = rv_["rev"] * 100 if rv_ is not None else np.nan
    r["rvd"] = rv_["rev_date"] if rv_ is not None else pd.NaT
    down = rv_ is not None and rv_["rev"] <= a.rev_bad
    if g is None:
        r["j_ern"] = NG if down else UNK
        memo.append("直近決算の前年比が取れない")
    elif g["growth"] <= a.gr_bad or down:
        r["j_ern"] = NG
    elif g["growth"] >= a.gr_good:
        r["j_ern"] = OK
    else:
        r["j_ern"] = MID
    if down:
        memo.append(f"下方修正 {rv_['rev'] * 100:+.1f}%（{rv_['rev_date']:%m/%d}）")

    # 7) トレンド（75日線と、その向き）
    ma = C.rolling(a.ma, min_periods=int(a.ma * 0.9)).mean()
    m0, m1 = ma.loc[last], ma.shift(a.slope_days).loc[last]
    r["dma"] = (c / m0 - 1) * 100 if pd.notna(m0) else np.nan
    r["slope"] = (m0 / m1 - 1) * 100 if pd.notna(m0) and pd.notna(m1) else np.nan
    if pd.isna(m0) or pd.isna(m1):
        r["j_trd"] = UNK
    elif c > m0 and m0 > m1:
        r["j_trd"] = OK
    elif c < m0 and m0 < m1:
        r["j_trd"] = NG
    else:
        r["j_trd"] = MID

    js = [r[k] for k, _ in CHECKS]
    r["n_ok"] = sum(v == OK for v in js)
    r["n_ng"] = sum(v == NG for v in js)
    buy_mid = [k for k in BUY_SIDE if r[k] != OK]
    ng_names = [n for k, n in CHECKS if r[k] == NG]
    if r["n_ng"] == 0 and not buy_mid and r["j_mrg"] in (OK, MID):
        r["kb"] = "★全クリア"
    elif r["n_ng"] == 0 and len(buy_mid) == 1 and r["j_mrg"] in (OK, MID):
        r["kb"] = "あと1つ"
        memo.insert(0, f"あと「{dict(CHECKS)[buy_mid[0]]}」だけ")
    elif r["n_ng"] == 0:
        r["kb"] = "様子見"
    else:
        r["kb"] = "買わない"
        memo.insert(0, "❌ " + "・".join(ng_names))
    r["memo"] = " ／ ".join(memo)
    return r


# ---------------------------------------------------------------------------
COLS = [["kb", "区分", "l"], ["code", "コード", "l"], ["name", "銘柄", "l"],
        ["j_pos", "月足", "l"], ["j_per", "PER", "l"], ["j_op", "営業益", "l"], ["j_div", "配当", "l"],
        ["j_mrg", "信用", "l"], ["j_ern", "決算", "l"], ["j_trd", "トレ", "l"],
        ["n_ok", "✅数", "", 0], ["n_ng", "❌数", "", 0],
        ["last", "終値", "", 1], ["pos", "月足位置%", "", 0], ["per", "PER(倍)", "", 1], ["perk", "予/実", "l"],
        ["dy", "配当利回り%", "", 2], ["gr", "決算前年比%", "", 1, 1], ["rvp", "直近修正%", "", 1, 1],
        ["ld", "買残(出来高日数)", "", 1], ["mr", "信用倍率", "", 1], ["dma", "75日線から%", "", 1, 1],
        ["sec", "業種", "l"], ["memo", "メモ", "l"]]
KB_ORDER = {"★全クリア": 0, "あと1つ": 1, "様子見": 2, "買わない": 3}


def rules_text(a):
    return (f"❌買わない：月足高値圏（過去{a.months}か月レンジの位置{a.pos_high:.0%}以上）／高PER（{a.per_high:g}倍超・赤字）／"
            f"営業赤字（予想）／無配（予想）／信用買残が出来高{a.ld_ng:g}日分以上／"
            f"直近悪決算（前年同期比{a.gr_bad:+.0%}以下 or 直近{a.rev_days}日の下方修正）／下落トレンド（{a.ma}日線の下＆下向き）。"
            f"✅買う＝その逆：位置{a.pos_low:.0%}以下・PER{a.per_low:g}倍以下・配当あり・前年同期比{a.gr_good:+.0%}以上・"
            f"{a.ma}日線の上＆上向き（信用買残{a.ld_warn:g}〜{a.ld_ng:g}日分は△＝注意）。")


def main():
    ap = argparse.ArgumentParser(description="ふみ式（買わない銘柄の逆）スクリーナー：日経225")
    today = pd.Timestamp.today().normalize()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--cache", default=os.environ.get("JQ_CACHE_DIR", str(HERE / "jq_cache")))
    ap.add_argument("--universe", default=str(HERE / "nikkei225.csv"))
    ap.add_argument("--json", default=str(HERE / "fumi" / "fumi_data.json"))
    ap.add_argument("--out", default=str(HERE / "out_fumi"))
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--refresh", type=int, default=5, help="直近何営業日分を毎回取り直すか")
    ap.add_argument("--months", type=int, default=60, help="月足の高値圏・安値圏を見る期間（か月）")
    ap.add_argument("--pos-high", type=float, default=0.80, help="これ以上＝高値圏（❌）")
    ap.add_argument("--pos-low", type=float, default=0.40, help="これ以下＝安値圏（✅）")
    ap.add_argument("--per-high", type=float, default=20.0, help="これ超＝高PER（❌）")
    ap.add_argument("--per-low", type=float, default=15.0, help="これ以下＝低PER（✅）")
    ap.add_argument("--ld-ng", type=float, default=5.0, help="信用買残がN日分以上で❌")
    ap.add_argument("--ld-warn", type=float, default=3.0, help="信用買残がN日分以上で△")
    ap.add_argument("--gr-good", type=float, default=0.10, help="前年同期比これ以上で好業績（✅）")
    ap.add_argument("--gr-bad", type=float, default=-0.10, help="前年同期比これ以下で悪決算（❌）")
    ap.add_argument("--rev-bad", type=float, default=-0.01, help="予想修正がこれ以下なら下方修正（❌）")
    ap.add_argument("--rev-days", type=int, default=90, help="何日以内の予想修正を見るか")
    ap.add_argument("--gr-days", type=int, default=130, help="何日以内の決算を「直近」とみなすか")
    ap.add_argument("--ma", type=int, default=75, help="トレンド判定の移動平均（日）")
    ap.add_argument("--slope-days", type=int, default=20, help="移動平均の向きを何営業日前と比べるか")
    ap.add_argument("--fins-days", type=int, default=560, help="決算データを何日さかのぼるか")
    a = ap.parse_args()

    uni = pd.read_csv(a.universe, dtype=str)
    uni["code"] = uni["code"].str.strip()
    if a.demo:
        client = fins_client = DemoClient()
        cache = Path(a.cache) / "_demo_fumi"
        weekdays = client.all_weekdays
        uni = pd.DataFrame({"code": [c[:4] for c in client.codes[:225]], "name": ""})
        a.months = 36
        print("*** デモモード（合成データ）: 結果に意味はありません。動作確認用です ***")
    else:
        key = base._clean_key(a.api_key) or base._clean_key(os.environ.get("JQUANTS_API_KEY"))
        if not key or base._key_problem(key):
            key = base.get_api_key(a.api_key)  # Macなら保存済みキー or 入力
        client = base.JQClient(key)
        fins_client = base.JQClient(key, min_interval=1.1)
        cache = Path(a.cache)
        weekdays = list(pd.bdate_range(today - pd.DateOffset(months=a.months + 2), today))
    uni["jq"] = uni["code"] + "0"
    keep = set(uni["jq"])

    # ---- 日足（5年＋α。初回だけ時間がかかる） ----
    bars = load_cached(client, cache, "bars", base.EP_BARS, weekdays, base.BAR_COLS, "日足", a.refresh, keep)
    if bars.empty:
        sys.exit("日足が取れなかったよ")
    p = base.build_panels(bars)
    td = p["C"].index
    last = td[-1]
    print(f"[日足] {td[0]:%Y-%m-%d}〜{last:%Y-%m-%d}  {len(td)}営業日 × {p['C'].shape[1]}銘柄")

    # ---- 銘柄一覧（業種・貸借区分） ----
    master = base.fetch_by_date(client, cache, "master", base.EP_MASTER, [last], base.MASTER_COLS, "銘柄一覧",
                                refresh_last=1)
    master["Code"] = master["Code"].astype(str)
    master = master.drop_duplicates("Code", keep="last").set_index("Code")

    # ---- 信用残（直近の数日。日次配信になってるので最新を使う） ----
    mdays = [d for d in weekdays if d <= last][-8:]
    margin = load_cached(client, cache, "margin", base.EP_MARGIN, mdays, base.MARGIN_COLS, "信用残", 3, keep)
    mg = {}
    if len(margin):
        m = base.prepare_margin(margin, p, SimpleNamespace(margin_lag=3),
                                master["Mrgn"] if "Mrgn" in master.columns else pd.Series(dtype=object))
        m = m[m["known"] <= last].sort_values("MarginDate").drop_duplicates("Code", keep="last")
        mg = {r["Code"]: r for r in m.to_dict("records")}

    # ---- 決算（EPS・配当・予想も含めて取得） ----
    fdays = [d for d in weekdays if d >= today - pd.Timedelta(days=a.fins_days)]
    fins = load_cached(fins_client, cache, "fins_ext", pead.EP_FINS, fdays, FINS_EXT_COLS, "決算", a.refresh, keep)
    if fins.empty:
        sys.exit("決算データが取れなかったよ")
    fins["Code"] = fins["Code"].astype(str)
    fc = {r["Code"]: r for r in latest_forecast(fins).to_dict("records")}
    pf = pead.prep_fins(fins, td)
    grt = pead.calc_growth(pf)
    grt = grt[grt["known"] >= last - pd.Timedelta(days=a.gr_days)].sort_values("known").drop_duplicates("Code", keep="last")
    gr = {r["Code"]: r for r in grt.to_dict("records")}
    rvt = pead.calc_revisions(pf)
    rvt = rvt[(rvt["known"] <= last) & (rvt["known"] >= last - pd.Timedelta(days=a.rev_days))]
    rvt = rvt.sort_values("known").drop_duplicates("Code", keep="last")
    rv = {r["Code"]: r for r in rvt.to_dict("records")}

    # ---- 判定 ----
    rows = []
    for u in uni.itertuples():
        if u.jq not in p["C"].columns:
            print(f"  {u.code} {u.name}: 日足が無いのでスキップ")
            continue
        r = judge(a, u.jq, last, p, fc, gr, rv, mg)
        if r is None:
            print(f"  {u.code} {u.name}: {last:%Y-%m-%d} の終値が無いのでスキップ")
            continue
        r["code"] = u.code
        r["name"] = u.name or str(master["CoName"].get(u.jq, "")) if "CoName" in master.columns else u.name
        r["sec"] = str(master["S33Nm"].get(u.jq, "")) if "S33Nm" in master.columns else ""
        rows.append(r)
    df = pd.DataFrame(rows)
    df["_o"] = df["kb"].map(KB_ORDER)
    df = df.sort_values(["_o", "n_ng", "n_ok", "per"], ascending=[True, True, False, True]).drop(columns="_o")

    # ---- 出力 ----
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cnt = df["kb"].value_counts().to_dict()
    ng_cnt = {n: int((df[k] == NG).sum()) for k, n in CHECKS}
    summary = (f"★全クリア {cnt.get('★全クリア', 0)}件 ／ あと1つ {cnt.get('あと1つ', 0)}件 ／ 様子見 {cnt.get('様子見', 0)}件 ／ "
               f"買わない {cnt.get('買わない', 0)}件（❌の内訳：" + "・".join(f"{n}{v}" for n, v in ng_cnt.items()) + "）")
    print("\n=== ふみ式 ===\n" + summary)
    for r in df[df["kb"].isin(["★全クリア", "あと1つ"])].itertuples():
        print(f"  {r.kb:6s} {r.code} {r.name}  PER{r.per:.1f}  利回り{r.dy:.2f}%  月足位置{r.pos:.0f}%  {r.memo}")

    def js_row(r):
        d = {}
        for k, *_ in COLS:
            v = r.get(k)
            if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool):
                d[k] = _f(v, 2)
            else:
                d[k] = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
        return d

    recs = df.to_dict("records")
    cand = [js_row(r) for r in recs if r["kb"] in ("★全クリア", "あと1つ")]
    allr = [js_row(r) for r in recs]
    rules = rules_text(a)
    md = max((v["MarginDate"] for v in mg.values()), default=None)
    data = dict(
        date=last.strftime("%Y-%m-%d"), generated=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), demo=bool(a.demo),
        summary=summary, n_clear=int(cnt.get("★全クリア", 0)), n_one=int(cnt.get("あと1つ", 0)),
        margin_date=md.strftime("%Y-%m-%d") if md is not None else "",
        lists=[
            dict(id="fumi", title="🦔 ふみ式候補", kind="fumi", n=len(cand), rows=cand, cols=COLS,
                 desc=f"{summary}。★全クリア＝❌が1つも無く、月足・PER・配当・決算・トレンドが全部✅。"
                      f"あと1つ＝❌なしで✅が1つだけ足りない（メモに書いてあるよ）。" + rules),
            dict(id="fumiall", title="🦔 ふみ式 全225", kind="fumi", n=len(allr), rows=allr, cols=COLS,
                 desc="225銘柄ぜんぶの判定。列の見出しをタップで並べ替えできるよ（❌数の少ない順など）。？＝データ不足で判定できず。" + rules),
        ],
    )
    jp = Path(a.json)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    csv = df[[k for k, *_ in COLS]].round(2).rename(columns={k: n for k, n, *_ in COLS})
    csv.to_csv(out / "fumi_all.csv", index=False, encoding="utf-8-sig")
    try:
        import jq_f7_screener as scr
        show = csv.copy()
        scr.to_html("ふみ式スクリーナー（日経225）", [
            ("h1", "🦔 ふみ式スクリーナー（日経225）"),
            ("sub", f"データ日付 {data['date']} ／ 作成 {data['generated']} ／ 信用残 {data['margin_date']}"
                    + (" ／ デモデータ（意味なし）" if a.demo else "")),
            ("note", summary), ("note", rules),
            ("h2", "★全クリア ＆ あと1つ"), ("table", show[show["区分"].isin(["★全クリア", "あと1つ"])]),
            ("h2", "225銘柄ぜんぶ"), ("table", show),
            ("warn", "検証用のツールで、売買の推奨ではありません。会社予想・信用残は開示時点のデータで、"
                     "最終判断は決算短信やチャートを自分で確認してね。"),
        ], out / "fumi_screener.html")
    except Exception as e:  # HTMLはおまけ。失敗してもJSONは出す
        print(f"（単体HTMLは作れなかった: {e}）")
    print(f"\nJSON: {jp}\nHTML: {out / 'fumi_screener.html'}\nCSV : {out / 'fumi_all.csv'}")


if __name__ == "__main__":
    main()
