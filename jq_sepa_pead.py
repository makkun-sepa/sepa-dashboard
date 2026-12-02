#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SEPAブレイク × 決算（上方修正・好決算） × 信用残フィルター

「決算が良くて上方修正した銘柄」が「SEPAブレイク」して、「信用残の危険サインがない」ときだけ買ったら？
を、ずる（未来のデータ）なしで検証する。

前提
  同じフォルダに jq_sepa_margin_study_v2.py があること（日足・信用残のキャッシュもそのまま使う）

使い方（デスクトップで）
  python3 jq_sepa_pead.py --demo      # 合成データで動作確認（数秒）
  caffeinate -i python3 jq_sepa_pead.py   # 本番。初回は決算データ取得で50分くらい（以後はキャッシュ）

判定ルール（すべて「その日の夜までに公表済み」の情報だけで判定し、翌日寄り付きで買う）
  上方修正 ：会社の通期予想（営業利益。無ければ経常→純利益）が、同じ年度の前回予想より +1%以上
             （直近90日以内の“最新の”予想変更が上方修正であること。後で下方修正されたら無効）
  好決算   ：直近の決算短信で、累計の営業利益（無ければ経常→純利益）が前年同期比 +20%以上
  信用残の危険サイン：信用売残が多い（貸借銘柄）or 信用買残が4週で急増
             （各ブレイク時点で『過去1年のイベントの中で上位20%』＝常に過去だけで判定）

注意：検証用のコードであり、売買の推奨ではありません。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import jq_sepa_margin_study_v2 as base
except ImportError:
    sys.exit("同じフォルダに jq_sepa_margin_study_v2.py が必要です（デスクトップに置いてね）")

EP_FINS = "/v2/fins/summary"
FINS_COLS = ["DiscDate", "DiscTime", "Code", "DiscNo", "DocType", "CurPerType", "CurPerEn", "CurFYEn",
             "NxtFYEn", "OP", "OdP", "NP", "FOP", "FOdP", "FNP", "NxFOP", "NxFOdP", "NxFNp"]
NUM_COLS = ["OP", "OdP", "NP", "FOP", "FOdP", "FNP", "NxFOP", "NxFOdP", "NxFNp"]


# ---------------------------------------------------------------------------
# デモ用：決算データも返す合成クライアント
# ---------------------------------------------------------------------------
class DemoClient(base.FakeClient):
    def __init__(self):
        super().__init__()
        rng = np.random.default_rng(11)
        tds = self.trading_days
        self.fins: dict[str, list] = {}

        def put(d, rec):
            full = {c: "" for c in FINS_COLS}
            full.update(rec)
            self.fins.setdefault(d, []).append(full)

        for j, c in enumerate(self.codes):
            base_op = rng.uniform(1e9, 5e10)
            g = rng.normal(0.08, 0.2)
            k = 0
            for t in range(5 + (j % 60), len(tds), 63):
                q, fy = k % 4, k // 4
                fyend = pd.Timestamp(f"{2023 + fy}-03-31")
                perend = fyend - pd.DateOffset(months=3 * (3 - q))
                level = base_op * (1 + g) ** fy
                d = tds[t].strftime("%Y-%m-%d")
                rec = dict(DiscDate=d, DiscTime="15:30:00", Code=c, DiscNo=f"{d.replace('-', '')}{j:05d}0",
                           CurPerType="FY" if q == 3 else f"{q + 1}Q",
                           CurPerEn=perend.strftime("%Y-%m-%d"), CurFYEn=fyend.strftime("%Y-%m-%d"),
                           OP=str(level * (q + 1) / 4 * rng.normal(1, 0.1)))
                if q == 3:
                    rec.update(DocType="FYFinancialStatements_Consolidated_JP",
                               NxtFYEn=(fyend + pd.DateOffset(years=1)).strftime("%Y-%m-%d"),
                               NxFOP=str(level * (1 + g) * rng.normal(1, 0.05)))
                else:
                    rec.update(DocType=f"{q + 1}QFinancialStatements_Consolidated_JP",
                               FOP=str(level * rng.normal(1, 0.08)))
                put(d, rec)
                if rng.random() < 0.25 and t + 20 < len(tds):
                    d2 = tds[t + 20].strftime("%Y-%m-%d")
                    put(d2, dict(DiscDate=d2, DiscTime="15:00:00", Code=c, DiscNo=f"{d2.replace('-', '')}{j:05d}1",
                                 DocType="EarnForecastRevision", CurFYEn=fyend.strftime("%Y-%m-%d"),
                                 FOP=str(level * rng.normal(1.08, 0.08))))
                k += 1

    def get_all(self, path, params):
        if path == EP_FINS:
            return self.fins.get(pd.Timestamp(params["date"]).strftime("%Y-%m-%d"), [])
        return super().get_all(path, params)


# ---------------------------------------------------------------------------
# 決算データの加工
# ---------------------------------------------------------------------------
def prep_fins(f: pd.DataFrame, td: pd.DatetimeIndex) -> pd.DataFrame:
    f = f.reindex(columns=FINS_COLS).copy()
    for c in NUM_COLS:
        f[c] = pd.to_numeric(f[c], errors="coerce")
    for c in ["DiscDate", "CurPerEn", "CurFYEn", "NxtFYEn"]:
        f[c] = pd.to_datetime(f[c], errors="coerce")
    f = f.dropna(subset=["DiscDate", "Code"])
    f["Code"] = f["Code"].astype(str)
    f["DiscNo"] = f["DiscNo"].astype(str)
    f["DocType"] = f["DocType"].astype(str)
    pos = td.searchsorted(f["DiscDate"].values)  # 公表日（休日なら次の営業日）＝その日の夜に判明
    ok = pos < len(td)
    f = f.loc[ok].copy()
    f["known"] = td[pos[ok]]
    return f.sort_values(["Code", "DiscDate", "DiscTime", "DiscNo"]).reset_index(drop=True)


def _change(new: np.ndarray, prev: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(prev > 0, new / prev - 1,
                     np.where(new > prev, 1.0, np.where(new < prev, -1.0, 0.0)))  # 赤字→黒字は+100%扱い
    return np.where(np.isnan(new) | np.isnan(prev), np.nan, r)


def _pick(df: pd.DataFrame, cols: list[str], pcols: list[str]) -> np.ndarray:
    """営業利益→経常利益→純利益の優先順で、前回と比べられる指標の変化率"""
    out = np.full(len(df), np.nan)
    for c, pc in reversed(list(zip(cols, pcols))):  # 後で上書き＝先頭（営業利益）が優先
        r = _change(df[c].values.astype(float), df[pc].values.astype(float))
        out = np.where(np.isnan(r), out, r)
    return out


def calc_revisions(f: pd.DataFrame) -> pd.DataFrame:
    dt = f["DocType"]
    usable = (dt.str.contains("FinancialStatements") | dt.eq("EarnForecastRevision")) & ~dt.str.contains("REIT")
    is_fy = dt.str.startswith("FYFinancialStatements")
    a = f[usable & ~is_fy][["Code", "known", "DiscDate", "DiscNo", "CurFYEn", "FOP", "FOdP", "FNP"]]
    a.columns = ["Code", "known", "DiscDate", "DiscNo", "E", "op", "odp", "np_"]
    b = f[usable & is_fy][["Code", "known", "DiscDate", "DiscNo", "NxtFYEn", "NxFOP", "NxFOdP", "NxFNp"]]
    b.columns = a.columns
    g = pd.concat([a, b], ignore_index=True).dropna(subset=["E"])
    g = g[g[["op", "odp", "np_"]].notna().any(axis=1)]
    # 同じ日に複数出たら最後のもの＝その日の最終的な予想
    g = g.sort_values(["Code", "E", "DiscDate", "DiscNo"]).drop_duplicates(["Code", "E", "DiscDate"], keep="last")
    grp = g.groupby(["Code", "E"])
    for c in ["op", "odp", "np_"]:
        g["p_" + c] = grp[c].shift(1)
    g["rev"] = _pick(g, ["op", "odp", "np_"], ["p_op", "p_odp", "p_np_"])
    # 予想据え置き（決算短信で前回と同じ予想を載せただけ）は「変更」に数えない
    #   → 数えると、上方修正の後の決算で“据え置き”が最新扱いになって修正が消えてしまう
    g = g.dropna(subset=["rev"])
    g = g[g["rev"].abs() >= 0.001]
    # 同じ日に別年度の変更もあれば、変化の大きいほうを採用
    g = g.assign(absrev=g["rev"].abs()).sort_values("absrev").drop_duplicates(["Code", "known"], keep="last")
    return g[["Code", "known", "DiscDate", "rev"]].rename(columns={"DiscDate": "rev_date"})


def calc_growth(f: pd.DataFrame) -> pd.DataFrame:
    dt = f["DocType"]
    st = f[dt.str.contains("FinancialStatements") & ~dt.str.contains("REIT")].dropna(subset=["CurPerEn"]).copy()
    st["ym"] = st["CurPerEn"].dt.to_period("M")
    st = st.sort_values(["DiscDate", "DiscNo"]).drop_duplicates(["Code", "CurPerType", "ym"], keep="last")
    prev = st[["Code", "CurPerType", "ym", "OP", "OdP", "NP"]].copy()
    prev["ym"] = prev["ym"] + 12
    m = st.merge(prev, on=["Code", "CurPerType", "ym"], how="left", suffixes=("", "_p"))
    m["growth"] = _pick(m, ["OP", "OdP", "NP"], ["OP_p", "OdP_p", "NP_p"])
    m = m.dropna(subset=["growth"]).sort_values("known").drop_duplicates(["Code", "known"], keep="last")
    return m[["Code", "known", "DiscDate", "growth"]].rename(columns={"DiscDate": "gr_date"})


def attach_asof(ev: pd.DataFrame, tbl: pd.DataFrame, tol_days: int, key: str) -> pd.DataFrame:
    t = tbl.sort_values("known").rename(columns={"known": key})
    out = pd.merge_asof(ev.sort_values("Date"), t, left_on="Date", right_on=key, by="Code",
                        direction="backward", tolerance=pd.Timedelta(days=tol_days))
    return out


# ---------------------------------------------------------------------------
# 信用残の危険サイン（ローリング・過去だけで判定）
# ---------------------------------------------------------------------------
def rolling_pct(df, col, mask, window_days, min_n):
    out = pd.Series(np.nan, index=df.index)
    sub = df.loc[mask & df[col].notna(), ["Date", col]].sort_values("Date")
    d = sub["Date"].values.astype("datetime64[D]")
    v = sub[col].values.astype(float)
    res = np.full(len(v), np.nan)
    for i in range(len(v)):
        lo = np.searchsorted(d, d[i] - np.timedelta64(window_days, "D"), side="left")
        hi = np.searchsorted(d, d[i], side="left")  # 同じ日・未来は見ない
        if hi - lo >= min_n:
            res[i] = (v[lo:hi] < v[i]).mean()
    out.loc[sub.index] = res
    return out


def margin_danger(ev, hi, window_days, min_n):
    lend = pd.to_numeric(ev.get("IssType"), errors="coerce") == 2
    ps = rolling_pct(ev, "short_days", lend, window_days, min_n)
    pc = rolling_pct(ev, "long_chg_4w", pd.Series(True, index=ev.index), window_days, min_n)
    return (lend & (ps >= hi)) | (pc >= hi)


# ---------------------------------------------------------------------------
# 集計
# ---------------------------------------------------------------------------
def stats(d, hz):
    ex, r, tr = d[f"ex{hz}"].dropna(), d[f"ret{hz}"].dropna(), d["trade"].dropna()
    pos, neg = tr[tr > 0].sum(), -tr[tr < 0].sum()
    return {
        "n": len(ex),
        f"超過{hz}日_平均%": ex.mean() * 100 if len(ex) else np.nan,
        f"超過{hz}日_中央%": ex.median() * 100 if len(ex) else np.nan,
        f"勝率{hz}日%": (r > 0).mean() * 100 if len(r) else np.nan,
        "t値(参考)": ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex))) if len(ex) > 2 else np.nan,
        "トレード平均%": tr.mean() * 100 if len(tr) else np.nan,
        "トレード勝率%": (tr > 0).mean() * 100 if len(tr) else np.nan,
        "PF": pos / neg if neg > 0 else np.nan,
    }


def make_table(sets: dict, periods: dict, hz: int) -> pd.DataFrame:
    rows = []
    for pname, (lo, hi_) in periods.items():
        for sname, d in sets.items():
            dd = d[(d["Date"] >= lo) & (d["Date"] < hi_)]
            s = stats(dd, hz)
            s["期間"], s["シナリオ"] = pname, sname
            rows.append(s)
    t = pd.DataFrame(rows).set_index(["期間", "シナリオ"])
    t["n"] = t["n"].astype(int)
    return t


def cooldown_arrays(I, J, cd):
    order = np.lexsort((I, J))
    I, J = I[order], J[order]
    keep = np.zeros(len(I), dtype=bool)
    last_j, last_i = -1, -10 ** 9
    for k in range(len(I)):
        if J[k] != last_j:
            last_j, last_i = J[k], -10 ** 9
        if I[k] - last_i > cd:
            keep[k] = True
            last_i = I[k]
    return I[keep], J[keep]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="SEPAブレイク × 決算 × 信用残")
    today = pd.Timestamp.today().normalize()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--cache", default="./jq_cache")
    ap.add_argument("--out", default="./out_sepa_pead")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    # 決算の条件
    ap.add_argument("--rev-min", type=float, default=0.01, help="上方修正とみなす予想の引き上げ幅（0.01=+1%）")
    ap.add_argument("--growth-min", type=float, default=0.20, help="好決算とみなす累計営業益の前年同期比")
    ap.add_argument("--lookback-days", type=int, default=90, help="何日前までの決算・修正を有効とするか")
    # ブレイク条件（v2と同じ）
    ap.add_argument("--rs-min", type=float, default=0.70)
    ap.add_argument("--breakout-lookback", type=int, default=50)
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--min-turnover", type=float, default=5.0)
    ap.add_argument("--cooldown", type=int, default=20)
    # 評価
    ap.add_argument("--main-horizon", type=int, default=20)
    ap.add_argument("--stop", type=float, default=0.08)
    ap.add_argument("--max-hold", type=int, default=20)
    ap.add_argument("--cost", type=float, default=0.002)
    ap.add_argument("--margin-lag", type=int, default=3)
    ap.add_argument("--danger-hi", type=float, default=0.80)
    ap.add_argument("--window-days", type=int, default=365)
    ap.add_argument("--min-n", type=int, default=150)
    ap.add_argument("--oos-start", default="2023-01-01")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    hz = args.main_horizon

    if args.demo:
        client = fins_client = DemoClient()
        cache = Path(args.cache) / "_demo_pead"
        weekdays = client.all_weekdays
        args.min_turnover = 0.0
        print("*** デモモード（合成データ）: 結果に意味はありません。動作確認用です ***")
    else:
        key = base.get_api_key(args.api_key)
        client = base.JQClient(key)
        fins_client = base.JQClient(key, min_interval=1.1)  # 財務情報APIは60回/分の別枠
        cache = Path(args.cache)
        start = pd.Timestamp(args.start) if args.start else today - pd.DateOffset(years=10) + pd.Timedelta(days=14)
        end = pd.Timestamp(args.end) if args.end else today - pd.Timedelta(days=1)
        weekdays = list(pd.bdate_range(start, end))

    # 1) 日足・銘柄一覧・信用残（v2のキャッシュを再利用）
    bars = base.fetch_by_date(client, cache, "bars", base.EP_BARS, weekdays, base.BAR_COLS, "日足")
    p = base.build_panels(bars)
    td = p["C"].index
    qdates = list(pd.Series(td).groupby(pd.Series(td).dt.to_period("Q")).first())
    master = base.fetch_by_date(client, cache, "master", base.EP_MASTER, qdates, base.MASTER_COLS, "銘柄一覧")
    master["Code"] = master["Code"].astype(str)
    master = master.sort_values("Date").drop_duplicates("Code", keep="last")
    stock_cols = pd.Index(master.loc[master["ProdCat"].astype(str) == "011", "Code"])
    master_mrgn = master.set_index("Code")["Mrgn"]
    wk = pd.Series(td)
    week_ends = list(wk.groupby(wk.dt.to_period("W-SUN")).max())
    margin = base.fetch_by_date(client, cache, "margin", base.EP_MARGIN, week_ends, base.MARGIN_COLS, "信用残")
    m = base.prepare_margin(margin, p, args, master_mrgn)

    # 2) 決算データ
    fins = base.fetch_by_date(fins_client, cache, "fins", EP_FINS, weekdays, FINS_COLS, "決算")
    f = prep_fins(fins, td)
    rv = calc_revisions(f)
    gr = calc_growth(f)
    print(f"[決算] 開示 {len(f)}件 → 予想変更 {len(rv)}件（うち上方修正 {(rv['rev'] >= args.rev_min).sum()}件）"
          f" / 前年比を計算できた決算 {len(gr)}件（うち+{args.growth_min:.0%}以上 {(gr['growth'] >= args.growth_min).sum()}件）")

    # 3) SEPAブレイク
    signal, universe = base.compute_signals(p, args, stock_cols)
    I, J = base.extract_events(signal, args.cooldown)
    horizons = sorted({5, 10, 20, 40, hz})
    ev = base.forward_returns(p, universe, I, J, horizons, args)
    ev = base.attach_margin(ev, m)
    ev = attach_asof(ev, rv, args.lookback_days, "rev_known")
    ev = attach_asof(ev, gr, args.lookback_days, "gr_known")
    ev = ev.sort_values(["Date", "Code"]).reset_index(drop=True)
    ev["上方修正"] = ev["rev"] >= args.rev_min
    ev["好決算"] = ev["growth"] >= args.growth_min
    ev["信用危険"] = margin_danger(ev, args.danger_hi, args.window_days, args.min_n)
    print(f"[ブレイク] {len(ev)}件（上方修正あり {int(ev['上方修正'].sum())} / 好決算 {int(ev['好決算'].sum())} / "
          f"両方 {int((ev['上方修正'] & ev['好決算']).sum())}）")

    # 4) 比較用：上方修正の翌日に買うだけ（ブレイク関係なし）
    up = rv[rv["rev"] >= args.rev_min]
    pi = td.get_indexer(up["known"])
    pj = p["C"].columns.get_indexer(up["Code"])
    ok = (pi >= 0) & (pj >= 0)
    pi, pj = pi[ok], pj[ok]
    inu = universe.values[pi, pj]
    pi, pj = cooldown_arrays(pi[inu], pj[inu], args.cooldown)
    pe = base.forward_returns(p, universe, pi, pj, horizons, args)
    pe = base.attach_margin(pe, m)
    pe = attach_asof(pe, gr, args.lookback_days, "gr_known")
    pe = pe.sort_values(["Date", "Code"]).reset_index(drop=True)
    pe["好決算"] = pe["growth"] >= args.growth_min
    pe["信用危険"] = margin_danger(pe, args.danger_hi, args.window_days, args.min_n)
    print(f"[上方修正だけ] {len(pe)}件")

    # 5) 評価期間（信用残のローリング判定が使えるようになってから）
    t0 = max(ev["Date"].min(), pe["Date"].min()) + pd.Timedelta(days=args.window_days)
    oos = pd.Timestamp(args.oos_start)
    far = pd.Timestamp("2100-01-01")
    split = max(oos, t0)
    periods = {"IS": (t0, split), "OOS": (split, far), "全期間": (t0, far)}

    A = ev
    sets = {
        "A SEPAブレイク全部": A,
        "B ＋上方修正": A[A["上方修正"]],
        "C ＋好決算": A[A["好決算"]],
        "D ＋上方修正＋好決算": A[A["上方修正"] & A["好決算"]],
        "E ＋上方修正＋好決算＋信用OK ★本命": A[A["上方修正"] & A["好決算"] & ~A["信用危険"]],
        "F ＋上方修正＋信用OK": A[A["上方修正"] & ~A["信用危険"]],
        "G ＋信用OK（前回のD）": A[~A["信用危険"]],
        "P 上方修正の翌日に買うだけ": pe,
        "Q 上方修正＋好決算の翌日に買うだけ": pe[pe["好決算"]],
        "R Q＋信用OK": pe[pe["好決算"] & ~pe["信用危険"]],
    }
    t = make_table(sets, periods, hz)

    L = ["=" * 110, "SEPAブレイク × 決算（上方修正・好決算） × 信用残",
         f"上方修正: 通期予想 +{args.rev_min:.0%}以上の引き上げ（直近{args.lookback_days}日の最新の変更）  "
         f"好決算: 累計営業益 前年同期比 +{args.growth_min:.0%}以上（直近{args.lookback_days}日の決算）",
         f"評価: シグナル翌日寄りで買い、{hz}日後の超過リターン（市場平均との差）＋ −{args.stop:.0%}損切りの簡易トレード",
         f"評価期間: {t0:%Y-%m-%d}〜（信用残の判定に過去{args.window_days}日分が必要なため）  IS=〜{oos:%Y-%m-%d}前 / OOS={oos:%Y-%m-%d}〜",
         "=" * 110, "", t.round(2).to_string()]

    # 本命の年別・タイミング別
    E = sets["E ＋上方修正＋好決算＋信用OK ★本命"]
    E = E[E["Date"] >= t0]
    A2 = A[A["Date"] >= t0]
    rows = []
    for y in sorted(A2["Date"].dt.year.unique()):
        a, e = stats(A2[A2["Date"].dt.year == y], hz), stats(E[E["Date"].dt.year == y], hz)
        rows.append({"年": y, "A件数": a["n"], "A超過%": a[f"超過{hz}日_平均%"], "A_PF": a["PF"],
                     "E件数": e["n"], "E超過%": e[f"超過{hz}日_平均%"], "E_PF": e["PF"]})
    ty = pd.DataFrame(rows).set_index("年")
    ty["E-A"] = ty["E超過%"] - ty["A超過%"]
    L += ["", "-" * 110, "■ 年別：A（ブレイク全部） vs E（★本命）", "", ty.round(2).to_string(),
          f"\n  E-A がプラスだった年: {int((ty['E-A'] > 0).sum())} / {int(ty['E-A'].notna().sum())}年"]

    if len(E):
        days = (E["Date"] - E["rev_date"]).dt.days
        bins = pd.cut(days, [-1, 7, 30, 10 ** 4], labels=["修正から0〜7日", "8〜30日", "31日〜"])
        tb = pd.DataFrame([dict(stats(E[bins == b], hz), タイミング=b) for b in bins.cat.categories]).set_index("タイミング")
        tb["n"] = tb["n"].astype(int)
        L += ["", "-" * 110, "■ ★本命のタイミング別：上方修正から何日後のブレイクか", "", tb.round(2).to_string()]

    L += ["", "※ 件数(n)が少ないシナリオは数字がブレやすい。nが100未満なら参考程度に",
          "※ t値は保有期間の重なりで甘め。IS・OOSでそろって良いかを重視してね"]
    text = "\n".join(L)
    (out_dir / "report.txt").write_text(text, encoding="utf-8")
    t.to_csv(out_dir / "summary.csv", encoding="utf-8-sig")
    keep_cols = ["Date", "Code", "entry", f"ret{hz}", f"ex{hz}", "trade", "hold", "rev", "rev_date", "growth",
                 "gr_date", "short_days", "long_chg_4w", "信用危険"]
    E2 = E.merge(master[["Code", "CoName", "S33Nm"]], on="Code", how="left")
    E2[[c for c in ["CoName", "S33Nm"] + keep_cols if c in E2.columns]].to_csv(
        out_dir / "events_star.csv", index=False, encoding="utf-8-sig")
    print("\n" + text)
    print(f"\n出力: {out_dir.resolve()}  (report.txt / summary.csv / events_star.csv＝★本命の全イベント一覧)")


if __name__ == "__main__":
    main()
