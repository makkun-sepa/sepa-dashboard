#!/usr/bin/env python3
"""
SEPAデイリーダッシュボード（日経225）
=====================================
毎日1回動かすと、225銘柄をスクリーニングしてチャート付きのHTMLを作る。

  python3 sepa_dashboard.py              # → sepa_dashboard.html を作ってブラウザで開く
  python3 sepa_dashboard.py --no-open    # 開かない（自動実行用）

データの取得元:
  環境変数 JQUANTS_API_KEY があれば J-Quants API V2（JPX公式・調整後株価）を使う。
  なければ yfinance（Yahoo Finance）を使う。
  ※APIキーはファイルに書かず、環境変数（GitHubならSecrets）で渡すこと。

リスト（タブ）:
  1. 今日のブレイク        テンプレ7〜8/8 ＋ 60日ぶりの終値高値 ＋ 出来高1.4倍以上
  2. ピボット接近          テンプレ8/8 ＆ 直近の戻り高値まで0〜5%（買いの準備）
  3. VCP候補               テンプレ8/8 ＆ ベース内の押し目がだんだん浅く、最後が10%以内
  4. テンプレ合格          トレンドテンプレート8/8（RSレーティング順）
  5. 浅い押し目            上昇トレンド中に25日乖離−10%以下 or 高値から−15%以下（ただし大暴落は除く）
  6. 売られすぎ（逆張り）  200日線の下で25日乖離−20%以下（短期リバ狙い・上級者向け）
  7. 警戒                  上昇トレンドなのに1日−10%以上 or 25日乖離−20%以下（天井サインのことが多い）
  8. 全銘柄

出力:
  sepa_dashboard.html          最新版（毎回上書き）
  reports/sepa_YYYY-MM-DD.html 日付つきのコピー
  history/YYYY-MM-DD.csv       その日の全銘柄の指標（「新規」判定に使う）
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import sys
import webbrowser

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = "^N225"
CHART_DAYS = 260

# ------------------------------------------------------------------ 銘柄リスト
def load_universe(path: str) -> list[tuple[str, str]]:
    df = pd.read_csv(path, dtype=str)
    return [(r.code.strip(), r.name.strip()) for r in df.itertuples()]


# ------------------------------------------------------------------ データ取得
def _split(raw: pd.DataFrame, tk: str) -> pd.DataFrame | None:
    try:
        df = raw[tk].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
    except KeyError:
        return None
    df = df.rename(columns=str.title).dropna(subset=["Close"])
    if len(df) < 210:
        return None
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df[["Open", "High", "Low", "Close", "Volume"]]


def fetch_all(tickers: list[str], csv_dir: str | None) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if csv_dir:  # テスト用：<ticker>.csv を読む
        for tk in tickers:
            p = os.path.join(csv_dir, f"{tk}.csv")
            if os.path.exists(p):
                d = _split(pd.read_csv(p, index_col=0, parse_dates=True), tk)
                if d is not None:
                    out[tk] = d
        return out
    import yfinance as yf
    print(f"株価をダウンロード中…（{len(tickers)}銘柄、1〜2分かかるよ）", file=sys.stderr)
    for i in range(0, len(tickers), 60):  # 60銘柄ずつ
        chunk = tickers[i:i + 60]
        raw = yf.download(chunk, period="2y", auto_adjust=True, group_by="ticker",
                          threads=True, progress=False)
        for tk in chunk:
            d = _split(raw, tk)
            if d is not None:
                out[tk] = d
    return out


JQ_BASE = "https://api.jquants.com/v2"


def _jq_get(path: str, params: dict, key: str) -> list[dict]:
    """J-Quants V2 を呼ぶ（pagination_key をたどって全件取得、429はリトライ）。"""
    import time
    import requests
    rows, params = [], dict(params)
    while True:
        for attempt in range(5):
            r = requests.get(f"{JQ_BASE}{path}", params=params,
                             headers={"x-api-key": key}, timeout=30)
            if r.status_code == 429:          # 呼びすぎ → 少し待って再挑戦
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        else:
            raise RuntimeError(f"J-Quants: 429が続いた ({path})")
        j = r.json()
        rows += j.get("data", [])
        if not j.get("pagination_key"):
            return rows
        params["pagination_key"] = j["pagination_key"]


def fetch_jquants(codes: list[str], key: str, days: int = 760) -> dict[str, pd.DataFrame]:
    """銘柄ごとに約2年分の調整後OHLCVを取る（Standardプランは毎分120回まで→0.55秒間隔）。"""
    import time
    frm = (dt.date.today() - dt.timedelta(days=days)).strftime("%Y%m%d")
    out: dict[str, pd.DataFrame] = {}
    print(f"J-Quantsから株価を取得中…（{len(codes)}銘柄、2〜3分かかるよ）", file=sys.stderr)
    for i, code in enumerate(codes):
        try:
            rows = _jq_get("/equities/bars/daily", {"code": code, "from": frm}, key)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {code}: {e}", file=sys.stderr)
            rows = []
        if rows:
            df = pd.DataFrame(rows)
            df = df.rename(columns={"AdjO": "Open", "AdjH": "High", "AdjL": "Low",
                                    "AdjC": "Close", "AdjVo": "Volume"})
            df.index = pd.to_datetime(df["Date"])
            df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
            d = _split(df.sort_index(), f"{code}.T")
            if d is not None:
                out[f"{code}.T"] = d
        if (i + 1) % 50 == 0:
            print(f"  …{i + 1}/{len(codes)}", file=sys.stderr)
        time.sleep(0.55)
    return out


def fetch_topix(key: str, days: int = 760) -> pd.DataFrame | None:
    frm = (dt.date.today() - dt.timedelta(days=days)).strftime("%Y%m%d")
    try:
        rows = _jq_get("/indices/bars/daily/topix", {"from": frm}, key)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] TOPIXが取れなかった: {e}", file=sys.stderr)
        return None
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    df.index = pd.to_datetime(df["Date"])
    df = df.rename(columns={"O": "Open", "H": "High", "L": "Low", "C": "Close"})
    return df[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce") \
        .dropna(subset=["Close"]).sort_index()


def fetch_n225_yf() -> pd.DataFrame | None:
    """日経平均はJ-Quantsにないので、yfinanceで取れたら使う（取れなくても止めない）。"""
    try:
        import yfinance as yf
        df = yf.download(BENCH, period="2y", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.title).dropna(subset=["Close"])
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df if len(df) > 210 else None
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 日経平均（yfinance）が取れなかった: {e}", file=sys.stderr)
        return None


# ------------------------------------------------------------------ 指標
def zigzag(close: pd.Series, pct: float):
    th = pct / 100
    pts = []
    t0, v0 = close.index[0], close.iloc[0]
    hi_t, hi, lo_t, lo = t0, v0, t0, v0
    trend = 0
    for t, v in close.items():
        if trend == 0:
            if v > hi: hi_t, hi = t, v
            if v < lo: lo_t, lo = t, v
            if v <= hi * (1 - th):
                pts.append((hi_t, hi, "H")); trend = -1; lo_t, lo = t, v
            elif v >= lo * (1 + th):
                pts.append((lo_t, lo, "L")); trend = 1; hi_t, hi = t, v
        elif trend == 1:
            if v > hi: hi_t, hi = t, v
            elif v <= hi * (1 - th):
                pts.append((hi_t, hi, "H")); trend = -1; lo_t, lo = t, v
        else:
            if v < lo: lo_t, lo = t, v
            elif v >= lo * (1 + th):
                pts.append((lo_t, lo, "L")); trend = 1; hi_t, hi = t, v
    if trend == 1: pts.append((hi_t, hi, "H*"))
    elif trend == -1: pts.append((lo_t, lo, "L*"))
    return pts


def pct(a, b):
    return (a / b - 1) * 100 if b and pd.notna(a) and pd.notna(b) else np.nan


def analyze(df: pd.DataFrame, zz=5.0, base_days=130) -> dict:
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    ma = {n: c.rolling(n).mean() for n in (10, 25, 50, 150, 200)}
    last = c.iloc[-1]
    m50, m150, m200 = ma[50].iloc[-1], ma[150].iloc[-1], ma[200].iloc[-1]
    m200_1m = ma[200].iloc[-22]
    hi52, lo52 = h.iloc[-252:].max(), l.iloc[-252:].min()

    tt = [last > m150 and last > m200, m150 > m200, m200 > m200_1m,
          m50 > m150 and m50 > m200, last > m50, last >= lo52 * 1.30, last >= hi52 * 0.75]

    rets = {d: pct(last, c.iloc[-1 - d]) if len(c) > d else np.nan for d in (63, 126, 189, 252)}
    rs_raw = 0.4 * rets[63] + 0.2 * rets[126] + 0.2 * rets[189] + 0.2 * rets[252]

    # ベースと押し目
    recent = c.iloc[-base_days:]
    pts = zigzag(recent, zz)
    pbs = []
    for i in range(len(pts) - 1):
        (t1, v1, k1), (t2, v2, k2) = pts[i], pts[i + 1]
        if k1.startswith("H") and k2.startswith("L"):
            pbs.append((t1, v1, t2, v2, (v2 / v1 - 1) * 100))
    base_t = recent.idxmax()
    base_pbs = [p for p in pbs if p[0] >= base_t]
    depths = [abs(p[4]) for p in base_pbs]
    vcp = len(depths) >= 2 and all(depths[i] > depths[i + 1] for i in range(len(depths) - 1)) \
        and depths[-1] <= 10
    if pts and pts[-1][2] == "H*" and pts[-1][1] >= recent.max():
        pivot, piv_state = pts[-1][1], "高値更新中"
    else:
        highs = [val for t, val, k in pts if k == "H"]
        pivot = highs[-1] if highs else recent.max()
        piv_state = "上抜け済" if last > pivot else "ベース内"

    vol50 = v.rolling(50).mean().iloc[-1]
    vol_today = v.iloc[-1] / vol50 if vol50 else np.nan
    vol10 = v.iloc[-10:].mean() / vol50 if vol50 else np.nan
    ret1d = pct(last, c.iloc[-2])
    min1d_5 = (c.pct_change().iloc[-5:].min()) * 100
    new_hi60 = last > c.iloc[-61:-1].max()

    above200 = last > m200
    up200 = m200 > m200_1m
    dev25 = pct(last, ma[25].iloc[-1])
    dd = pct(last, hi52)

    return dict(
        last=last, ret1d=ret1d, m50=m50, m150=m150, m200=m200, hi52=hi52, lo52=lo52,
        tt=tt, tt7=sum(tt), rs_raw=rs_raw, r3m=rets[63], r12m=rets[252],
        dd=dd, dev25=dev25, d200=pct(last, m200), above200=above200, up200=up200,
        pivot=pivot, piv_state=piv_state, piv_dist=pct(pivot, last),
        contractions=[round(x, 1) for x in depths], vcp=vcp,
        vol_today=vol_today, vol10=vol10, min1d_5=min1d_5, new_hi60=new_hi60,
        nh52=bool(h.iloc[-1] >= hi52), nl52=bool(l.iloc[-1] <= lo52),
        ma=ma,
    )


# ------------------------------------------------------------------ メイン処理
def build(universe, data, bench_df):
    rows, charts = [], {}
    for code, name in universe:
        tk = f"{code}.T"
        if tk not in data:
            continue
        df = data[tk]
        try:
            a = analyze(df)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {tk}: {e}", file=sys.stderr)
            continue
        rows.append(dict(code=code, name=name, **{k: v for k, v in a.items() if k != "ma"}))
        d = df.iloc[-CHART_DAYS:]
        r1 = lambda s: [None if pd.isna(x) else round(float(x), 1) for x in s]  # noqa: E731
        charts[code] = dict(
            d=[x.strftime("%Y-%m-%d") for x in d.index],
            o=r1(d.Open), h=r1(d.High), l=r1(d.Low), c=r1(d.Close),
            v=[int(x) if pd.notna(x) else 0 for x in d.Volume],
            m10=r1(a["ma"][10].iloc[-CHART_DAYS:]), m25=r1(a["ma"][25].iloc[-CHART_DAYS:]),
            m50=r1(a["ma"][50].iloc[-CHART_DAYS:]), m150=r1(a["ma"][150].iloc[-CHART_DAYS:]),
            m200=r1(a["ma"][200].iloc[-CHART_DAYS:]),
            piv=round(float(a["pivot"]), 1), hi52=round(float(a["hi52"]), 1),
        )
    t = pd.DataFrame(rows)
    # RSレーティング（225銘柄の中での順位、1〜99）
    t["rs"] = (t["rs_raw"].rank(pct=True) * 99).clip(lower=1).round().fillna(0).astype(int)
    t["tt8"] = t["tt7"] + (t["rs"] >= 70).astype(int)
    t["uptrend"] = t["above200"] & t["up200"]
    return t, charts


def make_lists(t: pd.DataFrame):
    up = t["uptrend"]
    crash = (t["min1d_5"] <= -10) | (t["dev25"] <= -20)
    L = [
        ("breakout", "🚀 今日のブレイク",
         "テンプレ7〜8/8で、60日ぶりの終値高値を出来高1.4倍以上で更新した銘柄。SEPAのいちばんの買いシグナル。",
         t[(t.tt8 >= 7) & t.new_hi60 & (t.vol_today >= 1.4)].sort_values("rs", ascending=False)),
        ("pivot", "🎯 ピボット接近",
         "テンプレ8/8で、直近の戻り高値（ピボット）まであと0〜5%。出来高を伴って抜けたら買い候補。",
         t[(t.tt8 == 8) & (t.piv_state == "ベース内") & (t.piv_dist >= 0) & (t.piv_dist <= 5)]
         .sort_values("piv_dist")),
        ("vcp", "🌀 VCP候補",
         "テンプレ8/8で、ベース内の押し目がだんだん浅くなり、最後の押し目が10%以内。",
         t[(t.tt8 == 8) & t.vcp].sort_values("rs", ascending=False)),
        ("tt", "✅ テンプレ合格",
         "ミネルヴィニのトレンドテンプレート8項目すべてクリア（8項目目はRSレーティング70以上）。",
         t[t.tt8 == 8].sort_values("rs", ascending=False)),
        ("dip", "🛒 浅い押し目",
         "200日線の上＆上向きで、25日乖離−10%以下か高値から−15%以下。ただし1日−10%以上や乖離−20%以下の大暴落は除く。"
         "バックテストでは上昇トレンド中の軽い押し目は反発しやすかった。",
         t[up & ((t.dev25 <= -10) | (t.dd <= -15)) & ~crash].sort_values("rs", ascending=False)),
        ("oversold", "🔄 売られすぎ（逆張り）",
         "200日線の下で25日乖離−20%以下。過去は20日後に反発しやすかったが、途中で約−10%の含み損が出がち。"
         "SEPAとは別の短期ゲーム。",
         t[~t.above200 & (t.dev25 <= -20)].sort_values("dev25")),
        ("warn", "⚠️ 警戒",
         "上昇トレンドなのに、直近5日で1日−10%以上の急落か25日乖離−20%以下。過去はその後も下がりやすかった（天井サインのことが多い）。",
         t[up & crash].sort_values("dev25")),
        ("all", "📋 全銘柄", "全銘柄。見出しをクリックすると並べ替えできるよ。",
         t.sort_values("rs", ascending=False)),
    ]
    return L


def row_json(r) -> dict:
    f = lambda x, n=1: None if pd.isna(x) else round(float(x), n)  # noqa: E731
    return dict(code=r.code, name=r.name, last=f(r.last), ret1d=f(r.ret1d), rs=int(r.rs),
                tt=int(r.tt8), dd=f(r.dd), dev25=f(r.dev25), d200=f(r.d200),
                piv=f(r.pivot), pivd=f(r.piv_dist), pivs=r.piv_state,
                vol=f(r.vol_today, 2), vol10=f(r.vol10, 2),
                cons=list(r.contractions), vcp=bool(r.vcp), new=bool(getattr(r, "new", False)),
                ttd=[bool(x) for x in r.tt] + [bool(r.rs >= 70)])


# ------------------------------------------------------------------ 新規判定
def mark_new(t: pd.DataFrame, lists, hist_dir: str, today: str):
    prev_files = sorted(f for f in glob.glob(os.path.join(hist_dir, "*.csv"))
                        if os.path.basename(f) < f"{today}.csv")
    prev_ids = {}
    if prev_files:
        p = pd.read_csv(prev_files[-1], dtype={"code": str})
        for col in [c for c in p.columns if c.startswith("in_")]:
            prev_ids[col[3:]] = set(p.loc[p[col] == 1, "code"])
    out = []
    for lid, title, desc, sub in lists:
        sub = sub.copy()
        sub["new"] = ~sub["code"].isin(prev_ids.get(lid, set())) if lid in prev_ids else False
        out.append((lid, title, desc, sub))
    return out, (os.path.basename(prev_files[-1])[:-4] if prev_files else None)


def save_history(t: pd.DataFrame, lists, hist_dir: str, today: str):
    os.makedirs(hist_dir, exist_ok=True)
    h = t.drop(columns=["tt", "contractions"]).copy()
    for lid, _, _, sub in lists:
        h[f"in_{lid}"] = h["code"].isin(sub["code"]).astype(int)
    h.to_csv(os.path.join(hist_dir, f"{today}.csv"), index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ F7
F7_CAND_COLS = [["kb", "区分", "l"], ["code", "コード", "l"], ["name", "銘柄", "l"], ["sd", "シグナル日", "l"],
                ["last", "終値", "", 1], ["vr", "出来高倍", "", 2], ["rsp", "RS順位%", "", 0], ["rev", "上方修正%", "", 1, 1],
                ["rd", "修正日", "l"], ["rdays", "修正から日数", "", 0], ["sdays", "売残(出来高日数)", "", 2],
                ["chg", "買残4週変化%", "", 1, 1], ["memo", "メモ", "l"]]
F7_WATCH_COLS = [["code", "コード", "l"], ["name", "銘柄", "l"], ["sec", "業種", "l"], ["last", "終値", "", 1],
                 ["bk", "ブレイク水準", "", 1], ["dist", "高値まで%", "", 2], ["rev", "上方修正%", "", 1, 1],
                 ["rd", "修正日", "l"], ["rdays", "修正から日数", "", 0], ["mok", "信用", "l"], ["memo", "メモ", "l"]]
F7_TRACK_COLS = [["sd", "シグナル日", "l"], ["code", "コード", "l"], ["name", "銘柄", "l"], ["rev", "上方修正%", "", 1, 1],
                 ["st", "状態", "l"], ["buy", "買値(翌日寄り)", "", 1], ["now", "現在値/決済値", "", 1],
                 ["pl", "損益%", "", 2, 1], ["days", "経過日数", "", 0], ["ed", "決済日", "l"]]


def load_f7(path: str, data_date: str):
    """f7_build.py が作った JSON を読んで、タブ3つ（候補・監視・記録）とチャートを返す"""
    if not path or not os.path.exists(path):
        return [dict(id="f7", title="⭐ F7候補", kind="f7", n=0, rows=[], cols=F7_CAND_COLS,
                     desc="今日はF7の計算ができなかったよ（GitHubの「Actions」でF7のステップのログを見てね）。")], {}, None
    with open(path, encoding="utf-8") as f:
        F = json.load(f)
    stale = "" if F["date"] == data_date else f"【注意】F7のデータ日付は {F['date']}（ダッシュボードは {data_date}）。"
    demo = "【デモデータ：中身に意味はありません】" if F.get("demo") else ""
    r = F["rules"]
    lists = [
        dict(id="f7", title="⭐ F7候補", kind="f7", n=F["n_today"] + F["n_recent"], rows=F["candidates"], cols=F7_CAND_COLS,
             desc=demo + stale + f"上方修正から7日以内に、トレンドテンプレート＋RS70以上（全銘柄の上位30%）＋50日高値を出来高1.5倍以上でブレイク、"
             f"かつ信用残の危険サインなし。対象は東証の売買代金5億円以上の全銘柄（{F['n_universe']}銘柄）。"
             "★今日＝今日の引けでシグナル→翌営業日の寄りで買う想定／★直近＝直近5営業日の見逃し確認用／"
             "△＝信用残の危険サインで除外／参考＝SEPAブレイクだけど上方修正7日以内ではない。"
             "チャートのオレンジ点線＝ブレイク水準（50日高値）、縦の点線＝シグナル日。"),
        dict(id="f7w", title="👀 F7監視", kind="f7", n=len(F["watch"]), rows=F["watch"], cols=F7_WATCH_COLS,
             desc=demo + stale + "上方修正7日以内＋テンプレ合格＋RS70以上で、50日高値まであと5%以内（まだブレイクしてない）。"
             "出来高1.5倍以上で高値を抜けたらF7候補になるよ。修正から8日目になるとリストから外れるよ。"),
        dict(id="f7p", title="📒 F7記録", kind="f7", n=len(F["track"]), rows=F["track"], cols=F7_TRACK_COLS,
             desc=demo + f"ペーパートレード：{F['summary']} ／ ルール：シグナルの翌営業日の寄りで買い、−{r['stop']:.0%}で損切り、"
             f"最大{r['max_hold']}日で引け決済（コスト往復{r['cost']:.1%}）。F7が出たら自動で記録されるよ。"
             "チャートの緑の点線＝買値、赤の点線＝損切りライン。"),
    ]
    kpi = dict(today=F["n_today"], open=F["n_open"], summary=F["summary"])
    return lists, F.get("charts", {}), kpi


# ------------------------------------------------------------------ ふみ式
def load_fumi(path: str, data_date: str):
    """fumi_build.py が作った JSON を読んで、タブ2つ（候補・全225）を返す"""
    if not path or not os.path.exists(path):
        return [dict(id="fumi", title="🦔 ふみ式候補", kind="fumi", n=0, rows=[], cols=[["code", "コード", "l"]],
                     desc="今日はふみ式の計算ができなかったよ（GitHubの「Actions」でふみ式のステップのログを見てね）。")], None
    with open(path, encoding="utf-8") as f:
        F = json.load(f)
    stale = "" if F["date"] == data_date else f"【注意】ふみ式のデータ日付は {F['date']}（ダッシュボードは {data_date}）。"
    demo = "【デモデータ：中身に意味はありません】" if F.get("demo") else ""
    lists = []
    for L in F["lists"]:
        L = dict(L)
        L["desc"] = demo + stale + L["desc"]
        lists.append(L)
    return lists, dict(clear=F["n_clear"], one=F["n_one"])


# ------------------------------------------------------------------ 急落リバウンド
def load_crash(path: str, data_date: str):
    """crash_build.py が作った JSON を読んで、タブ2つ（シグナル・記録）とチャートを返す"""
    if not path or not os.path.exists(path):
        return [dict(id="crash", title="📉 急落シグナル", kind="crash", n=0, rows=[], cols=[["code", "コード", "l"]],
                     desc="今日は急落リバウンドの計算ができなかったよ（GitHubの「Actions」で急落リバウンドのステップのログを見てね）。")], {}, None
    with open(path, encoding="utf-8") as f:
        F = json.load(f)
    stale = "" if F["date"] == data_date else f"【注意】急落リバウンドのデータ日付は {F['date']}（ダッシュボードは {data_date}）。"
    demo = "【テスト用データ：中身に意味はありません】" if F.get("demo") else ""
    lists = []
    for L in F["lists"]:
        L = dict(L)
        L["desc"] = demo + stale + L["desc"]
        lists.append(L)
    return lists, F.get("charts", {}), dict(today=F["n_today"], open=F["n_open"])


# ------------------------------------------------------------------ 強ブレイク（+5%）
def load_bo5(path: str, data_date: str):
    """breakout5_build.py が作った JSON を読んで、タブ2つ（シグナル・記録）を返す"""
    if not path or not os.path.exists(path):
        return [dict(id="bo5", title="🚀 強ブレイク(+5%)", kind="bo5", n=0, rows=[], cols=[["code", "コード", "l"]],
                     desc="今日は強ブレイクの計算ができなかったよ（GitHubの「Actions」で強ブレイクのステップのログを見てね）。")], None
    with open(path, encoding="utf-8") as f:
        F = json.load(f)
    stale = "" if F["date"] == data_date else f"【注意】強ブレイクのデータ日付は {F['date']}（ダッシュボードは {data_date}）。"
    demo = "【テスト用データ：中身に意味はありません】" if F.get("demo") else ""
    lists = []
    for L in F["lists"]:
        L = dict(L)
        L["desc"] = demo + stale + L["desc"]
        lists.append(L)
    return lists, dict(today=F["n_today"], open=F["n_open"])


# ------------------------------------------------------------------ 決算予定
def load_earn(path: str, data_date: str):
    """earnings_build.py が作った JSON を読んで、タブ・銘柄ごとの次の決算日・件数を返す"""
    if not path or not os.path.exists(path):
        return [dict(id="earn", title="📅 決算予定", kind="earn", n=0, rows=[], cols=[["code", "コード", "l"]],
                     desc="今日は決算予定日を取得できなかったよ（GitHubの「Actions」で決算予定のステップのログを見てね）。")], {}, None
    with open(path, encoding="utf-8") as f:
        F = json.load(f)
    demo = "【テスト用データ：中身に意味はありません】" if F.get("demo") else ""
    lists = []
    for L in F["lists"]:
        L = dict(L)
        L["desc"] = demo + L["desc"]
        lists.append(L)
    return lists, F.get("next", {}), dict(week=F["n_week"], soon=F["n_soon"])


def add_next_earnings(lists, nxt: dict):
    """ペーパートレードのタブ（急落・強ブレイク）に「次の決算」列を足す"""
    out = []
    for L in lists:
        if L.get("kind") in ("crash", "bo5") and L.get("rows") is not None:
            L = dict(L)
            L["rows"] = [dict(r, ne=(f"{nxt[r['code']]['d']}" + ("（予想）" if nxt[r['code']]["k"] == "予想" else ""))
                              if r.get("code") in nxt else "") for r in L["rows"]]
            L["cols"] = list(L["cols"]) + [["ne", "次の決算", "l"]]
        out.append(L)
    return out


# ------------------------------------------------------------------ HTML
def render(t, lists, charts, benches, meta, f7_lists=()) -> str:
    bl = []
    for label, bdf in benches.items():
        if bdf is None or len(bdf) < 200:
            continue
        bc = bdf["Close"]
        bl.append(dict(label=label, last=round(float(bc.iloc[-1]), 1),
                       ret1d=round(float(pct(bc.iloc[-1], bc.iloc[-2])), 2),
                       d50=round(float(pct(bc.iloc[-1], bc.rolling(50).mean().iloc[-1])), 1),
                       d200=round(float(pct(bc.iloc[-1], bc.rolling(200).mean().iloc[-1])), 1)))
    regime = None  # 地合い：TOPIX（なければ日経平均）の終値が200日平均より上なら新規買いOK
    for label in ("TOPIX", "日経平均"):
        bdf = benches.get(label)
        if bdf is None or len(bdf) < 200:
            continue
        bc = bdf["Close"].dropna()
        ma = bc.rolling(200).mean()
        on = (bc > ma).where(ma.notna())
        st = on.dropna()
        cur = bool(st.iloc[-1])
        chg = st[st != cur]
        since = st.index[st.index > chg.index[-1]][0] if len(chg) else st.index[0]
        regime = dict(idx=label, on=cur, date=bc.index[-1].strftime("%Y-%m-%d"),
                      close=round(float(bc.iloc[-1]), 1), ma=round(float(ma.iloc[-1]), 1),
                      dev=round(float(pct(bc.iloc[-1], ma.iloc[-1])), 2),
                      days=int((st.index >= since).sum()), since=since.strftime("%Y-%m-%d"))
        break
    breadth = dict(
        n=len(t), above200=int(t.above200.sum()), tt=int((t.tt8 == 8).sum()),
        nh=int(t["nh52"].sum()), nl=int(t["nl52"].sum()),
    )
    payload = dict(
        meta={**meta, "bench": bl, "breadth": breadth, "regime": regime},
        lists=list(f7_lists) + [dict(id=lid, title=title, desc=desc, rows=[row_json(r) for r in sub.itertuples()])
                                for lid, title, desc, sub in lists],
        charts=charts,
    )
    js = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return HTML.replace("__DATA__", js)


HTML = r"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SEPAダッシュボード</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1f2328;--mute:#6b7280;--line:#e5e7eb;--up:#16a34a;--dn:#dc2626;--acc:#2563eb}
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Hiragino Sans","Noto Sans JP",sans-serif;background:var(--bg);color:var(--ink);font-size:14px}
header{padding:16px 20px 8px}h1{font-size:20px;margin:0 0 4px}.sub{color:var(--mute);font-size:12px}
.warnbar{margin:8px 20px 0;padding:8px 12px;border-radius:8px;background:#fff7ed;border:1px solid #fed7aa;color:#9a3412;font-size:13px}
.kpis{display:flex;gap:10px;flex-wrap:wrap;padding:8px 20px}
.regime{margin:6px 20px 2px;padding:10px 14px;border-radius:10px;font-size:13px;line-height:1.6;border:1px solid}
.regime b{font-size:15px}.regime.on{background:#ecfdf5;border-color:#86efac;color:#14532d}.regime.off{background:#fef2f2;border-color:#fca5a5;color:#7f1d1d}
@media(max-width:1000px){.regime{margin:6px 10px 2px}}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;min-width:120px}
.kpi b{display:block;font-size:18px}.kpi span{color:var(--mute);font-size:11px}
.tabs{display:flex;gap:6px;flex-wrap:wrap;padding:8px 20px;position:sticky;top:0;background:var(--bg);z-index:5}
.tab{border:1px solid var(--line);background:var(--card);border-radius:999px;padding:6px 12px;cursor:pointer;font-size:13px}
.tab.on{background:var(--ink);color:#fff;border-color:var(--ink)}.tab .n{opacity:.7;margin-left:4px}
main{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:14px;padding:6px 20px 30px}
.back{display:none}
@media(max-width:1000px){main{grid-template-columns:minmax(0,1fr);padding:6px 10px 30px}#chartbox{position:relative;top:auto;z-index:2;scroll-margin-top:56px}.cv{height:340px}
 .tabs{flex-wrap:nowrap;overflow-x:auto;-webkit-overflow-scrolling:touch;padding:8px 10px;scrollbar-width:none}.tabs::-webkit-scrollbar{display:none}.tab{flex:0 0 auto}
 .search{flex:0 0 auto;margin-left:0}.search input{width:150px}
 .kpis{flex-wrap:nowrap;overflow-x:auto;padding:6px 10px;scrollbar-width:none}.kpis::-webkit-scrollbar{display:none}.kpi{flex:0 0 auto;min-width:110px}
 .tblwrap{max-height:52vh}header{padding:12px 12px 4px}
 .back{display:inline-block;border:1px solid var(--line);background:#fff;border-radius:6px;padding:3px 8px;font-size:12px;margin-right:6px;cursor:pointer}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
.desc{color:var(--mute);font-size:12px;margin:0 0 8px;line-height:1.5}
.tblwrap{overflow:auto;max-height:72vh}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:6px 7px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{position:sticky;top:0;background:#fafafa;cursor:pointer;font-size:12px;color:var(--mute);font-weight:600}
td.l,th.l{text-align:left}tr:hover td{background:#f3f6ff}tr.sel td{background:#e8efff}
.pos{color:var(--up)}.neg{color:var(--dn)}.badge{display:inline-block;font-size:10px;padding:1px 6px;border-radius:999px;background:#fde68a;color:#7c2d12;margin-left:4px}
.empty{color:var(--mute);padding:20px;text-align:center}
.tab.f7{border-color:#f59e0b}.tab.f7.on{background:#b45309;border-color:#b45309}
.tab.fumi{border-color:#a3a3a3}.tab.fumi.on{background:#57534e;border-color:#57534e}
.tab.crash{border-color:#60a5fa}.tab.crash.on{background:#1d4ed8;border-color:#1d4ed8}
.tab.bo5{border-color:#f472b6}.tab.bo5.on{background:#be185d;border-color:#be185d}
.tab.earn{border-color:#fbbf24}.tab.earn.on{background:#b45309;border-color:#b45309}
tr.hot td{background:#fffbeb}td.kb{font-weight:600}td.memo{white-space:normal;min-width:180px;font-size:12px;color:var(--mute)}
#chartbox{position:sticky;top:52px;align-self:start}
#ctitle{font-weight:700;font-size:16px}#cinfo{color:var(--mute);font-size:12px;margin:2px 0 6px}
.rng{float:right}.rng button{border:1px solid var(--line);background:#fff;border-radius:6px;padding:3px 8px;cursor:pointer;font-size:12px}
.rng button.on{background:var(--ink);color:#fff}
.cv{position:relative;width:100%;height:440px}.cv canvas{position:absolute;left:0;top:0;width:100%;height:100%}
#tip{position:absolute;pointer-events:none;background:rgba(31,35,40,.92);color:#fff;font-size:11px;padding:6px 8px;border-radius:6px;display:none;line-height:1.5;z-index:3}
.legend{font-size:11px;color:var(--mute);margin-top:4px;user-select:none}.legend span{cursor:pointer;white-space:nowrap}.legend span.off{opacity:.35;text-decoration:line-through}.legend i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin:0 4px 0 10px}
.ttgrid{display:grid;grid-template-columns:1fr 1fr;gap:2px 12px;font-size:12px;margin-top:8px}
.search{margin-left:auto}.search input{border:1px solid var(--line);border-radius:999px;padding:6px 12px;width:180px}
</style></head><body>
<header><h1>SEPAダッシュボード（日経225＋F7）</h1>
<div class="sub" id="sub"></div></header>
<div id="warn"></div>
<div class="regime" id="regime"></div>
<div class="kpis" id="kpis"></div>
<div class="tabs" id="tabs"></div>
<main>
 <section class="card"><p class="desc" id="desc"></p><div class="tblwrap"><table id="tbl"></table></div></section>
 <section class="card" id="chartbox">
  <div class="rng"><button class="back" id="back">↑ 一覧にもどる</button><button data-n="130">6か月</button><button data-n="260" class="on">1年</button></div>
  <div id="ctitle">銘柄をクリックしてね</div><div id="cinfo"></div>
  <div class="cv" id="cv"><canvas id="c1"></canvas><canvas id="c2"></canvas><div id="tip"></div></div>
  <div class="legend" id="legend"></div>
  <div class="ttgrid" id="ttgrid"></div>
 </section>
</main>
<script>
const D=__DATA__;
const MAS=[{k:"m10",n:"10日線",c:"#a855f7",w:1.1,d:[]},{k:"m25",n:"25日線",c:"#0891b2",w:1.1,d:[4,3]},{k:"m50",n:"50日線",c:"#2563eb",w:1.5,d:[]},{k:"m150",n:"150日線",c:"#f59e0b",w:1.3,d:[]},{k:"m200",n:"200日線",c:"#dc2626",w:1.6,d:[]}];
let maOn={m10:true,m25:true,m50:true,m150:false,m200:true};
try{const sv=JSON.parse(localStorage.getItem("sepa_ma")||"null");if(sv)maOn={...maOn,...sv}}catch(e){}
function legend(){$("legend").innerHTML=MAS.map(m=>`<span data-k="${m.k}" class="${maOn[m.k]?"":"off"}"><i style="background:${m.c};${m.d.length?`height:0;border-top:2px dashed ${m.c}`:""}"></i>${m.n}</span>`).join("")+
 '<span style="cursor:default"><i style="height:0;border-top:2px dashed #16a34a"></i>ピボット</span><span style="cursor:default"><i style="height:0;border-top:2px dotted #9ca3af"></i>52週高値</span><span style="cursor:default;margin-left:8px">（線の名前をタップで表示／非表示）</span>';
 document.querySelectorAll("#legend span[data-k]").forEach(e=>e.onclick=()=>{maOn[e.dataset.k]=!maOn[e.dataset.k];try{localStorage.setItem("sepa_ma",JSON.stringify(maOn))}catch(_){}legend();if(selCode&&D.charts[selCode])draw(D.charts[selCode])});}
const TTL=["株価>150日線&200日線","150日線>200日線","200日線が上向き(1か月)","50日線>150日線&200日線","株価>50日線","52週安値から+30%以上","52週高値から−25%以内","RSレーティング70以上"];
const COLS=[["code","コード","l"],["name","銘柄","l"],["last","終値"],["ret1d","前日比%"],["rs","RS"],["tt","テンプレ"],["dd","高値から%"],["dev25","25日乖離%"],["d200","200日線から%"],["pivd","ピボットまで%"],["vol","出来高倍"],["cons","ベース内の押し目%","l"]];
const cnt=l=>l.n??l.rows.length;
let cur=(D.lists.find(l=>cnt(l)>0)||D.lists.find(l=>l.rows.length)||D.lists[0]).id,sortK=null,sortA=false,selCode=null,span=260,curRows=[],X={lines:[],mark:null};
const $=id=>document.getElementById(id);
const fmt=(v,d=1)=>v==null||Number.isNaN(v)?"–":Number(v).toLocaleString("ja-JP",{minimumFractionDigits:d,maximumFractionDigits:d});
const sgn=v=>v==null?"":v>0?"pos":v<0?"neg":"";
function nextEarn(code){const e=(D.meta.earnNext||{})[code];return e?` ／ 次の決算 ${e.d}（${e.k}）`:""}
function head(){const m=D.meta,b=m.breadth;
 $("sub").textContent=`データ日付 ${m.date} ／ 作成 ${m.generated} ／ ${b.n}銘柄 ／ データ: ${m.source}`+(m.prev?` ／ 「NEW」は ${m.prev} との比較`:"");
 if(m.intraday)$("warn").innerHTML='<div class="warnbar">⚠️ 取引時間中に作ったから、今日の値段はまだ確定してないよ。15:30以降にもう一度動かすのがおすすめ！</div>';
 const sg=v=>v>0?"+":"";
 const k=[...m.bench.flatMap(x=>[[`${fmt(x.last)}`,`${x.label}（前日比 ${sg(x.ret1d)}${fmt(x.ret1d,2)}%）`],[`${sg(x.d50)}${fmt(x.d50)}% / ${sg(x.d200)}${fmt(x.d200)}%`,`${x.label}の50日線 / 200日線から`]]),[`${b.tt}`,"テンプレ合格の銘柄数"],[`${Math.round(b.above200/b.n*100)}%`,"200日線より上の銘柄の割合"],[`${b.nh} / ${b.nl}`,"52週高値 / 安値 の銘柄数"]];
 const R=m.regime;
 if(R){const md=d=>d.slice(5).replace("-","/");$("regime").className="regime "+(R.on?"on":"off");
  $("regime").innerHTML=R.on?`<b>🟢 今日の地合い：新規買いOK</b><br>${R.idx} ${fmt(R.close)} が200日線 ${fmt(R.ma)} より <b>${sg(R.dev)}${fmt(R.dev,2)}%</b> 上（${md(R.since)}から${R.days}営業日連続）。次の営業日の寄りで、新しく買ってもいい日だよ`
  :`<b>🔴 今日の地合い：新規買いはお休み</b><br>${R.idx} ${fmt(R.close)} が200日線 ${fmt(R.ma)} より <b>${fmt(R.dev,2)}%</b> 下（${md(R.since)}から${R.days}営業日連続）。新しくは買わない日。持ってる株は損切り・決済のルールどおりでOK`;}
 else $("regime").style.display="none";
 if(m.earn)k.unshift([`${m.earn.week}銘柄 / ${m.earn.soon}銘柄`,"決算発表 7日以内 / 30日以内"]);
 if(m.bo5)k.unshift([`${m.bo5.today}件 / ${m.bo5.open}件`,"強ブレイク 今日のシグナル / 待ち・保有中(ペーパー)"]);
 if(m.crash)k.unshift([`${m.crash.today}件 / ${m.crash.open}件`,"急落 今日の同時急落 / 待ち・保有中(ペーパー)"]);
 if(m.fumi)k.unshift([`${m.fumi.clear}件 / ${m.fumi.one}件`,"ふみ式 全クリア / あと1つ"]);
 if(m.f7)k.unshift([`${m.f7.today}件 / ${m.f7.open}件`,"F7 今日の候補 / 保有中(ペーパー)"]);
 $("kpis").innerHTML=k.map(([a,s])=>`<div class="kpi"><b>${a}</b><span>${s}</span></div>`).join("");}
function tabs(){$("tabs").innerHTML=D.lists.map(l=>`<div class="tab ${l.kind||""} ${l.id==cur?"on":""}" data-id="${l.id}">${l.title}<span class="n">${cnt(l)}</span></div>`).join("")+`<div class="search"><input id="q" placeholder="コード・銘柄名で検索"></div>`;
 document.querySelectorAll(".tab").forEach(e=>e.onclick=()=>{cur=e.dataset.id;sortK=null;tabs();table();});
 $("q").oninput=e=>table(e.target.value.trim());}
function table(q=""){let L=D.lists.find(l=>l.id==cur);$("desc").textContent=L.desc;
 let rows=L.rows;if(q){L=D.lists.find(l=>l.id=="all");rows=L.rows.filter(r=>r.code.includes(q)||r.name.includes(q));}
 if(sortK){rows=[...rows].sort((a,b)=>{let x=a[sortK],y=b[sortK];if(Array.isArray(x)){x=x.length;y=y.length}if(x==null)return 1;if(y==null)return -1;return (x>y?1:x<y?-1:0)*(sortA?1:-1)})}
 curRows=rows;
 if(L.cols)return ftable(L,rows,q);
 if(!rows.length){$("tbl").innerHTML=`<tr><td class="empty">今日は該当なし</td></tr>`;return;}
 $("tbl").innerHTML="<thead><tr>"+COLS.map(([k,n,c])=>`<th class="${c||""}" data-k="${k}">${n}${sortK==k?(sortA?" ▲":" ▼"):""}</th>`).join("")+"</tr></thead><tbody>"+
 rows.map(r=>`<tr data-c="${r.code}" class="${r.code==selCode?"sel":""}">`+COLS.map(([k,,c])=>{let v=r[k],cls=c||"";
  if(k=="name")v=r.name+(r.new?'<span class="badge">NEW</span>':"")+(r.vcp?'<span class="badge" style="background:#dbeafe;color:#1e3a8a">VCP</span>':"");
  else if(k=="cons")v=v.length?v.map(x=>"−"+fmt(x)).join(" → "):"–";
  else if(k=="tt")v=`${v}/8`;else if(k=="rs")v=v;else if(k=="vol")v=fmt(v,2);
  else if(k=="pivd")v=r.pivs=="ベース内"?fmt(v):r.pivs;
  else if(k=="code")v=v;else{cls+=" "+sgn(["ret1d","dd","dev25","d200"].includes(k)?v:null);v=fmt(v,k=="last"?1:1)}
  return `<td class="${cls}">${v}</td>`}).join("")+"</tr>").join("")+"</tbody>";
 document.querySelectorAll("#tbl th").forEach(th=>th.onclick=()=>{const k=th.dataset.k;sortA=sortK==k?!sortA:false;sortK=k;table($("q").value.trim())});
 document.querySelectorAll("#tbl tbody tr").forEach(tr=>tr.onclick=()=>{selCode=tr.dataset.c;document.querySelectorAll("#tbl tr.sel").forEach(x=>x.classList.remove("sel"));tr.classList.add("sel");show(selCode);toChart()});
 if(!selCode||!rows.find(r=>r.code==selCode))selCode=rows[0].code;
 document.querySelector(`#tbl tbody tr[data-c="${selCode}"]`)?.classList.add("sel");show(selCode);}
function ftable(L,rows,q){
 if(!rows.length){$("tbl").innerHTML=`<tr><td class="empty">今日は該当なし</td></tr>`;X={lines:[],mark:null};return;}
 $("tbl").innerHTML="<thead><tr>"+L.cols.map(([k,n,c])=>`<th class="${c||""}" data-k="${k}">${n}${sortK==k?(sortA?" ▲":" ▼"):""}</th>`).join("")+"</tr></thead><tbody>"+
 rows.map(r=>`<tr data-c="${r.code}" data-s="${r.sd||""}" class="${(r.kb||"").startsWith("★")?"hot":""} ${r.code==selCode?"sel":""}">`+L.cols.map(([k,,c,dg,sg])=>{let v=r[k],cls=(c||"")+(k=="memo"?" memo":k=="kb"?" kb":"");
  if(typeof v=="number"){if(sg)cls+=" "+sgn(v);v=(sg&&v>0?"+":"")+fmt(v,dg??1)}else if(v==null||v==="")v="–";
  if(k=="name"&&!D.charts[r.code])v+=' <span style="color:#9ca3af">(チャートなし)</span>';
  return `<td class="${cls}">${v}</td>`}).join("")+"</tr>").join("")+"</tbody>";
 document.querySelectorAll("#tbl th").forEach(th=>th.onclick=()=>{const k=th.dataset.k;sortA=sortK==k?!sortA:false;sortK=k;table($("q").value.trim())});
 const pick=tr=>{selCode=tr.dataset.c;document.querySelectorAll("#tbl tr.sel").forEach(x=>x.classList.remove("sel"));tr.classList.add("sel");show(selCode,rows.find(r=>r.code==tr.dataset.c&&(r.sd||"")==tr.dataset.s))};
 document.querySelectorAll("#tbl tbody tr").forEach(tr=>tr.onclick=()=>{pick(tr);toChart()});
 const first=[...document.querySelectorAll("#tbl tbody tr")].find(tr=>tr.dataset.c==selCode)||document.querySelector("#tbl tbody tr");pick(first);}
function rowOf(code){return D.lists.find(l=>l.id=="all").rows.find(r=>r.code==code)}
function showF7(code,f){const C=D.charts[code],a=rowOf(code),L=D.lists.find(l=>l.id==cur);
 const pl=f.pl!=null?` <span class="${sgn(f.pl)}" style="font-size:13px">${f.pl>0?"+":""}${fmt(f.pl,2)}%</span>`:"";
 $("ctitle").innerHTML=`${code} ${f.name}${f.last!=null?` <span style="font-size:13px">${fmt(f.last)}</span>`:""}${pl}`;
 const it=[];
 if(f.kb)it.push(`区分 ${f.kb}`);if(f.sd)it.push(`シグナル日 ${f.sd}`);if(f.st)it.push(`状態 ${f.st}`);
 if(f.buy!=null)it.push(`買値 ${fmt(f.buy)}`);if(f.now!=null)it.push(`${f.ed?"決済値":"現在値"} ${fmt(f.now)}`);if(f.ed)it.push(`決済日 ${f.ed}`);
 if(f.bk!=null)it.push(`ブレイク水準(50日高値) ${fmt(f.bk)}`+(f.dist!=null?`（あと${fmt(f.dist,2)}%）`:""));
 if(f.rev!=null)it.push(`上方修正 ${f.rev>0?"+":""}${fmt(f.rev)}%`+(f.rd?`（${f.rd}${f.rdays!=null?`・${f.rdays}日前`:""}）`:""));
 if(f.vr!=null)it.push(`出来高 50日平均の${fmt(f.vr,2)}倍`);if(f.rsp!=null)it.push(`RS 全銘柄の上位${Math.max(1,100-f.rsp)}%`);
 if(f.sdays!=null||f.chg!=null)it.push(`信用売残 出来高${fmt(f.sdays,2)}日分 ／ 買残4週 ${f.chg>0?"+":""}${fmt(f.chg)}%`);if(f.mok)it.push(`信用 ${f.mok}`);
 if(f.j_pos){const J=[["j_pos","月足",`位置${fmt(f.pos,0)}%`],["j_per","PER",f.per!=null?`${fmt(f.per)}倍${f.perk=="実"?"(実績)":""}`:""],["j_op","営業益",""],["j_div","配当",f.dy!=null?`利回り${fmt(f.dy,2)}%`:""],["j_mrg","信用買残",f.ld!=null?`出来高${fmt(f.ld)}日分・倍率${fmt(f.mr)}`:""],["j_ern","決算",(f.gr!=null?`前年比${f.gr>0?"+":""}${fmt(f.gr)}%`:"")+(f.rvp!=null?` 直近修正${f.rvp>0?"+":""}${fmt(f.rvp)}%`:"")],["j_trd","トレンド",f.dma!=null?`75日線から${f.dma>0?"+":""}${fmt(f.dma)}%`:""]];
  J.forEach(([k,n,v])=>it.push(`${f[k]} ${n} ${v}`));}
 if(f.sec)it.push(`業種 ${f.sec}`);if(f.memo)it.push(`メモ ${f.memo}`);
 $("cinfo").textContent=(a?`日経225銘柄 ／ RS(225内) ${a.rs} ／ テンプレ ${a.tt}/8`:"日経225以外の銘柄（チャートはF7・急落リバウンドのデータから）")+nextEarn(code);
 $("ttgrid").innerHTML=it.map(s=>`<div>${s}</div>`).join("")+(a?a.ttd.map((ok,i)=>`<div>${ok?"✅":"❌"} ${TTL[i]}</div>`).join(""):"");
 X={lines:[],mark:f.sd||null};
 if(f.bk!=null)X.lines.push([f.bk,"#f59e0b",[5,3],"ブレイク水準 "]);
 if(f.buy!=null){X.lines.push([f.buy,"#16a34a",[2,2],"買値 "]);if(!f.ed||f.st=="損切り")X.lines.push([f.buy*(1-0.08),"#dc2626",[2,2],"損切り "])}
 if(!C){const cv=$("c1"),g=cv.getContext("2d");g.clearRect(0,0,cv.width,cv.height);$("c2").getContext("2d").clearRect(0,0,cv.width,cv.height);return}
 draw(C);}
function show(code,f){if(f&&D.lists.find(l=>l.id==cur)?.cols)return showF7(code,f);X={lines:[],mark:null};
 const r=rowOf(code),C=D.charts[code];if(!C||!r)return;
 $("ctitle").innerHTML=`${code} ${r.name} <span class="${sgn(r.ret1d)}" style="font-size:13px">${fmt(r.last)}（${r.ret1d>0?"+":""}${fmt(r.ret1d)}%）</span>`;
 $("cinfo").textContent=`RS ${r.rs} ／ テンプレ ${r.tt}/8 ／ 高値から ${fmt(r.dd)}% ／ ピボット ${fmt(r.piv)}（${r.pivs=="ベース内"?"あと"+fmt(r.pivd)+"%":r.pivs}） ／ 出来高 今日${fmt(r.vol,2)}倍・10日${fmt(r.vol10,2)}倍`+nextEarn(code);
 $("ttgrid").innerHTML=r.ttd.map((ok,i)=>`<div>${ok?"✅":"❌"} ${TTL[i]}</div>`).join("");draw(C);}
function draw(C){const cv=$("c1"),ov=$("c2"),box=$("cv"),dpr=window.devicePixelRatio||1,W=box.clientWidth,H=box.clientHeight;
 [cv,ov].forEach(x=>{x.width=W*dpr;x.height=H*dpr;x.getContext("2d").setTransform(dpr,0,0,dpr,0,0)});
 const g=cv.getContext("2d"),n0=Math.max(0,C.c.length-span),idx=[...Array(C.c.length-n0).keys()].map(i=>i+n0),n=idx.length;
 const L=8,R=58,T=8,PH=H*0.74,VT=PH+18,VH=H-VT-18,w=(W-L-R)/n;
 let lo=Infinity,hi=-Infinity;idx.forEach(i=>{lo=Math.min(lo,C.l[i]??Infinity);hi=Math.max(hi,C.h[i]??-Infinity);MAS.filter(m=>maOn[m.k]&&C[m.k]).map(m=>C[m.k][i]).forEach(m=>{if(m!=null){lo=Math.min(lo,m);hi=Math.max(hi,m)}})});
 [C.piv,...X.lines.map(z=>z[0])].forEach(p=>{if(p!=null&&p<hi*1.15&&p>lo*0.85){lo=Math.min(lo,p);hi=Math.max(hi,p)}});const pad=(hi-lo)*0.05;lo-=pad;hi+=pad;
 const y=p=>T+(hi-p)/(hi-lo)*(PH-T),x=k=>L+(k+0.5)*w;
 g.clearRect(0,0,W,H);g.font="11px -apple-system,sans-serif";g.fillStyle="#6b7280";g.strokeStyle="#eef0f3";g.lineWidth=1;
 for(let s=0;s<=5;s++){const p=lo+(hi-lo)*s/5,yy=y(p);g.beginPath();g.moveTo(L,yy);g.lineTo(W-R,yy);g.stroke();g.fillText(Math.round(p).toLocaleString(),W-R+4,yy+4);}
 let pm="";idx.forEach((i,k)=>{const m=C.d[i].slice(0,7);if(m!=pm){if(pm){g.fillText(C.d[i].slice(2,7).replace("-","/"),x(k)-14,H-4);g.beginPath();g.moveTo(x(k),T);g.lineTo(x(k),H-16);g.stroke()}pm=m}});
 const line=(arr,col,dash,lw)=>{g.strokeStyle=col;g.lineWidth=lw||1.4;g.setLineDash(dash||[]);g.beginPath();let st=false;idx.forEach((i,k)=>{if(arr[i]==null)return;st?g.lineTo(x(k),y(arr[i])):g.moveTo(x(k),y(arr[i]));st=true});g.stroke();g.setLineDash([])};
 const hline=(p,col,dash,lab,right)=>{if(p<lo||p>hi)return;g.strokeStyle=col;g.setLineDash(dash);g.lineWidth=1.2;g.beginPath();g.moveTo(L,y(p));g.lineTo(W-R,y(p));g.stroke();g.setLineDash([]);g.fillStyle=col;const tw=g.measureText(lab).width;g.fillText(lab,right?W-R-tw-4:L+4,y(p)-4)};
 if(C.hi52!=null)hline(C.hi52,"#9ca3af",[2,3],"52週高値 "+Math.round(C.hi52).toLocaleString(),true);if(C.piv!=null&&!X.lines.length)hline(C.piv,"#16a34a",[6,4],"ピボット "+Math.round(C.piv).toLocaleString(),false);
 X.lines.forEach(([p,col,dash,lab],z)=>hline(p,col,dash,lab+Math.round(p).toLocaleString(),z%2==1));
 if(X.mark){const k=idx.findIndex(i=>C.d[i]==X.mark);if(k>=0){g.strokeStyle="#b45309";g.setLineDash([3,3]);g.lineWidth=1;g.beginPath();g.moveTo(x(k),T);g.lineTo(x(k),H-16);g.stroke();g.setLineDash([]);g.fillStyle="#b45309";g.fillText("シグナル",Math.min(x(k)+3,W-R-44),T+12)}}
 idx.forEach((i,k)=>{if(C.o[i]==null)return;const up=C.c[i]>=C.o[i],col=up?"#16a34a":"#dc2626";g.strokeStyle=col;g.fillStyle=col;g.lineWidth=1;
  g.beginPath();g.moveTo(x(k),y(C.h[i]));g.lineTo(x(k),y(C.l[i]));g.stroke();const bw=Math.max(1,w*0.7),yo=y(C.o[i]),yc=y(C.c[i]);
  if(up){g.fillStyle="#fff";g.fillRect(x(k)-bw/2,Math.min(yo,yc),bw,Math.max(1,Math.abs(yc-yo)));g.strokeRect(x(k)-bw/2,Math.min(yo,yc),bw,Math.max(1,Math.abs(yc-yo)))}
  else g.fillRect(x(k)-bw/2,Math.min(yo,yc),bw,Math.max(1,Math.abs(yc-yo)));});
 [...MAS].reverse().forEach(m=>{if(maOn[m.k]&&C[m.k]){g.lineWidth=m.w;line(C[m.k],m.c,m.d,m.w)}});
 const vmax=Math.max(...idx.map(i=>C.v[i]))||1,va=[];idx.forEach((i,k)=>{const s=C.v.slice(Math.max(0,i-49),i+1);va.push(s.reduce((a,b)=>a+b,0)/s.length);
  g.fillStyle=C.c[i]>=(C.c[i-1]??C.c[i])?"rgba(22,163,74,.55)":"rgba(220,38,38,.55)";const hh=C.v[i]/vmax*VH;g.fillRect(x(k)-Math.max(1,w*0.7)/2,VT+VH-hh,Math.max(1,w*0.7),hh)});
 g.strokeStyle="#6b7280";g.lineWidth=1;g.beginPath();va.forEach((v,k)=>{const yy=VT+VH-v/vmax*VH;k?g.lineTo(x(k),yy):g.moveTo(x(k),yy)});g.stroke();g.fillStyle="#6b7280";g.fillText("出来高",L+2,VT+10);
 const o=ov.getContext("2d"),tip=$("tip");
 ov.onmousemove=e=>{const rc=ov.getBoundingClientRect(),mx=e.clientX-rc.left,k=Math.floor((mx-L)/w);o.clearRect(0,0,W,H);if(k<0||k>=n){tip.style.display="none";return}
  const i=idx[k];o.strokeStyle="rgba(0,0,0,.35)";o.setLineDash([3,3]);o.beginPath();o.moveTo(x(k),T);o.lineTo(x(k),H-16);o.stroke();o.setLineDash([]);
  const ch=i>0?((C.c[i]/C.c[i-1]-1)*100):0;
  tip.innerHTML=`${C.d[i]}<br>始 ${fmt(C.o[i])} 高 ${fmt(C.h[i])}<br>安 ${fmt(C.l[i])} 終 ${fmt(C.c[i])}（${ch>0?"+":""}${fmt(ch)}%）<br>出来高 ${C.v[i].toLocaleString()}（50日平均の${fmt(C.v[i]/va[k],2)}倍）`;
  tip.style.display="block";tip.style.left=Math.min(mx+12,W-190)+"px";tip.style.top="10px"};
 ov.onmouseleave=()=>{o.clearRect(0,0,W,H);tip.style.display="none"};
 const tch=e=>{const t=e.touches[0];if(!t)return;ov.onmousemove({clientX:t.clientX});e.preventDefault()};
 ov.ontouchstart=tch;ov.ontouchmove=tch;ov.ontouchend=()=>setTimeout(()=>{o.clearRect(0,0,W,H);tip.style.display="none"},1500);}
document.querySelectorAll(".rng button").forEach(b=>b.onclick=()=>{span=+b.dataset.n;document.querySelectorAll(".rng button").forEach(x=>x.classList.toggle("on",x==b));if(selCode&&D.charts[selCode])draw(D.charts[selCode])});
const mob=()=>window.matchMedia("(max-width:1000px)").matches;
function toChart(){if(mob())$("chartbox").scrollIntoView({behavior:"smooth",block:"start"})}
$("back").onclick=()=>{const t=document.querySelector("#tbl tr.sel")||$("tbl");document.querySelector("main").scrollIntoView({behavior:"smooth",block:"start"});setTimeout(()=>t.scrollIntoView({block:"nearest"}),400)};
window.onresize=()=>{if(selCode&&D.charts[selCode])draw(D.charts[selCode])};
legend();head();tabs();table();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description="SEPAデイリーダッシュボード")
    ap.add_argument("--universe", default=os.path.join(HERE, "nikkei225.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "sepa_dashboard.html"))
    ap.add_argument("--reports-dir", default=os.path.join(HERE, "reports"),
                    help="日付つきコピーの保存先（GitHub Pages なら docs/reports）")
    ap.add_argument("--no-open", action="store_true", help="作ったあとブラウザで開かない")
    ap.add_argument("--csv-dir", help="テスト用：yfinanceの代わりに <ticker>.csv を読む")
    ap.add_argument("--fumi", default=os.path.join(HERE, "fumi", "fumi_data.json"),
                    help="fumi_build.py が作ったJSON（なければふみ式タブは「計算できなかった」表示）")
    ap.add_argument("--f7", default=os.path.join(HERE, "f7", "f7_data.json"),
                    help="f7_build.py が作ったJSON（なければF7タブは「計算できなかった」表示）")
    ap.add_argument("--crash", default=os.path.join(HERE, "crash", "crash_data.json"),
                    help="crash_build.py が作ったJSON（なければ急落タブは「計算できなかった」表示）")
    ap.add_argument("--earn", default=os.path.join(HERE, "earnings", "earnings_data.json"),
                    help="earnings_build.py が作ったJSON（なければ決算予定タブは「取得できなかった」表示）")
    ap.add_argument("--bo5", default=os.path.join(HERE, "breakout5", "breakout5_data.json"),
                    help="breakout5_build.py が作ったJSON（なければ強ブレイクタブは「計算できなかった」表示）")
    args = ap.parse_args()

    universe = load_universe(args.universe)
    tickers = [f"{c}.T" for c, _ in universe]
    key = os.environ.get("JQUANTS_API_KEY", "").strip()
    benches: dict[str, pd.DataFrame | None] = {}
    if key and not args.csv_dir:
        source = "J-Quants"
        data = fetch_jquants([c for c, _ in universe], key)
        benches["日経平均"] = fetch_n225_yf()
        benches["TOPIX"] = fetch_topix(key)
    else:
        source = "テスト用CSV" if args.csv_dir else "yfinance"
        data = fetch_all(tickers + [BENCH], args.csv_dir)
        benches["日経平均"] = data.pop(BENCH, None)
    if not data:
        sys.exit("株価が1銘柄も取れなかったよ。APIキーやネット接続を確認してね。")
    missing = [t for t in tickers if t not in data]
    print(f"取得できた銘柄: {len(data)} / {len(tickers)}", file=sys.stderr)
    if missing:
        print(f"取れなかった銘柄: {' '.join(missing)}", file=sys.stderr)

    t, charts = build(universe, data, None)
    data_date = max(df.index[-1] for df in data.values()).date()
    today = data_date.isoformat()
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    intraday = (data_date == now.date()) and (now.hour * 60 + now.minute < 15 * 60 + 30)

    hist_dir = os.path.join(HERE, "history")
    lists, prev = mark_new(t, make_lists(t), hist_dir, today)
    if not intraday:
        save_history(t, lists, hist_dir, today)

    f7_lists, f7_charts, f7_kpi = load_f7(args.f7, today)
    for k, v in f7_charts.items():
        charts.setdefault(k, v)  # 225銘柄はダッシュボードのチャート、それ以外はF7側のチャート
    fumi_lists, fumi_kpi = load_fumi(args.fumi, today)
    crash_lists, crash_charts, crash_kpi = load_crash(args.crash, today)
    bo5_lists, bo5_kpi = load_bo5(args.bo5, today)
    earn_lists, earn_next, earn_kpi = load_earn(args.earn, today)
    crash_lists = add_next_earnings(crash_lists, earn_next)
    bo5_lists = add_next_earnings(bo5_lists, earn_next)
    for k, v in crash_charts.items():
        charts.setdefault(k, v)  # 225銘柄はダッシュボードのチャート、KOKUSAIなどは急落リバウンド側のチャート
    meta = dict(date=today, generated=now.strftime("%Y-%m-%d %H:%M"), prev=prev, intraday=intraday,
                source=source, f7=f7_kpi, fumi=fumi_kpi, crash=crash_kpi, bo5=bo5_kpi, earn=earn_kpi,
                earnNext={c: dict(d=v["d"], k=v["k"]) for c, v in earn_next.items()})
    html = render(t, lists, charts, benches, meta, list(f7_lists) + list(fumi_lists) + list(crash_lists) + list(bo5_lists) + list(earn_lists))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    rep_dir = args.reports_dir
    os.makedirs(rep_dir, exist_ok=True)
    for fp in sorted(glob.glob(os.path.join(rep_dir, "sepa_*.html")))[:-29]: os.remove(fp)  # 30日分だけ残す
    with open(os.path.join(rep_dir, f"sepa_{today}.html"), "w", encoding="utf-8") as f:
        f.write(html)

    print("\n=== 今日のまとめ ===")
    for lid, title, _, sub in lists:
        if lid == "all":
            continue
        names = "、".join(f"{r.name}({r.code})" for r in sub.head(8).itertuples())
        print(f"{title} {len(sub)}件  {names}{' …' if len(sub) > 8 else ''}")
    for L in list(f7_lists) + list(fumi_lists) + list(crash_lists) + list(bo5_lists) + list(earn_lists):
        print(f"{L['title']} {L['n']}件")
    print(f"\nダッシュボード: {args.out}")
    if intraday:
        print("※取引時間中のデータだから、履歴（history）には保存してないよ。15:30以降にもう一度動かしてね。")
    if not args.no_open:
        webbrowser.open("file://" + os.path.abspath(args.out))


if __name__ == "__main__":
    main()
