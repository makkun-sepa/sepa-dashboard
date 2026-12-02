#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SEPAブレイクアウト × 信用残 イベントスタディ（J-Quants API v2 / Standardプラン想定）

やること
  1. 全上場銘柄の日足（未調整OHLC＋調整係数）を日付ごとに取得してキャッシュ
  2. 調整係数から分割調整済み株価を自前で計算
     （APIのAdj値は「取得した時点」基準なので、キャッシュを継ぎ足すとズレるため）
  3. ミネルヴィニのトレンドテンプレート＋RS＋出来高を伴う新高値ブレイクをイベントとして抽出
  4. 信用残（週末残高）を「公表後に使える日」でas-of結合（ルックアヘッド防止）
  5. 信用倍率・信用買残の出来高日数・買残の4週変化などで5分位に分け、
     翌日寄り付きエントリー後のリターン（対ユニバース平均の超過）と簡易トレード成績を比較
  6. インサンプル / アウトオブサンプルに分けて安定性を確認

使い方
  pip install pandas numpy requests matplotlib
  python3 jq_sepa_margin_study_v2.py          # 起動するとAPIキーを聞かれる（保存すれば次回から省略）
  python3 jq_sepa_margin_study_v2.py --demo   # APIを使わず合成データで動作確認だけ
  初回は取得に30〜60分くらい（以後はキャッシュ）

  主なオプションは python jq_sepa_margin_study.py -h を参照。

注意
  ・検証用のコードであり、売買の推奨ではありません。
  ・イベント同士の保有期間が重なるので、t値は楽観的に出ます（目安として見る）。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://api.jquants.com"
EP_BARS = "/v2/equities/bars/daily"
EP_MARGIN = "/v2/markets/margin-interest"
EP_MASTER = "/v2/equities/master"

BAR_COLS = ["Date", "Code", "O", "H", "L", "C", "Vo", "Va", "AdjFactor"]
MARGIN_COLS = ["Date", "Code", "PubDate", "IssType", "LongVol", "ShrtVol"]
MASTER_COLS = ["Date", "Code", "CoName", "S33Nm", "Mkt", "MktNm", "Mrgn", "ProdCat"]


# ---------------------------------------------------------------------------
# APIキーの取得（入力ミスに強くする）
# ---------------------------------------------------------------------------
KEY_FILE = Path.home() / ".jquants_api_key"


class APIBadRequest(Exception):
    pass


def _clean_key(k):
    if k is None:
        return None
    return k.strip().strip('"').strip("'").strip()


def _key_problem(k):
    if not k:
        return "空っぽ"
    bad = [ch for ch in k if not ("!" <= ch <= "~")]
    if bad:
        if any(ord(ch) > 127 for ch in bad):
            return f"日本語や全角の文字が{len(bad)}文字まざってる"
        return "スペースや改行がまざってる"
    if len(k) < 16:
        return f"短すぎる（{len(k)}文字）"
    return None


def get_api_key(cli_key):
    for src, k in [("--api-key", cli_key), ("環境変数JQUANTS_API_KEY", os.environ.get("JQUANTS_API_KEY"))]:
        k = _clean_key(k)
        if k:
            prob = _key_problem(k)
            if prob is None:
                return k
            print(f"[APIキー] {src} のキーは使えない形でした（{prob}）→ 無視して入力し直してもらうね")
    if KEY_FILE.exists():
        k = _clean_key(KEY_FILE.read_text(encoding="utf-8", errors="ignore"))
        if _key_problem(k) is None:
            print(f"[APIキー] 保存済みのキー（{KEY_FILE}）を使います")
            return k
    import getpass
    for _ in range(5):
        k = _clean_key(getpass.getpass("J-QuantsのAPIキーを貼ってEnter（貼っても画面には表示されません）: "))
        prob = _key_problem(k)
        if prob is None:
            print(f"  → OK！{len(k)}文字のキーを受け取りました")
            ans = input("このMacに保存して、次回から入力を省略する？ [y/n]: ").strip().lower()
            if ans.startswith("y"):
                KEY_FILE.write_text(k, encoding="utf-8")
                os.chmod(KEY_FILE, 0o600)
                print(f"  → {KEY_FILE} に保存しました（自分だけが読める設定）")
            return k
        print(f"  × そのキーは使えない形みたい（{prob}）。ダッシュボードのコピーボタンでコピーし直してね")
    sys.exit("キーの入力に5回失敗したので終了します")


# ---------------------------------------------------------------------------
# APIクライアント
# ---------------------------------------------------------------------------
class JQClient:
    """J-Quants API v2 クライアント（レート制御・429待機・ページネーション対応）"""

    def __init__(self, api_key: str, min_interval: float = 0.6):
        import requests

        self._requests = requests
        self.s = requests.Session()
        self.s.headers["x-api-key"] = api_key
        self.min_interval = min_interval  # Standardは120回/分 → 0.6秒間隔で約100回/分
        self._last = 0.0

    def _wait(self):
        dt = time.monotonic() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()

    def get_all(self, path: str, params: dict) -> list[dict]:
        params = dict(params)
        rows: list[dict] = []
        while True:
            for attempt in range(8):
                self._wait()
                try:
                    r = self.s.get(BASE_URL + path, params=params, timeout=60)
                except self._requests.RequestException as e:
                    print(f"  通信エラー({e.__class__.__name__}) → {10 * (attempt + 1)}秒後に再試行")
                    time.sleep(10 * (attempt + 1))
                    continue
                if r.status_code == 429:
                    # Retry-Afterは返らない。公式推奨は1分以上、確実には約2分
                    print("  429（レート制限）→ 120秒待機")
                    time.sleep(120)
                    continue
                if r.status_code >= 500:
                    time.sleep(15 * (attempt + 1))
                    continue
                if r.status_code == 401:
                    sys.exit("\n[エラー] APIキーが違うか、無効になっています。ダッシュボードでキーを確認してね。\n"
                             f"  保存したキーを消すときは: rm {KEY_FILE}")
                if r.status_code == 403:
                    sys.exit(f"\n[エラー] アクセスが拒否されました（403）: {r.text[:300]}\n"
                             "  契約プランで取れないデータか、キーの問題かも。")
                if r.status_code == 400:
                    raise APIBadRequest(r.text[:300])
                if r.status_code != 200:
                    raise RuntimeError(f"{path} {params} -> HTTP {r.status_code}: {r.text[:300]}")
                break
            else:
                raise RuntimeError(f"リトライ上限に到達: {path} {params}")
            js = r.json()
            rows.extend(js.get("data", []))
            pk = js.get("pagination_key")
            if not pk:
                break
            params["pagination_key"] = pk
        return rows


class FakeClient:
    """--demo 用：APIと同じ形のレスポンスを合成データで返す"""

    def __init__(self, n_codes: int = 300, n_days: int = 1100, seed: int = 7):
        rng = np.random.default_rng(seed)
        end = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
        days = pd.bdate_range(end=end, periods=n_days)
        holidays = set(rng.choice(len(days), size=n_days // 40, replace=False))
        self.trading_days = [d for k, d in enumerate(days) if k not in holidays]
        self.all_weekdays = list(days)
        T = len(self.trading_days)
        codes = [f"{1300 + 7 * k:04d}0" for k in range(n_codes)]
        self.codes = codes

        # 銘柄ごとにドリフトが時々切り替わるランダムウォーク（ブレイクが起きるように）
        regime = rng.normal(0, 0.0015, size=(T // 60 + 1, n_codes))
        drift = np.repeat(regime, 60, axis=0)[:T]
        rets = drift + rng.normal(0, 0.02, size=(T, n_codes))
        close = 1000 * np.exp(np.cumsum(rets, axis=0)) * rng.uniform(0.3, 3, n_codes)
        opn = close * np.exp(rng.normal(0, 0.006, size=close.shape))
        high = np.maximum(opn, close) * np.exp(np.abs(rng.normal(0, 0.01, size=close.shape)))
        low = np.minimum(opn, close) * np.exp(-np.abs(rng.normal(0, 0.01, size=close.shape)))
        vol = rng.lognormal(12, 0.6, size=close.shape) * (1 + 3 * (rets > 0.03))
        factor = np.ones_like(close)
        # 1銘柄目に1:2分割を入れて、調整ロジックのテストにする
        sp = T // 2
        for arr in (opn, high, low, close):
            arr[sp:, 0] /= 2
        vol[sp:, 0] *= 2
        factor[sp, 0] = 0.5
        self.bars = {}
        for t, d in enumerate(self.trading_days):
            self.bars[d.strftime("%Y-%m-%d")] = [
                dict(Date=d.strftime("%Y-%m-%d"), Code=c, O=opn[t, j], H=high[t, j], L=low[t, j],
                     C=close[t, j], Vo=vol[t, j], Va=vol[t, j] * close[t, j], AdjFactor=factor[t, j])
                for j, c in enumerate(codes)
            ]
        self.vol = vol
        self.rng = rng

    def get_all(self, path: str, params: dict) -> list[dict]:
        d = pd.Timestamp(params["date"]).strftime("%Y-%m-%d")
        if path == EP_BARS:
            return self.bars.get(d, [])
        if path == EP_MASTER:
            return [dict(Date=d, Code=c, CoName=f"デモ{c}", S33Nm="デモ業種", Mkt="0111",
                         MktNm="プライム", Mrgn="2", ProdCat="011") for c in self.codes]
        if path == EP_MARGIN:
            if d not in self.bars:
                return []
            t = [x.strftime("%Y-%m-%d") for x in self.trading_days].index(d)
            out = []
            for j, c in enumerate(self.codes):
                adv = self.vol[max(0, t - 20):t + 1, j].mean()
                out.append(dict(Date=d, Code=c, PubDate=None, IssType="2",
                                LongVol=float(adv * self.rng.uniform(0.5, 8)),
                                ShrtVol=float(adv * self.rng.uniform(0.0, 3))))
            return out
        raise ValueError(path)


# ---------------------------------------------------------------------------
# 取得＆キャッシュ
# ---------------------------------------------------------------------------
def _cache_path(cache: Path, kind: str, d: pd.Timestamp) -> Path:
    return cache / kind / f"{d:%Y%m%d}.pkl.gz"


def fetch_by_date(client, cache: Path, kind: str, path: str, dates, keep_cols, label: str,
                  refresh_last: int = 0) -> pd.DataFrame:
    """日付ごとにAPIを叩いてキャッシュ。空（休日など）も空ファイルとしてキャッシュする。"""
    dates = list(dates)
    todo = [d for d in dates if not _cache_path(cache, kind, d).exists()]
    todo += [d for d in dates[-refresh_last:] if refresh_last and d not in todo]
    if todo:
        print(f"[{label}] {len(todo)}日分を取得します（キャッシュ済み {len(dates) - len(todo)}日）")
    t0 = time.time()
    skipped = 0
    for k, d in enumerate(todo, 1):
        try:
            rows = client.get_all(path, {"date": d.strftime("%Y%m%d")})
        except APIBadRequest as e:
            skipped += 1
            if skipped <= 3:
                print(f"  {d:%Y-%m-%d} はスキップ（400: {e}）")
            continue
        df = pd.DataFrame(rows)
        df = df[[c for c in keep_cols if c in df.columns]] if len(df) else pd.DataFrame(columns=keep_cols)
        f = _cache_path(cache, kind, d)
        f.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(f)
        if k % 50 == 0 or k == len(todo):
            el = time.time() - t0
            print(f"  {label}: {k}/{len(todo)}  経過{el / 60:.1f}分  残り目安{el / k * (len(todo) - k) / 60:.1f}分")
    if skipped:
        print(f"  ※ {skipped}日分は取得できずスキップ（プランの期間外など）")
    frames = []
    for d in dates:
        f = _cache_path(cache, kind, d)
        if f.exists():
            df = pd.read_pickle(f)
            if len(df):
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=keep_cols)


# ---------------------------------------------------------------------------
# パネル作成・指標計算
# ---------------------------------------------------------------------------
def build_panels(bars: pd.DataFrame) -> dict[str, pd.DataFrame]:
    bars = bars.copy()
    bars["Date"] = pd.to_datetime(bars["Date"])
    bars["Code"] = bars["Code"].astype(str)
    for c in ["O", "H", "L", "C", "Vo", "Va", "AdjFactor"]:
        bars[c] = pd.to_numeric(bars[c], errors="coerce")
    bars = bars.drop_duplicates(["Date", "Code"], keep="last")

    def P(col):
        return bars.pivot(index="Date", columns="Code", values=col).sort_index()

    F = P("AdjFactor").fillna(1.0)
    # 権利落ち日 s の調整係数 f_s は、s より前の価格に掛かる → G_t = Π_{s>t} f_s
    G = F.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
    panels = {
        "O": P("O") * G, "H": P("H") * G, "L": P("L") * G, "C": P("C") * G,
        "V": P("Vo") / G,          # 調整後出来高
        "Va": P("Va"),             # 売買代金（調整不要）
        "G": G,
    }
    # 調整ミス検知：1日で±60%超の動きがある件数
    lr = np.log(panels["C"] / panels["C"].shift(1))
    big = int((lr.abs() > np.log(1.6)).sum().sum())
    print(f"[診断] 調整後終値で1日±60%超の変動: {big}件（多すぎる場合は調整係数の扱いを確認）")
    return panels


def compute_signals(p: dict, args, stock_cols: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    C, H, V, Va = p["C"], p["H"], p["V"], p["Va"]

    def sma(n):
        return C.rolling(n, min_periods=int(n * 0.9)).mean()

    s50, s150, s200 = sma(50), sma(150), sma(200)
    hi52 = C.rolling(252, min_periods=200).max()
    lo52 = C.rolling(252, min_periods=200).min()

    trend = ((C > s150) & (C > s200) & (s150 > s200) & (s200 > s200.shift(20))
             & (s50 > s150) & (C > s50) & (C >= 1.3 * lo52) & (C >= 0.75 * hi52))

    # IBD風RS（直近3か月に重み）→ 当日の全銘柄内パーセンタイル
    rs_raw = (0.4 * C / C.shift(63) + 0.2 * C / C.shift(126)
              + 0.2 * C / C.shift(189) + 0.2 * C / C.shift(252))
    rs = rs_raw.rank(axis=1, pct=True)

    pivot = H.shift(1).rolling(args.breakout_lookback, min_periods=int(args.breakout_lookback * 0.9)).max()
    vavg = V.shift(1).rolling(50, min_periods=40).mean()
    breakout = (C > pivot) & (V >= args.vol_mult * vavg)

    adv = Va.rolling(20, min_periods=15).mean()
    universe = (adv >= args.min_turnover * 1e8)
    universe.loc[:, ~universe.columns.isin(stock_cols)] = False

    signal = trend & (rs >= args.rs_min) & breakout & universe
    return signal, universe


def extract_events(signal: pd.DataFrame, cooldown: int) -> tuple[np.ndarray, np.ndarray]:
    I, J = np.nonzero(signal.values)
    order = np.lexsort((I, J))
    I, J = I[order], J[order]
    keep = np.zeros(len(I), dtype=bool)
    last_j, last_i = -1, -10 ** 9
    for k in range(len(I)):
        if J[k] != last_j:
            last_j, last_i = J[k], -10 ** 9
        if I[k] - last_i > cooldown:
            keep[k] = True
            last_i = I[k]
    return I[keep], J[keep]


def forward_returns(p: dict, universe: pd.DataFrame, I, J, horizons, args) -> pd.DataFrame:
    O, H, L, C = (p[k].values for k in ("O", "H", "L", "C"))
    T = O.shape[0]
    dates, codes = p["C"].index, p["C"].columns
    out = pd.DataFrame({"Date": dates[I], "Code": codes[J], "i": I, "j": J})
    ok = I + 1 < T
    entry = np.full(len(I), np.nan)
    entry[ok] = O[I[ok] + 1, J[ok]]
    out["entry"] = entry

    for h in horizons:
        # ベンチマーク：その日のユニバース（流動性条件を満たす全銘柄）の同期間・等ウェイト平均
        Rh = (p["C"].shift(-h) / p["O"].shift(-1) - 1).where(universe)
        bench = Rh.mean(axis=1).values
        ex = np.full(len(I), np.nan)
        r = np.full(len(I), np.nan)
        okh = I + h < T
        r[okh] = C[I[okh] + h, J[okh]] / entry[okh] - 1
        ex[okh] = r[okh] - bench[I[okh]]
        out[f"ret{h}"] = r
        out[f"ex{h}"] = ex

    # 簡易トレード：翌日寄りで買い、-stop%で損切り（ギャップダウンは寄りで約定）、最大N日で引け決済
    tr = np.full(len(I), np.nan)
    hold = np.full(len(I), np.nan)
    for k, (i, j) in enumerate(zip(I, J)):
        e = entry[k]
        if np.isnan(e) or i + args.max_hold >= T:
            continue
        stop = e * (1 - args.stop)
        px, last_c = np.nan, np.nan
        for n, d in enumerate(range(i + 1, i + 1 + args.max_hold), 1):
            o, l, c = O[d, j], L[d, j], C[d, j]
            if np.isnan(l):
                continue
            if l <= stop:
                px = min(o, stop) if not np.isnan(o) else stop
                break
            last_c = c
        else:
            px = last_c
        if not np.isnan(px):
            tr[k] = px / e - 1 - args.cost
            hold[k] = n
    out["trade"] = tr
    out["hold"] = hold
    return out


# ---------------------------------------------------------------------------
# 信用残
# ---------------------------------------------------------------------------
def prepare_margin(m: pd.DataFrame, p: dict, args, master_mrgn: pd.Series) -> pd.DataFrame:
    if m.empty:
        return m
    m = m.copy()
    m["Date"] = pd.to_datetime(m["Date"])
    m["Code"] = m["Code"].astype(str)
    for c in ["LongVol", "ShrtVol"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    td = p["C"].index
    G, V = p["G"], p["V"]

    # --- 使える日（known）を決める：ルックアヘッド防止の肝 ---
    pos = td.searchsorted(m["Date"].values)
    known_pos = pos + args.margin_lag  # 旧仕様（週次）はPubDateが無いので基準日＋N営業日
    if "PubDate" in m.columns:
        pub = pd.to_datetime(m["PubDate"], errors="coerce")
        has = pub.notna().values
        known_pos = np.where(has, td.searchsorted(pub.fillna(pd.Timestamp("1900-01-01")).values) + 1, known_pos)
    ok = known_pos < len(td)
    m = m.loc[ok].copy()
    m["known"] = td[known_pos[ok]]

    # --- 分割調整（株数ベースの残高を調整後出来高と同じ基準に） ---
    di = td.get_indexer(m["Date"])
    cj = G.columns.get_indexer(m["Code"])
    valid = (di >= 0) & (cj >= 0)
    g = np.full(len(m), np.nan)
    g[valid] = G.values[di[valid], cj[valid]]
    advV = V.rolling(20, min_periods=15).mean().values
    adv = np.full(len(m), np.nan)
    adv[valid] = advV[di[valid], cj[valid]]

    m["LongAdj"] = m["LongVol"] / g
    m["ShrtAdj"] = m["ShrtVol"] / g
    m["long_days"] = m["LongAdj"] / adv            # 信用買残が平均出来高の何日分か
    m["short_days"] = m["ShrtAdj"] / adv           # 信用売残が平均出来高の何日分か
    m["margin_ratio"] = m["LongVol"] / m["ShrtVol"].where(m["ShrtVol"] > 0)  # 信用倍率
    m = m.sort_values(["Code", "Date"])
    prev = m.groupby("Code")["LongAdj"].shift(4)
    prev_d = m.groupby("Code")["Date"].shift(4)
    gap_ok = (m["Date"] - prev_d) <= pd.Timedelta(days=35)
    m["long_chg_4w"] = (m["LongAdj"] / prev - 1).where(gap_ok)

    if "IssType" not in m.columns:
        m["IssType"] = np.nan
    m["IssType"] = m["IssType"].astype("object").where(m["IssType"].notna(), m["Code"].map(master_mrgn))
    keep = ["known", "Code", "Date", "IssType", "LongVol", "ShrtVol",
            "margin_ratio", "long_days", "short_days", "long_chg_4w"]
    return m[keep].rename(columns={"Date": "MarginDate"})


def attach_margin(ev: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    if m.empty:
        return ev
    ev = ev.sort_values("Date")
    m = m.sort_values("known")
    out = pd.merge_asof(ev, m, left_on="Date", right_on="known", by="Code",
                        direction="backward", tolerance=pd.Timedelta(days=21))
    return out.sort_values(["Date", "Code"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 集計
# ---------------------------------------------------------------------------
def stats(d: pd.DataFrame, hz: int) -> pd.Series:
    ex, r, tr = d[f"ex{hz}"].dropna(), d[f"ret{hz}"].dropna(), d["trade"].dropna()
    pos, neg = tr[tr > 0].sum(), -tr[tr < 0].sum()
    return pd.Series({
        "n": len(ex),
        f"超過{hz}日_平均%": ex.mean() * 100,
        f"超過{hz}日_中央%": ex.median() * 100,
        f"勝率{hz}日%": (r > 0).mean() * 100,
        "t値(参考)": ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex))) if len(ex) > 2 else np.nan,
        "トレード平均%": tr.mean() * 100,
        "トレード勝率%": (tr > 0).mean() * 100,
        "PF": pos / neg if neg > 0 else np.nan,
    })


def bucket_table(df: pd.DataFrame, col: str, hz: int, q: int) -> pd.DataFrame | None:
    d = df.dropna(subset=[col, f"ex{hz}"]).copy()
    if len(d) < q * 15:
        return None
    d["bucket"] = pd.qcut(d[col].rank(method="first"), q, labels=[f"Q{k}" for k in range(1, q + 1)])
    rows = []
    for b, g in d.groupby("bucket", observed=True):
        s = stats(g, hz)
        s["範囲"] = f"{g[col].min():.2f}〜{g[col].max():.2f}"
        s.name = b
        rows.append(s)
    t = pd.DataFrame(rows)
    t["n"] = t["n"].astype(int)
    return t[["範囲"] + [c for c in t.columns if c != "範囲"]]


FEATURES = [
    ("margin_ratio", "信用倍率（買残÷売残）※貸借銘柄のみ", True),
    ("long_days", "信用買残 ÷ 20日平均出来高（何日分のしこりか）", False),
    ("short_days", "信用売残 ÷ 20日平均出来高（踏み上げ燃料）※貸借銘柄のみ", True),
    ("long_chg_4w", "信用買残の4週変化率", False),
]


def report(ev: pd.DataFrame, args, out_dir: Path) -> str:
    hz = args.main_horizon
    lines = []
    oos = pd.Timestamp(args.oos_start)
    periods = [("全期間", ev), (f"IS（〜{oos:%Y-%m-%d}前）", ev[ev["Date"] < oos]),
               (f"OOS（{oos:%Y-%m-%d}〜）", ev[ev["Date"] >= oos])]

    lines.append("=" * 100)
    lines.append("SEPAブレイクアウト × 信用残 イベントスタディ")
    lines.append(f"条件: RS≥{args.rs_min:.0%} / {args.breakout_lookback}日高値ブレイク / 出来高≥{args.vol_mult}倍 / "
                 f"売買代金20日平均≥{args.min_turnover}億円 / クールダウン{args.cooldown}日")
    lines.append(f"エントリー: シグナル翌日寄り付き  主評価: {hz}日後引け（対ユニバース等ウェイト平均の超過）")
    lines.append(f"トレード: 損切り-{args.stop:.0%} / 最大{args.max_hold}日 / 往復コスト{args.cost:.2%}")
    lines.append("=" * 100)

    base = pd.DataFrame([stats(d, hz).rename(name) for name, d in periods])
    base["n"] = base["n"].astype(int)
    lines.append("\n■ ベースライン（ブレイクアウト全体）")
    lines.append(base.round(2).to_string())

    if "margin_ratio" in ev.columns:
        cov = ev["long_days"].notna().mean() * 100
        lines.append(f"\n信用データ結合率: {cov:.1f}%")
        for col, title, lend_only in FEATURES:
            d0 = ev[ev["IssType"].astype(str) == "2"] if lend_only else ev
            lines.append("\n" + "-" * 100)
            lines.append(f"■ {title}  （Q1=小さい → Q5=大きい）")
            for name, _ in periods:
                d = d0 if name == "全期間" else (d0[d0["Date"] < oos] if name.startswith("IS") else d0[d0["Date"] >= oos])
                t = bucket_table(d, col, hz, args.quantiles)
                lines.append(f"\n  [{name}]")
                lines.append("  サンプル不足" if t is None else t.round(2).to_string())
                if t is not None and name == "全期間":
                    t.to_csv(out_dir / f"bucket_{col}.csv", encoding="utf-8-sig")
    text = "\n".join(lines)
    (out_dir / "report.txt").write_text(text, encoding="utf-8")
    return text


def plot(ev: pd.DataFrame, args, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for fam in ["Hiragino Sans", "Hiragino Maru Gothic Pro", "Yu Gothic", "Noto Sans CJK JP", "IPAexGothic"]:
        try:
            from matplotlib import font_manager
            font_manager.findfont(fam, fallback_to_default=False)
            plt.rcParams["font.family"] = fam
            break
        except Exception:
            continue
    hz = args.main_horizon
    feats = [f for f in FEATURES if f[0] in ev.columns]
    if not feats:
        return
    fig, axes = plt.subplots(1, len(feats), figsize=(4.2 * len(feats), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (col, title, lend_only) in zip(axes, feats):
        d = ev[ev["IssType"].astype(str) == "2"] if lend_only else ev
        t = bucket_table(d, col, hz, args.quantiles)
        if t is None:
            ax.set_title(title.split("（")[0] + "\n(サンプル不足)", fontsize=9)
            continue
        y = t[f"超過{hz}日_平均%"]
        ax.bar(t.index, y, color=["#c0504d" if v < 0 else "#4f81bd" for v in y])
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_title(title.split("（")[0], fontsize=9)
    axes[0].set_ylabel(f"{hz}日 超過リターン平均 (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "buckets.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="SEPAブレイクアウト × 信用残 イベントスタディ（J-Quants v2）")
    today = pd.Timestamp.today().normalize()
    ap.add_argument("--start", default=None, help="取得開始日（既定: 10年前＋2週間 = Standardの上限内）")
    ap.add_argument("--end", default=None, help="取得終了日（既定: 前日）")
    ap.add_argument("--cache", default=os.environ.get("JQ_CACHE_DIR", "./jq_cache"))
    ap.add_argument("--out", default="./out_sepa_margin")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--demo", action="store_true", help="APIを使わず合成データで動作確認")
    ap.add_argument("--refresh-last", type=int, default=0, help="直近N日分はキャッシュがあっても取り直す")
    # シグナル条件
    ap.add_argument("--rs-min", type=float, default=0.70)
    ap.add_argument("--breakout-lookback", type=int, default=50, help="何日高値のブレイクか")
    ap.add_argument("--vol-mult", type=float, default=1.5, help="出来高が50日平均の何倍以上か")
    ap.add_argument("--min-turnover", type=float, default=5.0, help="20日平均売買代金の下限（億円）")
    ap.add_argument("--cooldown", type=int, default=20, help="同一銘柄の再シグナルを無視する営業日数")
    ap.add_argument("--no-prodcat-filter", action="store_true", help="ProdCat=011（内国株）での絞り込みをしない")
    # 評価
    ap.add_argument("--main-horizon", type=int, default=20)
    ap.add_argument("--stop", type=float, default=0.08)
    ap.add_argument("--max-hold", type=int, default=20)
    ap.add_argument("--cost", type=float, default=0.002, help="往復コスト（スリッページ込み）")
    ap.add_argument("--margin-lag", type=int, default=3,
                    help="週次信用残（PubDate無し）を基準日から何営業日後のシグナルから使うか。"
                         "金曜基準→翌週第2営業日夕方公表なので3が保守的")
    ap.add_argument("--oos-start", default="2023-01-01")
    ap.add_argument("--quantiles", type=int, default=5)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        client = FakeClient()
        cache = Path(args.cache) / "_demo"
        weekdays = client.all_weekdays
        args.min_turnover = 0.0
        print("*** デモモード（合成データ）: 結果に意味はありません。動作確認用です ***")
    else:
        client = JQClient(get_api_key(args.api_key))
        cache = Path(args.cache)
        start = pd.Timestamp(args.start) if args.start else today - pd.DateOffset(years=10) + pd.Timedelta(days=14)
        end = pd.Timestamp(args.end) if args.end else today - pd.Timedelta(days=1)
        weekdays = list(pd.bdate_range(start, end))

    # 1) 日足（休日は空で返るので、平日を全部叩いてキャッシュ）
    bars = fetch_by_date(client, cache, "bars", EP_BARS, weekdays, BAR_COLS, "日足",
                         refresh_last=args.refresh_last)
    if bars.empty:
        sys.exit("日足が取得できませんでした")
    p = build_panels(bars)
    td = p["C"].index
    print(f"[日足] {td[0]:%Y-%m-%d}〜{td[-1]:%Y-%m-%d}  {len(td)}営業日 × {p['C'].shape[1]}銘柄")

    # 2) 上場銘柄一覧（四半期ごと。上場廃止銘柄も拾うため複数時点）
    qdates = list(pd.Series(td).groupby(pd.Series(td).dt.to_period("Q")).first())
    master = fetch_by_date(client, cache, "master", EP_MASTER, qdates, MASTER_COLS, "銘柄一覧")
    master["Code"] = master["Code"].astype(str)
    master = master.sort_values("Date").drop_duplicates("Code", keep="last")
    if "ProdCat" in master.columns:
        print("[銘柄一覧] ProdCat内訳:", master["ProdCat"].value_counts().head(8).to_dict())
    if args.no_prodcat_filter or "ProdCat" not in master.columns:
        stock_cols = p["C"].columns
    else:
        stock_cols = pd.Index(master.loc[master["ProdCat"].astype(str) == "011", "Code"])
    master_mrgn = master.set_index("Code")["Mrgn"] if "Mrgn" in master.columns else pd.Series(dtype=object)

    # 3) シグナル
    signal, universe = compute_signals(p, args, stock_cols)
    I, J = extract_events(signal, args.cooldown)
    print(f"[シグナル] ブレイクアウト {len(I)}件（クールダウン後）")
    if len(I) == 0:
        sys.exit("イベントが0件。条件を緩めてね（--rs-min / --vol-mult / --min-turnover など）")
    horizons = sorted({5, 10, 20, 40, args.main_horizon})
    ev = forward_returns(p, universe, I, J, horizons, args)

    # 4) 信用残（週の最終営業日だけ取得。2026/9/25以降は日次だが、比較の一貫性のため週次に揃える）
    wk = pd.Series(td)
    week_ends = list(wk.groupby(wk.dt.to_period("W-SUN")).max())
    margin = fetch_by_date(client, cache, "margin", EP_MARGIN, week_ends, MARGIN_COLS, "信用残")
    m = prepare_margin(margin, p, args, master_mrgn)
    ev = attach_margin(ev, m)

    if "CoName" in master.columns:
        ev = ev.merge(master[["Code", "CoName", "S33Nm"]], on="Code", how="left")
    ev.drop(columns=["i", "j"]).to_csv(out_dir / "events.csv", index=False, encoding="utf-8-sig")

    text = report(ev, args, out_dir)
    print("\n" + text)
    plot(ev, args, out_dir)
    print(f"\n出力: {out_dir.resolve()}  (events.csv / report.txt / bucket_*.csv / buckets.png)")


if __name__ == "__main__":
    main()
