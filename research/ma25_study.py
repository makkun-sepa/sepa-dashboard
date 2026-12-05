#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
25日線は機能するのか？（全上場銘柄・上場廃止を含む、J-Quantsの日足）

調べること（どれも翌営業日の寄りで買い、N営業日目の引けで売り。往復0.2%差引）
  1. 25日線乖離率（終値÷25日線−1）の水準ごとの、その後の成績
  2. 上昇トレンド中（25日線が上向き、終値＞75日線）の「25日線タッチ」で買う
       反発：安値が25日線以下、終値は25日線以上
       割れ：終値が25日線を下回った
  3. 終値が25日線を下から上に抜けた日に買う
比べる相手：同じ条件（上昇トレンドなど）の日に毎日ただ買った場合（全日は5営業日おきに抽出）
対象：売買代金20日平均2億円以上
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jq_sepa_margin_study_v2 as base  # noqa: E402

HS = [5, 10, 20]


def fwd(O, C, I, J, h, cost):
    return C[I + h, J] / O[I + 1, J] - 1 - cost


def summarize(name, I, J, O, C, td, cost, oos):
    rows = []
    for per, msk in [("全期間", np.ones(len(I), bool)), ("〜2024", td[I] < oos), ("2025〜", td[I] >= oos)]:
        r = {"条件": name, "期間": per, "件数": int(msk.sum())}
        for h in HS:
            v = fwd(O, C, I[msk], J[msk], h, cost)
            v = v[np.isfinite(v) & (np.abs(v) < 2)]
            r[f"{h}日平均%"] = round(v.mean() * 100, 2) if len(v) else np.nan
            r[f"{h}日勝率%"] = round((v > 0).mean() * 100) if len(v) else np.nan
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=float, default=10)
    ap.add_argument("--cache", default=str(ROOT / "jq_cache"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--min-turnover", type=float, default=2e8)
    ap.add_argument("--cost", type=float, default=0.002)
    ap.add_argument("--oos-start", default="2025-01-01")
    a = ap.parse_args()
    today = pd.Timestamp.today().normalize()
    if a.demo:
        client = base.FakeClient(n_codes=200, n_days=800)
        cache = Path(a.cache) / "_demo_ma25"
        weekdays = client.all_weekdays
        a.min_turnover = 0
    else:
        key = base._clean_key(os.environ.get("JQUANTS_API_KEY"))
        client = base.JQClient(key)
        cache = Path(a.cache)
        weekdays = list(pd.bdate_range(today - pd.DateOffset(years=a.years) + pd.Timedelta(days=14),
                                       today - pd.Timedelta(days=1)))
    bars = base.fetch_by_date(client, cache, "bars", base.EP_BARS, weekdays, base.BAR_COLS, "日足", refresh_last=1)
    p = base.build_panels(bars)
    del bars
    O, H, L, C, Va = (p[k] for k in ("O", "H", "L", "C", "Va"))
    td = C.index
    T = len(td)
    print(f"日足：{td[0].date()}〜{td[-1].date()}、{C.shape[1]}銘柄")
    m25 = C.rolling(25, min_periods=25).mean()
    m75 = C.rolling(75, min_periods=75).mean()
    liq = (Va.rolling(20, min_periods=10).mean() >= a.min_turnover).values
    ok_t = np.zeros(T, bool)
    ok_t[80:T - max(HS)] = True
    valid = liq & ok_t[:, None] & np.isfinite(O.shift(-1).values) & np.isfinite(m75.values)
    Ov, Cv, Lv, M25, M75 = O.values, C.values, L.values, m25.values, m75.values
    dev = Cv / M25 - 1
    rising = M25 > np.roll(M25, 5, axis=0)
    rising[:5] = False
    upt = rising & (Cv > M75)
    oos = pd.Timestamp(a.oos_start)
    sample = np.zeros(T, bool)
    sample[::5] = True
    rows = []

    def add(name, mask):
        I, J = np.nonzero(mask & valid)
        rows.extend(summarize(name, I, J, Ov, Cv, td, a.cost, oos))

    # 1. 乖離率
    add("全日（比較用）", sample[:, None] & np.ones_like(valid))
    edges = [-1, -0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15, 10]
    labels = ["−15%以下", "−15〜−10%", "−10〜−5%", "−5〜0%", "0〜+5%", "+5〜+10%", "+10〜+15%", "+15%以上"]
    for lo, hi_, lb in zip(edges[:-1], edges[1:], labels):
        add(f"乖離率 {lb}", (dev > lo) & (dev <= hi_))
    # 2. 上昇トレンド中の25日線タッチ
    prev_above = np.roll(Cv > M25, 1, axis=0)
    add("上昇トレンド中・毎日（比較用）", upt & sample[:, None])
    add("上昇トレンド中・25日線タッチして反発", upt & prev_above & (Lv <= M25) & (Cv >= M25))
    add("上昇トレンド中・25日線を終値で割れた", upt & prev_above & (Cv < M25))
    # 3. 下から上抜け
    prev_below = np.roll(Cv < M25, 1, axis=0)
    add("終値が25日線を上抜け（全体）", prev_below & (Cv > M25))
    add("終値が25日線を上抜け（75日線の上）", prev_below & (Cv > M25) & (Cv > M75))
    add("終値が25日線を上抜け（75日線の下）", prev_below & (Cv > M25) & (Cv < M75))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    for per in ["全期間", "〜2024", "2025〜"]:
        print(f"\n===== {per} =====")
        print(df[df["期間"] == per].drop(columns="期間").to_string(index=False))


if __name__ == "__main__":
    main()
