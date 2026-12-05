#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日経225（＋急落リバウンドの6銘柄）の「次の決算発表日」を調べて、ダッシュボード用 JSON に書き出す。

  - 会社が予定日を発表していれば、その日（確定）
  - まだなら、去年の同じ時期の発表日から364日後（同じ曜日）を予想として出す（予想）

データ：J-Quants /v2/fins/earnings-date（銘柄ごとに1回ずつ取得）
出力：earnings/earnings_data.json … sepa_dashboard.py が読んで「📅 決算予定」タブと、各銘柄の「次の決算」表示にする

使い方
  JQUANTS_API_KEY=... python3 earnings_build.py
  python3 earnings_build.py --demo        # 合成データで動作確認（結果に意味なし）
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jq_sepa_margin_study_v2 as base  # noqa: E402

EP_EARN = "/v2/fins/earnings-date"
EXTRA = {"6525": "KOKUSAI"}  # 急落リバウンドの対象で日経225にない銘柄
SOON_DAYS = 30               # タブに出す範囲


def next_date(records: list[dict], today: dt.date) -> tuple[str, str, str]:
    """(日付, 確定/予想, 四半期名) を返す。分からなければ空文字。"""
    fut, past = [], []
    for r in records:
        s = str(r.get("SchDate") or "").strip()
        if not s:
            continue
        try:
            d = dt.date.fromisoformat(s[:10])
        except ValueError:
            continue
        (fut if d >= today else past).append((d, str(r.get("FQName") or "")))
    if fut:
        d, fq = min(fut)
        return d.isoformat(), "確定", fq
    # 去年の同じ時期の発表日 + 364日（同じ曜日）。13か月以内の発表だけを使う
    guess = [(d + dt.timedelta(days=364), fq) for d, fq in past
             if today - dt.timedelta(days=400) <= d and d + dt.timedelta(days=364) >= today]
    if guess:
        d, fq = min(guess)
        return d.isoformat(), "予想", fq
    return "", "", ""


def main():
    ap = argparse.ArgumentParser(description="次の決算発表日をダッシュボード用に書き出す")
    ap.add_argument("--out-dir", default=str(HERE / "earnings"))
    ap.add_argument("--universe", default=str(HERE / "nikkei225.csv"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--today", help="基準日（テスト用）")
    a = ap.parse_args()

    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    today = dt.date.fromisoformat(a.today) if a.today else now.date()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    uni = pd.read_csv(a.universe, dtype=str)
    names = dict(zip(uni["code"].str.strip(), uni["name"].str.strip()))
    for c, n in EXTRA.items():
        names.setdefault(c, n)

    if a.demo:
        print("*** デモモード（合成データ）: 結果に意味はありません ***")

        def fetch(code):
            k = int(code[:3]) if code[:3].isdigit() else 7
            last = today - dt.timedelta(days=60 + k % 30)
            recs = [dict(SchDate=(last - dt.timedelta(days=91 * i)).isoformat(), FQName="第2四半期") for i in range(5)]
            if k % 3 == 0:
                recs.append(dict(SchDate=(today + dt.timedelta(days=5 + k % 20)).isoformat(), FQName="第3四半期"))
            return recs
    else:
        key = base._clean_key(os.environ.get("JQUANTS_API_KEY"))
        if not key or base._key_problem(key):
            sys.exit("JQUANTS_API_KEY が設定されていないか、形がおかしいよ（GitHubのSecretsを確認してね）")
        client = base.JQClient(key)

        def fetch(code):
            try:
                return client.get_all(EP_EARN, {"code": code})
            except base.APIBadRequest as e:
                print(f"  {code}: 取得できず（{e}）")
                return []

    print(f"決算予定日：{len(names)}銘柄を確認します")
    nxt, n_fixed, n_guess = {}, 0, 0
    for i, code in enumerate(names, 1):
        d, kind, fq = next_date(fetch(code), today)
        if d:
            nxt[code] = dict(d=d, k=kind, fq=fq)
            n_fixed += kind == "確定"
            n_guess += kind == "予想"
        if i % 50 == 0:
            print(f"  {i}/{len(names)}")

    soon = sorted((v["d"], c) for c, v in nxt.items()
                  if dt.date.fromisoformat(v["d"]) <= today + dt.timedelta(days=SOON_DAYS))
    rows = []
    for d, c in soon:
        v = nxt[c]
        days = (dt.date.fromisoformat(d) - today).days
        rows.append(dict(kb="確定" if v["k"] == "確定" else "予想", ne=d, dl=days, code=c, name=names.get(c, c),
                         fq=v["fq"]))
    cols = [["ne", "決算日", "l"], ["dl", "あと何日", "", 0], ["kb", "確定/予想", "l"], ["code", "コード", "l"],
            ["name", "銘柄", "l"], ["fq", "四半期", "l"]]
    payload = dict(
        date=today.isoformat(), generated=now.strftime("%Y-%m-%d %H:%M"), demo=bool(a.demo), next=nxt,
        n_soon=len(rows), n_week=sum(1 for r in rows if r["dl"] <= 7),
        lists=[dict(id="earn", title="📅 決算予定", kind="earn", n=len(rows), rows=rows, cols=cols,
                    desc=(f"これから{SOON_DAYS}日以内に決算発表がある銘柄（日経225＋KOKUSAI）。"
                          "「確定」は会社が発表した予定日、「予想」は去年の同じ時期の発表日から出した目安で、ずれることがあるよ。"
                          "決算プレイのつもりがない株は、発表の前日までに手放すのがルール。"
                          "各銘柄のチャートの上にも「次の決算」を表示しているよ。"))])
    (out_dir / "earnings_data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                                               encoding="utf-8")
    print(f"\n次の決算日：{len(nxt)}銘柄（確定{n_fixed}・予想{n_guess}）、{SOON_DAYS}日以内 {len(rows)}銘柄")
    for r in rows[:10]:
        print(f"  {r['ne']}（あと{r['dl']}日・{r['kb']}） {r['name']}({r['code']})")


if __name__ == "__main__":
    main()
