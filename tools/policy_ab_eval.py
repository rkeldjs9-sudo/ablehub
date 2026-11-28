"""
policy_ab_eval.py - '감정 맞춤 응답'이 '일반 응답'보다 나은지 사람이 블라인드로 비교하기 위한 시트를 만들고 점수를 집계한다.

각 시나리오(policy_scenarios.csv: 발화, 음성 감정, 확신도)에 대해 GPT 응답 두 개를 만든다.
  맞춤 : 서버 정책이 고르는 모드(SAD_EMPATHETIC 등)로 만든 응답
  일반 : NEUTRAL_ASSISTANT 모드로 만든 응답
A/B 순서는 무작위로 섞고, 어느 쪽이 맞춤인지는 별도 파일(policy_ab_key.csv)에만 적는다. 평가자에게는 policy_ab_sheet.csv 만 준다.

쓰는 법 (cmd, ablehub-model 폴더; gpt_service.py, policy.py, .env 와 같은 폴더)
  py policy_ab_eval.py gen              : 시트 생성 (시나리오 20개 x 응답 2개 = GPT 40번 호출, 비용 소액)
  (평가자가 policy_ab_sheet.csv 의 평가 열을 채움: 엑셀로 열 때 UTF-8 이면 그대로, 깨지면 '데이터 > 텍스트/CSV 가져오기' 에서 UTF-8)
  py policy_ab_eval.py score 채운시트.csv  : 집계 (맞춤이 이긴 비율, 감정별, 평가자 수)

평가자 안내 (시트 맨 위 설명과 같음)
  - 사용자 발화와 응답 A, B 를 읽고 '공감/적절함'과 '쉽고 편안함'을 각각 1~5점으로 매기고, 더 나은 쪽(A/B/차이없음)을 고릅니다.
  - 대상 사용자(지적장애인)를 가장 잘 아는 보호자·특수교사 1~2명이 포함되면 결과의 가치가 크게 올라갑니다.
판정은 결과를 보기 전에 정한다: 맞춤 승률(차이없음 제외)이 60% 이상이고 평가자 3명 이상일 때 '맞춤 응답이 도움이 된다고 볼 만하다', 40% 미만이면 '일반 응답이 낫거나 차이 없음',
  그 사이는 '차이를 단정할 수 없음'. 시나리오 20개 x 평가자 수가 작아 통계적 결론은 아니다.
"""
import asyncio
import csv
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gpt_service
import policy

SC = os.path.join(HERE, "policy_scenarios.csv")
SHEET = os.path.join(HERE, "policy_ab_sheet.csv")
KEY = os.path.join(HERE, "policy_ab_key.csv")
HEADER_NOTE = "평가 방법: 발화와 응답 A, B 를 읽고 공감_적절_A/B, 쉬움_A/B 에 1~5점을, 더나은쪽 에 A 또는 B 또는 차이없음 을 적으세요. 어느 쪽이 어떤 응답인지는 알려 주지 않습니다."


async def make_pair(row, rng):
    emo, conf, text = row["emotion"], float(row["confidence"]), row["text"]
    tailored_mode = policy.MODE_BY_EMOTION.get(emo)
    if not tailored_mode:
        raise SystemExit("감정 %s 는 맞춤 모드가 없어 비교할 수 없습니다 (policy.MODE_BY_EMOTION)" % emo)
    sp_t = gpt_service.build_system_prompt(tailored_mode, emo, conf)
    sp_n = gpt_service.build_system_prompt(policy.NEUTRAL_MODE)
    r_t = await gpt_service.ask_gpt(sp_t, [], text)
    r_n = await gpt_service.ask_gpt(sp_n, [], text)
    pair = [("맞춤", r_t), ("일반", r_n)]
    rng.shuffle(pair)
    return tailored_mode, pair


def gen():
    if not gpt_service.key_loaded():
        raise SystemExit(".env 에 OPENAI_API_KEY 가 없습니다.")
    rng = random.Random(2026)
    with open(SC, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    sheet, key = [], []
    for r in rows:
        mode, pair = asyncio.run(make_pair(r, rng))
        sheet.append([r["id"], r["text"], pair[0][1], pair[1][1], "", "", "", "", ""])
        key.append([r["id"], r["emotion"], r["confidence"], mode, "A" if pair[0][0] == "맞춤" else "B"])
        print("  시나리오 %s 완료" % r["id"])
    with open(SHEET, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow([HEADER_NOTE])
        w.writerow(["id", "사용자 발화", "응답 A", "응답 B", "공감_적절_A", "공감_적절_B", "쉬움_A", "쉬움_B", "더나은쪽"])
        w.writerows(sheet)
    with open(KEY, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "emotion", "confidence", "tailored_mode", "tailored_is"])
        w.writerows(key)
    print("저장: policy_ab_sheet.csv (평가자에게 전달), policy_ab_key.csv (평가자에게 보여 주지 말 것)")


def read_sheet(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    start = next(i for i, r in enumerate(rows) if r and r[0] == "id")
    hdr = rows[start]
    return [dict(zip(hdr, r)) for r in rows[start + 1:] if r and r[0].strip()]


def score(paths):
    with open(KEY, newline="", encoding="utf-8-sig") as fh:
        key = {r["id"]: r for r in csv.DictReader(fh)}
    wins = defaultdict(lambda: [0, 0, 0])  # 맞춤 승, 일반 승, 차이없음
    pts = defaultdict(lambda: [[], [], [], []])  # 맞춤 공감, 일반 공감, 맞춤 쉬움, 일반 쉬움
    for p in paths:
        for r in read_sheet(p):
            k = key.get(r["id"])
            ch = (r.get("더나은쪽") or "").strip().upper()
            if not k or ch not in ("A", "B", "차이없음", "차이 없음"):
                continue
            emo = k["emotion"]
            if ch.startswith("차이"):
                wins[emo][2] += 1
            else:
                wins[emo][0 if ch == k["tailored_is"] else 1] += 1
            def num(x):
                try: return float(x)
                except Exception: return None
            a_e, b_e, a_s, b_s = num(r.get("공감_적절_A")), num(r.get("공감_적절_B")), num(r.get("쉬움_A")), num(r.get("쉬움_B"))
            t = k["tailored_is"]
            tail_e, neut_e = (a_e, b_e) if t == "A" else (b_e, a_e)
            tail_s, neut_s = (a_s, b_s) if t == "A" else (b_s, a_s)
            for lst, v in zip(pts[emo], (tail_e, neut_e, tail_s, neut_s)):
                if v is not None: lst.append(v)
    L = ["=== 응답 정책 블라인드 비교 (평가 시트 %d개) ===" % len(paths)]
    tw = nw = dr = 0
    for emo, (a, b, c) in sorted(wins.items()):
        tw += a; nw += b; dr += c
        m = lambda l: ("%.2f" % (sum(l) / len(l))) if l else "-"
        L.append("  %-6s 맞춤 승 %d | 일반 승 %d | 차이없음 %d | 공감·적절 맞춤 %s 대 일반 %s | 쉬움 맞춤 %s 대 일반 %s" % (
            emo, a, b, c, m(pts[emo][0]), m(pts[emo][1]), m(pts[emo][2]), m(pts[emo][3])))
    decided = tw + nw
    rate = tw / decided if decided else float("nan")
    L.append("\n전체: 맞춤 승 %d, 일반 승 %d, 차이없음 %d | 맞춤 승률(차이없음 제외) %.0f%%" % (tw, nw, dr, 100 * rate if decided else float("nan")))
    if decided == 0:
        L.append("  => 집계할 응답이 없습니다.")
    elif len(paths) >= 3 and rate >= 0.6:
        L.append("  => 맞춤 응답이 도움이 된다고 볼 만합니다 (표본이 작아 통계적 결론은 아님).")
    elif rate < 0.4:
        L.append("  => 일반 응답이 낫거나 차이가 없어 보입니다.")
    else:
        L.append("  => 차이를 단정할 수 없습니다 (평가자 수 %d명, 승률 %.0f%%)." % (len(paths), 100 * rate))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(HERE, "policy_ab_result.txt"), "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "gen":
        gen()
    elif len(sys.argv) >= 3 and sys.argv[1] == "score":
        score(sys.argv[2:])
    else:
        print(__doc__)
