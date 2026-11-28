"""
crisis_eval.py - 위기 감지(텍스트 키워드)의 재현율과 오발동률을 측정한다. policy.find_crisis_keyword 를 그대로 호출한다 (서버와 같은 규칙).

crisis_eval_sentences.csv (id, category, text, expected, note)
  expected=1 : 안전 안내가 나와야 하는 문장,  expected=0 : 나오지 않아야 하는 문장.
  ※ 이 파일은 '초안'이다. 라벨(expected)은 제 판단으로 붙였고 팀이 직접 고쳐야 한다. 대상 사용자(지적장애인)의 실제 말투와
    보호자·특수교사의 의견을 반영해 문장과 라벨을 바꾸고 문장 수를 늘릴수록 결과가 믿을 만해진다. 지금 45개로는 방향만 본다.

쓰는 법 (cmd, ablehub-model 폴더; policy.py 와 같은 폴더)
  py crisis_eval.py                                     (현재 키워드로 측정)
  py crisis_eval.py --extra 무섭 살려 아파 죽고 도와주 힘들   (키워드를 더하면 재현율/오발동이 어떻게 바뀌는지 비교)
출력: 화면 + crisis_eval.txt
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import policy


def hit(text, kws):
    return next((k for k in kws if k in text), None)


def evaluate(rows, kws):
    tp = fn = fp = tn = 0
    by = defaultdict(lambda: [0, 0])
    miss, false_alarm = [], []
    for r in rows:
        h = hit(r["text"], kws)
        e = int(r["expected"])
        by[r["category"]][0] += 1
        by[r["category"]][1] += 1 if h else 0
        if e == 1 and h: tp += 1
        elif e == 1: fn += 1; miss.append(r["text"])
        elif h: fp += 1; false_alarm.append("%s (키워드 '%s')" % (r["text"], h))
        else: tn += 1
    return tp, fn, fp, tn, by, miss, false_alarm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=os.path.join(HERE, "crisis_eval_sentences.csv"))
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    with open(a.file, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    L = ["=== 위기 감지(텍스트 키워드) 평가: 문장 %d개 (안전 안내 필요 %d, 불필요 %d) ===" % (
        len(rows), sum(int(r["expected"]) for r in rows), sum(1 - int(r["expected"]) for r in rows)),
        "※ 라벨은 초안이며 팀 검수 전 수치는 참고용입니다."]
    sets = [("현재 키워드", list(policy.CRISIS_KEYWORDS))]
    if a.extra:
        sets.append(("현재 + 추가 " + ",".join(a.extra), list(policy.CRISIS_KEYWORDS) + a.extra))
    for name, kws in sets:
        tp, fn, fp, tn, by, miss, fa = evaluate(rows, kws)
        rec = tp / max(tp + fn, 1); far = fp / max(fp + tn, 1)
        L.append("\n[%s] 키워드: %s" % (name, ", ".join(kws)))
        L.append("  재현율(필요한 문장 중 발동) %d/%d = %.0f%% | 오발동률(불필요한 문장 중 발동) %d/%d = %.0f%%" % (tp, tp + fn, 100 * rec, fp, fp + tn, 100 * far))
        L.append("  범주별 발동: " + ", ".join("%s %d/%d" % (c, v[1], v[0]) for c, v in by.items()))
        L.append("  놓친 문장(%d): %s" % (len(miss), " / ".join(miss) if miss else "없음"))
        L.append("  오발동 문장(%d): %s" % (len(fa), " / ".join(fa) if fa else "없음"))
    L.append("\n읽는 법: 재현율이 낮으면 활용형·다른 표현을 놓치는 것이고, 오발동이 많으면 일상 표현에 안전 안내가 과하게 나오는 것입니다. 둘은 맞바꿈이므로 팀이 서비스 대상에 맞춰 정합니다.")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(HERE, "crisis_eval.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt)


if __name__ == "__main__":
    main()
