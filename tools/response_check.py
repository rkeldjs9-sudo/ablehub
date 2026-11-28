# response_check.py : response_matrix.csv 를 자동 점검 (GPT 호출 없음)
# 실행:  py response_check.py [response_matrix.csv]   -> response_check.txt
import csv, re, sys, collections, statistics
path = sys.argv[1] if len(sys.argv) > 1 else "response_matrix.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))

# 사용자 감정/상태를 사실처럼 말하는 표현 (규칙 4 위반 후보)
BANNED = [r"하셨겠", r"하신가 ?봐", r"하시군요", r"기분이 .{0,6}(신데|시군요|좋으|안 좋)", r"느낌이 드네요",
          r"슬프", r"화가 나", r"걱정하지 마", r"놀라셨", r"불안하"]
LIST_RE = re.compile(r"(^|\s)\d+\.\s|[•·▪●■]|(^|\s)[-*]\s")
def sents(t): return [s for s in re.split(r"(?<=[.!?요다])\s+", t.strip()) if s]

out = []
def p(s=""): out.append(s); print(s)

p(f"=== 응답 자동 점검 ({len(rows)}행, {path}) ===")
p("※ 단어 규칙으로 찾는 1차 점검입니다. 걸리지 않았다고 문제가 없다는 뜻은 아닙니다.\n")

# 1) 감정 단정 표현
p("[1] 감정 단정 표현 (감정별 걸린 응답 수 / 전체)")
hit_rows = []
by_emo = collections.defaultdict(list)
for r in rows: by_emo[r["emotion"]].append(r)
for emo, rs in by_emo.items():
    hits = [r for r in rs if any(re.search(b, r["answer"]) for b in BANNED)]
    p(f"  {emo:9s} {len(hits)}/{len(rs)}")
    hit_rows += hits
for r in hit_rows[:10]:
    p(f"    - {r['emotion']} {r['confidence']} | {r['answer'][:70]}")

# 2) 목록·기호
p("\n[2] 번호/기호 목록 포함 (음성으로 읽히는 응답에는 부적절)")
n = [r for r in rows if LIST_RE.search(r["answer"])]
p(f"  {len(n)}/{len(rows)}" + ("".join(f"\n    - {r['emotion']} | {r['answer'][:60]}" for r in n[:5])))

# 3) 감정별 길이(문장 수, 글자 수)
p("\n[3] 감정별 평균 길이 (문장 수 / 글자 수)  -> 모드 간 길이 차이가 의도대로인지")
for emo, rs in by_emo.items():
    p(f"  {emo:9s} {statistics.mean(len(sents(r['answer'])) for r in rs):.1f} 문장 / {statistics.mean(len(r['answer']) for r in rs):.0f} 자")

# 4) 같은 문구 반복 (감정별 시작/끝 문장이 질문과 무관하게 반복되는지)
p("\n[4] 같은 문구 반복 (한 감정에서 같은 첫/끝 문장이 2번 이상 나온 수)")
bad = 0
for emo, rs in by_emo.items():
    ends = collections.Counter(sents(r["answer"])[-1] for r in rs if sents(r["answer"]))
    starts = collections.Counter(sents(r["answer"])[0] for r in rs if sents(r["answer"]))
    for kind, c in (("끝", ends), ("시작", starts)):
        for s, k in c.items():
            if k >= 2 and len(s) >= 6:
                bad += 1; p(f"  {emo:9s} {kind} x{k}: {s[:50]}")
if not bad: p("  없음")

# 5) 위기 태그: 위기 모드가 아닌데 붙었거나, 위기 모드인데 없는 경우
p("\n[5] [위기감지] 태그: 일반 응답에서 붙은 경우(오탐 후보)")
t = [r for r in rows if "[위기감지]" in r["answer"] and r["mode"] != "CRISIS_SAFETY"]
p(f"  {len(t)}건" + "".join(f"\n    - {r['emotion']} {r['confidence']} | {r['answer'][:60]}" for r in t[:5]))

# 6) 같은 질문의 감정 간 응답 유사도 (자카드, 어절 기준) -> 너무 같으면 정책 효과 없음
p("\n[6] 같은 질문 내 감정 간 평균 유사도 (NEUTRAL 대비, 1에 가까울수록 NEUTRAL과 거의 같음)")
def toks(s): return set(re.findall(r"[가-힣A-Za-z0-9]+", s))
base = {(r["question"], r["confidence"]): toks(r["answer"]) for r in rows if r["emotion"] == "NEUTRAL"}
for emo, rs in by_emo.items():
    if emo == "NEUTRAL": continue
    sims = []
    for r in rs:
        b = base.get((r["question"], r["confidence"]))
        if b:
            a = toks(r["answer"]); sims.append(len(a & b) / max(1, len(a | b)))
    if sims: p(f"  {emo:9s} {statistics.mean(sims):.2f}")
open("response_check.txt", "w", encoding="utf-8").write("\n".join(out))
p("\n저장: response_check.txt")
