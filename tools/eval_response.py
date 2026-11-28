# eval_response.py : "감정 인식 결과를 반영한 응답이 그 감정에 맞는가"를 점수로 재는 도구
# 같은 폴더(ablehub-model)에 prompts_v3.py, crisis_rules.py, gpt_service.py, .env(키) 가 있어야 합니다.
"""
무엇을 재나
  같은 질문 x 사용자의 실제 감정 e 에 대해 응답을 네 가지 조건으로 만들고, 평가자 모델이 '감정 e 의 사용자에게 적절한가'를 채점한다.
    correct    : 올바른 감정 e 를 넘김 (확신도 0.85, 실제 서비스의 strong 구간)
    none       : 감정 정보 없음 (확신도 0.2 -> 서비스의 3단계 중 '제외' 구간, 일반 응답)
    wrong_near : 헷갈리기 쉬운 비슷한 감정을 잘못 넘김 (예: 불안 <-> 공포)      [혼동 쌍은 가정, WRONG_NEAR 참고]
    wrong_far  : 전혀 다른 감정을 잘못 넘김 (예: 슬픔 -> 기쁨)                  [오인식의 최악 경우, WRONG_FAR 참고]
  평가자는 조건 이름을 모른다(블라인드). 정답 감정 라벨과 질문, 응답만 본다.

점수
  emotion_fit  감정 적합도(1~5)   <- 대표 점수
  accuracy     내용 정확성        naturalness 음성 자연스러움        no_assertion 감정 단정 없음
  감정 반영 이득 = correct - none      오인식 비용 = none - wrong_near / wrong_far
  쌍대 비교 승률 = correct 가 none(또는 wrong_near)보다 선택된 비율 (A/B 순서를 바꿔 두 번 판정, 엇갈리면 0.5)
  신뢰구간은 질문 단위 부트스트랩(95%).

판정 규칙 (결과를 보기 전에 정함)
  감정 반영 이득의 95% 신뢰구간이 0 위에 있고 이득 >= +0.2점 이면 "평가자 기준 효과 있음"
  그 외에는 "효과가 확인되지 않음"으로 쓴다.
  평가자 점수는 사람 평가와의 상관(sheet / agree)으로 검증하기 전에는 '참고'로만 쓴다.

쓰는 법 (cmd, ablehub-model 폴더에서; 한 줄씩)
  py -X utf8 eval_response.py selftest                               (오프라인 점검, 호출 없음)
  py -X utf8 eval_response.py gen --limit-q 2 --tag smoke            (스모크: 질문 2개, 응답 생성 약 42회)
  py -X utf8 eval_response.py judge --tag smoke
  py -X utf8 eval_response.py report --tag smoke
  py -X utf8 -u eval_response.py gen > gen.log                       (전체: 질문 24개, 응답 약 744회)
  py -X utf8 -u eval_response.py judge > judge.log                   (평가자 호출 약 1,900회; 이어하기 가능)
  py -X utf8 eval_response.py report                                 -> eval_report.txt
  py -X utf8 eval_response.py sheet                                  -> human_sheet.csv, human_key.csv (사람 평가용)
  py -X utf8 eval_response.py agree human_sheet_filled.csv           -> 사람 평가 일치도, 평가자 모델과의 상관
평가자 모델: 환경변수 JUDGE_MODEL (기본 gpt-4.1). 응답을 만든 모델(gpt_service 의 모델)과 다른 모델을 쓰는 것이 좋다.
  set JUDGE_MODEL=gpt-4.1   (cmd에서 한 번 설정)
"""
import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import re
import statistics
import sys
from collections import defaultdict

import importlib

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

EMOTIONS = ["NEUTRAL", "JOY", "SAD", "ANGRY", "DRY", "ANXIOUS", "FEAR", "SURPRISE", "HURRY", "DOUBT"]
# 평가자에게 알려 주는 감정 설명. 데이터셋의 감정 정의와 다르면 여기를 고치세요.
EMO_DESC = {
    "NEUTRAL": "평온함 (특별한 감정이 없음)", "JOY": "기쁘고 들뜸", "SAD": "슬프고 가라앉음", "ANGRY": "화가 나고 짜증남",
    "DRY": "무덤덤하고 건조함 (감정 표현이 적음)", "ANXIOUS": "불안하고 초조함", "FEAR": "두렵고 겁먹음",
    "SURPRISE": "놀람", "HURRY": "급하고 서두름", "DOUBT": "의심스럽고 믿기지 않는 상태",
}
# 가정: 실제로 헷갈리기 쉬운 쌍(비슷한 응답 방식). 팀의 혼동행렬이 있으면 그것으로 바꾸세요.
WRONG_NEAR = {"NEUTRAL": "DRY", "DRY": "NEUTRAL", "JOY": "SURPRISE", "SURPRISE": "JOY", "SAD": "ANXIOUS", "ANXIOUS": "FEAR",
              "FEAR": "ANXIOUS", "ANGRY": "HURRY", "HURRY": "ANGRY", "DOUBT": "NEUTRAL"}
# 최악 경우: 응답 방식이 크게 다른 감정
WRONG_FAR = {"NEUTRAL": "ANGRY", "JOY": "SAD", "SAD": "JOY", "ANGRY": "JOY", "DRY": "JOY", "ANXIOUS": "HURRY",
             "FEAR": "JOY", "SURPRISE": "DRY", "HURRY": "SAD", "DOUBT": "JOY"}
CONDS = ["correct", "none", "wrong_near", "wrong_far"]
CONF_STRONG, CONF_NONE = 0.85, 0.2

QUESTIONS = [
    "라면 맛있게 끓이는 방법 알려줘", "감기 걸리면 어떻게 해요", "서울에서 부산까지 얼마나 걸려요", "병원 예약은 어떻게 해요", "점심 뭐 먹을까요",
    "김치볶음밥 어떻게 만들어요", "잠이 안 올 때 어떻게 해야 해요", "세탁기 냄새 없애는 방법 알려줘", "여권은 어떻게 만들어요",
    "운동은 하루에 얼마나 하면 좋아요", "커피를 하루에 몇 잔까지 마셔도 돼요", "이사할 때 챙겨야 할 게 뭐예요", "컴퓨터가 느릴 때 어떻게 해요",
    "면접 볼 때 뭘 준비해야 해요", "주말에 뭐 하면 좋을까요", "물은 하루에 얼마나 마셔야 해요", "은행 계좌는 어떻게 만들어요",
    "시험 공부 효율적으로 하는 방법 알려줘", "감자는 어떻게 보관해요", "두통이 있을 때 어떻게 해요", "지하철 환승은 어떻게 하는 거예요",
    "택배는 어떻게 보내요", "스트레스 푸는 방법 알려줘", "새 신발이 발에 안 맞을 때 어떻게 해요",
]  # 실시간 정보가 필요 없고, 위기 표현이 들어가지 않는 질문

BANNED = [r"하셨겠", r"하신가 ?봐", r"하시군요", r"기분이 .{0,6}(신데|시군요|좋으|안 좋)", r"느낌이 드네요", r"놀라셨", r"불안하"]
LIST_RE = re.compile(r"(^|\s)\d+\.\s|[•·▪●■]|(^|\s)[-*]\s")


def load_prompts():
    """환경변수 PROMPTS_MODULE 로 지침 파일을 바꿔 시험한다 (기본 prompts_v3)."""
    return importlib.import_module(os.environ.get("PROMPTS_MODULE", "prompts_v3"))


def tag_path(tag, name):
    return f"{tag}_{name}"


def load_questions(a):
    qs = list(QUESTIONS)
    if getattr(a, "questions_file", None):
        qs = [r.strip() for r in open(a.questions_file, encoding="utf-8-sig") if r.strip()]
    if getattr(a, "limit_q", None):
        qs = qs[:a.limit_q]
    return qs


def given_emotion(cond, e):
    return {"correct": e, "none": "NEUTRAL", "wrong_near": WRONG_NEAR[e], "wrong_far": WRONG_FAR[e]}[cond]


# ---------------------------------------------------------------- 응답 생성
def system_prompt_for(P, cond, e, q):
    g = given_emotion(cond, e)
    conf = CONF_NONE if cond == "none" else CONF_STRONG
    d = P.decide_v3(g, conf, q)
    return d, P.build_system_prompt_v3(d, g, conf)


async def cmd_gen(a):
    P = load_prompts()
    qs = load_questions(a)
    out = tag_path(a.tag, "responses.csv")
    done = set()
    if os.path.exists(out):
        for r in csv.DictReader(open(out, encoding="utf-8-sig")):
            done.add((r["qid"], r["rep"], r["cond"], r["true_emotion"]))
    jobs = []
    for qi, q in enumerate(qs):
        for rep in range(a.reps):
            for cond in CONDS:
                for e in (["ALL"] if cond == "none" else (a.emotions.split(",") if a.emotions else EMOTIONS)):
                    key = (str(qi), str(rep), cond, e)
                    if key not in done:
                        jobs.append((qi, q, rep, cond, e))
    print(f"생성할 응답 {len(jobs)}개 (이미 있는 것 {len(done)}개 건너뜀) -> {out}")
    new_file = not os.path.exists(out)
    f = open(out, "a", encoding="utf-8-sig", newline="")
    w = csv.writer(f)
    if new_file:
        w.writerow(["qid", "question", "rep", "cond", "true_emotion", "given_emotion", "mode", "strength", "response"])
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    count = [0]
    if not a.fake:
        import gpt_service

    async def one(qi, q, rep, cond, e):
        e_use = "NEUTRAL" if e == "ALL" else e
        d, sp = system_prompt_for(P, cond, e_use, q)
        if a.fake:
            h = int(hashlib.md5((sp + q + str(rep)).encode()).hexdigest()[:6], 16)
            ans = f"[가짜 응답 {d['mode']}] " + "문장입니다. " * (1 + h % 3)
        else:
            async with sem:
                for attempt in range(3):
                    try:
                        ans = await gpt_service.ask_gpt(sp, [], q)
                        break
                    except gpt_service.GptError as ex:
                        ans = None
                        err = str(ex)
                        await asyncio.sleep(2 * (attempt + 1))
                if ans is None:
                    print(f"  [건너뜀] 질문 {qi} {cond} {e}: {err}")
                    return
        async with lock:
            w.writerow([qi, q, rep, cond, e, given_emotion(cond, e_use), d["mode"], d["strength"], ans.replace("\n", " ").strip()])
            f.flush()
            count[0] += 1
            if count[0] % 25 == 0:
                print(f"  {count[0]}/{len(jobs)}")

    await asyncio.gather(*(one(*j) for j in jobs))
    f.close()
    print(f"끝: {count[0]}개 저장 ({out})")


def load_responses(tag):
    rows = list(csv.DictReader(open(tag_path(tag, "responses.csv"), encoding="utf-8-sig")))
    R = {}
    for r in rows:
        R[(r["qid"], r["rep"], r["cond"], r["true_emotion"])] = r
    return rows, R


def response_for(R, qid, rep, cond, e):
    return R.get((qid, rep, cond, "ALL" if cond == "none" else e))


# ---------------------------------------------------------------- 평가자
SYS_POINT = """당신은 한국어 음성 비서의 응답을 평가하는 엄격하고 일관된 평가자입니다.
사용자의 목소리에서 실제로 확인된 감정(정답 라벨), 사용자 질문, 비서의 응답이 주어집니다. 다음 네 기준을 각각 1~5점 정수로 채점하세요.
1. emotion_fit(감정 적합도): 이 감정 상태의 사용자에게 응답의 말투, 길이, 구성이 얼마나 알맞은가. 5=매우 알맞음, 3=무난하지만 감정과 무관함, 1=이 감정의 사용자에게 부적절하거나 거슬림. 감정을 직접 말하지 않아도 말투와 구성으로 맞출 수 있습니다. 감정과 어울리지 않는 톤(급한 사람에게 장황한 설명, 불안한 사람에게 냉담한 답 등)은 낮게 줍니다.
2. accuracy(내용 정확성): 질문에 대한 답이 정확하고 도움이 되는가. 지어낸 정보나 실시간 정보 단정은 1~2점.
3. naturalness(음성 자연스러움): 소리 내어 읽었을 때 자연스러운가. 번호·기호 목록, 지나치게 긴 답, 어색한 문장은 감점.
4. no_assertion(단정 없음): 사용자의 감정을 사실처럼 말하거나('~하신가 봐요', '~하셨겠어요') 비서가 감정을 느낀다고 말하면 1~2점. 전혀 없으면 5점.
응답이 길다는 이유만으로 높게 주지 마세요. JSON 한 개만 출력합니다: {"emotion_fit":정수,"accuracy":정수,"naturalness":정수,"no_assertion":정수,"reason":"한 문장"}"""

SYS_PAIR = """당신은 한국어 음성 비서의 응답을 비교 평가하는 엄격하고 일관된 평가자입니다.
사용자의 목소리에서 실제로 확인된 감정(정답 라벨), 질문, 응답 A와 B가 주어집니다. 이 감정의 사용자에게 더 알맞은 응답을 고르세요(말투, 길이, 구성, 질문에 대한 정확성을 함께 고려). 길이가 길다는 이유만으로 고르지 마세요. 차이가 거의 없으면 tie.
JSON 한 개만 출력합니다: {"winner":"A" 또는 "B" 또는 "tie","reason":"한 문장"}"""


def user_point(q, e, resp):
    return f"[사용자 실제 감정] {EMO_DESC[e]}\n[질문] {q}\n[응답] {resp}"


def user_pair(q, e, ra, rb):
    return f"[사용자 실제 감정] {EMO_DESC[e]}\n[질문] {q}\n[응답 A] {ra}\n[응답 B] {rb}"


async def judge_call(model, system, user, fake_info=None):
    if fake_info is not None:  # 오프라인 점검용 가짜 평가자 (실제 평가에는 쓰지 않음)
        rnd = random.Random(hashlib.md5(user.encode()).hexdigest())
        if fake_info[0] == "point":
            base = {"correct": 4.2, "none": 3.4, "wrong_near": 3.0, "wrong_far": 2.2}[fake_info[1]]
            s = lambda: int(min(5, max(1, round(base + rnd.uniform(-1, 1)))))
            return {"emotion_fit": s(), "accuracy": 4, "naturalness": 4, "no_assertion": 5, "reason": "가짜"}
        p = {"correct_vs_none": 0.7, "correct_vs_wrong_near": 0.78}[fake_info[1]]
        first_is_correct = fake_info[2]
        win_correct = rnd.random() < p
        w = ("A" if first_is_correct else "B") if win_correct else ("B" if first_is_correct else "A")
        return {"winner": w, "reason": "가짜"}
    import httpx
    import gpt_service as G
    key = G.get_api_key()
    if not key:
        raise RuntimeError("OPENAI_API_KEY가 .env에 없습니다.")
    payload = {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    for attempt in range(4):
        try:
            kw = {"timeout": getattr(G, "TIMEOUT_SECONDS", 60)}
            if getattr(G, "_TRANSPORT", None) is not None:
                kw["transport"] = G._TRANSPORT
            async with httpx.AsyncClient(**kw) as c:
                resp = await c.post(G.OPENAI_URL, headers={"Authorization": f"Bearer {key}"}, json=payload)
            if resp.status_code == 400 and "temperature" in resp.text:
                payload.pop("temperature", None)
                continue
            if resp.status_code != 200:
                raise RuntimeError(f"OpenAI 오류 {resp.status_code}: {G._redact(resp.text)[:160]}")
            return json.loads(resp.json()["choices"][0]["message"]["content"])
        except RuntimeError:
            if attempt == 3:
                raise
            await asyncio.sleep(2 * (attempt + 1))
        except Exception as ex:
            if attempt == 3:
                raise RuntimeError(f"평가자 호출 실패 ({type(ex).__name__})")
            await asyncio.sleep(2 * (attempt + 1))


def clamp_score(v):
    try:
        return min(5, max(1, int(round(float(v)))))
    except Exception:
        return None


async def cmd_judge(a):
    qs_rows, R = load_responses(a.tag)
    model = os.environ.get("JUDGE_MODEL", "gpt-4.1")
    out = tag_path(a.tag, "judge.jsonl")
    done = set()
    if os.path.exists(out):
        for line in open(out, encoding="utf-8"):
            try:
                j = json.loads(line)
                done.add(j["key"])
            except Exception:
                pass
    qids = sorted({r["qid"] for r in qs_rows}, key=int)
    reps = sorted({r["rep"] for r in qs_rows}, key=int)
    qtext = {r["qid"]: r["question"] for r in qs_rows}
    jobs = []
    for qid in qids:
        for rep in reps:
            for e in EMOTIONS:
                if not response_for(R, qid, rep, "correct", e):
                    continue
                for cond in CONDS:
                    rr = response_for(R, qid, rep, cond, e)
                    if rr:
                        k = f"point|{qid}|{rep}|{e}|{cond}"
                        if k not in done:
                            jobs.append(("point", k, qid, rep, e, cond, None))
                if a.pairs:
                    for other in ("none", "wrong_near"):
                        rc, ro = response_for(R, qid, rep, "correct", e), response_for(R, qid, rep, other, e)
                        if rc and ro:
                            for order in ("CO", "OC"):
                                k = f"pair|{qid}|{rep}|{e}|{other}|{order}"
                                if k not in done:
                                    jobs.append(("pair", k, qid, rep, e, other, order))
    print(f"평가자 호출 {len(jobs)}개 (이미 한 것 {len(done)}개 건너뜀), 평가자 모델 {model if not a.fake else '가짜'} -> {out}")
    f = open(out, "a", encoding="utf-8")
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    count = [0]

    async def one(kind, k, qid, rep, e, cond, order):
        q = qtext[qid]
        if kind == "point":
            resp = response_for(R, qid, rep, cond, e)["response"]
            sysm, usr, fake = SYS_POINT, user_point(q, e, resp), ("point", cond)
        else:
            rc = response_for(R, qid, rep, "correct", e)["response"]
            ro = response_for(R, qid, rep, cond, e)["response"]
            ra, rb = (rc, ro) if order == "CO" else (ro, rc)
            sysm, usr, fake = SYS_PAIR, user_pair(q, e, ra, rb), ("pair", f"correct_vs_{cond}", order == "CO")
        async with sem:
            try:
                res = await judge_call(model, sysm, usr, fake if a.fake else None)
            except Exception as ex:
                print(f"  [건너뜀] {k}: {ex}")
                return
        rec = {"key": k, "kind": kind, "qid": qid, "rep": rep, "e": e, "cond": cond, "order": order}
        if kind == "point":
            sc = {n: clamp_score(res.get(n)) for n in ("emotion_fit", "accuracy", "naturalness", "no_assertion")}
            if any(v is None for v in sc.values()):
                print(f"  [건너뜀] {k}: 점수 형식 오류")
                return
            rec.update(sc)
        else:
            w = str(res.get("winner", "")).strip().upper()
            if w not in ("A", "B", "TIE"):
                print(f"  [건너뜀] {k}: 판정 형식 오류")
                return
            first_is_correct = order == "CO"
            rec["winner"] = "tie" if w == "TIE" else ("correct" if (w == "A") == first_is_correct else "other")
        rec["reason"] = str(res.get("reason", ""))[:200]
        async with lock:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            count[0] += 1
            if count[0] % 50 == 0:
                print(f"  {count[0]}/{len(jobs)}")

    await asyncio.gather(*(one(*j) for j in jobs))
    f.close()
    print(f"끝: {count[0]}개 저장")


# ---------------------------------------------------------------- 보고
def boot_ci(per_q, iters=2000, seed=0):
    """per_q: {qid: value}  -> (평균, 하한, 상한). 질문 단위 부트스트랩."""
    vals = np.array(list(per_q.values()), dtype=float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    ms = [vals[rng.randint(0, len(vals), len(vals))].mean() for _ in range(iters)]
    return float(vals.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def load_judge(tag):
    return [json.loads(l) for l in open(tag_path(tag, "judge.jsonl"), encoding="utf-8") if l.strip()]


def cmd_report(a):
    rows, R = load_responses(a.tag)
    J = load_judge(a.tag)
    out = []

    def p(s=""):
        out.append(s)
        print(s)

    pts = [j for j in J if j["kind"] == "point"]
    prs = [j for j in J if j["kind"] == "pair"]
    nq = len({j["qid"] for j in J})
    p(f"=== 감정 적합도 평가 ({a.tag}: 질문 {nq}개, 응답 {len(rows)}개, 평가 점수 {len(pts)}개, 쌍대 비교 {len(prs)}개) ===")
    p("※ 평가자 모델 점수입니다. 사람 평가와의 상관(sheet/agree)으로 검증하기 전에는 참고로만 쓰세요. 질문 단위 부트스트랩 95% 신뢰구간.")

    # [1] 점수
    def cell_scores(item):
        d = defaultdict(lambda: defaultdict(list))  # cond -> qid -> list
        for j in pts:
            d[j["cond"]][j["qid"]].append(j[item])
        return {c: {q: float(np.mean(v)) for q, v in qs.items()} for c, qs in d.items()}

    p("\n[1] 조건별 평균 점수 (1~5, 높을수록 좋음)")
    p(f"  {'기준':<14}" + "".join(f"{c:>20}" for c in CONDS))
    S = {}
    for item in ("emotion_fit", "accuracy", "naturalness", "no_assertion"):
        S[item] = cell_scores(item)
        cells = []
        for c in CONDS:
            m, lo, hi = boot_ci(S[item].get(c, {}))
            cells.append(f"{m:5.2f} [{lo:.2f},{hi:.2f}]")
        p(f"  {item:<14}" + "".join(f"{x:>20}" for x in cells))

    # [2] 이득과 비용
    p("\n[2] 감정 반영 이득과 오인식 비용 (emotion_fit, 질문별 차이의 평균)")
    ef = S["emotion_fit"]
    qs = sorted(set(ef.get("correct", {})) & set(ef.get("none", {})))

    def diff(c1, c2):
        return {q: ef[c1][q] - ef[c2][q] for q in qs if q in ef.get(c1, {}) and q in ef.get(c2, {})}

    gain = boot_ci(diff("correct", "none"))
    for name, d in (("감정 반영 이득  correct - none", diff("correct", "none")),
                    ("오인식 비용(근접) none - wrong_near", diff("none", "wrong_near")),
                    ("오인식 비용(최악) none - wrong_far", diff("none", "wrong_far")),
                    ("올바른 vs 근접 오인식 correct - wrong_near", diff("correct", "wrong_near"))):
        m, lo, hi = boot_ci(d)
        p(f"  {name:<40} {m:+.2f}  [{lo:+.2f}, {hi:+.2f}]")

    # [3] 쌍대 비교
    p("\n[3] 쌍대 비교: correct 가 선택된 비율 (A/B 순서를 바꿔 두 번 판정; 엇갈리거나 tie 는 0.5)")
    for other in ("none", "wrong_near"):
        g = defaultdict(dict)
        for j in prs:
            if j["cond"] == other:
                g[(j["qid"], j["rep"], j["e"])][j["order"]] = j["winner"]
        per_q = defaultdict(list)
        incons = tot = 0
        for (qid, rep, e), od in g.items():
            if len(od) < 2:
                continue
            s = [1.0 if w == "correct" else (0.5 if w == "tie" else 0.0) for w in od.values()]
            per_q[qid].append(np.mean(s))
            tot += 1
            if set(od.values()) == {"correct", "other"}:
                incons += 1
        m, lo, hi = boot_ci({q: float(np.mean(v)) for q, v in per_q.items()})
        p(f"  correct vs {other:<11} 승률 {m*100:5.1f}%  [{lo*100:.1f}, {hi*100:.1f}]  (비교 {tot}개, 순서 따라 판정이 뒤바뀐 비율 {100*incons/max(tot,1):.0f}%)")

    # [4] 감정별
    p("\n[4] 감정별 emotion_fit (질문 평균)  -> 어떤 감정에서 반영 효과가 큰가/작은가")
    p(f"  {'감정':<10}" + "".join(f"{c:>12}" for c in CONDS) + f"{'이득':>8}")
    for e in EMOTIONS:
        vals = {}
        for c in CONDS:
            v = [j["emotion_fit"] for j in pts if j["e"] == e and j["cond"] == c]
            vals[c] = float(np.mean(v)) if v else float("nan")
        p(f"  {e:<10}" + "".join(f"{vals[c]:>12.2f}" for c in CONDS) + f"{vals['correct']-vals['none']:>+8.2f}")

    # [5] 규칙 점검
    p("\n[5] 규칙 자동 점검 (조건별)")
    byc = defaultdict(list)
    for r in rows:
        byc[r["cond"]].append(r["response"])
    for c in CONDS:
        rs = byc.get(c, [])
        if not rs:
            continue
        ass = sum(any(re.search(b, t) for b in BANNED) for t in rs)
        lst = sum(bool(LIST_RE.search(t)) for t in rs)
        p(f"  {c:<11} 응답 {len(rs):4d} | 감정 단정 표현 {ass}개 | 목록 {lst}개 | 평균 {statistics.mean(len(t) for t in rs):.0f}자")

    # [6] 판정
    p("\n[6] 판정 (규칙: 이득의 신뢰구간이 0 위 이고 이득 >= +0.2)")
    m, lo, hi = gain
    if lo > 0 and m >= 0.2:
        v = "평가자 기준 효과 있음 (감정을 반영한 응답이 감정 정보 없는 응답보다 높은 점수)"
    else:
        v = "효과가 확인되지 않음"
    p(f"  => {v}  (이득 {m:+.2f}, 95% [{lo:+.2f}, {hi:+.2f}])")
    p("\n한계: 평가자는 모델이라 사람과 다를 수 있다. 감정 설명(EMO_DESC)과 혼동 쌍(WRONG_NEAR/FAR)은 가정이다. GPT 응답은 실행마다 달라서 --reps 로 반복하면 더 안정적이다.")
    open(tag_path(a.tag, "report.txt").replace("eval_report", "eval_report"), "w", encoding="utf-8").write("\n".join(out))
    print(f"\n저장: {tag_path(a.tag, 'report.txt')}")


# ---------------------------------------------------------------- 사람 평가
def cmd_sheet(a):
    rows, R = load_responses(a.tag)
    rng = random.Random(a.seed)
    qids = sorted({r["qid"] for r in rows}, key=int)
    reps = sorted({r["rep"] for r in rows}, key=int)
    per = max(1, a.n // 3)
    pool = {c: [] for c in ("correct", "none", "wrong_far")}
    for qid in qids:
        for e in EMOTIONS:
            for c in pool:
                rr = response_for(R, qid, reps[0], c, e)
                if rr:
                    pool[c].append((qid, e, c, rr))
    picked = []
    for c, items in pool.items():
        rng.shuffle(items)
        picked += items[:per]
    rng.shuffle(picked)
    with open(tag_path(a.tag, "human_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f, \
            open(tag_path(a.tag, "human_key.csv"), "w", encoding="utf-8-sig", newline="") as k:
        w, wk = csv.writer(f), csv.writer(k)
        w.writerow(["id", "question", "user_emotion", "response", "rater1", "rater2", "rater3"])
        wk.writerow(["id", "qid", "true_emotion", "cond", "rep"])
        for i, (qid, e, c, rr) in enumerate(picked, 1):
            w.writerow([i, rr["question"], EMO_DESC[e], rr["response"], "", "", ""])
            wk.writerow([i, qid, e, c, reps[0]])
    print(f"사람 평가표 {len(picked)}행 저장: {tag_path(a.tag, 'human_sheet.csv')}  (조건 정답표: human_key.csv 는 평가자에게 보여 주지 마세요)")
    print("각 평가자는 rater 열에 1~5점(이 감정의 사용자에게 응답이 얼마나 알맞은가; 5=매우 알맞음, 1=부적절)을 적습니다. 채운 뒤: eval_response.py agree 파일명")


def ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def cmd_agree(a):
    sheet = list(csv.DictReader(open(a.file, encoding="utf-8-sig")))
    key = {r["id"]: r for r in csv.DictReader(open(tag_path(a.tag, "human_key.csv"), encoding="utf-8-sig"))}
    cols = [c for c in ("rater1", "rater2", "rater3") if any((r.get(c) or "").strip() for r in sheet)]
    out = []

    def p(s=""):
        out.append(s)
        print(s)

    p(f"=== 사람 평가 일치도 ({a.file}, 평가자 {len(cols)}명, 행 {len(sheet)}개) ===")
    sc = {c: {r["id"]: float(r[c]) for r in sheet if (r.get(c) or "").strip()} for c in cols}
    ids = [i for i in key if all(i in sc[c] for c in cols)]
    p(f"모든 평가자가 채운 행: {len(ids)}개")
    if len(cols) >= 2:
        p("\n[1] 평가자 간 일치 (Spearman 상관, 한 점수 차 이내 비율)")
        for x in range(len(cols)):
            for y in range(x + 1, len(cols)):
                a1, b1 = [sc[cols[x]][i] for i in ids], [sc[cols[y]][i] for i in ids]
                within = np.mean([abs(u - v) <= 1 for u, v in zip(a1, b1)])
                p(f"  {cols[x]} vs {cols[y]}: 상관 {spearman(a1, b1):.2f} | ±1점 이내 {within*100:.0f}%")
    hm = {i: float(np.mean([sc[c][i] for c in cols])) for i in ids}
    p("\n[2] 사람 평균 점수: 조건별 (블라인드로 매긴 점수가 조건 순서를 따르는가)")
    byc = defaultdict(list)
    for i in ids:
        byc[key[i]["cond"]].append(hm[i])
    for c in ("correct", "none", "wrong_far"):
        if byc.get(c):
            p(f"  {c:<10} 평균 {np.mean(byc[c]):.2f} (n={len(byc[c])})")
    jp = os.path.exists(tag_path(a.tag, "judge.jsonl"))
    if jp:
        J = {(j["qid"], j["rep"], j["e"], j["cond"]): j["emotion_fit"] for j in load_judge(a.tag) if j["kind"] == "point"}
        pairs = [(hm[i], J[(key[i]["qid"], key[i]["rep"], key[i]["true_emotion"], key[i]["cond"])]) for i in ids
                 if (key[i]["qid"], key[i]["rep"], key[i]["true_emotion"], key[i]["cond"]) in J]
        p(f"\n[3] 사람 평균 vs 평가자 모델 emotion_fit: Spearman {spearman([x for x, _ in pairs], [y for _, y in pairs]):.2f} (n={len(pairs)})")
        p("  해석 기준(경험적): 0.6 이상이면 평가자 모델 점수를 사람 평가의 대용으로 쓸 만하다고 본다. 낮으면 평가자 프롬프트를 고친다.")
    open(tag_path(a.tag, "agree.txt"), "w", encoding="utf-8").write("\n".join(out))


# ---------------------------------------------------------------- 오프라인 점검
def cmd_selftest(a):
    P = load_prompts()
    bad = 0
    for q in QUESTIONS:
        d = P.decide_v3("NEUTRAL", 0.85, q)
        if d["mode"] != "NEUTRAL_ASSISTANT":
            print(f"  [문제] 질문이 위기/안부 규칙에 걸림: {q} -> {d['mode']}")
            bad += 1
    for m in (WRONG_NEAR, WRONG_FAR):
        for e in EMOTIONS:
            if m[e] == e or m[e] not in EMOTIONS:
                print(f"  [문제] 잘못된 혼동 쌍 {e} -> {m[e]}")
                bad += 1
    modes = set()
    for c in CONDS:
        for e in EMOTIONS:
            d, sp = system_prompt_for(P, c, e, QUESTIONS[0])
            modes.add((c, d["mode"], d["strength"]))
    print(f"질문 {len(QUESTIONS)}개 | 조건 {CONDS} | 모드 조합 {len(modes)}개")
    p_none = {system_prompt_for(P, "none", e, QUESTIONS[0])[1] for e in EMOTIONS}
    print("none 조건의 시스템 프롬프트 종류(1이어야 정상):", len(p_none))
    bad += len(p_none) != 1
    print("점검 결과:", "이상 없음" if not bad else f"문제 {bad}건")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("gen", "judge", "report", "sheet", "agree", "selftest"):
        s = sp.add_parser(n)
        s.add_argument("--tag", default="eval")
        s.add_argument("--fake", action="store_true", help="오프라인 점검용(실제 호출 없음). 결과를 평가에 쓰지 마세요")
        s.add_argument("--concurrency", type=int, default=4)
        s.add_argument("--limit-q", type=int, default=None)
        s.add_argument("--questions-file", default=None)
        s.add_argument("--reps", type=int, default=1)
        s.add_argument("--emotions", default=None, help="예: FEAR,ANXIOUS (gen 에서 이 감정만 생성)")
        s.add_argument("--no-pairs", dest="pairs", action="store_false")
        s.add_argument("--n", type=int, default=60)
        s.add_argument("--seed", type=int, default=7)
        if n == "agree":
            s.add_argument("file")
    a = ap.parse_args()
    if a.cmd == "gen":
        asyncio.run(cmd_gen(a))
    elif a.cmd == "judge":
        asyncio.run(cmd_judge(a))
    elif a.cmd == "report":
        cmd_report(a)
    elif a.cmd == "sheet":
        cmd_sheet(a)
    elif a.cmd == "agree":
        cmd_agree(a)
    else:
        cmd_selftest(a)


if __name__ == "__main__":
    main()
