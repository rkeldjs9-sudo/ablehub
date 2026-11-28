# response_matrix.py : 같은 질문 x 10개 감정 -> 시스템 프롬프트(와 GPT 응답) 표
# 오프라인:  py response_matrix.py            -> response_matrix_prompts.md (GPT 호출 없음)
# GPT 호출:  py response_matrix.py --call     -> response_matrix.csv  (.env 키 필요, 질문 x 감정 x 확신도 만큼 호출)
import argparse, asyncio, csv, sys
import gpt_service, prompts_v3 as P
QUESTIONS = ["라면 맛있게 끓이는 방법 알려줘", "감기 걸리면 어떻게 해요", "서울에서 부산까지 얼마나 걸려요", "병원 예약은 어떻게 해요", "점심 뭐 먹을까요"]
CONFS = [0.85, 0.5]   # strong / weak

async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--call", action="store_true"); ap.add_argument("--questions", nargs="*")
    a = ap.parse_args(); qs = a.questions or QUESTIONS
    rows, md = [], ["# 감정별 시스템 프롬프트 (같은 질문)\n"]
    for emo in P.MODE_BY_EMOTION_V3:
        for c in CONFS:
            d = P.decide_v3(emo, c, qs[0]); sp = P.build_system_prompt_v3(d, emo, c)
            md.append(f"## {emo} / 확신도 {c:.2f} -> {d['mode']} ({d['strength']})\n```\n{sp}\n```\n")
            for q in qs:
                ans = ""
                if a.call:
                    try: ans = await gpt_service.ask_gpt(sp, [], q)
                    except gpt_service.GptError as e: ans = f"[오류] {e}"; 
                rows.append([emo, c, d["mode"], d["strength"], q, ans.replace("\n", " ")])
    open("response_matrix_prompts.md", "w", encoding="utf-8").write("\n".join(md))
    if a.call:
        with open("response_matrix.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["emotion", "confidence", "mode", "strength", "question", "answer"]); w.writerows(rows)
        print("response_matrix.csv 저장:", len(rows), "행")
    print("response_matrix_prompts.md 저장 (감정 10 x 확신도 2)")
asyncio.run(main())
