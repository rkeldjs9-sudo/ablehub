"""
audit_groups.py - 문장 그룹(번호+라벨) 구조 점검 + 문장 분리 분할 미리보기
(읽기 전용, 학습 없음, 외부 패키지 없음)

배경: 같은 번호 + 같은 라벨의 음성은 화자가 달라도 같은 문장일 가능성이 높다
      (길이 상관 r 0.76~0.97, 라벨이 다른 번호는 r≈0). 이를 '문장 키'로 본다.
      키 = (파일 번호, 감정 라벨). 간접 추정이며 문장 텍스트를 직접 본 것은 아니다.

확인하는 것
  1) 고유 문장 키 개수, 키 하나를 몇 명이 읽었는지
  2) 클래스별 고유 문장 수 (소수 클래스의 '실제 다양성')
  3) val/test 화자의 문장 키가 train 화자에 얼마나 있는지
  4) 문장 키 기준으로 나눴을 때(70/15/15, 클래스별 층화) 분할별 파일 수 미리보기

쓰는 법 (cmd)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py audit_groups.py

만드는 파일: audit_groups_report.txt (1개). CSV/오디오는 수정하지 않는다.
"""
import csv
import os
import random
import re
import sys
from collections import Counter, defaultdict

FILES = {"train": "train.csv", "val": "validation.csv", "test": "test.csv"}
VAL_SPK = "M0003"
TEST_SPK = "M0004"
_out = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    _out.append(line)


def idx_of(path):
    m = re.search(r"_(\d+)\.[A-Za-z0-9]+$", os.path.basename(path.replace("\\", "/")))
    return int(m.group(1)) if m else None


def main():
    root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
    rows = []  # (speaker, split, key, emotion)
    for split, name in FILES.items():
        p = os.path.join(root, name)
        if not os.path.exists(p):
            continue
        for enc in ("utf-8-sig", "cp949"):
            try:
                with open(p, newline="", encoding=enc) as fh:
                    for r in csv.DictReader(fh):
                        i = idx_of(r["audio_path"])
                        if i is not None:
                            rows.append((r["speaker_id"], split, (i, r["emotion"]), r["emotion"]))
                break
            except UnicodeDecodeError:
                continue
    log("=== 문장 그룹(번호+라벨) 구조 점검 ===")
    log("전체 파일 수:", len(rows))
    keys = defaultdict(set)   # key -> speakers
    for s, sp, k, e in rows:
        keys[k].add(s)
    log("고유 문장 키 수:", len(keys), " (파일 수 / 키 수 = %.2f)" % (len(rows) / max(1, len(keys))))

    log("\n[1] 키 하나를 읽은 화자 수 분포")
    mult = Counter(len(v) for v in keys.values())
    for m in sorted(mult):
        log("  %d명이 읽음: 키 %d개 (%.1f%%)" % (m, mult[m], 100.0 * mult[m] / len(keys)))

    log("\n[2] 클래스별 고유 문장 수")
    by_e_keys = defaultdict(set)
    by_e_rows = Counter()
    for s, sp, k, e in rows:
        by_e_keys[e].add(k)
        by_e_rows[e] += 1
    log("  %-10s %9s %9s %12s" % ("class", "파일", "고유문장", "문장당 파일"))
    for e in sorted(by_e_rows, key=lambda x: -by_e_rows[x]):
        log("  %-10s %9d %9d %12.2f" % (e, by_e_rows[e], len(by_e_keys[e]),
                                       by_e_rows[e] / len(by_e_keys[e])))

    log("\n[3] val/test 화자의 문장 키가 train 화자에 있는 비율")
    train_keys = {k for s, sp, k, e in rows if sp == "train"}
    for name, spk in (("val", VAL_SPK), ("test", TEST_SPK)):
        ks = [k for s, sp, k, e in rows if s == spk]
        if ks:
            inn = sum(1 for k in ks if k in train_keys)
            log("  %s 화자 %s: 파일 %d개 중 문장 키가 train 화자에도 있는 파일 %d개 (%.1f%%)" % (
                name, spk, len(ks), inn, 100.0 * inn / len(ks)))
    log("  (100%에 가까우면 val/test는 '새 화자, 같은 문장' 평가)")

    log("\n[4] 문장 키 기준 분할 미리보기 (클래스별 층화 70/15/15, seed 0)")
    random.seed(0)
    assign = {}
    for e, ks in by_e_keys.items():
        ks = sorted(ks)
        random.shuffle(ks)
        n = len(ks)
        a, b = int(n * 0.70), int(n * 0.85)
        for i, k in enumerate(ks):
            assign[k] = "train" if i < a else ("val" if i < b else "test")
    cnt = defaultdict(Counter)  # emotion -> split -> files
    kcnt = defaultdict(Counter)
    for e, ks in by_e_keys.items():
        for k in ks:
            kcnt[e][assign[k]] += 1
    for s, sp, k, e in rows:
        g = assign[k]
        if g == "train" and s not in (VAL_SPK, TEST_SPK):
            cnt[e]["train"] += 1
        elif g == "val" and s == VAL_SPK:
            cnt[e]["val"] += 1
        elif g == "test" and s == TEST_SPK:
            cnt[e]["test"] += 1
    log("  train=키 70%% x 학습 화자들, val=키 15%% x %s, test=키 15%% x %s" % (VAL_SPK, TEST_SPK))
    log("  %-10s %17s %17s" % ("class", "문장 키(tr/va/te)", "파일(tr/va/te)"))
    tot = Counter()
    for e in sorted(by_e_rows, key=lambda x: -by_e_rows[x]):
        kc, fc = kcnt[e], cnt[e]
        log("  %-10s %5d/%4d/%4d %7d/%4d/%4d" % (
            e, kc["train"], kc["val"], kc["test"], fc["train"], fc["val"], fc["test"]))
        for sp in ("train", "val", "test"):
            tot[sp] += fc[sp]
    log("  합계 파일: train %d / val %d / test %d" % (tot["train"], tot["val"], tot["test"]))
    log("\n=== 끝 ===")
    try:
        with open("audit_groups_report.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(_out))
        print("\n(저장됨: %s)" % os.path.abspath("audit_groups_report.txt"))
    except Exception as e:  # noqa
        print("리포트 저장 실패:", e)


if __name__ == "__main__":
    main()
