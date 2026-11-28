"""
make_splits_v2.py - 평가 프로토콜 v2 분할표 만들기 (학습 없음, 외부 패키지 없음)

프로토콜 v2: 화자 순환(leave-one-speaker-out) + 문장 분리
  각 fold 는 화자 한 명 S 를 시험 화자로 둔다.
  - S 의 문장 키(번호+라벨) 중 TEST_FRAC(20%)를 클래스별로 뽑아 시험 문장으로 한다.
  - test : S 의 파일 중 시험 문장
  - 제외 : S 의 나머지 파일 + 다른 화자의 파일 중 시험 문장과 같은 키  (문장 누수 차단)
  - val  : 나머지 학습 후보에서 문장 키 VAL_FRAC(10%)를 클래스별로 뽑음 (조기 종료/모델 선택용)
  - train: 나머지. 키마다 읽은 화자에게 무작위 순번(rank)을 붙임
           (NEUTRAL 을 문장당 N명까지만 쓰고 싶을 때 rank < N 으로 거름)
  Test 는 모델 선택에 쓰지 않는다. 선택은 val 로 하고 test 는 마지막에 합쳐서 한 번만 본다.

입력 : train.csv, validation.csv, test.csv (audio_path, emotion, speaker_id)
출력 : splits_v2.csv, splits_v2_summary.txt  (기존 CSV 는 수정하지 않는다. 이미 있으면 중단)

splits_v2.csv 의 fold_<화자> 열 값
  te      시험      va      검증      tr0,tr1,..  학습(문장 내 화자 순번)      -  사용 안 함

쓰는 법 (cmd)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py make_splits_v2.py
"""
import csv
import os
import random
import re
import sys
from collections import Counter, defaultdict

TEST_FRAC = 0.20
VAL_FRAC = 0.10
SEED = 1000
OUT_CSV = "splits_v2.csv"
OUT_TXT = "splits_v2_summary.txt"
_out = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    _out.append(line)


def idx_of(path):
    m = re.search(r"_(\d+)\.[A-Za-z0-9]+$", os.path.basename(path.replace("\\", "/")))
    return int(m.group(1)) if m else None


def read_all(root):
    rows = []
    for name in ("train.csv", "validation.csv", "test.csv"):
        p = os.path.join(root, name)
        if not os.path.exists(p):
            raise SystemExit("파일 없음: " + p)
        for enc in ("utf-8-sig", "cp949"):
            try:
                with open(p, newline="", encoding=enc) as fh:
                    for r in csv.DictReader(fh):
                        i = idx_of(r["audio_path"])
                        if i is None:
                            raise SystemExit("번호를 읽을 수 없음: " + r["audio_path"])
                        rows.append({"audio_path": r["audio_path"], "emotion": r["emotion"],
                                     "speaker_id": r["speaker_id"], "key": (i, r["emotion"])})
                break
            except UnicodeDecodeError:
                continue
    return rows


def pick_keys(keys_by_emotion, frac, rng):
    chosen = set()
    for e, ks in keys_by_emotion.items():
        ks = sorted(ks)
        rng.shuffle(ks)
        n = max(1, int(round(frac * len(ks)))) if ks else 0
        chosen.update(ks[:n])
    return chosen


def build_fold(rows, S, fold_no):
    rng = random.Random(SEED + fold_no)
    n = len(rows)
    status = ["-"] * n
    s_keys = defaultdict(set)
    for r in rows:
        if r["speaker_id"] == S:
            s_keys[r["emotion"]].add(r["key"])
    test_keys = pick_keys(s_keys, TEST_FRAC, rng)
    cand = [i for i, r in enumerate(rows) if r["speaker_id"] != S and r["key"] not in test_keys]
    cand_keys = defaultdict(set)
    for i in cand:
        cand_keys[rows[i]["emotion"]].add(rows[i]["key"])
    val_keys = pick_keys(cand_keys, VAL_FRAC, rng)
    train_by_key = defaultdict(list)
    for i in cand:
        k = rows[i]["key"]
        if k in val_keys:
            status[i] = "va"
        else:
            train_by_key[k].append(i)
    for k in sorted(train_by_key):
        lst = train_by_key[k]
        rng.shuffle(lst)
        for rank, i in enumerate(lst):
            status[i] = "tr%d" % rank
    for i, r in enumerate(rows):
        if r["speaker_id"] == S and r["key"] in test_keys:
            status[i] = "te"
    return status, test_keys, val_keys


def check(rows, status, S, test_keys, val_keys):
    tr_keys, tr_spk = set(), set()
    for r, s in zip(rows, status):
        if s.startswith("tr"):
            tr_keys.add(r["key"])
            tr_spk.add(r["speaker_id"])
    assert S not in tr_spk, "시험 화자가 학습에 포함됨"
    assert not (tr_keys & test_keys), "시험 문장이 학습에 포함됨"
    assert not (tr_keys & val_keys), "검증 문장이 학습에 포함됨"
    va_keys = {r["key"] for r, s in zip(rows, status) if s == "va"}
    assert not (va_keys & test_keys), "시험 문장이 검증에 포함됨"
    te_spk = {r["speaker_id"] for r, s in zip(rows, status) if s == "te"}
    assert te_spk == {S}, "시험에 다른 화자 포함"


def main():
    root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
    if os.path.exists(os.path.join(root, OUT_CSV)) or os.path.exists(os.path.join(root, OUT_TXT)):
        raise SystemExit("이미 %s 또는 %s 가 있어 중단합니다 (덮어쓰지 않음)." % (OUT_CSV, OUT_TXT))
    rows = read_all(root)
    speakers = sorted({r["speaker_id"] for r in rows})
    emos = sorted({r["emotion"] for r in rows})
    log("=== 평가 프로토콜 v2 분할표 ===")
    log("파일 %d개 / 화자 %d명 / 고유 문장 키 %d개" % (
        len(rows), len(speakers), len({r["key"] for r in rows})))
    log("TEST_FRAC=%.2f VAL_FRAC=%.2f SEED=%d" % (TEST_FRAC, VAL_FRAC, SEED))

    cols = {}
    pooled_test = Counter()
    log("\n[fold별 파일 수]  (train 은 rank 제한 없음)")
    log("  %-8s %8s %8s %8s %8s" % ("시험화자", "train", "val", "test", "제외"))
    cap_tot = {2: Counter(), 3: Counter()}
    train_cls = Counter()
    for f, S in enumerate(speakers):
        status, tk, vk = build_fold(rows, S, f)
        check(rows, status, S, tk, vk)
        cols["fold_" + S] = status
        c = Counter("tr" if s.startswith("tr") else s for s in status)
        log("  %-8s %8d %8d %8d %8d" % (S, c["tr"], c["va"], c["te"], c["-"]))
        for r, s in zip(rows, status):
            if s == "te":
                pooled_test[r["emotion"]] += 1
            elif s.startswith("tr"):
                train_cls[r["emotion"]] += 1
                rk = int(s[2:])
                for cap in (2, 3):
                    if r["emotion"] != "NEUTRAL" or rk < cap:
                        cap_tot[cap][r["emotion"]] += 1
    log("\n검증 통과: 모든 fold 에서 (1) 시험 화자가 학습에 없음 (2) 시험/검증 문장이 학습에 없음 (3) 시험 문장이 검증에 없음")

    nf = len(speakers)
    log("\n[클래스별: 8개 fold 를 합친 test 파일 수 / fold 평균 train 파일 수]")
    log("  %-10s %10s %12s %16s %16s" % ("class", "pooled test", "평균 train",
                                         "NEUTRAL문장당2명", "NEUTRAL문장당3명"))
    for e in sorted(emos, key=lambda x: -train_cls[x]):
        log("  %-10s %10d %12.0f %16.0f %16.0f" % (
            e, pooled_test[e], train_cls[e] / nf, cap_tot[2][e] / nf, cap_tot[3][e] / nf))
    log("  (NEUTRAL 외 클래스는 cap 과 무관하게 같은 값)")
    log("\n주의: FEAR 등 소수 클래스는 fold 를 합쳐도 test 표본이 작다. 점수 해석 시 표본 수를 같이 적을 것.")

    out_csv = os.path.join(root, OUT_CSV)
    names = ["audio_path", "emotion", "speaker_id"] + sorted(cols)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(names)
        for i, r in enumerate(rows):
            w.writerow([r["audio_path"], r["emotion"], r["speaker_id"]] +
                       [cols[c][i] for c in sorted(cols)])
    log("\n저장: " + out_csv)
    with open(os.path.join(root, OUT_TXT), "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out))
    log("저장: " + os.path.join(root, OUT_TXT))


if __name__ == "__main__":
    main()
