"""
audit_sentences.py - '같은 번호 = 같은 문장인가' 간접 확인 (읽기 전용, 학습 없음)

방법: 같은 번호(예: F0004_000123, M0004_000123)의 두 화자 음성 길이를 비교한다.
  같은 문장이면 길이가 화자가 달라도 강하게 비례한다 (상관계수 r 이 높음).
  다른 문장이면 r 이 0 근처.
  - 라벨이 같은 번호끼리 / 라벨이 다른 번호끼리 / 무작위로 섞은 쌍(대조군) 을 비교한다.
주의: 문장 텍스트를 직접 본 것이 아니라 길이로 추정하는 간접 증거다.

쓰는 법 (cmd)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py audit_sentences.py

만드는 파일: audit_sentences_report.txt (1개). CSV/오디오는 수정하지 않는다.
"""
import csv
import os
import random
import re
import statistics
import sys
import wave

FILES = ["train.csv", "validation.csv", "test.csv"]
N = 300
PAIRS = [("F0004", "M0004"), ("F0001", "M0004"), ("F0001", "F0004"),
         ("F0001", "F0002"), ("F0002", "M0003"), ("M0001", "M0002"),
         ("F0001", "M0003")]
_out = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    _out.append(line)


def idx_of(path):
    m = re.search(r"_(\d+)\.[A-Za-z0-9]+$", os.path.basename(path.replace("\\", "/")))
    return int(m.group(1)) if m else None


def secs(p):
    try:
        with wave.open(p, "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


def corr(xs, ys):
    if len(xs) < 5:
        return None
    try:
        return statistics.correlation(xs, ys)
    except Exception:
        return None


def pair_stats(items):
    a, b = [], []
    for pa, pb in items:
        da, db = secs(pa), secs(pb)
        if da is not None and db is not None:
            a.append(da)
            b.append(db)
    return a, b


def main():
    root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
    data = {}
    for name in FILES:
        p = os.path.join(root, name)
        if not os.path.exists(p):
            continue
        for enc in ("utf-8-sig", "cp949"):
            try:
                with open(p, newline="", encoding=enc) as fh:
                    for r in csv.DictReader(fh):
                        i = idx_of(r["audio_path"])
                        if i is not None:
                            data.setdefault(r["speaker_id"], {})[i] = (r["emotion"], r["audio_path"])
                break
            except UnicodeDecodeError:
                continue
    log("=== 같은 번호 = 같은 문장? (음성 길이 상관으로 간접 확인) ===")
    log("화자:", sorted(data))
    random.seed(0)
    log("\n%-14s %-22s %6s %8s" % ("pair", "group", "n", "r(길이)"))
    for a, b in PAIRS:
        if a not in data or b not in data:
            continue
        common = sorted(set(data[a]) & set(data[b]))
        same = [i for i in common if data[a][i][0] == data[b][i][0]]
        diff = [i for i in common if data[a][i][0] != data[b][i][0]]
        for tag, lst in (("라벨 같은 번호", same), ("라벨 다른 번호", diff)):
            if not lst:
                continue
            s = random.sample(lst, min(N, len(lst)))
            xs, ys = pair_stats([(data[a][i][1], data[b][i][1]) for i in s])
            r = corr(xs, ys)
            log("%-14s %-22s %6d %8s" % ("%s-%s" % (a, b), tag, len(xs),
                                          "%.2f" % r if r is not None else "n/a"))
        # 대조군: 같은 라벨 번호를 서로 어긋나게 섞은 쌍
        if len(same) >= 10:
            s = random.sample(same, min(N, len(same)))
            sh = s[:]
            random.shuffle(sh)
            xs, ys = pair_stats([(data[a][i][1], data[b][j][1]) for i, j in zip(s, sh)])
            r = corr(xs, ys)
            log("%-14s %-22s %6d %8s" % ("%s-%s" % (a, b), "대조군(번호 섞음)", len(xs),
                                          "%.2f" % r if r is not None else "n/a"))
    log("\n해석: '라벨 같은 번호' r 이 높고 '대조군' r 이 0 근처면 같은 번호 = 같은 문장일 가능성이 높다.")
    log("=== 끝 ===")
    try:
        with open("audit_sentences_report.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(_out))
        print("\n(저장됨: %s)" % os.path.abspath("audit_sentences_report.txt"))
    except Exception as e:  # noqa
        print("리포트 저장 실패:", e)


if __name__ == "__main__":
    main()
