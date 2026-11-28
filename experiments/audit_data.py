"""
audit_data.py - 데이터 A 점검 (읽기 전용, 학습 없음, 외부 패키지 없음)

하는 일
  1) 폴더 안 CSV 목록과 컬럼 구조 출력
  2) 라벨 컬럼 후보를 자동 탐지해 클래스별 개수/비율/불균형 비율 출력
  3) train/val/test 파일명이 구분되면 분할별 분포와 화자 겹침 확인
  4) 오디오 경로 존재 여부(일부 표본) 확인
  5) 클래스별 오디오 길이 분포(표본, wav 표준 라이브러리만 사용)

쓰는 법 (cmd)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py audit_data.py
  (CSV가 다른 폴더면)  py audit_data.py "폴더경로"

만드는 파일: audit_report.txt (실행한 폴더에 1개, 화면 출력과 동일)
CSV/오디오는 수정하지 않습니다.
"""
import csv
import os
import random
import sys
import wave
from collections import Counter, defaultdict

LABEL_CANDS = ["emotion", "label", "class", "emotion_label", "target", "감정", "라벨"]
SPK_CANDS = ["speaker", "speaker_id", "spk", "spk_id", "actor", "person", "화자"]
PATH_CANDS = ["path", "file", "filepath", "file_path", "wav", "wav_path",
              "audio", "audio_path", "filename", "file_name", "파일"]
SPLIT_WORDS = ["train", "val", "valid", "validation", "test"]
SAMPLE_PER_CLASS = 300  # 길이 측정 표본 수
EXIST_SAMPLE = 200      # 경로 존재 확인 표본 수
MAX_ROWS_NOTE = 5

_out = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    _out.append(line)


def find_csvs(root):
    found = []
    for dp, dn, fn in os.walk(root):
        # 너무 깊거나 오디오 폴더는 건너뜀
        depth = dp[len(root):].count(os.sep)
        if depth > 3:
            dn[:] = []
            continue
        for f in fn:
            if f.lower().endswith(".csv"):
                found.append(os.path.join(dp, f))
    return sorted(found)


def read_csv(path):
    for enc in ("utf-8-sig", "cp949", "utf-8"):
        try:
            with open(path, newline="", encoding=enc) as fh:
                rows = list(csv.DictReader(fh))
            return rows, enc
        except UnicodeDecodeError:
            continue
        except Exception as e:  # noqa
            return None, str(e)
    return None, "encoding?"


def pick(cols, cands):
    low = {c.lower().strip(): c for c in cols}
    for k in cands:
        if k.lower() in low:
            return low[k.lower()]
    return None


def split_of(name):
    n = os.path.basename(name).lower()
    for w, tag in (("train", "train"), ("validation", "val"), ("valid", "val"),
                   ("val", "val"), ("test", "test")):
        if w in n:
            return tag
    return None


def dist(counter, total):
    for k, v in counter.most_common():
        log("   %-14s %8d  %6.2f%%" % (k, v, 100.0 * v / total))
    vals = [v for v in counter.values() if v > 0]
    if len(vals) > 1:
        log("   -> 최다/최소 비율 = %.1f : 1  (클래스 %d개)" % (max(vals) / min(vals), len(vals)))


def wav_seconds(p):
    try:
        with wave.open(p, "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


def resolve(p, root, csv_dir):
    if os.path.isabs(p) and os.path.exists(p):
        return p
    for base in (os.getcwd(), root, csv_dir):
        c = os.path.join(base, p)
        if os.path.exists(c):
            return c
    return None


def main():
    root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
    log("=== 데이터 점검 시작 ===")
    log("검색 폴더:", root)
    csvs = find_csvs(root)
    if not csvs:
        log("CSV를 찾지 못했습니다. 폴더 경로를 인자로 주세요.")
        return
    log("\n[1] CSV 목록")
    tables = {}
    for p in csvs:
        rows, enc = read_csv(p)
        if rows is None:
            log(" - %s  (읽기 실패: %s)" % (p, enc))
            continue
        cols = list(rows[0].keys()) if rows else []
        log(" - %s  행=%d  컬럼=%s" % (os.path.relpath(p, root), len(rows), cols))
        tables[p] = (rows, cols)

    log("\n[2] 컬럼 자동 탐지 + 라벨 분포")
    split_tables = defaultdict(list)
    for p, (rows, cols) in tables.items():
        lab = pick(cols, LABEL_CANDS)
        spk = pick(cols, SPK_CANDS)
        pth = pick(cols, PATH_CANDS)
        sp = split_of(p)
        log("\n* %s" % os.path.relpath(p, root))
        log("   라벨컬럼=%s  화자컬럼=%s  경로컬럼=%s  분할추정=%s" % (lab, spk, pth, sp))
        if rows:
            log("   첫 행 예시:", {k: rows[0][k] for k in list(rows[0])[:6]})
        if not lab:
            log("   (라벨 컬럼 후보 없음 -> 컬럼명을 알려주세요)")
            continue
        c = Counter(r[lab] for r in rows)
        dist(c, len(rows))
        if sp and lab and pth and spk:
            split_tables[sp].append((p, rows, lab, spk, pth))

    for sp in list(split_tables):
        split_tables[sp].sort(key=lambda t: -len(t[1]))
        # 같은 분할 이름의 CSV가 여러 개면 행이 가장 많은 것만 사용
        log("\n(분할 %s 에 사용한 CSV: %s, %d행)" % (
            sp, os.path.basename(split_tables[sp][0][0]), len(split_tables[sp][0][1])))

    log("\n[3] 분할별 비교 / 화자 겹침")
    if not split_tables:
        log(" train/val/test로 구분되는 파일명을 찾지 못했습니다.")
    else:
        labsets = {}
        for sp, items in split_tables.items():
            p, rows, lab, spk, pth = items[0]
            labsets[sp] = Counter(r[lab] for r in rows)
            log(" %s: %d행 (%s)" % (sp, len(rows), os.path.basename(p)))
        allc = set()
        for c in labsets.values():
            allc |= set(c)
        log(" 분할별 클래스 개수:")
        hdr = "   %-14s" % "class" + "".join("%10s" % s for s in labsets)
        log(hdr)
        for k in sorted(allc):
            log("   %-14s" % k + "".join("%10d" % labsets[s].get(k, 0) for s in labsets))
        spk_sets = {}
        for sp, items in split_tables.items():
            p, rows, lab, spk, pth = items[0]
            if spk:
                spk_sets[sp] = set(r[spk] for r in rows)
        if len(spk_sets) >= 2:
            names = list(spk_sets)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    ov = spk_sets[names[i]] & spk_sets[names[j]]
                    log(" 화자 겹침 %s∩%s = %d명 (각 %d / %d명)" % (
                        names[i], names[j], len(ov), len(spk_sets[names[i]]), len(spk_sets[names[j]])))
        else:
            log(" 화자 컬럼이 없어 화자 겹침은 CSV로 확인 못 함")
        # 경로 중복
        paths = {}
        for sp, items in split_tables.items():
            p, rows, lab, spk, pth = items[0]
            if pth:
                paths[sp] = set(r[pth] for r in rows)
        names = list(paths)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ov = paths[names[i]] & paths[names[j]]
                log(" 같은 파일 경로가 두 분할에 있음 %s∩%s = %d" % (names[i], names[j], len(ov)))

    log("\n[4] 오디오 경로 존재 확인 + [5] 길이 분포 (표본)")
    random.seed(0)
    for sp in ("train", "val", "test"):
        if sp not in split_tables:
            continue
        p, rows, lab, spk, pth = split_tables[sp][0]
        if not pth:
            log(" %s: 경로 컬럼 없음" % sp)
            continue
        csv_dir = os.path.dirname(p)
        samp = random.sample(rows, min(EXIST_SAMPLE, len(rows)))
        ok = sum(1 for r in samp if resolve(r[pth], root, csv_dir))
        log(" %s: 표본 %d개 중 파일 존재 %d개" % (sp, len(samp), ok))
        by = defaultdict(list)
        for r in rows:
            by[r[lab]].append(r)
        log(" %s 클래스별 길이(초) - 표본 최대 %d개/클래스, wav만" % (sp, SAMPLE_PER_CLASS))
        log("   %-14s %6s %7s %7s %7s %12s" % ("class", "n", "min", "median", "max", "3초미만비율"))
        for k, lst in sorted(by.items()):
            s = random.sample(lst, min(SAMPLE_PER_CLASS, len(lst)))
            ds = []
            for r in s:
                fp = resolve(r[pth], root, csv_dir)
                if fp:
                    d = wav_seconds(fp)
                    if d is not None:
                        ds.append(d)
            if ds:
                ds.sort()
                short = sum(1 for d in ds if d < 3.0) / len(ds)
                log("   %-14s %6d %7.2f %7.2f %7.2f %11.0f%%" % (
                    k, len(ds), ds[0], ds[len(ds) // 2], ds[-1], 100 * short))
            else:
                log("   %-14s 길이 측정 불가(파일 없음/비wav)" % k)

    log("\n=== 점검 끝 ===")
    try:
        with open("audit_report.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(_out))
        print("\n(저장됨: %s)" % os.path.abspath("audit_report.txt"))
    except Exception as e:  # noqa
        print("리포트 저장 실패:", e)


if __name__ == "__main__":
    main()
