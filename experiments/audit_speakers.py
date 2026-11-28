"""
audit_speakers.py - 화자별 구성 점검 (읽기 전용, 학습 없음, 외부 패키지 없음)

확인하는 것
  1) 화자별 파일 수, 소속 분할(train/val/test), 클래스별 개수
  2) 화자들이 '같은 문장 목록'을 읽었는지:
     같은 번호(예: F0001_000123, M0004_000123)의 감정 라벨이 화자 간에 같은 비율
  3) 화자별 오디오 길이 중앙값(표본)

쓰는 법 (cmd)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py audit_speakers.py

만드는 파일: audit_speakers_report.txt (실행한 폴더에 1개, 화면 출력과 동일)
CSV/오디오는 수정하지 않습니다.
"""
import csv
import os
import random
import re
import sys
import wave
from collections import Counter, defaultdict

FILES = {"train": "train.csv", "val": "validation.csv", "test": "test.csv"}
DUR_SAMPLE = 100
_out = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    _out.append(line)


def read_rows(path):
    for enc in ("utf-8-sig", "cp949", "utf-8"):
        try:
            with open(path, newline="", encoding=enc) as fh:
                return list(csv.DictReader(fh))
        except UnicodeDecodeError:
            continue
    return []


def index_of(path):
    base = os.path.basename(path.replace("\\", "/"))
    m = re.search(r"_(\d+)\.[A-Za-z0-9]+$", base)
    return int(m.group(1)) if m else None


def seconds(p):
    try:
        with wave.open(p, "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


def main():
    root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
    log("=== 화자별 구성 점검 ===")
    log("폴더:", root)
    spk_split = {}
    spk_rows = defaultdict(list)   # speaker -> [(index, emotion, path)]
    for split, name in FILES.items():
        p = os.path.join(root, name)
        if not os.path.exists(p):
            log("파일 없음:", p)
            continue
        for r in read_rows(p):
            s = r.get("speaker_id", "")
            spk_split[s] = split
            spk_rows[s].append((index_of(r["audio_path"]), r["emotion"], r["audio_path"]))
    if not spk_rows:
        log("읽은 데이터가 없습니다.")
        return

    emos = sorted({e for rows in spk_rows.values() for _, e, _ in rows})
    log("\n[1] 화자별 파일 수와 클래스별 개수")
    hdr = "  %-8s %-6s %7s " % ("speaker", "split", "rows") + " ".join("%8s" % e[:8] for e in emos)
    log(hdr)
    for s in sorted(spk_rows, key=lambda x: (spk_split[x], x)):
        c = Counter(e for _, e, _ in spk_rows[s])
        log("  %-8s %-6s %7d " % (s, spk_split[s], len(spk_rows[s])) +
            " ".join("%8d" % c.get(e, 0) for e in emos))
    log("  화자 수:", len(spk_rows), " | 분할별:",
        dict(Counter(spk_split.values())))

    log("\n[2] 같은 번호의 감정 라벨이 화자 간에 같은가 (같은 문장 목록 여부)")
    by_idx = defaultdict(dict)  # idx -> {speaker: emotion}
    for s, rows in spk_rows.items():
        for idx, e, _ in rows:
            if idx is not None:
                by_idx[idx][s] = e
    multi = {i: d for i, d in by_idx.items() if len(d) >= 2}
    if not multi:
        log("  번호를 읽을 수 없거나 겹치는 번호가 없음")
    else:
        same = sum(1 for d in multi.values() if len(set(d.values())) == 1)
        log("  2명 이상이 가진 번호 %d개 중 라벨이 모두 같은 번호: %d개 (%.1f%%)" % (
            len(multi), same, 100.0 * same / len(multi)))
        spks = sorted(spk_rows)
        log("  화자 쌍별 같은 번호 라벨 일치율 (겹치는 번호 기준):")
        for i in range(len(spks)):
            for j in range(i + 1, len(spks)):
                a, b = spks[i], spks[j]
                both = [d for d in multi.values() if a in d and b in d]
                if both:
                    ag = sum(1 for d in both if d[a] == d[b])
                    log("    %s-%s: %d/%d (%.1f%%)" % (a, b, ag, len(both), 100.0 * ag / len(both)))
        # 우연 수준 비교: 클래스 비율 제곱합
        tot = Counter(e for rows in spk_rows.values() for _, e, _ in rows)
        n = sum(tot.values())
        chance = sum((v / n) ** 2 for v in tot.values())
        log("  (참고) 라벨이 무관하게 섞였을 때 기대 일치율 약 %.1f%%" % (100 * chance))

    log("\n[3] 화자별 오디오 길이 중앙값 (표본 %d개/화자, wav)" % DUR_SAMPLE)
    random.seed(0)
    for s in sorted(spk_rows, key=lambda x: (spk_split[x], x)):
        samp = random.sample(spk_rows[s], min(DUR_SAMPLE, len(spk_rows[s])))
        ds = sorted(d for d in (seconds(p) for _, _, p in samp if os.path.exists(p)) if d is not None)
        if ds:
            short = sum(1 for d in ds if d < 3.0) / len(ds)
            log("  %-8s %-6s n=%3d 중앙값=%.2f초  3초미만=%.0f%%" % (
                s, spk_split[s], len(ds), ds[len(ds) // 2], 100 * short))
        else:
            log("  %-8s 길이 측정 불가" % s)

    log("\n=== 끝 ===")
    try:
        with open("audit_speakers_report.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(_out))
        print("\n(저장됨: %s)" % os.path.abspath("audit_speakers_report.txt"))
    except Exception as e:  # noqa
        print("리포트 저장 실패:", e)


if __name__ == "__main__":
    main()
