"""
data_quality.py - 데이터 품질 점검 (읽기 전용: 오디오/CSV 를 수정하지 않음, 새 패키지 없음: numpy + soundfile)

대상: 지금까지 특징을 뽑은 26,208개 (feat_subset.csv + feat_extra_cap3000.csv)

하는 일
  1) 파일마다 녹음 특성을 잰다: 샘플링 레이트/채널/비트 형식, 길이, 최대 진폭, 평균 음량, 잡음 바닥(조용한 구간 음량),
     음량 범위, 찌그러짐 비율, 직류 성분, 앞/뒤 무음, 주파수 상한(95% 에너지 롤오프), 고주파 비율, 무음 프레임 비율, 음원 해시
     -> dq_feats.csv 에 저장 (이어하기 가능: 다시 실행하면 이미 잰 파일은 건너뜀)
  2) 클래스별/화자별 요약표, 이상 파일 개수, 완전 중복 음원, 경로-라벨 일치 여부
  3) 핵심 검사: '감정과 무관해야 하는 녹음 환경 특성만'으로 감정을 맞히는 분류기를 화자 순환(DEV 6 fold)으로 평가
       환경 특성(엄격): 잡음 바닥, 직류, 디지털 0 비율, 샘플링 레이트, 앞/뒤 무음  <- 오염의 가장 깨끗한 증거
       스펙트럼 특성   : 주파수 상한, 고주파 비율  (마이크/채널의 영향도 있지만 감정에 따른 목소리 음색 변화도 반영 -> 해석 주의)
       세기 특성       : 평균 음량, 최대 진폭, 상위 음량, 음량 범위, 찌그러짐, 무음 프레임 비율 (감정에 따라 달라지는 게 정상)
     '엄격한 환경 특성'만으로 무작위(0.10)보다 크게 높거나 NEUTRAL 을 잘 구분하면 -> 녹음 환경이 감정과 얽혀 있다는 증거(오염 의심)
     스펙트럼/세기 특성은 감정을 반영하는 정상적인 신호일 수 있으므로 단독으로는 오염 증거로 쓰지 않는다.

쓰는 법 (cmd; probe_big.py 와 같은 폴더)
  py data_quality.py --limit 200          (스모크 테스트)
  py data_quality.py                       (전체)
  py data_quality.py --workers 6           (파일 읽기 스레드 수, 기본 4)

만드는 파일: dq_feats.csv, data_quality_report.txt
"""
import argparse
import csv
import hashlib
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

COLS = ["row_id", "sr", "ch", "subtype", "dur", "peak_db", "rms_db", "p90_db", "noise_db", "dyn_db", "clip_frac",
        "dc", "zero_frac", "sil_frac", "lead_sil", "trail_sil", "rolloff_hz", "hf_db", "md5", "err"]
ENV = ["noise_db", "dc", "zero_frac", "sr", "lead_sil", "trail_sil"]
SPEC = ["rolloff_hz", "hf_db"]
INT = ["rms_db", "peak_db", "p90_db", "dyn_db", "clip_frac", "sil_frac"]
_out = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    _out.append(line)


def read_items(root):
    items = {}
    for name in ("feat_subset.csv", "feat_extra_cap3000.csv"):
        p = os.path.join(root, name)
        if not os.path.exists(p):
            raise SystemExit("파일 없음: " + p)
        with open(p, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                items[int(r["row_id"])] = (r["audio_path"], r["emotion"], r["speaker_id"])
    return items


def measure(args):
    rid, path = args
    out = {"row_id": rid, "err": ""}
    try:
        import soundfile as sf
        with sf.SoundFile(path) as f:
            sr, ch, sub = f.samplerate, f.channels, f.subtype
            x = f.read(dtype="float32", always_2d=True)
        mono = x.mean(axis=1)
        n = len(mono)
        out.update(sr=sr, ch=ch, subtype=sub, dur=n / float(sr))
        out["md5"] = hashlib.md5(x.tobytes()).hexdigest()
        peak = float(np.abs(mono).max()) if n else 0.0
        out["peak_db"] = 20 * np.log10(max(peak, 1e-9))
        out["rms_db"] = 20 * np.log10(float(np.sqrt(np.mean(mono ** 2))) + 1e-9) if n else -180.0
        out["clip_frac"] = float(np.mean(np.abs(mono) >= 0.999)) if n else 0.0
        out["dc"] = float(mono.mean()) if n else 0.0
        out["zero_frac"] = float(np.mean(mono == 0.0)) if n else 1.0
        fl = max(1, int(0.025 * sr))
        m = n // fl
        if m >= 4:
            fr = mono[: m * fl].reshape(m, fl)
            fdb = 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)
            noise, p90, p95 = np.percentile(fdb, [10, 90, 95])
            thr = p95 - 30.0
            sil = fdb < thr
            ns = np.where(~sil)[0]
            out.update(noise_db=noise, p90_db=p90, dyn_db=p90 - noise, sil_frac=float(sil.mean()),
                       lead_sil=float(ns[0] * 0.025) if len(ns) else m * 0.025,
                       trail_sil=float((m - 1 - ns[-1]) * 0.025) if len(ns) else m * 0.025)
        seg_n = min(n, 8 * sr) // 2048
        if seg_n >= 1:
            seg = mono[: seg_n * 2048].reshape(seg_n, 2048) * np.hanning(2048)[None, :]
            pw = (np.abs(np.fft.rfft(seg, axis=1)) ** 2).mean(axis=0)
            fq = np.fft.rfftfreq(2048, 1.0 / sr)
            tot = pw.sum() + 1e-20
            out["rolloff_hz"] = float(fq[min(np.searchsorted(np.cumsum(pw) / tot, 0.95), len(fq) - 1)])
            out["hf_db"] = 10 * np.log10(pw[fq >= 4000].sum() / tot + 1e-12) if sr >= 8000 else -120.0
    except Exception as e:  # noqa
        out["err"] = (type(e).__name__ + ": " + str(e))[:80]
    return out


def load_feats(path):
    rows = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                rows[int(r["row_id"])] = r
    return rows


def fnum(r, k):
    try:
        v = float(r.get(k, ""))
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def eta2(v, g):
    ok = ~np.isnan(v)
    v, g = v[ok], g[ok]
    if len(v) < 10 or v.var() == 0:
        return float("nan")
    tot = ((v - v.mean()) ** 2).sum()
    btw = 0.0
    for u in np.unique(g):
        m = g == u
        btw += m.sum() * (v[m].mean() - v.mean()) ** 2
    return btw / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    items = read_items(a.root)
    ids = sorted(items)
    if a.limit:
        rng = np.random.RandomState(0)
        ids = sorted(rng.choice(ids, size=min(a.limit, len(ids)), replace=False).tolist())
    fpath = os.path.join(a.root, "dq_feats.csv")
    done = load_feats(fpath)
    todo = [i for i in ids if i not in done]
    print("대상 %d개 (이미 측정 %d, 새로 측정 %d)" % (len(ids), len(ids) - len(todo), len(todo)))
    if todo:
        new_file = not os.path.exists(fpath)
        with open(fpath, "a", newline="", encoding="utf-8-sig") as fh, ThreadPoolExecutor(a.workers) as ex:
            w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
            if new_file:
                w.writeheader()
            for k, res in enumerate(ex.map(measure, [(i, items[i][0]) for i in todo], chunksize=16), 1):
                w.writerow(res)
                if k % 2000 == 0:
                    fh.flush()
                    el = time.time() - t0
                    print("  %d/%d | 경과 %.1f분 | 남은 시간 약 %.1f분" % (k, len(todo), el / 60, el / k * (len(todo) - k) / 60))
        done = load_feats(fpath)
    ids = [i for i in ids if i in done]
    emo = np.array([items[i][1] for i in ids])
    spk = np.array([items[i][2] for i in ids])
    names = sorted(set(emo))
    R = [done[i] for i in ids]

    log("=== 데이터 품질 점검 (%d개) ===" % len(ids))
    bad = [r for r in R if r["err"]]
    log("\n[1] 읽기 실패: %d개" % len(bad))
    for r in bad[:5]:
        log("   ", items[int(r["row_id"])][0], r["err"])

    log("\n[2] 포맷 분포 (샘플링 레이트 / 채널 / 비트 형식)")
    for key in ("sr", "ch", "subtype"):
        c = Counter(r[key] for r in R if not r["err"])
        log("  %-8s %s" % (key, dict(c.most_common(6))))
        for grp_name, grp in (("클래스", emo), ("화자", spk)):
            by = defaultdict(Counter)
            for r, g in zip(R, grp):
                if not r["err"]:
                    by[g][r[key]] += 1
            diff = [g for g in by if len(by[g]) > 1 or list(by[g])[0] != c.most_common(1)[0][0]]
            if diff:
                log("     %s 별로 다른 값이 섞임: %s" % (grp_name, {g: dict(by[g]) for g in sorted(diff)[:6]}))
            else:
                log("     %s 별 모두 동일" % grp_name)

    feats = ["dur", "rms_db", "peak_db", "noise_db", "dyn_db", "sil_frac", "lead_sil", "trail_sil", "rolloff_hz", "hf_db"]
    V = {k: np.array([fnum(r, k) for r in R]) for k in feats + ["clip_frac", "dc", "zero_frac", "sr"]}
    for grp_name, grp, keys in (("클래스", emo, names), ("화자", spk, sorted(set(spk)))):
        log("\n[3] %s별 평균 (dur 는 중앙값 초)" % grp_name)
        log("  %-9s %5s %6s %7s %7s %7s %6s %6s %6s %8s %7s" % (
            "", "n", "dur", "rms_dB", "peak_dB", "noise", "dyn", "lead", "trail", "rolloff", "hf_dB"))
        for g in keys:
            m = grp == g
            f = lambda k: np.nanmean(V[k][m])
            log("  %-9s %5d %6.2f %7.1f %7.1f %7.1f %6.1f %6.2f %6.2f %8.0f %7.1f" % (
                g, m.sum(), np.nanmedian(V["dur"][m]), f("rms_db"), f("peak_db"), f("noise_db"), f("dyn_db"),
                f("lead_sil"), f("trail_sil"), f("rolloff_hz"), f("hf_db")))

    log("\n[4] 특성이 클래스/화자로 설명되는 정도 (eta², 0~1, 클수록 그룹 간 차이가 큼)")
    log("  %-12s %8s %8s %12s   (마지막 열: 화자 평균을 뺀 뒤 클래스로 설명되는 정도)" % ("특성", "클래스", "화자", "클래스|화자"))
    for k in ["noise_db", "dc", "zero_frac", "lead_sil", "trail_sil", "rolloff_hz", "hf_db", "rms_db", "peak_db", "p90_db", "dyn_db", "sil_frac", "dur"]:
        v = np.array([fnum(r, k) for r in R])
        w = v.copy()
        for s in np.unique(spk):
            m = spk == s
            w[m] = v[m] - np.nanmean(v[m])
        tag = "환경" if k in ENV else ("스펙트럼" if k in SPEC else ("세기" if k in INT else "길이"))
        log("  %-12s %8.3f %8.3f %12.3f   [%s]" % (k, eta2(v, emo), eta2(v, spk), eta2(w, emo), tag))

    log("\n[5] 이상 파일 (클래스별 개수)")
    checks = [("거의 무음 (rms < -55 dB)", V["rms_db"] < -55), ("찌그러짐 (>0.1%)", V["clip_frac"] > 0.001),
              ("0.5초 미만", V["dur"] < 0.5), ("직류 큼 (|dc|>0.01)", np.abs(V["dc"]) > 0.01),
              ("디지털 0 절반 초과", V["zero_frac"] > 0.5), ("10초 초과", V["dur"] > 10)]
    for nm, mask in checks:
        mask = np.nan_to_num(mask.astype(float)) > 0
        log("  %-26s 전체 %5d | %s" % (nm, mask.sum(), {n: int((mask & (emo == n)).sum()) for n in names if (mask & (emo == n)).any()}))

    log("\n[6] 완전 중복 음원 (바이트 단위로 같은 소리)")
    groups = defaultdict(list)
    for i, r in zip(ids, R):
        if r["md5"]:
            groups[r["md5"]].append(i)
    dups = [g for g in groups.values() if len(g) > 1]
    cross_lab = [g for g in dups if len({items[i][1] for i in g}) > 1]
    cross_spk = [g for g in dups if len({items[i][2] for i in g}) > 1]
    log("  중복 그룹 %d개 (파일 %d개) | 라벨이 서로 다른 그룹 %d | 화자가 서로 다른 그룹 %d" % (
        len(dups), sum(len(g) for g in dups), len(cross_lab), len(cross_spk)))
    for g in (cross_lab or dups)[:3]:
        log("   예:", [(items[i][1], items[i][2], os.path.basename(items[i][0])) for i in g[:3]])

    log("\n[7] 경로에 감정 이름이 들어 있는가 (경로-라벨 일치 확인)")
    inpath = Counter()
    mism = 0
    for i in ids:
        p = items[i][0].lower().replace("\\", "/")
        found = [n for n in names if n.lower() in p]
        inpath[len(found)] += 1
        if found and items[i][1] not in found:
            mism += 1
    log("  경로에 감정 이름이 0개/1개/2개 이상 들어 있는 파일 수:", dict(sorted(inpath.items())), "| 있는데 라벨과 다른 파일:", mism)

    log("\n[8] 핵심: 녹음 특성만으로 감정 맞히기 (화자 순환, DEV 6 fold, 무작위 약 0.10)")
    import probe_big as B
    import probe_loso as P
    y = np.array([names.index(e) for e in emo])
    K = len(names)
    fold_names, roles = P.load_roles(a.root, set(ids))
    Rl = [roles[i] for i in ids]
    sets = [("환경(엄격)만", ENV), ("스펙트럼만", SPEC), ("세기만", INT), ("환경+스펙트럼", ENV + SPEC),
            ("전부(길이 제외)", ENV + SPEC + INT), ("전부+길이", ENV + SPEC + INT + ["dur"])]
    for nm, cols in sets:
        X = np.stack([np.array([fnum(r, c) for r in R]) for c in cols], axis=1)
        med = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), med, X).astype(np.float32)
        ys, ps = [], []
        for S in P.DEV:
            k = fold_names.index(S)
            role = np.array([r[k] for r in Rl])
            trm = np.array([s.startswith("tr") for s in role])
            vam, tem = role == "va", role == "te"
            if tem.sum() == 0 or trm.sum() == 0:
                continue
            (z,), _, _ = B.fit_mlp(X[trm], y[trm], X[vam], y[vam], [X[tem]], K, "wce", hidden=64, epochs=40)
            ys.append(y[tem]); ps.append(z.argmax(1))
        if not ys:
            log("  %-14s (시험 파일 없음: --limit 가 너무 작음)" % nm)
            continue
        yc, pc = np.concatenate(ys), np.concatenate(ps)
        pcf = P.per_class_f1(yc, pc, K)
        log("  %-14s Macro F1 %.3f | NEUTRAL F1 %.3f | 클래스별 %s" % (
            nm, P.macro_f1(yc, pc, K), pcf[names.index("NEUTRAL")][0] if "NEUTRAL" in names else float("nan"),
            " ".join("%s %.2f" % (n[:4], f) for n, (f, _) in zip(names, pcf))))
    log("  해석: '환경(엄격)만' 이 0.10 근처면 녹음 환경은 감정과 무관 (정상). 0.20 이상이거나 NEUTRAL F1 이 높으면 오염 의심.")
    log("        '스펙트럼만', '세기만' 은 감정(화남=큰 소리, 날카로운 음색 등)이 반영된 정상 신호일 수 있어 단독으로는 오염 증거가 아님.")
    log("\n=== 끝 (%.1f분) ===" % ((time.time() - t0) / 60))
    with open(os.path.join(a.root, "data_quality_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out))
    print("저장: data_quality_report.txt")


if __name__ == "__main__":
    main()
