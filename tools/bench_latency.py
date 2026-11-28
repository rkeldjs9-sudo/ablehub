"""
bench_latency.py - CPU 추론 지연 측정 (점수 계산 없음). emotion_infer.py 와 같은 코드로 잰다.

무엇을: 길이 1, 2, 3, 5, 8, 12초의 오디오(소음; 지연은 내용과 거의 무관)로
        (a) 파형 준비 + 앞 3초 특징, (b) 뒤쪽 창 특징(3초 이상일 때), (c) MLP 앙상블+보정 의 시간을 잰다.
        스레드 수를 바꿔서도 잴 수 있다. 이 PC 의 측정이고 서버 하드웨어에서는 달라진다.

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서)
  py bench_latency.py --model deploy_model.npz
  py bench_latency.py --model deploy_model.npz --threads 1 2 4 --reps 8
  (--fake: XLSR 없이 흐름만 점검하는 시험용; 지연 수치로 쓰면 안 됨)
만드는 파일: bench_latency.txt
"""
import argparse
import os
import time

import numpy as np

import emotion_infer as EI


class Fake:
    sample_rate = 16000
    normalize = True

    def extract_features(self, wav, num_layers=None):
        import torch
        return [torch.randn(1, 40, 1024) for _ in range(num_layers)], None


def pct(v, q):
    return float(np.percentile(v, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--model", default="deploy_model.npz")
    ap.add_argument("--threads", type=int, nargs="*", default=[0])
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--durs", type=float, nargs="*", default=[1, 2, 3, 5, 8, 12])
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()

    lines = ["=== CPU 지연 측정 (이 PC, 반복 %d회, 소음 오디오) ===" % a.reps]
    head_only = EI.EmotionHead(os.path.join(a.root, a.model))
    t0 = time.time()
    for th in a.threads:
        import torch
        fx = EI.XlsrFeatures(th or None, Fake() if a.fake else None)
        em = EI.EmotionModel.__new__(EI.EmotionModel)
        em.head, em.fx = head_only, fx
        nt = torch.get_num_threads()
        lines.append("\n스레드 %d (모델 로딩 포함 준비 %.1f초)" % (nt, time.time() - t0))
        lines.append("  %-6s %-22s %-22s %-18s %-10s" % ("길이", "(a) 앞 3초 중앙/95%", "(b) 뒤쪽 창 중앙/95%", "(c) MLP 중앙(ms)", "창 개수"))
        rg = np.random.RandomState(0)
        for d in a.durs:
            audio = (rg.randn(int(16000 * d)) * 0.05).astype("float32")
            ta, tb, tc = [], [], []
            for r in range(a.reps + 1):
                s = time.time()
                wav, orig = fx.to_wave(audio, 16000)
                f0 = fx.first(wav)
                e1 = time.time()
                lf, ld = fx.later(wav, orig)
                e2 = time.time()
                em.predict_from_feats(f0, lf, ld, EI.UserProfile(f0, 50))
                e3 = time.time()
                if r > 0:                   # 첫 반복은 워밍업
                    ta.append(e1 - s)
                    tb.append(e2 - e1)
                    tc.append(e3 - e2)
            lines.append("  %-6.0f %5.2f / %-5.2f 초         %5.2f / %-5.2f 초         %-8.1f %d" % (
                d, np.median(ta), pct(ta, 95), np.median(tb), pct(tb, 95), 1000 * np.median(tc), len(EI.windows_of(d))))
    lines.append("\n읽는 법: 사용자가 말을 끝낸 뒤 첫 응답까지는 (a) + (c) 만 필요하다 (뒤쪽 창은 쓰지 않을 때 0).")
    lines.append("      서버 하드웨어, 동시 요청 수, 오디오 디코딩/업로드 시간은 포함되지 않았다.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "bench_latency.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
