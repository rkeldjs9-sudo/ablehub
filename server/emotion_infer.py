"""
emotion_infer.py - 서버에 붙일 감정 추론 모듈 (참고 구현). 학습 때 쓴 특징 추출/모델/보정 규칙을 그대로 따른다.

구성
  XlsrFeatures   : 오디오 -> XLSR 층 9~15 특징 (앞 3초 + 뒤쪽 3초 창들). extract_more.py / extract_windows.py 와 같은 규칙.
  EmotionHead    : deploy_model.npz 를 읽어 MLP 앙상블(nat / base)로 확률을 계산 (numpy 만 사용).
  UserProfile    : 사용자별 평균 특징 벡터와 발화 수 (화자 정규화용; Firebase 등에 저장하는 값).
  EmotionModel   : 위를 묶은 것. analyze() 한 번 호출로 라벨, 확신도, 3단계 수준을 돌려줌.

쓰는 법 (서버 코드에서)
  from emotion_infer import EmotionModel, UserProfile
  em = EmotionModel("deploy_model.npz", threads=4)           # 서버 시작 때 한 번 (XLSR 로딩 포함)
  prof = UserProfile.from_dict(saved) if saved else UserProfile()
  res = em.analyze_file("utt.wav", profile=prof, use_windows=False)
  if res["valid"]: prof.update(res["first_feat"])             # 분석 뒤 사용자 평균 갱신, prof.to_dict() 를 저장
  group5* : 비슷한 감정 5계열로 묶은 결과(group5, group5_confidence, group5_level). 10개 라벨이 애매할 때(예: 불안/놀람/두려움)
            계열 단위로 응답하는 데 쓸 수 있다. 확신도는 10개 라벨용 온도 T 를 그대로 쓴 값(묶음에는 다시 맞추지 않음).
  res = {valid, label, confidence, level, probs, top2, used, n_windows, seconds, first_feat}  (valid=False 이면 reason 이 들어 있음)
  short_sec : (선택, 기본 None=끔) 이 길이(초)보다 짧은 발화는 수준을 한 단계 낮춘다. FINAL B 에서 4초 미만 정확도가 0.609 로
              4초 이상(0.743)보다 낮았다는 관찰에서 나온 옵션이며, 응답 품질이 좋아지는지는 검증하지 않았다.

  level : "assertive"(확신도 >= 0.6, 단정) / "hedged"(0.4 이상, 완곡) / "unknown"(0.4 미만, 감정 정보 없음으로 취급)
          경계값은 DEV 확신도 구간표의 경계이고 FINAL 에서도 구간이 올라갈수록 정답률이 올라갔다(0.6 이상 약 91%, 0.4~0.6 약 55%, 0.4 미만 약 34%).
  used  : "nat" = 사용자 평균을 뺀 모델 (사용자 발화 >= 30개, MIN_USER_UTTS), "base" = 정규화 없는 모델 (콜드 스타트)
          FINAL 평가에서 정규화 이득은 발화 30개 이상에서 분명했고 10개에서는 정규화 없음과 비슷했다.
  valid : False 이면 분석하지 않은 입력(빈 소리, 1초 미만, 무음, NaN). label=None, level="unknown" 이므로 감정 정보 없이 응답하고,
          prof.update() 를 부르지 않는다(사용자 평균이 망가지지 않게).

use_windows : 3초 뒤쪽 창 합치기. DEV 에서는 +0.009, FINAL 에서는 효과가 없거나 약간 낮았다(Macro F1 기준). 지연을 늘리므로 기본값은 False.

이 파일 단독으로 검증하는 방법: parity_check.py (저장된 특징과 비교), bench_latency.py (CPU 지연).
참고: XLSR 로딩은 torchaudio 의 WAV2VEC2_XLSR_300M 번들을 쓴다 (학습 때와 같은 가중치/정규화).
"""
import json
import time

import numpy as np

CROP_SEC, MIN_SEC, WIN, MIN_REST, MAX_WIN = 3.0, 1.0, 3.0, 1.0, 3
SILENCE_RMS = 1e-4          # 이보다 작으면 사실상 무음(디지털 무음 수준). 실제 녹음 소음 기준으로 조정하지 않은 보수적 값
# 비슷하게 들려 서로 자주 섞이는 감정을 묶은 5개 계열(analyze_groups.py 의 5개 묶음과 같은 정의).
# DEV 혼동을 보고 정한 묶음이라 DEV 점수는 낙관적이고, FINAL 에서는 검증하지 않았다(응답 품질 효과도 검증하지 않음).
GROUPS5 = {"NEUTRAL": ["NEUTRAL"], "JOY": ["JOY"], "ANGRY+DRY": ["ANGRY", "DRY"],
           "ANXIOUS+FEAR+SURPRISE+HURRY": ["ANXIOUS", "FEAR", "SURPRISE", "HURRY"], "SAD+DOUBT": ["SAD", "DOUBT"]}
_DOWN = {"assertive": "hedged", "hedged": "unknown", "unknown": "unknown"}


def check_audio(audio, sr):
    """분석 가능한 입력인지 확인. 반환: (ok, reason, 길이(초))."""
    a = np.asarray(audio, dtype=np.float32)
    if a.size == 0 or not sr:
        return False, "empty", 0.0
    dur = a.shape[-1] / float(sr)
    if not np.all(np.isfinite(a)):
        return False, "not_finite", dur
    if dur < MIN_SEC:
        return False, "too_short", dur
    if float(np.sqrt(np.mean(a.astype(np.float64) ** 2))) < SILENCE_RMS:
        return False, "silence", dur
    return True, None, dur
LAYERS = [9, 10, 11, 12, 13, 14, 15]


def windows_of(dur):
    """3~6, 6~9, 9~12초 창 (남은 길이 1초 이상일 때만, 마지막 창은 3초보다 짧을 수 있음)."""
    out, s, k = [], WIN, 1
    while k <= MAX_WIN and dur - s >= MIN_REST:
        out.append((k, s, min(WIN, dur - s)))
        s += WIN
        k += 1
    return out


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class XlsrFeatures:
    def __init__(self, threads=None, extractor=None):
        """extractor: 시험용으로 XLSR 대신 끼워 넣는 객체 (extract_features(wav, num_layers) -> (outs, _), sample_rate, normalize)."""
        import torch
        self.torch = torch
        if extractor is None:
            import torchaudio
            bundle = torchaudio.pipelines.WAV2VEC2_XLSR_300M
            self.model = bundle.get_model().eval()
            self.sr = bundle.sample_rate
            self.norm = bool(getattr(bundle, "_normalize_waveform", False))
        else:
            self.model, self.sr, self.norm = extractor, extractor.sample_rate, extractor.normalize
        if threads:
            torch.set_num_threads(int(threads))
        self._resamplers = {}

    def _feats(self, wav):
        torch = self.torch
        with torch.inference_mode():
            outs, _ = self.model.extract_features(wav, num_layers=max(LAYERS))
            sel = [outs[l - 1] for l in LAYERS]
            m = torch.stack([x.mean(dim=1)[0] for x in sel])
            s = torch.stack([x.std(dim=1, unbiased=False)[0] for x in sel])
            f = torch.cat([m, s], dim=1).numpy()
        # 학습 때는 층별 특징을 float16 으로 저장한 뒤 float32 로 평균냈다: 같은 반올림을 따라 한다
        return f.astype(np.float16).astype(np.float32).mean(axis=0)

    def to_wave(self, audio, sr):
        """audio: (samples,) 또는 (channels, samples) float32 [-1,1]. 반환: (1, n) 16 kHz 파형, 원래 길이(초)."""
        torch = self.torch
        wav = torch.from_numpy(np.asarray(audio, dtype=np.float32))
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        orig = wav.shape[1] / float(sr)
        if sr != self.sr:
            if sr not in self._resamplers:
                import torchaudio.transforms as T
                self._resamplers[sr] = T.Resample(orig_freq=sr, new_freq=self.sr)
            wav = self._resamplers[sr](wav)
        return wav, orig

    def first(self, wav):
        import torch.nn.functional as F
        w = wav[:, : int(CROP_SEC * self.sr)]
        if w.shape[1] < int(MIN_SEC * self.sr):
            w = F.pad(w, (0, int(MIN_SEC * self.sr) - w.shape[1]))
        if self.norm:
            w = F.layer_norm(w, w.shape)
        return self._feats(w)

    def later(self, wav, orig):
        import torch.nn.functional as F
        feats, durs = [], []
        for (wi, start, wl) in windows_of(orig):
            seg = wav[:, int(start * self.sr): int((start + wl) * self.sr)]
            if self.norm:
                seg = F.layer_norm(seg, seg.shape)
            feats.append(self._feats(seg))
            durs.append(seg.shape[1] / float(self.sr))
        return feats, durs


# 정규화(사용자 평균 빼기)를 켜는 최소 발화 수. 논문의 주 평가 설정(N=30)과 같다.
# N=30 은 DEV 6 fold 결과로 FINAL 평가 전에 정했고(final_eval.py 사전 명시), FINAL 에서 N=10 은 이득이 없었다(A 0.543 vs 기본 0.548).
# deploy_model.npz 안의 config["min_user_utts"] (이전 모델은 10)는 무시한다. 모델 가중치는 바꾸지 않는다.
MIN_USER_UTTS = 30


class EmotionHead:
    def __init__(self, path, min_user_utts=None):
        z = np.load(path, allow_pickle=False)
        self.classes = [str(c) for c in z["classes"]]
        self.cfg = json.loads(str(z["config"]))
        self.z = {k: z[k] for k in z.files if k not in ("classes", "config")}
        self.cfg_min_user = int(self.cfg.get("min_user_utts", 10))      # 모델 파일에 적힌 값(참고용, 사용하지 않음)
        self.min_user = MIN_USER_UTTS if min_user_utts is None else int(min_user_utts)
        self.t_assert = float(self.cfg["tiers"]["assertive"])
        self.t_hedge = float(self.cfg["tiers"]["hedged"])

    def probs(self, tag, X):
        """X: (n, d) 원 특징 (nat 이면 이미 사용자 평균을 뺀 값). 반환: 앙상블 평균 확률 (n, K)."""
        z = self.z
        Xs = (np.atleast_2d(X).astype(np.float32) - z[tag + "_mu"]) / z[tag + "_sd"]
        ps = []
        for i in range(z[tag + "_W1"].shape[0]):
            h = np.maximum(Xs @ z[tag + "_W1"][i] + z[tag + "_b1"][i], 0)
            ps.append(softmax(h @ z[tag + "_W2"][i] + z[tag + "_b2"][i]))
        return np.mean(ps, axis=0)

    def calibrate(self, tag, p):
        return softmax(np.log(np.clip(p, 1e-9, 1)) / float(self.z[tag + "_T"]))

    def level(self, conf):
        return "assertive" if conf >= self.t_assert else ("hedged" if conf >= self.t_hedge else "unknown")


class UserProfile:
    """사용자의 원 특징(앞 3초) 평균과 발화 수. 정규화 입력 = 특징 - mean."""

    def __init__(self, mean=None, n=0):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.n = int(n)

    def update(self, feat):
        if feat is None:
            return self
        feat = np.asarray(feat, dtype=np.float32)
        if not np.all(np.isfinite(feat)) or (self.mean is not None and feat.shape != self.mean.shape):
            return self
        if self.mean is None:
            self.mean, self.n = feat.copy(), 1
        else:
            self.n += 1
            self.mean = self.mean + (feat - self.mean) / self.n
        return self

    def to_dict(self):
        return {"n": self.n, "mean": None if self.mean is None else [float(v) for v in self.mean]}

    @classmethod
    def from_dict(cls, d):
        return cls(d.get("mean"), d.get("n", 0)) if d else cls()


class EmotionModel:
    def __init__(self, model_path, threads=None, extractor=None, load_xlsr=True):
        self.head = EmotionHead(model_path)
        self.fx = XlsrFeatures(threads, extractor) if load_xlsr else None

    def predict_from_feats(self, first_feat, later_feats=None, later_durs=None, profile=None):
        h = self.head
        use_nat = profile is not None and profile.mean is not None and profile.n >= h.min_user
        tag = "nat" if use_nat else "base"
        x0 = first_feat - profile.mean if use_nat else first_feat
        p = h.probs(tag, x0)[0]
        if later_feats:
            xw = np.stack(later_feats) - (profile.mean if use_nat else 0.0)
            pw = h.probs(tag, xw)
            d = np.asarray(later_durs, dtype=np.float64)
            p = (p * 3.0 + (pw * d[:, None]).sum(0)) / (3.0 + d.sum())       # 길이 가중 평균 (앞 창 비중 3초 고정)
        pc = h.calibrate(tag, p)
        order = np.argsort(-pc)
        conf = float(pc[order[0]])
        gp = {g: float(sum(pc[h.classes.index(c)] for c in m if c in h.classes)) for g, m in GROUPS5.items()}
        g_best = max(gp, key=gp.get)
        return dict(group5=g_best, group5_confidence=gp[g_best], group5_level=h.level(gp[g_best]), group5_probs=gp,
                    label=h.classes[order[0]], confidence=conf, level=h.level(conf),
                    probs={c: float(v) for c, v in zip(h.classes, pc)},
                    top2=[(h.classes[i], float(pc[i])) for i in order[:2]], used=tag,
                    n_windows=1 + (len(later_feats) if later_feats else 0), first_feat=first_feat)

    def analyze(self, audio, sr, profile=None, use_windows=False, short_sec=None):
        t0 = time.time()
        ok, reason, dur = check_audio(audio, sr)
        if not ok:
            return dict(valid=False, reason=reason, label=None, confidence=0.0, level="unknown", probs={}, top2=[],
                        used="none", n_windows=0, first_feat=None, seconds=time.time() - t0, audio_seconds=dur)
        wav, orig = self.fx.to_wave(audio, sr)
        f0 = self.fx.first(wav)
        lf, ld = (self.fx.later(wav, orig) if use_windows else (None, None))
        res = self.predict_from_feats(f0, lf, ld, profile)
        res["valid"], res["reason"] = True, None
        if short_sec is not None and orig < float(short_sec):
            res["level"] = _DOWN[res["level"]]
        res["seconds"] = time.time() - t0
        res["audio_seconds"] = orig
        return res

    def analyze_file(self, path, profile=None, use_windows=False, short_sec=None):
        import librosa
        audio, sr = librosa.load(path, sr=None, mono=False)                 # 학습 때와 같은 로더
        return self.analyze(audio, sr, profile, use_windows, short_sec)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deploy_model.npz")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--windows", action="store_true")
    a = ap.parse_args()
    em = EmotionModel(a.model)
    r = em.analyze_file(a.wav, use_windows=a.windows)
    r.pop("first_feat", None)
    print(json.dumps(r, ensure_ascii=False, indent=2))
