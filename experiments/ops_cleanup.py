"""
ops_cleanup.py - 시연 전 운영 정리 (개인정보가 담긴 파일을 확인하고 정리). 지우기 전에 반드시 백업/확인 단계를 거친다.

쓰는 법 (cmd, ablehub-model 폴더)
  py ops_cleanup.py status                    : 사용자 프로필 수, 녹음 파일 수/크기를 보여 줌 (아무것도 바꾸지 않음)
  py ops_cleanup.py reset-profiles            : user_profiles.json 을 user_profiles.backup_<시각>.json 으로 복사한 뒤 비움
  py ops_cleanup.py purge-recordings --yes    : debug_audio 와 realmic_data 의 녹음을 삭제 (realmic_manifest.csv 는 평가 결과 재현용이라 남김)
  py ops_cleanup.py purge-recordings --keep   : 삭제하지 않고 _to_delete_<시각> 폴더로 옮김 (나중에 직접 삭제)
※ realmic_feats.npz(특징 캐시)는 음성이 아니라 숫자 특징이지만 평가를 다시 돌릴 일이 없으면 같이 지우세요.
"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILES = os.path.join(HERE, "user_profiles.json")
REC_DIRS = [os.path.join(HERE, "debug_audio"), os.path.join(HERE, "realmic_data")]


def dir_stats(d):
    n = size = 0
    for root, _, files in os.walk(d):
        for f in files:
            n += 1
            size += os.path.getsize(os.path.join(root, f))
    return n, size


def status():
    try:
        with open(PROFILES, encoding="utf-8") as fh:
            prof = json.load(fh)
        print("사용자 프로필 %d명: %s" % (len(prof), ", ".join("%s(발화 %s)" % (k, v.get("n")) for k, v in list(prof.items())[:10])))
    except (OSError, ValueError):
        print("사용자 프로필 파일 없음 또는 비어 있음")
    for d in REC_DIRS:
        if os.path.isdir(d):
            n, s = dir_stats(d)
            print("%s : 파일 %d개, %.1f MB" % (os.path.basename(d), n, s / 1e6))
        else:
            print("%s : 없음" % os.path.basename(d))
    for f in ("realmic_feats.npz", "realmic_manifest.csv"):
        p = os.path.join(HERE, f)
        print("%s : %s" % (f, "있음 %.1f MB" % (os.path.getsize(p) / 1e6) if os.path.exists(p) else "없음"))


def reset_profiles():
    if not os.path.exists(PROFILES):
        print("프로필 파일이 없어 할 일이 없습니다."); return
    bk = os.path.join(HERE, "user_profiles.backup_%s.json" % time.strftime("%Y%m%d_%H%M%S"))
    shutil.copy(PROFILES, bk)
    with open(PROFILES, "w", encoding="utf-8") as fh:
        json.dump({}, fh)
    print("백업: %s\n프로필을 비웠습니다. 서버가 켜져 있으면 껐다가 다시 켜세요(메모리에 남아 있는 값이 파일을 덮어쓸 수 있음)." % os.path.basename(bk))
    print("백업 파일에도 음성 특성(평균 벡터)이 들어 있으니 확인 후 직접 지우세요.")


def purge(mode):
    if mode == "keep":
        dest = os.path.join(HERE, "_to_delete_%s" % time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(dest, exist_ok=True)
    for d in REC_DIRS:
        if not os.path.isdir(d):
            continue
        n, s = dir_stats(d)
        if mode == "keep":
            shutil.move(d, os.path.join(dest, os.path.basename(d)))
            print("%s: %d개(%.1f MB)를 %s 로 옮김" % (os.path.basename(d), n, s / 1e6, os.path.basename(dest)))
        else:
            shutil.rmtree(d)
            print("%s: %d개(%.1f MB) 삭제" % (os.path.basename(d), n, s / 1e6))
    print("완료.")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["status"]:
        status()
    elif a[:1] == ["reset-profiles"]:
        reset_profiles()
    elif a[:1] == ["purge-recordings"] and "--yes" in a:
        purge("delete")
    elif a[:1] == ["purge-recordings"] and "--keep" in a:
        purge("keep")
    elif a[:1] == ["purge-recordings"]:
        print("지우려면 --yes, 옮기기만 하려면 --keep 을 붙이세요.")
    else:
        print(__doc__)
