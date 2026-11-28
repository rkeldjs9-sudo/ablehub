"""
patch_app_userid.py - ablehub-app\\src\\App.js 의 고정 USER_ID 를 브라우저마다 다른 ID 로 바꾼다 (모든 사용자가 한 프로필을 공유하는 문제 방지).

쓰는 법 (cmd, ablehub-app 폴더 밖 어디서든)
  py patch_app_userid.py C:\\Users\\PC_1\\Desktop\\ablehub-app\\src\\App.js
동작: 'const USER_ID = ...;' 한 줄을 찾아 localStorage 에 저장되는 무작위 ID 로 바꿈. 원본은 App.js.bak_userid 로 백업.
      그 줄이 없거나 여러 개면 아무것도 바꾸지 않고 알려 줌. 이미 바뀌어 있으면 아무것도 안 함.
"""
import re
import shutil
import sys

NEW = '''const USER_ID = (() => {
  try {
    let v = localStorage.getItem("ablehub_user_id");
    if (!v) {
      v = "u-" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
      localStorage.setItem("ablehub_user_id", v);
    }
    return v;
  } catch (e) {
    return "u-anon";
  }
})();'''


def main(path):
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    if "ablehub_user_id" in src:
        print("이미 패치되어 있습니다. 바꾼 것이 없습니다."); return 0
    pat = re.compile(r"^[ \t]*(?:const|let|var)\s+USER_ID\s*=\s*[^;\n]+;[ \t]*$", re.M)
    found = pat.findall(src)
    if len(found) != 1:
        print("USER_ID 정의 줄을 %d개 찾았습니다. 한 개일 때만 자동으로 바꿉니다. 아래 명령으로 위치를 확인해 알려 주세요:" % len(found))
        print('  findstr /n "USER_ID" "%s"' % path)
        return 1
    shutil.copy(path, path + ".bak_userid")
    m = pat.search(src)
    indent = re.match(r"[ \t]*", m.group(0)).group(0)
    new = "\n".join(indent + ln if ln else ln for ln in NEW.split("\n"))
    out = src[:m.start()] + new + src[m.end():]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(out)
    print("바꿨습니다: %s\n원래 줄: %s\n백업: %s.bak_userid" % (path, found[0].strip(), path))
    print("React 개발 서버는 저장을 감지해 자동으로 다시 불러옵니다. 브라우저를 새로고침하세요.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]) if len(sys.argv) > 1 else print(__doc__))
