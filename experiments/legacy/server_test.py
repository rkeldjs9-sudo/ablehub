# server_test.py
# 기존 server.py를 수정하지 않고, 그 app을 불러와서 /live 테스트 페이지 경로만 추가한다.
# 실행: py -m uvicorn server_test:app --port 8000
import os
from fastapi.responses import HTMLResponse

from server import app  # 기존 서버 (CORS, /predict-emotion, 모델 로딩 포함)

HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_test.html")


@app.get("/live", response_class=HTMLResponse)
def live_page():
    with open(HTML_PATH, encoding="utf-8") as f:
        html = f.read()
    # 파일을 고칠 때마다 새로고침으로 바로 반영되도록 캐시 금지
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})
