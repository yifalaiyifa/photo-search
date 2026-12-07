import json
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from db import get_db, init_db
from indexer import semantic_search, start_scan, scan_status

BASE_DIR = Path(__file__).parent
CONFIG = json.loads((BASE_DIR / "config.json").read_text(encoding="utf-8"))

app = FastAPI(title="本地照片搜索")
init_db()


def _auto_scan():
    """每 30 秒自动扫描照片目录，新照片自动识别入库。"""
    while True:
        start_scan(CONFIG["photo_dir"])
        time.sleep(30)


threading.Thread(target=_auto_scan, daemon=True).start()


def auth(authorization: str = Header(default="")):
    if authorization != f"Bearer {CONFIG['token']}":
        raise HTTPException(status_code=401, detail="无效 token")


def _row_to_dict(row):
    return {
        "id": row["id"],
        "filename": row["filename"],
        "tags": json.loads(row["tags"]),
        "thumb": f"/thumbs/{row['id']}.jpg",
        "file": f"/api/photo/{row['id']}/file",
        "favorite": bool(row["favorite"]),
    }


@app.get("/api/semantic_search")
def semantic(q: str, _: None = Depends(auth)):
    hits = semantic_search(q)
    if not hits:
        return {"count": 0, "results": []}
    ids = [h["id"] for h in hits]
    placeholders = ",".join("?" * len(ids))
    with get_db() as conn:
        rows = conn.execute(
            f"SELECT * FROM photos WHERE id IN ({placeholders})", ids
        ).fetchall()
    by_id = {r["id"]: _row_to_dict(r) for r in rows}
    return {
        "count": len(hits),
        "results": [dict(by_id[h["id"]], score=h["score"]) for h in hits],
    }


@app.post("/api/favorite/{photo_id}")
def favorite(photo_id: int, _: None = Depends(auth)):
    with get_db() as conn:
        conn.execute(
            "UPDATE photos SET favorite = 1 - COALESCE(favorite, 0) WHERE id=?",
            (photo_id,),
        )
    return {"ok": True}


@app.get("/api/search")
def search(q: str = "", _: None = Depends(auth)):
    like = f"%{q}%"
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM photos WHERE filename LIKE ? OR tags LIKE ?"
            " ORDER BY id DESC LIMIT 200",
            (like, like),
        ).fetchall()
    return {"count": len(rows), "results": [_row_to_dict(r) for r in rows]}


@app.get("/api/photo/{photo_id}/file")
def photo_file(photo_id: int, _: None = Depends(auth)):
    with get_db() as conn:
        row = conn.execute("SELECT path FROM photos WHERE id=?", (photo_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="照片不存在")
    return FileResponse(row["path"])


@app.post("/api/scan")
def scan(_: None = Depends(auth)):
    started = start_scan(CONFIG["photo_dir"])
    return {"started": started, "msg": "扫描已启动" if started else "正在扫描中"}


@app.get("/api/scan/status")
def status(_: None = Depends(auth)):
    return scan_status


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


app.mount("/thumbs", StaticFiles(directory=BASE_DIR / "static" / "thumbs"), name="thumbs")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=CONFIG.get("port", 8321))
