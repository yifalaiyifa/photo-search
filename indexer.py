import json
import threading
from pathlib import Path

from PIL import Image, ImageOps

from db import get_db, init_db

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
THUMB_DIR = Path(__file__).parent / "static" / "thumbs"
THUMB_DIR.mkdir(parents=True, exist_ok=True)

# 中文 CLIP 零样本分类标签，可按需增删
TAGS = [
    "人物", "风景", "建筑", "美食", "动物", "植物花卉",
    "夜景", "海边", "雪景", "城市街景", "室内场景",
    "文档资料", "屏幕截图", "汽车", "天空云朵", "自拍",
]

_model = None
_processor = None

scan_status = {"running": False, "total": 0, "done": 0, "error": ""}
_scan_lock = threading.Lock()


def _load_model():
    global _model, _processor
    if _model is None:
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        name = "OFA-Sys/chinese-clip-vit-base-patch16"
        _processor = ChineseCLIPProcessor.from_pretrained(name)
        _model = ChineseCLIPModel.from_pretrained(name)
        _model.eval()
    return _model, _processor


def classify(image):
    """用中文 CLIP 给照片打标签，返回最相关的 3 个标签。"""
    import torch

    model, processor = _load_model()
    texts = [f"一张{t}的照片" for t in TAGS]
    inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits_per_image
        probs = logits.softmax(dim=1)[0]
        top = torch.topk(probs, k=3)
    return [TAGS[i] for i in top.indices.tolist()]


def _make_thumb(src: Path, photo_id: int) -> None:
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((480, 480))
        img.save(THUMB_DIR / f"{photo_id}.jpg", quality=82)


def _scan(photo_dir: str):
    init_db()
    root = Path(photo_dir)
    files = [p for p in root.rglob("*") if p.suffix.lower() in PHOTO_EXTS]
    scan_status.update(total=len(files), done=0)
    try:
        for path in files:
            try:
                stat = path.stat()
                with get_db() as conn:
                    row = conn.execute(
                        "SELECT id, mtime FROM photos WHERE path=?", (str(path),)
                    ).fetchone()
                    if row and row["mtime"] == stat.st_mtime:
                        scan_status["done"] += 1
                        continue
                    with Image.open(path) as img:
                        img = ImageOps.exif_transpose(img).convert("RGB")
                        tags = classify(img)
                    if row:
                        conn.execute(
                            "UPDATE photos SET tags=?, mtime=?, size=? WHERE id=?",
                            (json.dumps(tags, ensure_ascii=False),
                             stat.st_mtime, stat.st_size, row["id"]),
                        )
                        photo_id = row["id"]
                    else:
                        cur = conn.execute(
                            "INSERT INTO photos(path, filename, tags, mtime, size)"
                            " VALUES(?,?,?,?,?)",
                            (str(path), path.name,
                             json.dumps(tags, ensure_ascii=False),
                             stat.st_mtime, stat.st_size),
                        )
                        photo_id = cur.lastrowid
                _make_thumb(path, photo_id)
            except Exception as exc:  # 单张失败不影响整体
                scan_status["error"] = f"{path.name}: {exc}"
            scan_status["done"] += 1
    finally:
        scan_status["running"] = False


def semantic_search(query: str, limit: int = 50):
    """自然语言搜图：计算查询文本与每张照片的相似度并排序。"""
    import torch

    model, processor = _load_model()
    results = []
    with get_db() as conn:
        rows = conn.execute("SELECT id, path FROM photos").fetchall()
    for row in rows:
        try:
            with Image.open(row["path"]) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
            inputs = processor(text=[query], images=img, return_tensors="pt", padding=True)
            with torch.no_grad():
                score = model(**inputs).logits_per_image[0][0].item()
            results.append({"id": row["id"], "score": round(score, 3)})
        except Exception:
            continue
    results.sort(key=lambda x: -x["score"])
    return results[:limit]


def start_scan(photo_dir: str) -> bool:
    """后台启动扫描；已在运行则返回 False。"""
    with _scan_lock:
        if scan_status["running"]:
            return False
        scan_status.update(running=True, total=0, done=0, error="")
    threading.Thread(target=_scan, args=(photo_dir,), daemon=True).start()
    return True
