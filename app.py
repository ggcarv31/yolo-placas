from ultralytics import YOLO
from flask import Flask, render_template, request, redirect, url_for
import os
import uuid
import sqlite3
import datetime
import re

import cv2
import requests

# ==========================
# CONFIGURAÇÕES GERAIS
# ==========================
MODEL_PATH = "runs/detect/placas_br/weights/best.pt"  # ajuste se necessário
STATIC_DIR = "static"
OUTPUT_DIR = os.path.join(STATIC_DIR, "outputs")
DB_PATH = "plates.db"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# YOLO (detecta a placa e desenha bounding boxes)
model = YOLO(MODEL_PATH)

# ==========================
# CONFIG DA API DE PLACA
# ==========================
PLATE_API_URL = "https://api.platerecognizer.com/v1/plate-reader/"
# >>> COLE SEU TOKEN AQUI <<<
PLATE_API_TOKEN = "c8830261d526bfae4b8982ed92552fd0b1ba848b"  # exemplo: "pr_123456789abcdef..."

# ==========================
# BANCO DE DADOS
# ==========================

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS plates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate TEXT UNIQUE,
            owner TEXT,
            notes TEXT,
            created_at TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def get_plate_from_db(plate_text):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, plate, owner, notes, created_at FROM plates WHERE plate = ?",
        (plate_text,)
    )
    row = cur.fetchone()
    conn.close()
    return row


def insert_plate_into_db(plate_text, owner=None, notes=None):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT OR IGNORE INTO plates (plate, owner, notes, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (plate_text, owner, notes, datetime.datetime.utcnow().isoformat())
    )
    conn.commit()
    conn.close()


def get_last_plates(limit=10):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT plate, owner, notes, created_at
        FROM plates
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,)
    )
    rows = cur.fetchall()
    conn.close()
    return rows

# ==========================
# NORMALIZAÇÃO SIMPLES
# ==========================

def normalize_plate(raw: str) -> str:
    """
    Limpa o texto da placa vindo da API:
    - Maiúsculo
    - Remove espaços e símbolos
    - Corta em no máximo 7 caracteres
    NÃO tenta forçar padrão.
    """
    if not raw:
        return ""
    t = raw.upper()
    t = re.sub(r"[^A-Z0-9]", "", t)
    if len(t) > 7:
        t = t[:7]
    return t

# (Podemos até não usar is_valid por enquanto)
def is_valid_plate(txt: str) -> bool:
    # Aceita placas com pelo menos 5 caracteres alfanuméricos
    return bool(txt) and len(txt) >= 5

# ==========================
# RECORTE DA PLACA (via YOLO)
# ==========================

def get_plate_crop(image_bgr, xyxy):
    """
    Recorta a placa usando a bbox do YOLO com uma margem pequena.
    """
    x1, y1, x2, y2 = map(int, xyxy)
    h, w = image_bgr.shape[:2]

    margin_x = int((x2 - x1) * 0.15)
    margin_y = int((y2 - y1) * 0.15)

    x1 = max(0, x1 - margin_x)
    x2 = min(w, x2 + margin_x)
    y1 = max(0, y1 - margin_y)
    y2 = min(h, y2 + margin_y)

    return image_bgr[y1:y2, x1:x2]

# ==========================
# CHAMADA À API (Crop + fallback em full)
# ==========================

def call_plate_api_from_image(image_bgr):
    """
    Envia a imagem inteira para a API e retorna a primeira placa lida.
    """
    ok, buf = cv2.imencode(".jpg", image_bgr)
    if not ok:
        return ""

    img_bytes = buf.tobytes()

    headers = {"Authorization": f"Token {PLATE_API_TOKEN}"}
    data = {"regions": ["br"]}  # foca em placas do Brasil
    files = {"upload": ("frame.jpg", img_bytes, "image/jpeg")}

    try:
        resp = requests.post(
            PLATE_API_URL,
            headers=headers,
            data=data,
            files=files,
            timeout=10,
        )
    except requests.RequestException as e:
        print("Erro de rede na API:", e)
        return ""

    print("Status code API:", resp.status_code)
    # 200 ou 201 são normais nessa API
    if resp.status_code not in (200, 201):
        print("Resposta inesperada da API:", resp.text)
        return ""

    js = resp.json()
    results = js.get("results", [])
    if not results:
        print("API não retornou nenhuma placa.")
        return ""

    plate_raw = results[0].get("plate", "")
    print("API RAW:", plate_raw)
    return plate_raw.upper()


def ocr_plate_api(image_bgr, xyxy):
    """
    Tenta ler a placa a partir do recorte (crop).
    Se falhar, usa a imagem inteira como fallback.
    """
    crop = get_plate_crop(image_bgr, xyxy)
    if crop is None or crop.size == 0:
        return call_plate_api_from_image(image_bgr)

    # 1º tentativa: só o recorte
    ok, buf = cv2.imencode(".jpg", crop)
    if not ok:
        return call_plate_api_from_image(image_bgr)

    img_bytes = buf.tobytes()

    headers = {"Authorization": f"Token {PLATE_API_TOKEN}"}
    data = {"regions": ["br"]}
    files = {"upload": ("plate.jpg", img_bytes, "image/jpeg")}

    try:
        resp = requests.post(
            PLATE_API_URL,
            headers=headers,
            data=data,
            files=files,
            timeout=10,
        )
    except requests.RequestException as e:
        print("Erro de rede na API (crop):", e)
        return call_plate_api_from_image(image_bgr)

    print("Status code API (crop):", resp.status_code)
    if resp.status_code not in (200, 201):
        print("Resposta inesperada da API (crop):", resp.text)
        # fallback na imagem inteira
        return call_plate_api_from_image(image_bgr)

    js = resp.json()
    results = js.get("results", [])
    if not results:
        print("API (crop) não retornou nenhuma placa, tentando full image...")
        return call_plate_api_from_image(image_bgr)

    plate_raw = results[0].get("plate", "")
    print("API RAW (crop):", plate_raw)
    return plate_raw.upper()

# ==========================
# FLASK
# ==========================

app = Flask(__name__)
init_db()

@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        output_image=None,
        detections=[],
        last_plates=get_last_plates(),
        msg=request.args.get("msg")
    )

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")

    if not file:
        return render_template(
            "index.html",
            output_image=None,
            detections=[],
            last_plates=get_last_plates(),
            msg="Nenhuma imagem enviada."
        )

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png"]:
        return render_template(
            "index.html",
            output_image=None,
            detections=[],
            last_plates=get_last_plates(),
            msg="Formato inválido. Use JPG ou PNG."
        )

    tmp_name = f"{uuid.uuid4().hex}{ext}"
    tmp_path = os.path.join(OUTPUT_DIR, tmp_name)
    file.save(tmp_path)

    original = cv2.imread(tmp_path)
    if original is None:
        return render_template(
            "index.html",
            output_image=None,
            detections=[],
            last_plates=get_last_plates(),
            msg="Não foi possível ler a imagem enviada."
        )

    # Confiança fixa
    conf = 0.55

    # YOLO detecta placa para desenhar bounding box
    results = model.predict(original, conf=conf, imgsz=960, iou=0.5)
    res = results[0]

    annotated = res.plot()
    out_name = f"out_{uuid.uuid4().hex}.jpg"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    cv2.imwrite(out_path, annotated)

    detections = []

    for b in res.boxes:
        xyxy = b.xyxy.cpu().numpy().tolist()[0]

        # Lê placa via API (crop + fallback full)
        api_raw = ocr_plate_api(original, xyxy)
        plate = normalize_plate(api_raw)

        print("Placa final normalizada:", plate)

        if not is_valid_plate(plate):
            # ainda mostramos algo, mesmo se for curta, para debug
            print("Placa considerada curta/estranha, mas vamos exibir:", plate)

        db_row = get_plate_from_db(plate) if plate else None

        detections.append({
            "plate_text": plate,
            "registered": db_row is not None,
            "owner": db_row[2] if db_row else None,
            "notes": db_row[3] if db_row else None,
        })

    rel_path = f"/static/outputs/{out_name}"

    return render_template(
        "index.html",
        output_image=rel_path,
        detections=detections,
        last_plates=get_last_plates(),
        msg=None
    )

@app.route("/register", methods=["POST"])
def register():
    plate = request.form.get("plate", "").strip().upper()
    owner = request.form.get("owner", "").strip() or None
    notes = request.form.get("notes", "").strip() or None

    if not plate:
        return redirect(url_for("index", msg="Placa vazia."))

    insert_plate_into_db(plate, owner, notes)
    return redirect(url_for("index", msg=f"Placa {plate} cadastrada!"))

if __name__ == "__main__":
    app.run(debug=True)
