import cv2
import requests
import re

PLATE_API_URL = "https://api.platerecognizer.com/v1/plate-reader/"
PLATE_API_TOKEN = "c8830261d526bfae4b8982ed92552fd0b1ba848b"  # MESMO TOKEN DO app.py

def normalize_plate(raw: str) -> str:
    if not raw:
        return ""
    t = raw.upper()
    t = re.sub(r"[^A-Z0-9]", "", t)
    if len(t) > 7:
        t = t[:7]
    return t

def test_image(path):
    img = cv2.imread(path)
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        print("Erro ao ler/encode da imagem")
        return

    img_bytes = buf.tobytes()

    headers = {"Authorization": f"Token {PLATE_API_TOKEN}"}
    data = {"regions": ["br"]}  # foca em placas do Brasil
    files = {"upload": ("test.jpg", img_bytes, "image/jpeg")}

    resp = requests.post(PLATE_API_URL, headers=headers, data=data, files=files, timeout=15)
    print("Status code:", resp.status_code)
    print("Resposta bruta:", resp.text)

    if resp.status_code == 200:
        js = resp.json()
        results = js.get("results", [])
        if results:
            plate_raw = results[0].get("plate", "")
            print("plate_raw:", plate_raw)
            print("plate_normalizada:", normalize_plate(plate_raw))
        else:
            print("Nenhum resultado em 'results'.")

if __name__ == "__main__":
    # coloque o caminho de uma das imagens de teste
    test_image(r"C:\Users\juliano\Desktop\yolo-placas\datasets\placas_br\train\images\novo-ford-ka-2015-1-4-_jpg.rf.d2e4498de0f50edb97445aeeb2ff5740.jpg")
