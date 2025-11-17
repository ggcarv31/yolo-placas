# Sistema de Reconhecimento de Placas com YOLOv8 + IA Externa

Projeto desenvolvido para a disciplina de Processamento de Imagens / Visão Computacional, com foco em **detecção e leitura automática de placas de veículos**.

O sistema é composto por:

- **YOLOv8** para detecção da placa na imagem.
- Uma **API de IA especializada em leitura de placas** (Plate Recognizer) para fazer o OCR.
- Uma **aplicação web em Flask** para upload de imagens, exibição do resultado e cadastro em banco de dados.
- **Banco de dados SQLite** para armazenar placas e informações associadas (proprietário, observações).

---

## 🎯 Objetivo

Demonstrar um fluxo completo de visão computacional:

1. Upload de imagem com veículo.
2. Detecção automática da placa (bounding box).
3. Envio do recorte da placa para uma IA externa.
4. Leitura da placa (OCR) e normalização.
5. Verificação/cadastro da placa em banco de dados.
6. Interface web simples para uso em laboratório/apresentação.

---

## 🧱 Tecnologias Utilizadas

- **Python 3.11**
- **Flask 3**
- **YOLOv8 (Ultralytics)** – detecção de placas
- **OpenCV** – manipulação de imagens
- **Plate Recognizer API** – leitura de placas (OCR)
- **SQLite** – armazenamento local das placas
- HTML + CSS simples para o front-end

---

## 🗂 Estrutura do Projeto

```text
yolo-placas/
├── app.py                # Aplicação Flask (back-end)
├── requirements.txt      # Dependências do projeto
├── plates.db             # Banco de dados SQLite (gerado em tempo de execução)
├── runs/
│   └── detect/
│       └── placas_br/
│           └── weights/
│               └── best.pt   # Modelo YOLOv8 treinado para detectar placas
├── templates/
│   └── index.html        # Interface web principal
└── static/
    └── outputs/          # Imagens com detecções anotadas
