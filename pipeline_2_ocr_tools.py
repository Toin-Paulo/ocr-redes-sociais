import os

os.environ["FLAGS_use_mkldnn"] = "0"  # necessário para o PaddleOCR no Windows


_azure_client = None


def extrair_texto_azure(caminho_imagem: str) -> str:
    global _azure_client
    from azure.ai.vision.imageanalysis import ImageAnalysisClient
    from azure.ai.vision.imageanalysis.models import VisualFeatures
    from azure.core.credentials import AzureKeyCredential
    from dotenv import load_dotenv

    if _azure_client is None:
        load_dotenv(override=True)
        endpoint = os.getenv("VISION_ENDPOINT")
        key = os.getenv("VISION_KEY")
        _azure_client = ImageAnalysisClient(endpoint=endpoint, credential=AzureKeyCredential(key))

    with open(caminho_imagem, "rb") as f:
        image_data = f.read()

    result = _azure_client.analyze(image_data=image_data, visual_features=[VisualFeatures.READ])

    if result.read is None or not result.read.blocks:
        return ""

    linhas = [line.text for line in result.read.blocks[0].lines]
    return "\n".join(linhas)


# ---------------------------------------------------------------------------
# 2. PyTesseract
# ---------------------------------------------------------------------------
def extrair_texto_pytesseract(caminho_imagem: str) -> str:
    import pytesseract
    from PIL import Image

    # ajuste o caminho conforme sua instalação
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    img = Image.open(caminho_imagem)
    return pytesseract.image_to_string(img, lang="por")


# ---------------------------------------------------------------------------
# 3. EasyOCR
# ---------------------------------------------------------------------------
_easyocr_reader = None


def extrair_texto_easyocr(caminho_imagem: str) -> str:
    global _easyocr_reader
    import easyocr

    if _easyocr_reader is None:
        _easyocr_reader = easyocr.Reader(["pt"], gpu=False)

    resultados = _easyocr_reader.readtext(caminho_imagem, detail=0)
    return "\n".join(resultados)


# ---------------------------------------------------------------------------
# 4. PaddleOCR
# ---------------------------------------------------------------------------
_paddle_ocr = None


def extrair_texto_paddleocr(caminho_imagem: str) -> str:
    global _paddle_ocr
    from paddleocr import PaddleOCR

    if _paddle_ocr is None:
        _paddle_ocr = PaddleOCR(
            lang="pt",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
        )

    resultado = _paddle_ocr.predict(caminho_imagem)
    textos = []
    for pagina in resultado:
        textos.extend(pagina.get("rec_texts", []))
    return "\n".join(textos)


# ---------------------------------------------------------------------------
# 5. docTR
# ---------------------------------------------------------------------------
_doctr_model = None


def extrair_texto_doctr(caminho_imagem: str) -> str:
    global _doctr_model
    from doctr.io import DocumentFile
    from doctr.models import ocr_predictor

    if _doctr_model is None:
        _doctr_model = ocr_predictor(pretrained=True)

    doc = DocumentFile.from_images(caminho_imagem)
    resultado = _doctr_model(doc)

    linhas = []
    for pagina in resultado.pages:
        for bloco in pagina.blocks:
            for linha in bloco.lines:
                linhas.append(" ".join(p.value for p in linha.words))
    return "\n".join(linhas)


# ---------------------------------------------------------------------------
# Registro central: adicione/remova ferramentas aqui
# ---------------------------------------------------------------------------
OCR_TOOLS = {
    "azure": extrair_texto_azure,
    "pytesseract": extrair_texto_pytesseract,
    "easyocr": extrair_texto_easyocr,
    "paddleocr": extrair_texto_paddleocr,
    "doctr": extrair_texto_doctr,
}