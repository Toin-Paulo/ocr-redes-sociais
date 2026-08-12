from doctr.io import DocumentFile
from doctr.models import ocr_predictor

imagem = "ocr-image-test-2.png"

try:
    # Na primeira execução, baixa os modelos automaticamente (~ alguns
    # minutos, depende da sua internet). Nas próximas, usa o cache local.
    print("Carregando modelo (pode demorar na primeira vez)...")
    modelo = ocr_predictor(pretrained=True)

    doc = DocumentFile.from_images(imagem)
    resultado = modelo(doc)

    print("\nTexto encontrado na imagem:\n")
    texto_encontrado = False
    for pagina in resultado.pages:
        for bloco in pagina.blocks:
            for linha in bloco.lines:
                texto_linha = " ".join(palavra.value for palavra in linha.words)
                if texto_linha.strip():
                    print(texto_linha)
                    texto_encontrado = True

    if not texto_encontrado:
        print("Nenhum texto encontrado.")

except FileNotFoundError:
    print(f"Erro: a imagem '{imagem}' não foi encontrada na pasta do projeto.")

except Exception as e:
    print("Erro ao rodar o docTR:")
    print(e)