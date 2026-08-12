import pytesseract
from PIL import Image

imagem = "ocr-image-test-2.png"

try:
    img = Image.open(imagem)
    texto = pytesseract.image_to_string(img, lang="por")

    print("\nTexto encontrado na imagem:\n")
    if texto.strip():
        for linha in texto.splitlines():
            if linha.strip():
                print(linha, "\n")
    else:
        print("Nenhum texto encontrado.")

except FileNotFoundError:
    print(f"Erro: a imagem '{imagem}' não foi encontrada na pasta do projeto.")

except Exception as e:
    print("Erro ao rodar o PyTesseract:")
    print(e)