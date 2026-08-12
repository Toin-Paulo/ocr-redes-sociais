import easyocr

imagem = "ocr-image-test-2.png"

try:
    # gpu=True se você tiver GPU disponível (bem mais rápido)
    reader = easyocr.Reader(["pt"], gpu=False)
    resultados = reader.readtext(imagem, detail=0)  # detail=0 -> só o texto

    print("\nTexto encontrado na imagem:\n")
    if resultados:
        for linha in resultados:
            print(linha, "\n")
    else:
        print("Nenhum texto encontrado.")

except FileNotFoundError:
    print(f"Erro: a imagem '{imagem}' não foi encontrada na pasta do projeto.")

except Exception as e:
    print("Erro ao rodar o EasyOCR:")
    print(e)