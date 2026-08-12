import os

# Desativa o backend oneDNN, que está causando o erro
# "ConvertPirAttribute2RuntimeAttribute not support" em algumas
# combinações de Windows + PaddlePaddle 3.x
os.environ["FLAGS_use_mkldnn"] = "0"

from paddleocr import PaddleOCR

imagem = "ocr-image-test-2.png"

try:
    print("Carregando modelo (pode demorar na primeira vez)...")
    ocr = PaddleOCR(
        lang="pt",
        use_doc_orientation_classify=False,  # não precisamos disso no nosso cenário
        use_doc_unwarping=False,             # nem disso
        use_textline_orientation=False,      # nosso ângulo já é conhecido/controlado
        enable_mkldnn=False,                 # reforça a desativação acima
    )

    resultado = ocr.predict(imagem)

    print("\nTexto encontrado na imagem:\n")
    encontrou_texto = False
    for pagina in resultado:
        textos = pagina.get("rec_texts", [])
        confiancas = pagina.get("rec_scores", [])
        for texto, confianca in zip(textos, confiancas):
            if texto.strip():
                print(f"{texto}  (confiança: {confianca:.2f})")
                encontrou_texto = True

    if not encontrou_texto:
        print("Nenhum texto encontrado.")

except FileNotFoundError:
    print(f"Erro: a imagem '{imagem}' não foi encontrada na pasta do projeto.")

except Exception as e:
    print("Erro ao rodar o PaddleOCR:")
    print(e)