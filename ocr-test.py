import os
from dotenv import load_dotenv
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError

load_dotenv(override=True)

endpoint = os.getenv("VISION_ENDPOINT")
key = os.getenv("VISION_KEY")

print("Endpoint:", endpoint)
print("Key carregada?", "Sim" if key else "Não")

if not endpoint or not key:
    print("Erro: VISION_ENDPOINT ou VISION_KEY não encontrados no arquivo .env")
    exit()

client = ImageAnalysisClient(
    endpoint=endpoint,
    credential=AzureKeyCredential(key)
)

imagem = "ocr-image-test-3.png"

try:
    with open(imagem, "rb") as arquivo:
        image_data = arquivo.read()

    result = client.analyze(
        image_data=image_data,
        visual_features=[VisualFeatures.READ]
    )

    print("\nTexto encontrado na imagem:\n")

    if result.read is not None:
        for line in result.read.blocks[0].lines:
            print(line.text,"\n")
    else:
        print("Nenhum texto encontrado.")

except FileNotFoundError:
    print(f"Erro: a imagem '{imagem}' não foi encontrada na pasta do projeto.")

except HttpResponseError as e:
    print("Erro ao chamar o Azure OCR:")
    print(e)