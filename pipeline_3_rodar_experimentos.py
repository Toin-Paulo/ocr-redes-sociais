import csv
import os
import time

import jiwer
import Levenshtein

from pipeline_2_ocr_tools import OCR_TOOLS

DATASET_DIR = "dataset"
METADATA_PATH = os.path.join(DATASET_DIR, "metadata_amostra.csv")
OUTPUT_PATH = "resultados_ocr.csv"


FERRAMENTAS_A_TESTAR = ["azure", "pytesseract", "easyocr", "paddleocr", "doctr"]


import re


def normalizar(texto: str) -> str:
    texto = re.sub(r"\s+", " ", texto) 
    return texto.strip()
    return texto.strip()


def calcular_metricas(referencia: str, hipotese: str) -> dict:
    referencia = normalizar(referencia)
    hipotese = normalizar(hipotese)

    if not referencia:
        return {"cer": None, "wer": None, "levenshtein": None}

    try:
        cer = jiwer.cer(referencia, hipotese)
        wer = jiwer.wer(referencia, hipotese)
        lev = Levenshtein.distance(referencia, hipotese)
    except Exception:
        cer, wer = 1.0, 1.0
        lev = Levenshtein.distance(referencia, hipotese or "")

    return {"cer": cer, "wer": wer, "levenshtein": lev}


def carregar_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def carregar_ja_processados():
    if not os.path.exists(OUTPUT_PATH):
        return set()

    with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        return {(l["arquivo"], l["ferramenta_ocr"]) for l in leitor}


def main():
    metadata = carregar_metadata()
    ja_processados = carregar_ja_processados()
    print(f"{len(metadata)} imagens carregadas de '{METADATA_PATH}'")
    if ja_processados:
        print(f"{len(ja_processados)} combinações já processadas anteriormente -- serão puladas")

    total = len(metadata) * len(FERRAMENTAS_A_TESTAR)
    contador = 0

    # Salvamento incremental: abre o arquivo em modo "append" e escreve
    # cada linha assim que ela é processada, em vez de acumular tudo em
    # memória e salvar só no final. Isso evita perder o progresso (e o
    # dinheiro gasto com o Azure) se o script travar no meio do caminho.
    arquivo_existe = os.path.exists(OUTPUT_PATH)
    campos = [
        "arquivo", "noticia_id", "ferramenta_ocr", "texto_original",
        "texto_extraido", "cer", "wer", "levenshtein", "tempo_segundos",
        "erro", "angulo", "estilo_fonte", "tamanho_fonte", "cor_fonte",
        "plano_fundo", "sombra", "fake",
    ]

    with open(OUTPUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        if not arquivo_existe:
            writer.writeheader()

        for linha in metadata:
            caminho_imagem = os.path.join(DATASET_DIR, linha["arquivo"])
            texto_original = linha["texto_original"]

            for nome_ferramenta in FERRAMENTAS_A_TESTAR:
                contador += 1

                if (linha["arquivo"], nome_ferramenta) in ja_processados:
                    print(f"[{contador}/{total}] {linha['arquivo']} x {nome_ferramenta} -> PULADO (já processado)")
                    continue

                funcao_ocr = OCR_TOOLS[nome_ferramenta]

                inicio = time.time()
                try:
                    texto_extraido = funcao_ocr(caminho_imagem)
                    erro = None
                except Exception as e:
                    texto_extraido = ""
                    erro = str(e)
                duracao = time.time() - inicio

                metricas = calcular_metricas(texto_original, texto_extraido)

                writer.writerow({
                    "arquivo": linha["arquivo"],
                    "noticia_id": linha["noticia_id"],
                    "ferramenta_ocr": nome_ferramenta,
                    "texto_original": texto_original,
                    "texto_extraido": texto_extraido,
                    "cer": metricas["cer"],
                    "wer": metricas["wer"],
                    "levenshtein": metricas["levenshtein"],
                    "tempo_segundos": round(duracao, 3),
                    "erro": erro,
                    "angulo": linha.get("angulo"),
                    "estilo_fonte": linha.get("estilo_fonte"),
                    "tamanho_fonte": linha.get("tamanho_fonte"),
                    "cor_fonte": linha.get("cor_fonte"),
                    "plano_fundo": linha.get("plano_fundo"),
                    "sombra": linha.get("sombra"),
                    "fake": linha.get("fake"),
                })
                f.flush()  # força a escrita em disco imediatamente

                status = "OK" if erro is None else f"ERRO: {erro[:60]}"
                print(f"[{contador}/{total}] {linha['arquivo']} x {nome_ferramenta} -> {status}")

    print(f"\nConcluído. Resultados salvos em '{OUTPUT_PATH}'")


if __name__ == "__main__":
    main()