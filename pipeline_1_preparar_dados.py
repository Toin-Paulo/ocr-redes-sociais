import csv
import os
import requests

from multivariate_generator import (
    sample_multivariate_config,
    passes_automatic_legibility_filter,
    render_image,
)

FACTCK_URL = "https://raw.githubusercontent.com/jghm-f/FACTCK.BR/master/FACTCKBR.tsv"
OUTPUT_DIR = "dataset"
N_IMAGES_PER_NEWS = 3          # ajuste conforme sua capacidade computacional
MAX_TEXT_LENGTH = 280          # mesmo limite usado por Santos (2024), padrão Twitter/X


def baixar_textos_factckbr():
    """Baixa e filtra as notícias do FACTCK.BR, replicando o critério de
    Santos (2024): título com até 280 caracteres."""
    print("Baixando FACTCK.BR...")
    resp = requests.get(FACTCK_URL, timeout=30)
    resp.raise_for_status()

    linhas = resp.text.splitlines()
    leitor = csv.DictReader(linhas, delimiter="\t")

    noticias = []
    for i, linha in enumerate(leitor):
        titulo = (linha.get("title") or "").strip()
        rotulo = (linha.get("alternativeName") or "").strip().lower()

        if not titulo or len(titulo) > MAX_TEXT_LENGTH:
            continue

        # Simplificação do rótulo: 'falso' -> fake (True), demais -> not fake (False)
        # Ajuste essa regra se sua versão do FACTCK.BR usar rótulos diferentes.
        is_fake = "falso" in rotulo or "fake" in rotulo

        noticias.append({"id": i, "texto": titulo, "fake": is_fake})

    print(f"Total de notícias válidas (<= {MAX_TEXT_LENGTH} caracteres): {len(noticias)}")
    return noticias


def gerar_dataset_de_imagens(noticias):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metadata_path = os.path.join(OUTPUT_DIR, "metadata.csv")

    linhas_metadata = []

    for noticia in noticias:
        for j in range(N_IMAGES_PER_NEWS):
            config = sample_multivariate_config(seed=None)

            # tenta até 10 vezes sortear uma combinação que passe no
            # filtro automático de contraste (ver Seção 3.1 do artigo)
            tentativas = 0
            while not passes_automatic_legibility_filter(config) and tentativas < 10:
                config = sample_multivariate_config(seed=None)
                tentativas += 1

            img = render_image(noticia["texto"], config)
            nome_arquivo = f"noticia{noticia['id']}_amostra{j}.jpg"
            caminho = os.path.join(OUTPUT_DIR, nome_arquivo)
            img.save(caminho, quality=90)

            linha = {
                "arquivo": nome_arquivo,
                "noticia_id": noticia["id"],
                "texto_original": noticia["texto"],
                "fake": noticia["fake"],
                **config.as_dict(),
            }
            linhas_metadata.append(linha)

    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        campos = list(linhas_metadata[0].keys())
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas_metadata)

    print(f"\n{len(linhas_metadata)} imagens geradas em '{OUTPUT_DIR}/'")
    print(f"Metadados salvos em '{metadata_path}'")


if __name__ == "__main__":
    noticias = baixar_textos_factckbr()

    # Para um primeiro teste rápido, descomente a linha abaixo e rode
    # com poucas notícias antes de gerar o lote completo (que pode
    # levar bastante tempo dependendo de N_IMAGES_PER_NEWS):
    #noticias = noticias[:20]

    gerar_dataset_de_imagens(noticias)