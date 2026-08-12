import csv
import re

import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

FACTCK_URL = "https://raw.githubusercontent.com/jghm-f/FACTCK.BR/master/FACTCKBR.tsv"
RESULTADOS_OCR_PATH = "resultados_ocr.csv"
OUTPUT_PATH = "resultados_classificacao.csv"
MAX_TEXT_LENGTH = 280
SEED = 42


def baixar_todas_as_noticias():
    resp = requests.get(FACTCK_URL, timeout=30)
    resp.raise_for_status()
    leitor = csv.DictReader(resp.text.splitlines(), delimiter="\t")

    noticias = []
    for i, linha in enumerate(leitor):
        titulo = (linha.get("title") or "").strip()
        rotulo = (linha.get("alternativeName") or "").strip().lower()
        if not titulo or len(titulo) > MAX_TEXT_LENGTH:
            continue
        is_fake = "falso" in rotulo or "fake" in rotulo
        noticias.append({"noticia_id": i, "texto": titulo, "fake": is_fake})

    return pd.DataFrame(noticias)


def montar_conjunto_treino(todas_noticias: pd.DataFrame, ids_de_teste: set) -> pd.DataFrame:
    """Remove as notícias que estão no conjunto de teste (evita vazamento)
    e balanceia as classes por subamostragem, replicando Santos (2024)."""
    treino = todas_noticias[~todas_noticias["noticia_id"].isin(ids_de_teste)].copy()

    n_fake = (treino["fake"]).sum()
    n_nao_fake = (~treino["fake"]).sum()
    n_por_classe = min(n_fake, n_nao_fake)

    fake_amostrado = treino[treino["fake"]].sample(n=n_por_classe, random_state=SEED)
    nao_fake_amostrado = treino[~treino["fake"]].sample(n=n_por_classe, random_state=SEED)

    treino_balanceado = pd.concat([fake_amostrado, nao_fake_amostrado]).sample(frac=1, random_state=SEED)
    return treino_balanceado


def normalizar(texto: str) -> str:
    if not isinstance(texto, str):
        return ""
    return re.sub(r"\s+", " ", texto).strip()


def treinar_classificador(textos_treino, rotulos_treino):
    vetorizador = TfidfVectorizer(lowercase=True, max_features=5000)
    X_treino = vetorizador.fit_transform(textos_treino)

    modelo = XGBClassifier(
        objective="binary:logistic",
        max_depth=7,
        n_estimators=100,
        learning_rate=0.05,
        colsample_bytree=0.3,
        subsample=0.8,
        gamma=1,
        random_state=SEED,
        eval_metric="logloss",
    )
    modelo.fit(X_treino, rotulos_treino)
    return modelo, vetorizador


def avaliar(modelo, vetorizador, textos_teste, rotulos_teste) -> dict:
    textos_teste = [normalizar(t) for t in textos_teste]
    X_teste = vetorizador.transform(textos_teste)

    predicoes = modelo.predict(X_teste)
    probabilidades = modelo.predict_proba(X_teste)[:, 1]

    return {
        "n": len(rotulos_teste),
        "acuracia": accuracy_score(rotulos_teste, predicoes),
        "auc": roc_auc_score(rotulos_teste, probabilidades),
        "f1_macro": f1_score(rotulos_teste, predicoes, average="macro"),
        "precisao": precision_score(rotulos_teste, predicoes, zero_division=0),
        "recall": recall_score(rotulos_teste, predicoes),
    }


def main():
    print("Baixando FACTCK.BR completo...")
    todas_noticias = baixar_todas_as_noticias()

    print("Carregando resultados de OCR...")
    resultados_ocr = pd.read_csv(RESULTADOS_OCR_PATH)
    ids_de_teste = set(resultados_ocr["noticia_id"].unique())
    print(f"{len(ids_de_teste)} notícias distintas no conjunto de teste (excluídas do treino)")

    treino = montar_conjunto_treino(todas_noticias, ids_de_teste)
    print(f"Conjunto de treino balanceado: {len(treino)} notícias "
          f"({(treino['fake']).sum()} fake, {(~treino['fake']).sum()} não-fake)")

    textos_treino = [normalizar(t) for t in treino["texto"]]
    modelo, vetorizador = treinar_classificador(textos_treino, treino["fake"])

    resultados_finais = []

    # --- Baseline: texto original, sem ruído de OCR ---
    teste_original = resultados_ocr.drop_duplicates(subset="noticia_id")
    metrica_baseline = avaliar(modelo, vetorizador, teste_original["texto_original"], teste_original["fake"])
    metrica_baseline["fonte"] = "texto_original (sem OCR)"
    resultados_finais.append(metrica_baseline)
    print(f"\n[BASELINE - texto original] {metrica_baseline}")

    # --- Uma avaliação por ferramenta de OCR ---
    for ferramenta in sorted(resultados_ocr["ferramenta_ocr"].unique()):
        subset = resultados_ocr[resultados_ocr["ferramenta_ocr"] == ferramenta]
        metrica = avaliar(modelo, vetorizador, subset["texto_extraido"].fillna(""), subset["fake"])
        metrica["fonte"] = ferramenta
        resultados_finais.append(metrica)
        print(f"[{ferramenta}] {metrica}")

    df_resultado = pd.DataFrame(resultados_finais)
    colunas_ordenadas = ["fonte", "n", "acuracia", "auc", "f1_macro", "precisao", "recall"]
    df_resultado = df_resultado[colunas_ordenadas]
    df_resultado.to_csv(OUTPUT_PATH, index=False)

    print(f"\nResultados salvos em '{OUTPUT_PATH}'")
    print(df_resultado.round(3).to_string(index=False))


if __name__ == "__main__":
    main()