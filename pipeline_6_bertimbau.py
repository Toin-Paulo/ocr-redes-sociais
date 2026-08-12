import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from pipeline_4_classificador_baseline import (
    RESULTADOS_OCR_PATH,
    SEED,
    baixar_todas_as_noticias,
    montar_conjunto_treino,
    normalizar,
)

MODELO_NOME = "neuralmind/bert-base-portuguese-cased"
OUTPUT_PATH = "resultados_classificacao_bertimbau.csv"
MAX_LENGTH = 64          # manchetes são curtas; 64 tokens é mais que suficiente
BATCH_SIZE = 16
EPOCHS = 4
LEARNING_RATE = 2e-5

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Dispositivo em uso: {device}" + (" (GPU detectada)" if device == "cuda" else " (SEM GPU -- será lento)"))


class DatasetTextoClassificacao(Dataset):
    def __init__(self, textos, rotulos, tokenizer):
        self.encodings = tokenizer(
            list(textos), truncation=True, padding=True, max_length=MAX_LENGTH
        )
        self.rotulos = list(rotulos)

    def __len__(self):
        return len(self.rotulos)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.rotulos[idx]))
        return item


def calcular_metricas_eval(eval_pred):
    logits, rotulos = eval_pred
    predicoes = np.argmax(logits, axis=-1)
    return {"acuracia": accuracy_score(rotulos, predicoes)}


def avaliar_bertimbau(modelo, tokenizer, textos, rotulos) -> dict:
    modelo.eval()
    textos = [normalizar(t) for t in textos]

    todas_probs = []
    todas_predicoes = []

    with torch.no_grad():
        for i in range(0, len(textos), BATCH_SIZE):
            lote = textos[i:i + BATCH_SIZE]
            encodings = tokenizer(lote, truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt")
            encodings = {k: v.to(device) for k, v in encodings.items()}

            saida = modelo(**encodings)
            probs = torch.softmax(saida.logits, dim=-1)[:, 1].cpu().numpy()
            predicoes = (probs >= 0.5).astype(int)

            todas_probs.extend(probs)
            todas_predicoes.extend(predicoes)

    rotulos = np.array(rotulos).astype(int)
    return {
        "n": len(rotulos),
        "acuracia": accuracy_score(rotulos, todas_predicoes),
        "auc": roc_auc_score(rotulos, todas_probs),
        "f1_macro": f1_score(rotulos, todas_predicoes, average="macro"),
        "precisao": precision_score(rotulos, todas_predicoes, zero_division=0),
        "recall": recall_score(rotulos, todas_predicoes),
    }


def main():
    print("Baixando FACTCK.BR completo...")
    todas_noticias = baixar_todas_as_noticias()

    print("Carregando resultados de OCR...")
    resultados_ocr = pd.read_csv(RESULTADOS_OCR_PATH)
    ids_de_teste = set(resultados_ocr["noticia_id"].unique())

    treino = montar_conjunto_treino(todas_noticias, ids_de_teste)
    print(f"Conjunto de treino: {len(treino)} notícias "
          f"({(treino['fake']).sum()} fake, {(~treino['fake']).sum()} não-fake)")

    print(f"\nCarregando tokenizer e modelo '{MODELO_NOME}' (baixa na primeira vez)...")
    tokenizer = AutoTokenizer.from_pretrained(MODELO_NOME)
    modelo = AutoModelForSequenceClassification.from_pretrained(MODELO_NOME, num_labels=2)
    modelo.to(device)

    textos_treino = [normalizar(t) for t in treino["texto"]]
    rotulos_treino = treino["fake"].astype(int).tolist()

    dataset_treino = DatasetTextoClassificacao(textos_treino, rotulos_treino, tokenizer)

    args_treino = TrainingArguments(
        output_dir="bertimbau_checkpoints",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        logging_steps=20,
        save_strategy="no",       
        report_to=[],            
    )

    trainer = Trainer(model=modelo, args=args_treino, train_dataset=dataset_treino)

    print("\nIniciando fine-tuning do BERTimbau...")
    trainer.train()
    print("Fine-tuning concluído.\n")

    resultados_finais = []

    # --- Baseline: texto original, sem ruído de OCR ---
    teste_original = resultados_ocr.drop_duplicates(subset="noticia_id")
    metrica_baseline = avaliar_bertimbau(modelo, tokenizer, teste_original["texto_original"], teste_original["fake"])
    metrica_baseline["fonte"] = "texto_original (sem OCR)"
    metrica_baseline["modelo"] = "bertimbau"
    resultados_finais.append(metrica_baseline)
    print(f"[BASELINE - texto original] {metrica_baseline}")

    # --- Uma avaliação por ferramenta de OCR ---
    for ferramenta in sorted(resultados_ocr["ferramenta_ocr"].unique()):
        subset = resultados_ocr[resultados_ocr["ferramenta_ocr"] == ferramenta]
        metrica = avaliar_bertimbau(modelo, tokenizer, subset["texto_extraido"].fillna(""), subset["fake"])
        metrica["fonte"] = ferramenta
        metrica["modelo"] = "bertimbau"
        resultados_finais.append(metrica)
        print(f"[{ferramenta}] {metrica}")

    df_resultado = pd.DataFrame(resultados_finais)
    colunas = ["modelo", "fonte", "n", "acuracia", "auc", "f1_macro", "precisao", "recall"]
    df_resultado = df_resultado[colunas]
    df_resultado.to_csv(OUTPUT_PATH, index=False)

    print(f"\nResultados salvos em '{OUTPUT_PATH}'")
    print(df_resultado.round(3).to_string(index=False))


if __name__ == "__main__":
    main()