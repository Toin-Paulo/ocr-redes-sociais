import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_style("whitegrid")
FIGURES_DIR = "figuras"
os.makedirs(FIGURES_DIR, exist_ok=True)

ORDEM_FERRAMENTAS = ["azure", "paddleocr", "easyocr", "doctr", "pytesseract"]
PALETA = sns.color_palette("viridis", n_colors=len(ORDEM_FERRAMENTAS))
CORES = dict(zip(ORDEM_FERRAMENTAS, PALETA))


def salvar(fig, nome):
    caminho = os.path.join(FIGURES_DIR, nome)
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {caminho}")


def fig_cer_wer_por_ferramenta(df_ocr):
    resumo = df_ocr.groupby("ferramenta_ocr")[["cer", "wer"]].mean().reindex(ORDEM_FERRAMENTAS) * 100

    fig, ax = plt.subplots(figsize=(9, 5))
    resumo.plot(kind="bar", ax=ax, color=["#2c7fb8", "#f03b20"])
    ax.set_ylabel("Taxa média (%)")
    ax.set_xlabel("Ferramenta de OCR")
    ax.set_title("CER e WER médios sob ruído visual multivariado")
    ax.legend(["CER", "WER"])
    plt.xticks(rotation=30, ha="right")
    salvar(fig, "01_cer_wer_por_ferramenta.png")


def fig_cer_por_angulo(df_ocr):
    df = df_ocr.copy()
    df["faixa_angulo"] = pd.cut(
        df["angulo"], bins=[-31, -15, -1, 1, 15, 31],
        labels=["<=-15", "-14 a -1", "0", "1 a 14", ">=15"]
    )
    pivot = df.pivot_table(index="faixa_angulo", columns="ferramenta_ocr", values="cer", aggfunc="mean")
    pivot = pivot.reindex(columns=[c for c in ORDEM_FERRAMENTAS if c in pivot.columns])

    fig, ax = plt.subplots(figsize=(9, 5))
    for ferramenta in pivot.columns:
        ax.plot(pivot.index.astype(str), pivot[ferramenta] * 100, marker="o", label=ferramenta, color=CORES.get(ferramenta))
    ax.set_ylabel("CER médio (%)")
    ax.set_xlabel("Faixa de ângulo de rotação")
    ax.set_title("Impacto do ângulo de rotação na precisão do OCR (ruído combinado)")
    ax.legend()
    salvar(fig, "02_cer_por_angulo.png")


def fig_heatmap_fundo(df_ocr):
    pivot = df_ocr.pivot_table(index="plano_fundo", columns="ferramenta_ocr", values="cer", aggfunc="mean") * 100
    pivot = pivot.reindex(columns=[c for c in ORDEM_FERRAMENTAS if c in pivot.columns])

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlBu_r", ax=ax, cbar_kws={"label": "CER (%)"})
    ax.set_title("CER médio por plano de fundo e ferramenta (ruído combinado)")
    salvar(fig, "03_heatmap_plano_fundo.png")


def fig_taxa_sem_resultado(df_ocr):
    vazio = df_ocr["texto_extraido"].isna() | (df_ocr["texto_extraido"].fillna("") == "")
    taxa = (vazio.groupby(df_ocr["ferramenta_ocr"]).mean() * 100).reindex(ORDEM_FERRAMENTAS)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(taxa.index, taxa.values, color=[CORES.get(f) for f in taxa.index])
    ax.set_ylabel("% de imagens sem nenhum texto extraído")
    ax.set_xlabel("Ferramenta de OCR")
    ax.set_title("Taxa de falha total por ferramenta")
    plt.xticks(rotation=30, ha="right")
    salvar(fig, "04_taxa_sem_resultado.png")


def fig_impacto_classificacao(df_class):
    df = df_class.set_index("fonte").reindex(
        ["texto_original (sem OCR)"] + ORDEM_FERRAMENTAS
    ).dropna(how="all")

    fig, ax = plt.subplots(figsize=(10, 5))
    df[["acuracia", "f1_macro", "auc"]].plot(kind="bar", ax=ax)
    ax.set_ylabel("Valor da métrica")
    ax.set_xlabel("Fonte do texto")
    ax.set_title("Impacto do OCR na detecção de desinformação")
    ax.axhline(df.loc["texto_original (sem OCR)", "f1_macro"], color="gray", linestyle="--", linewidth=1)
    plt.xticks(rotation=30, ha="right")
    plt.legend(["Acurácia", "F1-Macro", "AUC"])
    salvar(fig, "05_impacto_classificacao.png")


def fig_divergencia_cer_f1(df_ocr, df_class):
    cer_medio = df_ocr.groupby("ferramenta_ocr")["cer"].mean() * 100
    f1_macro = df_class.set_index("fonte")["f1_macro"]

    dados = pd.DataFrame({"cer_medio": cer_medio})
    dados["f1_macro"] = [f1_macro.get(f, None) for f in dados.index]
    dados = dados.dropna().reindex(ORDEM_FERRAMENTAS).dropna()

    fig, ax = plt.subplots(figsize=(8, 6))
    deslocamentos = [(10, 8), (10, -14), (10, 8), (10, -14), (10, 8)]

    for i, (ferramenta, linha) in enumerate(dados.iterrows()):
        ax.scatter(linha["cer_medio"], linha["f1_macro"], s=150, color=CORES.get(ferramenta), label=ferramenta)
        dx, dy = deslocamentos[i % len(deslocamentos)]
        ax.annotate(ferramenta, (linha["cer_medio"], linha["f1_macro"]),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=10, fontweight="bold")
    ax.set_xlabel("CER médio (%) -- qualidade da extração")
    ax.set_ylabel("F1-Macro -- desempenho na classificação")
    ax.set_title("Qualidade de OCR nem sempre prediz utilidade para classificação")
    ax.margins(x=0.15, y=0.1)  # espaço extra nas bordas para os rótulos não cortarem
    salvar(fig, "06_divergencia_cer_f1.png")


def main():
    df_ocr = pd.read_csv("resultados_ocr.csv")
    df_class = pd.read_csv("resultados_classificacao.csv")

    fig_cer_wer_por_ferramenta(df_ocr)
    fig_cer_por_angulo(df_ocr)
    fig_heatmap_fundo(df_ocr)
    fig_taxa_sem_resultado(df_ocr)
    fig_impacto_classificacao(df_class)
    fig_divergencia_cer_f1(df_ocr, df_class)

    print(f"\nTodas as figuras foram salvas em '{FIGURES_DIR}/'")


if __name__ == "__main__":
    main()