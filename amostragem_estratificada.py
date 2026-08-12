import pandas as pd

METADATA_COMPLETO = "dataset/metadata.csv"
SAIDA = "dataset/metadata_amostra.csv"


TAMANHO_AMOSTRA_DESEJADO = 600

SEED = 42  # fixo, para reprodutibilidade -- documente esse valor no artigo


def main():
    df = pd.read_csv(METADATA_COMPLETO)
    total = len(df)
    fracao = min(TAMANHO_AMOSTRA_DESEJADO / total, 1.0)

    print(f"Dataset completo: {total} imagens")
    print(f"Amostra desejada: {TAMANHO_AMOSTRA_DESEJADO} imagens ({fracao*100:.1f}% do total)")

    # Estratifica por faixa de ângulo x plano de fundo
    df["_faixa_angulo"] = pd.cut(
        df["angulo"], bins=[-31, -15, -1, 1, 15, 31],
        labels=["<=-15", "-14a-1", "0", "1a14", ">=15"]
    )
    df["_estrato"] = df["_faixa_angulo"].astype(str) + "_" + df["plano_fundo"].astype(str)

    amostra = (
        df.groupby("_estrato", group_keys=False)
        .apply(lambda g: g.sample(
            n=max(1, round(len(g) * fracao)),
            random_state=SEED
        ))
    )

    # Se o arredondamento por estrato passou um pouco do desejado, corta o excesso
    if len(amostra) > TAMANHO_AMOSTRA_DESEJADO:
        amostra = amostra.sample(n=TAMANHO_AMOSTRA_DESEJADO, random_state=SEED)

    amostra = amostra.drop(columns=["_faixa_angulo", "_estrato"], errors="ignore")
    amostra.to_csv(SAIDA, index=False)

    print(f"\nAmostra final: {len(amostra)} imagens salvas em '{SAIDA}'")
    print("\n=== Checagem: distribuição de ângulo preservada? ===")
    print("Completo:")
    print((df["_faixa_angulo"].value_counts(normalize=True) * 100).round(1).sort_index())
    print("\nAmostra:")
    faixa_amostra = pd.cut(
        amostra["angulo"], bins=[-31, -15, -1, 1, 15, 31],
        labels=["<=-15", "-14a-1", "0", "1a14", ">=15"]
    )
    print((faixa_amostra.value_counts(normalize=True) * 100).round(1).sort_index())


if __name__ == "__main__":
    main()