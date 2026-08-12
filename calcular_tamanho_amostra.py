import pandas as pd
from scipy import stats

df = pd.read_csv("resultados_ocr.csv")

Z = 1.96  # 95% de confiança
E = 0.03  # margem de erro desejada: +/- 3 pontos percentuais no CER médio

print(f"Margem de erro desejada: +/-{E*100:.0f} pontos percentuais | Confiança: 95%\n")
print(f"{'Ferramenta':<15}{'Média CER':<12}{'Desvio-padrão':<16}{'n necessário':<15}{'n no piloto'}")

for ferramenta, grupo in df.groupby("ferramenta_ocr"):
    media = grupo["cer"].mean()
    desvio = grupo["cer"].std()
    n_piloto = len(grupo)

    n_necessario = (Z ** 2 * desvio ** 2) / (E ** 2)

    print(f"{ferramenta:<15}{media:<12.3f}{desvio:<16.3f}{int(n_necessario):<15}{n_piloto}")

print("\nObs: 'n necessário' é o mínimo de imagens para estimar o CER médio")
print("dessa ferramenta com a margem de erro definida acima. Use o MAIOR")
print("valor entre as ferramentas como seu tamanho de amostra final --")
print("assim todas as ferramentas ficam com precisão adequada.")