import pandas as pd

df = pd.read_csv("resultados_ocr.csv")

print("=== Média de CER e WER por ferramenta ===")
print(df.groupby("ferramenta_ocr")[["cer", "wer"]].mean().round(3))

print("\n=== Taxa de 'sem resultado' (texto vazio) por ferramenta ===")
sem_resultado = df["texto_extraido"].isna() | (df["texto_extraido"].fillna("") == "")
print(df.groupby("ferramenta_ocr").apply(
    lambda g: (sem_resultado.loc[g.index]).mean() * 100
).round(1).rename("% sem resultado"))

print("\n=== Média de CER por faixa de ângulo ===")
df["faixa_angulo"] = pd.cut(
    df["angulo"], bins=[-31, -15, -1, 1, 15, 31],
    labels=["<=-15", "-14 a -1", "0", "1 a 14", ">=15"]
)
print(df.groupby("faixa_angulo", observed=True)["cer"].mean().round(3))

print("\n=== Média de CER por ferramenta e plano de fundo ===")
print(df.pivot_table(index="plano_fundo", columns="ferramenta_ocr", values="cer", aggfunc="mean").round(3))