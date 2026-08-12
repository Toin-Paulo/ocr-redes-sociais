import pandas as pd

df = pd.read_csv("dataset/metadata.csv")

aspectos = ["angulo", "estilo_fonte", "tamanho_fonte", "cor_fonte", "plano_fundo", "sombra"]

print(f"Total de imagens: {len(df)}\n")

print("=== Diversidade de valores por aspecto (deve ser > 1 em todos) ===")
for aspecto in aspectos:
    valores_unicos = df[aspecto].nunique()
    print(f"  {aspecto}: {valores_unicos} valores distintos únicos -> {sorted(df[aspecto].unique(), key=str)}")

print("\n=== Em quantas imagens o aspecto está no valor 'padrão' de Santos (2024)? ===")
padrao = {
    "angulo": 0,
    "estilo_fonte": "Timeless",
    "tamanho_fonte": 40,
    "cor_fonte": "preto",
    "plano_fundo": "branco",
    "sombra": False,
}
for aspecto, valor_padrao in padrao.items():
    no_padrao = (df[aspecto].astype(str) == str(valor_padrao)).sum()
    pct = 100 * no_padrao / len(df)
    print(f"  {aspecto} == '{valor_padrao}': {no_padrao}/{len(df)} imagens ({pct:.1f}%)")

print("\n=== Quantas imagens têm TODOS os 6 aspectos no padrão simultaneamente? ===")
mascara_todos_padrao = pd.Series(True, index=df.index)
for aspecto, valor_padrao in padrao.items():
    mascara_todos_padrao &= (df[aspecto].astype(str) == str(valor_padrao))
print(f"  {mascara_todos_padrao.sum()} imagens (esperado: próximo de 0, já que sorteamos tudo)")

print("\n=== Amostra de 5 imagens aleatórias (para inspeção visual) ===")
print(df[aspectos].sample(5, random_state=1).to_string(index=False))