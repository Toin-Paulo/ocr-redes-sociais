import pandas as pd

df = pd.read_csv("resultados_ocr.csv")
paddle = df[df["ferramenta_ocr"] == "paddleocr"].sample(5, random_state=42)

for _, linha in paddle.iterrows():
    print("Arquivo   :", linha["arquivo"])
    print("Original  :", linha["texto_original"])
    print("Extraído  :", repr(linha["texto_extraido"]))
    print("CER / WER :", round(linha["cer"], 3), "/", round(linha["wer"], 3))
    print("Ângulo / Fonte / Fundo:", linha["angulo"], "/", linha["estilo_fonte"], "/", linha["plano_fundo"])
    print("-" * 80)