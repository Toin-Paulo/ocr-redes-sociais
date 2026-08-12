import csv
import json
import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

load_dotenv(override=True)

RESULTADOS_OCR_PATH = "resultados_ocr.csv"
OUTPUT_PATH = "resultados_classificacao_llms.csv"
N_AMOSTRA = 150  
SEED = 42

MODELOS_A_TESTAR = ["llama_groq", "gemini"]  

PAUSA_ENTRE_CHAMADAS = {"llama_groq": 0.3, "gemini": 4.5}


def montar_prompt(texto: str) -> str:
    return (
        "Você é um verificador de fatos experiente. Classifique a manchete de "
        "notícia abaixo como desinformação ou legítima.\n\n"
        f'Manchete: "{texto}"\n\n'
        "Responda APENAS em JSON, sem nenhum texto antes ou depois, no formato:\n"
        '{"classificacao": "FAKE" ou "REAL", "confianca_fake": <número de 0 a 100, '
        "sua confiança de que é desinformação>}"
    )


def extrair_json_da_resposta(texto_resposta: str) -> dict:
    try:
        return json.loads(texto_resposta)
    except (json.JSONDecodeError, TypeError):
        pass

    match = re.search(r"\{.*\}", texto_resposta or "", re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    if texto_resposta and "FAKE" in texto_resposta.upper():
        return {"classificacao": "FAKE", "confianca_fake": 75}
    return {"classificacao": "REAL", "confianca_fake": 25}


def com_retentativa(func, max_tentativas=5, espera_inicial=8):
    def wrapper(*args, **kwargs):
        espera = espera_inicial
        ultimo_erro = None
        for tentativa in range(max_tentativas):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                mensagem = str(e).lower()
                eh_rate_limit = "429" in str(e) or "quota" in mensagem or "rate" in mensagem
                if eh_rate_limit and tentativa < max_tentativas - 1:
                    print(f"    -> limite de taxa atingido, aguardando {espera}s "
                          f"(tentativa {tentativa + 1}/{max_tentativas})...")
                    time.sleep(espera)
                    espera *= 2  # espera exponencial: 8s, 16s, 32s, 64s...
                    ultimo_erro = e
                else:
                    raise
        raise ultimo_erro
    return wrapper



MODELO_GROQ = "llama-3.1-8b-instant"  

_groq_client = None


def classificar_llama_groq(texto: str) -> dict:
    global _groq_client
    from groq import Groq

    if _groq_client is None:
        _groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    resposta = _groq_client.chat.completions.create(
        model=MODELO_GROQ,
        messages=[{"role": "user", "content": montar_prompt(texto)}],
        temperature=0,
        max_tokens=60,
    )
    conteudo = resposta.choices[0].message.content
    return extrair_json_da_resposta(conteudo)


# ---------------------------------------------------------------------------
# 2. Gemini
# ---------------------------------------------------------------------------
_gemini_model = None


def classificar_gemini(texto: str) -> dict:
    global _gemini_model
    import google.generativeai as genai

    if _gemini_model is None:
        genai.configure(api_key=os.getenv("GOOGLE_AI_API_KEY"))
        _gemini_model = genai.GenerativeModel("gemini-2.0-flash")

    resposta = _gemini_model.generate_content(
        montar_prompt(texto),
        generation_config={"temperature": 0, "max_output_tokens": 60},
    )
    return extrair_json_da_resposta(resposta.text)


CLASSIFICADORES = {
    "llama_groq": com_retentativa(classificar_llama_groq),
    "gemini": com_retentativa(classificar_gemini),
}


def selecionar_subamostra(df: pd.DataFrame, n_imagens: int) -> set:
    imagens_unicas = df.drop_duplicates(subset="arquivo")[["arquivo", "angulo"]].copy()
    imagens_unicas["faixa"] = pd.cut(
        imagens_unicas["angulo"], bins=[-31, -15, -1, 1, 15, 31],
        labels=["<=-15", "-14a-1", "0", "1a14", ">=15"]
    )

    fracao = min(n_imagens / len(imagens_unicas), 1.0)
    selecionadas = (
        imagens_unicas.groupby("faixa", group_keys=False, observed=True)
        .apply(lambda g: g.sample(n=max(1, round(len(g) * fracao)), random_state=SEED))
    )
    if len(selecionadas) > n_imagens:
        selecionadas = selecionadas.sample(n=n_imagens, random_state=SEED)

    return set(selecionadas["arquivo"])


def carregar_ja_processados():
    """Retorna apenas as combinações que já foram processadas COM SUCESSO.
    Linhas com erro registrado (ex: falha de API) NÃO contam como
    processadas, para que sejam tentadas de novo na próxima execução."""
    if not os.path.exists(OUTPUT_PATH):
        return set()
    with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        return {
            (l["arquivo"], l["fonte"], l["modelo"])
            for l in leitor
            if not l.get("erro") 
        }


def main():
    print(f"Carregando '{RESULTADOS_OCR_PATH}'...")
    df = pd.read_csv(RESULTADOS_OCR_PATH)

    arquivos_selecionados = selecionar_subamostra(df, N_AMOSTRA)
    df_sub = df[df["arquivo"].isin(arquivos_selecionados)].copy()
    print(f"Subamostra: {len(arquivos_selecionados)} imagens únicas, "
          f"{len(df_sub)} linhas (imagens x ferramentas de OCR)")

    itens = []
    for _, linha in df_sub.drop_duplicates(subset="noticia_id").iterrows():
        itens.append({
            "arquivo": f"baseline_{linha['noticia_id']}",
            "fonte": "texto_original (sem OCR)",
            "texto": linha["texto_original"],
            "fake": linha["fake"],
        })
    for _, linha in df_sub.iterrows():
        itens.append({
            "arquivo": linha["arquivo"],
            "fonte": linha["ferramenta_ocr"],
            "texto": linha["texto_extraido"],
            "fake": linha["fake"],
        })

    ja_processados = carregar_ja_processados()
    total = len(itens) * len(MODELOS_A_TESTAR)
    contador = 0

    arquivo_existe = os.path.exists(OUTPUT_PATH)
    campos = ["arquivo", "fonte", "modelo", "fake", "classificacao_predita",
              "confianca_fake", "texto", "erro"]

    with open(OUTPUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        if not arquivo_existe:
            writer.writeheader()

        for item in itens:
            for nome_modelo in MODELOS_A_TESTAR:
                contador += 1
                chave = (item["arquivo"], item["fonte"], nome_modelo)

                if chave in ja_processados:
                    print(f"[{contador}/{total}] {chave} -> PULADO (já processado)")
                    continue

                texto = item["texto"] if isinstance(item["texto"], str) else ""
                classificador = CLASSIFICADORES[nome_modelo]

                erro = None
                try:
                    if not texto.strip():
                        # texto vazio (OCR não extraiu nada): classifica
                        # como incerto, sem gastar chamada de API à toa
                        resultado = {"classificacao": "REAL", "confianca_fake": 50}
                    else:
                        resultado = classificador(texto)
                except Exception as e:
                    resultado = {"classificacao": None, "confianca_fake": None}
                    erro = str(e)

                writer.writerow({
                    "arquivo": item["arquivo"],
                    "fonte": item["fonte"],
                    "modelo": nome_modelo,
                    "fake": item["fake"],
                    "classificacao_predita": resultado.get("classificacao"),
                    "confianca_fake": resultado.get("confianca_fake"),
                    "texto": texto,
                    "erro": erro,
                })
                f.flush()

                status = "OK" if erro is None else f"ERRO: {erro[:60]}"
                print(f"[{contador}/{total}] {item['fonte']} x {nome_modelo} -> {status}")

                time.sleep(PAUSA_ENTRE_CHAMADAS.get(nome_modelo, 1.0))  # respiro entre chamadas, evita estourar rate limit

    print(f"\nConcluído. Resultados salvos em '{OUTPUT_PATH}'")
    calcular_e_imprimir_metricas()


def calcular_e_imprimir_metricas():
    df = pd.read_csv(OUTPUT_PATH)

    df = df.drop_duplicates(subset=["arquivo", "fonte", "modelo"], keep="last")

    total_antes = len(df)
    df = df[df["classificacao_predita"].notna()]  # remove linhas que ainda estão com erro
    if total_antes > len(df):
        print(f"\nAviso: {total_antes - len(df)} linhas com erro foram excluídas do cálculo "
              f"(rode o script de novo para tentar reprocessá-las).")

    df["predito_fake"] = df["classificacao_predita"].str.upper() == "FAKE"
    df["confianca_fake"] = df["confianca_fake"].fillna(50) / 100.0

    linhas_resumo = []
    for (modelo, fonte), grupo in df.groupby(["modelo", "fonte"]):
        linhas_resumo.append({
            "modelo": modelo,
            "fonte": fonte,
            "n": len(grupo),
            "acuracia": accuracy_score(grupo["fake"], grupo["predito_fake"]),
            "auc": roc_auc_score(grupo["fake"], grupo["confianca_fake"]) if grupo["fake"].nunique() > 1 else None,
            "f1_macro": f1_score(grupo["fake"], grupo["predito_fake"], average="macro"),
            "precisao": precision_score(grupo["fake"], grupo["predito_fake"], zero_division=0),
            "recall": recall_score(grupo["fake"], grupo["predito_fake"]),
        })

    resumo = pd.DataFrame(linhas_resumo)
    print("\n=== Resumo por modelo e fonte ===")
    print(resumo.round(3).to_string(index=False))
    resumo.to_csv("resumo_classificacao_llms.csv", index=False)


if __name__ == "__main__":
    main()