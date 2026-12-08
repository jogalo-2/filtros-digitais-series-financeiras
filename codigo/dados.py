"""
Módulo: dados.py
Projeto Final de Processamento Digital de Sinais (PDS) - UNIFESSPA
Coleta, tratamento causal e formalização do domínio discreto para o índice Ibovespa (^BVSP).

Formalização Matemática em Tempo Discreto:
------------------------------------------
- Índice discreto: n = 0, 1, 2, ..., N_amostras - 1
- Período de amostragem: T_s = 1 dia útil (pregão oficial da B3)
- Frequência de amostragem: f_s = 1 / T_s = 1,0 amostra/dia útil
- Frequência de Nyquist: f_N = f_s / 2 = 0,5 ciclos/dia útil (omega_N = pi rad/amostra)
- Sinal discreto principal: x[n] = Fechamento (Close) no pregão n
- Retorno percentual diário causal:
    R[n] = ((x[n] - x[n-1]) / x[n-1]) * 100%, para n >= 1, com R[0] = 0.0
"""

import os
import sys
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

# Caminhos padrões do projeto (compatível com execução normal e executável PyInstaller)
if getattr(sys, "frozen", False):
    DIRETORIO_RECURSOS = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    DIRETORIO_PROJETO = os.path.dirname(sys.executable)
    DIRETORIO_DADOS = os.path.join(DIRETORIO_RECURSOS, "dados")
else:
    DIRETORIO_ATUAL = os.path.dirname(os.path.abspath(__file__))
    DIRETORIO_PROJETO = os.path.dirname(DIRETORIO_ATUAL)
    DIRETORIO_DADOS = os.path.join(DIRETORIO_PROJETO, "dados")

CAMINHO_CSV_PADRAO = os.path.join(DIRETORIO_DADOS, "ibovespa.csv")

# Catálogo de ativos por setor para análise via API (yfinance)
ATIVOS_DISPONIVEIS = [
    {"ticker": "^BVSP", "nome": "Ibovespa (Índice B3)", "setor": "Índices & Macro", "moeda": "pts"},
    {"ticker": "^GSPC", "nome": "S&P 500 (EUA)", "setor": "Índices & Macro", "moeda": "pts"},
    {"ticker": "^IXIC", "nome": "Nasdaq Composite", "setor": "Índices & Macro", "moeda": "pts"},
    {"ticker": "USDBRL=X", "nome": "Dólar / Real (USD/BRL)", "setor": "Índices & Macro", "moeda": "R$"},
    {"ticker": "BTC-USD", "nome": "Bitcoin (BTC/USD)", "setor": "Índices & Macro", "moeda": "US$"},
    {"ticker": "GC=F", "nome": "Ouro (Futuros)", "setor": "Índices & Macro", "moeda": "US$"},
    {"ticker": "NVDA", "nome": "NVIDIA Corp.", "setor": "Tecnologia & IA", "moeda": "US$"},
    {"ticker": "AAPL", "nome": "Apple Inc.", "setor": "Tecnologia & IA", "moeda": "US$"},
    {"ticker": "MSFT", "nome": "Microsoft Corp.", "setor": "Tecnologia & IA", "moeda": "US$"},
    {"ticker": "AMD", "nome": "AMD Inc.", "setor": "Tecnologia & IA", "moeda": "US$"},
    {"ticker": "UNH", "nome": "UnitedHealth Group", "setor": "Saúde", "moeda": "US$"},
    {"ticker": "JNJ", "nome": "Johnson & Johnson", "setor": "Saúde", "moeda": "US$"},
    {"ticker": "PFE", "nome": "Pfizer Inc.", "setor": "Saúde", "moeda": "US$"},
    {"ticker": "RDOR3.SA", "nome": "Rede D'Or São Luiz", "setor": "Saúde", "moeda": "R$"},
    {"ticker": "HYPE3.SA", "nome": "Hypera Pharma", "setor": "Saúde", "moeda": "R$"},
    {"ticker": "CYRE3.SA", "nome": "Cyrela Brazil Realty", "setor": "Construção Civil", "moeda": "R$"},
    {"ticker": "MRVE3.SA", "nome": "MRV Engenharia", "setor": "Construção Civil", "moeda": "R$"},
    {"ticker": "DIRR3.SA", "nome": "Direcional Engenharia", "setor": "Construção Civil", "moeda": "R$"},
    {"ticker": "EZTC3.SA", "nome": "Eztec Empreendimentos", "setor": "Construção Civil", "moeda": "R$"},
    {"ticker": "LEN", "nome": "Lennar Corp. (EUA)", "setor": "Construção Civil", "moeda": "US$"},
    {"ticker": "PETR4.SA", "nome": "Petrobras PN", "setor": "Brasil Blue Chips", "moeda": "R$"},
    {"ticker": "VALE3.SA", "nome": "Vale ON", "setor": "Brasil Blue Chips", "moeda": "R$"},
    {"ticker": "ITUB4.SA", "nome": "Itaú Unibanco PN", "setor": "Brasil Blue Chips", "moeda": "R$"},
    {"ticker": "WEGE3.SA", "nome": "WEG S.A.", "setor": "Brasil Blue Chips", "moeda": "R$"},
]

# Parâmetros formais de amostragem
FS_AMOSTRAS_POR_DIA = 1.0
FN_NYQUIST_CICLOS_POR_DIA = 0.5
OMEGA_NYQUIST_RAD = np.pi


def _normalizar_dataframe_yfinance(df_bruto: pd.DataFrame) -> pd.DataFrame:
    """
    Normaliza o DataFrame retornado pelo yfinance (tratando MultiIndex se presente)
    e aplica tratamento estritamente causal sem look-ahead bias.
    """
    df = df_bruto.copy()

    # Caso o yfinance retorne MultiIndex nas colunas (comum em versões recentes)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df = df.reset_index()

    # Identificar coluna de data
    col_data = "Date"
    if "Date" not in df.columns:
        for c in df.columns:
            if "date" in str(c).lower() or "index" in str(c).lower():
                col_data = c
                break

    df = df.rename(columns={col_data: "Date"})
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")

    colunas_necessarias = ["Date", "Open", "High", "Low", "Close", "Volume"]
    for col in colunas_necessarias:
        if col not in df.columns:
            df[col] = np.nan

    df = df[colunas_necessarias].copy()

    # Converter colunas numéricas
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remover dias sem pregão válido (onde Close é NaN ou <= 0)
    df = df.dropna(subset=["Close"]).copy()
    df = df[df["Close"] > 0].copy()

    # Ordenar cronologicamente e remover duplicatas de datas mantendo o registro válido
    df = df.sort_values("Date", ascending=True).drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    # Tratamento estritamente causal (forward fill) para eventuais falhas pontuais em Open/High/Low/Volume
    df[["Open", "High", "Low"]] = df[["Open", "High", "Low"]].ffill()
    # Se a primeiríssima linha tiver NaN em Open/High/Low, preencher com o próprio Close[0] (causal no instante n=0)
    for col in ["Open", "High", "Low"]:
        df[col] = df[col].fillna(df["Close"])
    df["Volume"] = df["Volume"].ffill().fillna(0.0)

    # Índice discreto n = 0, 1, ..., N-1
    df["n"] = np.arange(len(df), dtype=int)

    # Série de retornos percentuais diários: R[n] = ((x[n] - x[n-1]) / x[n-1]) * 100
    fechamento = df["Close"].to_numpy(dtype=float)
    retorno_pct = np.zeros_like(fechamento)
    retorno_pct[1:] = ((fechamento[1:] - fechamento[:-1]) / fechamento[:-1]) * 100.0
    df["Retorno_Pct"] = retorno_pct

    # Organizar ordem final das colunas
    colunas_finais = ["n", "Date", "Open", "High", "Low", "Close", "Volume", "Retorno_Pct"]
    return df[colunas_finais]


def carregar_dados_ibovespa(
    forcar_download: bool = False,
    caminho_csv: str = CAMINHO_CSV_PADRAO,
    data_inicio_download: str = "2007-01-01",
    data_fim_download: Optional[str] = None,
) -> pd.DataFrame:
    """
    Carrega os dados históricos diários reais do Ibovespa (^BVSP).
    Se o arquivo CSV local já existir e `forcar_download=False`, carrega 100% offline do disco.
    Caso contrário, realiza o download via yfinance, trata causalmente e salva o CSV.
    """
    os.makedirs(os.path.dirname(os.path.abspath(caminho_csv)), exist_ok=True)

    if not forcar_download and os.path.exists(caminho_csv):
        df = pd.read_csv(caminho_csv)
        # Garantir integridade dos tipos e do índice discreto n
        df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values("Date", ascending=True).drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
        df["n"] = np.arange(len(df), dtype=int)
        if "Retorno_Pct" not in df.columns:
            fechamento = df["Close"].to_numpy(dtype=float)
            ret = np.zeros_like(fechamento)
            ret[1:] = ((fechamento[1:] - fechamento[:-1]) / fechamento[:-1]) * 100.0
            df["Retorno_Pct"] = ret
        return df

    import yfinance as yf
    print(f"[dados.py] Baixando série histórica real do Ibovespa (^BVSP) desde {data_inicio_download} via yfinance...")
    df_bruto = yf.download(
        "^BVSP",
        start=data_inicio_download,
        end=data_fim_download,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if df_bruto is None or df_bruto.empty:
        raise RuntimeError("Falha ao baixar dados do Ibovespa (^BVSP) via yfinance: DataFrame vazio.")

    df_tratado = _normalizar_dataframe_yfinance(df_bruto)
    df_tratado.to_csv(caminho_csv, index=False, encoding="utf-8")
    print(f"[dados.py] Base salva com sucesso em: {caminho_csv} ({len(df_tratado)} amostras/pregões).")
    return df_tratado


def carregar_dados_ativo(
    ticker: str,
    forcar_download: bool = False,
    data_inicio_download: str = "2007-01-01",
) -> pd.DataFrame:
    """
    Carrega dados históricos diários (e atualizados via API yfinance) para qualquer ticker.
    Usa cache local em `dados/` para abertura instantânea e permite atualização online via API.
    """
    ticker_limpo = str(ticker).strip().upper()
    if ticker_limpo == "^BVSP":
        caminho = CAMINHO_CSV_PADRAO
    else:
        nome_arq = "".join(c if c.isalnum() else "_" for c in ticker_limpo).strip("_")
        # Quando frozen (PyInstaller), gravar cache na pasta do executável/dados para ter permissão de escrita
        dir_cache = os.path.join(DIRETORIO_PROJETO, "dados")
        os.makedirs(dir_cache, exist_ok=True)
        caminho = os.path.join(dir_cache, f"cache_{nome_arq}.csv")

    if not forcar_download and os.path.exists(caminho):
        df = pd.read_csv(caminho)
        df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values("Date", ascending=True).drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
        df["n"] = np.arange(len(df), dtype=int)
        if "Retorno_Pct" not in df.columns:
            fech = df["Close"].to_numpy(dtype=float)
            ret = np.zeros_like(fech)
            ret[1:] = ((fech[1:] - fech[:-1]) / fech[:-1]) * 100.0
            df["Retorno_Pct"] = ret
        return df

    import yfinance as yf
    df_bruto = yf.download(
        ticker_limpo,
        start=data_inicio_download,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if df_bruto is None or df_bruto.empty:
        raise RuntimeError(f"Nenhum dado encontrado na API para o ticker '{ticker_limpo}'.")

    df_tratado = _normalizar_dataframe_yfinance(df_bruto)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
        df_tratado.to_csv(caminho, index=False, encoding="utf-8")
    except Exception:
        pass
    return df_tratado


def filtrar_periodo(
    df: pd.DataFrame,
    data_inicio: Optional[str] = None,
    data_fim: Optional[str] = None,
    recalcular_indice_n: bool = False,
) -> pd.DataFrame:
    """
    Filtra o DataFrame do Ibovespa no intervalo [data_inicio, data_fim] (formato 'YYYY-MM-DD').
    Preserva a coluna 'n_global' com o índice original e, se recalcular_indice_n=True,
    renumera 'n' de 0 até N_recorte - 1.
    """
    df_recorte = df.copy()
    df_recorte["n_global"] = df_recorte["n"]

    if data_inicio is not None and str(data_inicio).strip() != "":
        df_recorte = df_recorte[df_recorte["Date"] >= str(data_inicio).strip()]
    if data_fim is not None and str(data_fim).strip() != "":
        df_recorte = df_recorte[df_recorte["Date"] <= str(data_fim).strip()]

    df_recorte = df_recorte.reset_index(drop=True)
    if recalcular_indice_n:
        df_recorte["n"] = np.arange(len(df_recorte), dtype=int)

    return df_recorte


def obter_estatisticas_base(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calcula estatísticas descritivas e parâmetros de amostragem de PDS sobre a série discreta x[n].
    """
    if df.empty:
        raise ValueError("DataFrame vazio ao calcular estatísticas da base.")

    x = df["Close"].to_numpy(dtype=float)
    r = df["Retorno_Pct"].to_numpy(dtype=float)
    idx_min = int(np.argmin(x))
    idx_max = int(np.argmax(x))
    idx_maior_queda = int(np.argmin(r))
    idx_maior_alta = int(np.argmax(r))

    return {
        "n_amostras": int(len(df)),
        "data_inicial": str(df["Date"].iloc[0]),
        "data_final": str(df["Date"].iloc[-1]),
        "fs_amostras_por_dia_util": float(FS_AMOSTRAS_POR_DIA),
        "fn_nyquist_ciclos_por_dia_util": float(FN_NYQUIST_CICLOS_POR_DIA),
        "omega_nyquist_rad_por_amostra": float(OMEGA_NYQUIST_RAD),
        "fechamento_inicial": float(x[0]),
        "fechamento_final": float(x[-1]),
        "fechamento_medio": float(np.mean(x)),
        "fechamento_desvio_padrao": float(np.std(x, ddof=1)),
        "fechamento_minimo": float(x[idx_min]),
        "data_minimo": str(df["Date"].iloc[idx_min]),
        "fechamento_maximo": float(x[idx_max]),
        "data_maximo": str(df["Date"].iloc[idx_max]),
        "retorno_diario_medio_pct": float(np.mean(r[1:])),
        "volatilidade_diaria_pct": float(np.std(r[1:], ddof=1)),
        "maior_queda_diaria_pct": float(r[idx_maior_queda]),
        "data_maior_queda": str(df["Date"].iloc[idx_maior_queda]),
        "maior_alta_diaria_pct": float(r[idx_maior_alta]),
        "data_maior_alta": str(df["Date"].iloc[idx_maior_alta]),
    }


if __name__ == "__main__":
    df_ibov = carregar_dados_ibovespa(forcar_download=True)
    stats = obter_estatisticas_base(df_ibov)
    print("\n=== RESUMO DA SÉRIE DISCRETA DO IBOVESPA x[n] ===")
    for chave, valor in stats.items():
        print(f"  {chave}: {valor}")
