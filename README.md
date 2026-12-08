# PDS Financeiro

Aplicação desktop em Python para aplicar filtros digitais clássicos a séries temporais financeiras, desenvolvida na disciplina de Processamento Digital de Sinais (Engenharia da Computação, UNIFESSPA).

O projeto trata o preço de fechamento diário de um ativo como um sinal discreto `x[n]` com taxa de amostragem de 1 amostra por dia útil (`f_s = 1.0`, Nyquist em `0.5` ciclos/dia útil). Toda a análise usa processamento clássico de sinais, sem modelos de machine learning.

## O que o sistema faz

A interface gráfica (Tkinter + Matplotlib) busca cotações via `yfinance`, mantém cache local em CSV na pasta `dados/` e divide a análise em três abas:

1. Série e anomalias: exibe o preço original junto com o sinal filtrado (Butterworth IIR), marca desvios abruptos usando escore-Z causal e permite navegar por eventos históricos (Crise de 2008, Joesley Day, pandemia de COVID-19, entre outros).
2. Análise PDS: mostra a resposta em frequência (magnitude em dB e fase), atraso de grupo, espectro via FFT unilateral e plano Z (polos, zeros e estabilidade BIBO), com controles para ajustar a ordem `N` e a frequência de corte `f_c` na hora.
3. Equação de diferenças: abre o cálculo algébrico passo a passo de uma amostra específica `n`, mostrando os coeficientes e os termos recursivos usados pelo filtro.

No módulo de análise (`codigo/analise.py`), além do IIR Butterworth projetado por transformação bilinear, também estão implementados o filtro de média móvel (FIR), um filtro FIR passa-baixas por janela de Hamming, extração de resíduo passa-altas (`r[n] = x[n] - y[n]`) e um experimento sintético controlado para medir RMSE e SNR.

## Estrutura do projeto

```text
PDS_Financeiro/
├── codigo/
│   ├── main.py         # Ponto de entrada da aplicação e modo --auto-test
│   ├── interface.py    # Interface gráfica em Tkinter/ttk e gráficos Matplotlib
│   ├── analise.py      # Projeto de filtros (FIR/IIR), FFT, plano Z e escore-Z causal
│   ├── dados.py        # Download via yfinance, cache local e catálogo de ativos
│   └── eventos.py      # Base de eventos históricos e métricas em janela de +-30 pregões
├── dados/              # Cache local em CSV (Ibovespa, S&P 500, USD/BRL, PETR4, NVDA)
└── requirements.txt
```

## Como rodar

Requisitos: Python 3.10 ou superior.

```bash
git clone <url-do-repositorio>
cd PDS_Financeiro
python -m venv .venv
```

Ative o ambiente virtual:

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Instale as dependências e execute a interface:

```bash
pip install -r requirements.txt
python codigo/main.py
```

Para rodar a validação automatizada da interface sem abrir o loop interativo:

```bash
python codigo/main.py --auto-test
```

## Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE) para mais detalhes.
