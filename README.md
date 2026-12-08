# Filtros Digitais em Séries Financeiras

**Butterworth, análise espectral e detecção de anomalias**

Aplicativo desktop em Python desenvolvido na disciplina de Processamento Digital de Sinais da UNIFESSPA. A interface permite comparar o fechamento diário de um ativo com a série suavizada por um filtro Butterworth, investigar os desvios no resíduo e acompanhar o cálculo de uma amostra.

[Veja a demonstração](#demonstração) · [Execute o projeto](#como-executar) · [Explore o código](#estrutura-do-repositório)

## Demonstração

![Ibovespa no início de 2020. O gráfico superior compara o fechamento com a série filtrada. O inferior apresenta o resíduo e os alertas de queda.](docs/figuras/ibovespa-marco-2020.png)

*Ibovespa durante a queda de março de 2020. A linha verde mostra a saída do Butterworth de 4ª ordem. Embaixo, os marcadores vermelhos indicam os pregões em que o resíduo cruzou o limite inferior.*

| Aba | O que explorar |
| --- | --- |
| Série & Anomalias | Compare as séries, ajuste o limiar de alerta e use o menu de crises históricas para navegar pelo gráfico. |
| Análise PDS | Altere a ordem e a frequência de corte. Observe o espectro por FFT, o ganho, a fase, o atraso de grupo e os polos e zeros no plano Z. |
| Equação Butterworth | Escolha um pregão por índice ou data para ver os coeficientes e os termos recursivos que compõem a saída do filtro. |

<details>
<summary>Ver os gráficos da aba Análise PDS</summary>

![Espectro via FFT, resposta em frequência, atraso de grupo e fase, e polos e zeros do filtro Butterworth.](docs/figuras/analise-butterworth.png)

</details>

## Como o filtro entra na análise

O fechamento é o sinal `x[n]`, com uma amostra por pregão. O Butterworth passa-baixas gera a série suavizada `y[n]`. A diferença `r[n] = x[n] - y[n]` é o resíduo usado na detecção. O alerta aparece quando o valor absoluto do escore Z do resíduo ultrapassa o limiar configurado. A janela móvel termina no próprio pregão avaliado.

O código também implementa dois filtros FIR, média móvel e passa-baixas com janela de Hamming. Um experimento sintético no módulo de análise mede RMSE e SNR com uma referência conhecida.

## Como executar

Use Python 3.10 ou superior com Tkinter. No Linux, instale o pacote Tk da sua distribuição se `python3 -m tkinter` indicar que o módulo está ausente.

**Windows (PowerShell)**

```powershell
git clone https://github.com/jogalo-2/filtros-digitais-series-financeiras.git
cd filtros-digitais-series-financeiras
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe codigo/main.py
```

**Linux e macOS**

```bash
git clone https://github.com/jogalo-2/filtros-digitais-series-financeiras.git
cd filtros-digitais-series-financeiras
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python codigo/main.py
```

O aplicativo abre com o histórico local do Ibovespa. O repositório também inclui dados de S&P 500, NVIDIA, Petrobras e dólar/real. A consulta de ativos fora do cache e a atualização das cotações usam `yfinance` e precisam de internet.

Para exportar os gráficos das três abas, execute o comando de abertura com `--auto-test`. Os arquivos ficam em `resultados/figuras_gui/`. A exportação usa Tkinter e requer uma sessão gráfica.

## Estrutura do repositório

| Caminho | Conteúdo |
| --- | --- |
| [`codigo/main.py`](codigo/main.py) | Inicialização do aplicativo e comando de exportação. |
| [`codigo/interface.py`](codigo/interface.py) | Abas, controles Tkinter e gráficos Matplotlib. |
| [`codigo/analise.py`](codigo/analise.py) | Filtros FIR e IIR, FFT, estabilidade, anomalias e cálculo amostra a amostra. |
| [`codigo/dados.py`](codigo/dados.py) | Catálogo de ativos, consulta de cotações, normalização e cache CSV. |
| [`codigo/eventos.py`](codigo/eventos.py) | Eventos históricos e funções para analisar a janela ao redor de cada marco. |
| [`dados/`](dados/) | Históricos incluídos para a demonstração local. |
| [`docs/figuras/`](docs/figuras/) | Gráficos da demonstração. |

## Créditos e licença

Projeto de **João Gabriel Lourenço, Luiza Reis e Pedro Henrique de Sousa** para a disciplina de Processamento Digital de Sinais, ministrada pela Profa. Aline Farias no curso de Engenharia da Computação da UNIFESSPA.

O código está sob a [licença MIT](LICENSE).
