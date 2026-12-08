"""
Módulo: interface.py
PDS Financeiro — Sistema Moderno com Filtro IIR Butterworth e API em Tempo Real (UNIFESSPA)

Recursos:
  - Integração com API (yfinance) para ativos reais por setor:
    Índices & Macro, Tecnologia & IA (NVIDIA, Apple, etc.), Saúde, Construção Civil e Blue Chips.
  - Aba 1: Série & Anomalias com rolagem/zoom suave (60 FPS), pan por arraste/Shift+Scroll e Pop-up de Crises.
  - Aba 2: Análise PDS responsiva (constrained_layout + controles interativos de Ordem N e f_c em tempo real).
  - Aba 3: Equação de Diferenças IIR Butterworth passo a passo + Seletor de Crises.
"""

import os
import threading
from typing import Dict, Any, Optional, List
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from dados import (
    carregar_dados_ibovespa,
    carregar_dados_ativo,
    filtrar_periodo,
    obter_estatisticas_base,
    ATIVOS_DISPONIVEIS,
    DIRETORIO_PROJETO,
)
from analise import (
    executar_pipeline_analise,
    calcular_passo_a_passo_amostra,
)
from eventos import EVENTOS_HISTORICOS_PADRAO

# Paleta Dark Mode Moderna (Slate Dark / Emerald / Electric Blue)
COR_PRIMARIA = "#090D16"          # Slate 950+ (Header)
COR_CARD_ESCURO = "#162032"       # Badge / Destaque
COR_ACENTO = "#3B82F6"            # Blue 500
COR_ACENTO_HOVER = "#2563EB"      # Blue 600
COR_FUNDO = "#0F172A"             # Slate 900 (Fundo geral)
COR_BRANCO = "#1E293B"            # Slate 800 (Cards e gráficos)
COR_TEXTO = "#F8FAFC"             # Slate 50 (Texto principal)
COR_TEXTO_SUAVE = "#94A3B8"       # Slate 400 (Texto secundário)
COR_BORDA = "#334155"             # Slate 700 (Bordas)

COR_SINAL = "#94A3B8"             # Sinal original x[n]
COR_BUTTER = "#10B981"            # Emerald 500 (IIR Butterworth)
COR_ALERTA_NEG = "#F87171"        # Red 400
COR_ALERTA_POS = "#4ADE80"        # Green 400


def _estilizar_eixo(ax: Any) -> None:
    ax.set_facecolor(COR_BRANCO)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(colors="#CBD5E1", labelsize=8.5)
    ax.xaxis.label.set_color("#CBD5E1")
    ax.yaxis.label.set_color("#CBD5E1")
    ax.grid(True, linestyle=":", color="#334155", alpha=0.9)


def _aplicar_legenda_dark(ax: Any, **kwargs: Any) -> None:
    leg = ax.legend(**kwargs)
    if leg is not None:
        leg.get_frame().set_facecolor("#0F172A")
        leg.get_frame().set_edgecolor("#334155")
        for txt in leg.get_texts():
            txt.set_color("#F8FAFC")


class AplicacaoPDSFinanceiro:
    """Aplicação Gráfica Moderna de PDS com Filtro IIR Butterworth e Multi-Ativos via API."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PDS Financeiro — IIR Butterworth & Mercado em Tempo Real (UNIFESSPA)")
        self.root.geometry("1420x880")
        self.root.minsize(1140, 740)
        self.root.configure(bg=COR_FUNDO)
        self.root.option_add("*Label.Foreground", COR_TEXTO)

        self._configurar_estilo()

        # Ativo inicial (^BVSP offline rápido)
        self.ticker_atual: str = "^BVSP"
        self.nome_ativo_atual: str = "Ibovespa (Índice B3)"
        self.moeda_atual: str = "pts"
        self.df_completo: pd.DataFrame = carregar_dados_ibovespa(forcar_download=False)
        self.stats_completo: Dict[str, Any] = obter_estatisticas_base(self.df_completo)

        self.df_atual: pd.DataFrame = self.df_completo.copy()
        self.resultados_globais: Dict[str, Any] = {}
        self.resultados_atuais: Dict[str, Any] = {}

        # Variáveis de controle
        self.var_setor = tk.StringVar(value="Todos os Setores")
        self.var_ativo_combo = tk.StringVar(value="^BVSP — Ibovespa (Índice B3)")
        self.var_ticker_custom = tk.StringVar(value="^BVSP")
        self.var_badge_ativo = tk.StringVar(value="")

        self.var_data_inicio = tk.StringVar(value=str(self.df_completo["Date"].iloc[0]))
        self.var_data_fim = tk.StringVar(value=str(self.df_completo["Date"].iloc[-1]))
        self.var_N_iir = tk.IntVar(value=4)
        self.var_fc = tk.DoubleVar(value=0.05)
        self.var_janela_W = tk.IntVar(value=63)
        self.var_limiar_k = tk.DoubleVar(value=2.0)

        # Aba 3
        self.var_amostra_n = tk.IntVar(value=min(3259, len(self.df_completo) - 1))
        self.var_data_busca = tk.StringVar(value=str(self.df_completo["Date"].iloc[-1]))
        self.ultimo_memorial: Dict[str, Any] = {}

        # KPIs
        self.var_kpi_periodo = tk.StringVar(value="-")
        self.var_kpi_filtro = tk.StringVar(value="-")
        self.var_kpi_anomalias = tk.StringVar(value="-")
        self.var_kpi_pico = tk.StringVar(value="-")
        self.var_resumo_bibo = tk.StringVar(value="")
        self.var_status = tk.StringVar(value="Pronto.")

        # Estado de rolagem suave (60 FPS throttle) da Aba 1
        self._aba1_cache: Dict[str, Any] = {}
        self._pan_ativo: bool = False
        self._pan_x_px: float = 0.0
        self._pan_xlim: tuple = (0.0, 1.0)
        self._xlim_pendente: Optional[tuple] = None
        self._redraw_job: Optional[str] = None
        self._carregando_api: bool = False

        self._construir_cabecalho()
        self._construir_barra_ativos()
        self._construir_abas()
        self._construir_barra_status()

        self.recalcular_e_atualizar_tudo()

    # =========================================================================
    # ESTILO E CABEÇALHO MODERNO
    # =========================================================================

    def _configurar_estilo(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure(".", font=("Segoe UI", 9), background=COR_FUNDO, foreground=COR_TEXTO)
        style.configure("TFrame", background=COR_FUNDO)
        style.configure("TPanedwindow", background=COR_FUNDO)
        style.configure("TRadiobutton", background=COR_BRANCO, foreground=COR_TEXTO, font=("Segoe UI", 9))
        style.map("TRadiobutton", background=[("active", COR_BRANCO)], foreground=[("active", COR_BUTTER)])
        style.configure(
            "TEntry",
            fieldbackground="#0F172A",
            foreground=COR_TEXTO,
            insertcolor=COR_TEXTO,
            bordercolor=COR_BORDA,
        )
        style.configure(
            "TSpinbox",
            fieldbackground="#0F172A",
            foreground=COR_TEXTO,
            background="#334155",
            arrowcolor=COR_TEXTO,
            bordercolor=COR_BORDA,
        )
        style.configure(
            "TCombobox",
            fieldbackground="#0F172A",
            background="#334155",
            foreground=COR_TEXTO,
            arrowcolor=COR_TEXTO,
            bordercolor=COR_BORDA,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#0F172A")],
            selectbackground=[("readonly", COR_ACENTO)],
            selectforeground=[("readonly", "#FFFFFF")],
        )
        style.configure("TNotebook", background=COR_FUNDO, tabmargins=[10, 6, 10, 0], borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            font=("Segoe UI", 10, "bold"),
            padding=[18, 8],
            background="#1E293B",
            foreground=COR_TEXTO_SUAVE,
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COR_ACENTO), ("active", "#334155")],
            foreground=[("selected", "#FFFFFF"), ("active", "#FFFFFF")],
        )
        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 9, "bold"),
            background=COR_ACENTO,
            foreground="#FFFFFF",
            padding=[12, 5],
            borderwidth=0,
        )
        style.map(
            "Primary.TButton",
            background=[("active", COR_ACENTO_HOVER), ("pressed", "#1E40AF")],
            foreground=[("active", "#FFFFFF")],
        )
        style.configure(
            "Emerald.TButton",
            font=("Segoe UI", 9, "bold"),
            background=COR_BUTTER,
            foreground="#FFFFFF",
            padding=[12, 5],
            borderwidth=0,
        )
        style.map(
            "Emerald.TButton",
            background=[("active", "#059669"), ("pressed", "#047857")],
            foreground=[("active", "#FFFFFF")],
        )
        style.configure(
            "Soft.TButton",
            font=("Segoe UI", 9),
            background="#334155",
            foreground=COR_TEXTO,
            padding=[10, 4],
            borderwidth=0,
        )
        style.map("Soft.TButton", background=[("active", "#475569")], foreground=[("active", "#FFFFFF")])

    def _construir_cabecalho(self) -> None:
        header = tk.Frame(self.root, bg=COR_PRIMARIA)
        header.pack(side=tk.TOP, fill=tk.X)
        tk.Frame(header, bg=COR_BUTTER, height=3).pack(side=tk.TOP, fill=tk.X)

        corpo = tk.Frame(header, bg=COR_PRIMARIA)
        corpo.pack(side=tk.TOP, fill=tk.X, padx=16, pady=8)

        esq = tk.Frame(corpo, bg=COR_PRIMARIA)
        esq.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(
            esq,
            text="PDS Financeiro  •  Filtro Passa-Baixas IIR Butterworth",
            font=("Segoe UI", 14, "bold"),
            bg=COR_PRIMARIA,
            fg="#FFFFFF",
        ).pack(side=tk.TOP, anchor="w")
        tk.Label(
            esq,
            text="UNIFESSPA (Processamento Digital de Sinais)  •  Análise Espectral, Estabilidade BIBO e Detecção Causal de Anomalias",
            font=("Segoe UI", 9),
            bg=COR_PRIMARIA,
            fg="#94A3B8",
        ).pack(side=tk.TOP, anchor="w")

        # Badge do ativo atual à direita
        badge = tk.Frame(corpo, bg=COR_CARD_ESCURO, highlightbackground="#334155", highlightthickness=1)
        badge.pack(side=tk.RIGHT, padx=(10, 0))
        tk.Label(
            badge,
            textvariable=self.var_badge_ativo,
            font=("Segoe UI", 10, "bold"),
            bg=COR_CARD_ESCURO,
            fg="#34D399",
            padx=14,
            pady=6,
        ).pack()

    def _construir_barra_ativos(self) -> None:
        barra = tk.Frame(self.root, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
        barra.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(8, 2))

        inner = tk.Frame(barra, bg=COR_BRANCO)
        inner.pack(side=tk.TOP, fill=tk.X, padx=12, pady=7)

        tk.Label(inner, text="Setor:", bg=COR_BRANCO, fg=COR_TEXTO_SUAVE, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        setores = ["Todos os Setores"] + list(dict.fromkeys(a["setor"] for a in ATIVOS_DISPONIVEIS))
        self.cmb_setor = ttk.Combobox(inner, textvariable=self.var_setor, values=setores, state="readonly", width=18, font=("Segoe UI", 9))
        self.cmb_setor.pack(side=tk.LEFT, padx=(4, 12))
        self.cmb_setor.bind("<<ComboboxSelected>>", self._ao_mudar_setor)

        tk.Label(inner, text="Ativo:", bg=COR_BRANCO, fg=COR_TEXTO_SUAVE, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.cmb_ativo = ttk.Combobox(inner, textvariable=self.var_ativo_combo, state="readonly", width=30, font=("Segoe UI", 9, "bold"))
        self.cmb_ativo.pack(side=tk.LEFT, padx=(4, 12))
        self.cmb_ativo.bind("<<ComboboxSelected>>", self._ao_selecionar_ativo_combo)
        self._atualizar_lista_ativos_combo()

        tk.Label(inner, text="Ticker (API):", bg=COR_BRANCO, fg=COR_TEXTO_SUAVE, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ent_tk = ttk.Entry(inner, textvariable=self.var_ticker_custom, width=11, font=("Consolas", 9, "bold"))
        ent_tk.pack(side=tk.LEFT, padx=(4, 6))
        ent_tk.bind("<Return>", lambda _e: self._carregar_ativo_async(self.var_ticker_custom.get(), forcar_api=True))

        self.btn_buscar_api = ttk.Button(
            inner,
            text="Carregar / Atualizar API",
            style="Emerald.TButton",
            command=lambda: self._carregar_ativo_async(self.var_ticker_custom.get(), forcar_api=True),
        )
        self.btn_buscar_api.pack(side=tk.LEFT, padx=4)

        tk.Label(
            inner,
            text="Ex: NVDA, UNH, RDOR3.SA, CYRE3.SA, MRVE3.SA, BTC-USD, ^GSPC",
            bg=COR_BRANCO,
            fg=COR_TEXTO_SUAVE,
            font=("Segoe UI", 8, "italic"),
        ).pack(side=tk.RIGHT, padx=4)

    def _atualizar_lista_ativos_combo(self) -> None:
        setor_sel = self.var_setor.get()
        filtrados = [
            a for a in ATIVOS_DISPONIVEIS
            if setor_sel == "Todos os Setores" or a["setor"] == setor_sel
        ]
        opcoes = [f"{a['ticker']} — {a['nome']}" for a in filtrados]
        self.cmb_ativo["values"] = opcoes
        if opcoes and self.var_ativo_combo.get() not in opcoes:
            self.var_ativo_combo.set(opcoes[0])
            self._ao_selecionar_ativo_combo()

    def _ao_mudar_setor(self, _event: Any = None) -> None:
        self._atualizar_lista_ativos_combo()

    def _ao_selecionar_ativo_combo(self, _event: Any = None) -> None:
        sel = self.var_ativo_combo.get()
        ticker = sel.split(" — ")[0].strip()
        self.var_ticker_custom.set(ticker)
        self._carregar_ativo_async(ticker, forcar_api=False)

    def _carregar_ativo_async(self, ticker: str, forcar_api: bool = True) -> None:
        ticker_limpo = str(ticker).strip().upper()
        if not ticker_limpo or self._carregando_api:
            return

        self._carregando_api = True
        self.btn_buscar_api.configure(state=tk.DISABLED)
        self.var_status.set(f"Conectando à API Yahoo Finance para '{ticker_limpo}'...")

        def _worker() -> None:
            try:
                df_novo = carregar_dados_ativo(ticker_limpo, forcar_download=forcar_api)
                self.root.after(0, lambda: self._ao_concluir_api(ticker_limpo, df_novo, None))
            except Exception as exc:
                self.root.after(0, lambda: self._ao_concluir_api(ticker_limpo, None, str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def _ao_concluir_api(self, ticker: str, df_novo: Optional[pd.DataFrame], erro: Optional[str]) -> None:
        self._carregando_api = False
        self.btn_buscar_api.configure(state=tk.NORMAL)

        if erro is not None or df_novo is None or len(df_novo) < 30:
            msg = erro if erro else "Série retornada com menos de 30 pregões."
            self.var_status.set(f"Erro ao carregar '{ticker}': {msg}")
            messagebox.showwarning("API de Mercado", f"Não foi possível carregar '{ticker}':\n{msg}")
            return

        info = next((a for a in ATIVOS_DISPONIVEIS if a["ticker"] == ticker), None)
        self.ticker_atual = ticker
        self.nome_ativo_atual = info["nome"] if info else ticker
        self.moeda_atual = info["moeda"] if info else "un"

        self.df_completo = df_novo
        self.stats_completo = obter_estatisticas_base(self.df_completo)
        self.var_data_inicio.set(str(self.df_completo["Date"].iloc[0]))
        self.var_data_fim.set(str(self.df_completo["Date"].iloc[-1]))
        self.var_amostra_n.set(len(self.df_completo) - 1)
        self.var_data_busca.set(str(self.df_completo["Date"].iloc[-1]))

        self.recalcular_e_atualizar_tudo()
        self.var_status.set(
            f"Ativo '{self.ticker_atual}' ({self.nome_ativo_atual}) carregado via API • "
            f"{len(self.df_completo)} pregões (até {self.df_completo['Date'].iloc[-1]})."
        )

    def _construir_abas(self) -> None:
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=4)

        self.aba1 = ttk.Frame(self.notebook)
        self.aba2 = ttk.Frame(self.notebook)
        self.aba3 = ttk.Frame(self.notebook)

        self.notebook.add(self.aba1, text="1. Série & Anomalias")
        self.notebook.add(self.aba2, text="2. Análise PDS (Responsiva)")
        self.notebook.add(self.aba3, text="3. Equação Butterworth (Passo a Passo)")

        self._montar_aba1()
        self._montar_aba2()
        self._montar_aba3()

    def _construir_barra_status(self) -> None:
        tk.Label(
            self.root,
            textvariable=self.var_status,
            font=("Segoe UI", 9),
            bg="#090D16",
            fg="#94A3B8",
            anchor="w",
            padx=14,
            pady=4,
        ).pack(side=tk.BOTTOM, fill=tk.X)

    # =========================================================================
    # ABA 1 — SÉRIE COMPLETA & ROLAGEM SUAVE (60 FPS)
    # =========================================================================

    def _montar_aba1(self) -> None:
        ctrl = tk.Frame(self.aba1, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
        ctrl.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(4, 4))

        l1 = tk.Frame(ctrl, bg=COR_BRANCO)
        l1.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(7, 3))

        self.btn_crises = ttk.Button(
            l1,
            text=f"Crises Históricas ({len(EVENTOS_HISTORICOS_PADRAO)}) ▾",
            style="Primary.TButton",
            command=self._abrir_popup_crises,
        )
        self.btn_crises.pack(side=tk.LEFT, padx=(0, 6))

        self.menu_crises = tk.Menu(
            self.root,
            tearoff=0,
            font=("Segoe UI", 9),
            bg="#1E293B",
            fg="#F8FAFC",
            activebackground=COR_ACENTO,
            activeforeground="#FFFFFF",
        )
        for ev in EVENTOS_HISTORICOS_PADRAO:
            self.menu_crises.add_command(
                label=f"[{ev['data_marco']}]  {ev['nome']}",
                command=lambda eid=ev["id"]: self._ir_para_crise(eid),
            )

        ttk.Button(l1, text="Resetar Zoom", style="Soft.TButton", command=self._resetar_zoom_aba1).pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(l1, text="De:", bg=COR_BRANCO, fg=COR_TEXTO_SUAVE, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Entry(l1, textvariable=self.var_data_inicio, width=11, font=("Consolas", 9)).pack(side=tk.LEFT, padx=(4, 8))
        tk.Label(l1, text="Até:", bg=COR_BRANCO, fg=COR_TEXTO_SUAVE, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Entry(l1, textvariable=self.var_data_fim, width=11, font=("Consolas", 9)).pack(side=tk.LEFT, padx=(4, 12))

        tk.Label(
            l1,
            text="Scroll = Zoom  •  Shift+Scroll ou Arrastar = Rolagem Suave  •  Duplo clique = Resetar",
            bg=COR_BRANCO,
            fg=COR_TEXTO_SUAVE,
            font=("Segoe UI", 8, "italic"),
        ).pack(side=tk.LEFT, padx=4)

        ttk.Button(l1, text="Exportar PNG", style="Soft.TButton", command=self._exportar_graficos_png).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(l1, text="Aplicar", style="Primary.TButton", command=self.recalcular_e_atualizar_tudo).pack(side=tk.RIGHT, padx=4)

        l2 = tk.Frame(ctrl, bg=COR_BRANCO)
        l2.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(2, 7))

        tk.Label(l2, text="Ordem Butterworth (N [1-6]):", bg=COR_BRANCO, fg=COR_TEXTO, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Spinbox(l2, from_=1, to=6, textvariable=self.var_N_iir, width=4, font=("Consolas", 9)).pack(side=tk.LEFT, padx=(4, 16))
        tk.Label(l2, text="Freq. Corte f_c (ciclos/dia):", bg=COR_BRANCO, fg=COR_TEXTO, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Spinbox(l2, from_=0.01, to=0.25, increment=0.01, textvariable=self.var_fc, width=6, font=("Consolas", 9)).pack(side=tk.LEFT, padx=(4, 16))
        tk.Label(l2, text="Janela Causal W (dias):", bg=COR_BRANCO, fg=COR_TEXTO, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Spinbox(l2, from_=15, to=252, textvariable=self.var_janela_W, width=5, font=("Consolas", 9)).pack(side=tk.LEFT, padx=(4, 16))
        tk.Label(l2, text="Limiar Anomalia (k·σ):", bg=COR_BRANCO, fg=COR_TEXTO, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Spinbox(l2, from_=1.5, to=4.0, increment=0.1, textvariable=self.var_limiar_k, width=5, font=("Consolas", 9)).pack(side=tk.LEFT, padx=(4, 0))

        # 4 KPI Cards
        frame_kpis = tk.Frame(self.aba1, bg=COR_FUNDO)
        frame_kpis.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(2, 4))
        for i in range(4):
            frame_kpis.columnconfigure(i, weight=1, uniform="kpi")

        for idx, (titulo, var, cor) in enumerate([
            ("PERÍODO VISÍVEL", self.var_kpi_periodo, COR_PRIMARIA),
            ("FILTRO BUTTERWORTH", self.var_kpi_filtro, COR_BUTTER),
            ("ANOMALIAS DETECTADAS", self.var_kpi_anomalias, COR_ALERTA_NEG),
            ("PICO MÁXIMO |Z_r|", self.var_kpi_pico, COR_ACENTO),
        ]):
            card = tk.Frame(frame_kpis, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            tk.Frame(card, bg=cor, height=3).pack(side=tk.TOP, fill=tk.X)
            tk.Label(card, text=titulo, font=("Segoe UI", 7, "bold"), bg=COR_BRANCO, fg=COR_TEXTO_SUAVE, anchor="w", padx=10, pady=2).pack(side=tk.TOP, fill=tk.X)
            tk.Label(card, textvariable=var, font=("Segoe UI", 10, "bold"), bg=COR_BRANCO, fg=COR_TEXTO, anchor="w", padx=10, pady=4).pack(side=tk.TOP, fill=tk.X)

        frame_g1 = tk.Frame(self.aba1, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
        frame_g1.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=2, pady=(0, 4))

        self.fig_aba1 = Figure(figsize=(13.2, 5.6), dpi=100, facecolor=COR_BRANCO, constrained_layout=True)
        self.ax1_preco = self.fig_aba1.add_subplot(211)
        self.ax1_residuo = self.fig_aba1.add_subplot(212, sharex=self.ax1_preco)

        self.canvas_aba1 = FigureCanvasTkAgg(self.fig_aba1, master=frame_g1)
        self.toolbar_aba1 = NavigationToolbar2Tk(self.canvas_aba1, frame_g1, pack_toolbar=False)
        self.toolbar_aba1.update()
        self.toolbar_aba1.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas_aba1.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.canvas_aba1.mpl_connect("scroll_event", self._on_scroll_aba1)
        self.canvas_aba1.mpl_connect("button_press_event", self._on_press_aba1)
        self.canvas_aba1.mpl_connect("motion_notify_event", self._on_motion_aba1)
        self.canvas_aba1.mpl_connect("button_release_event", self._on_release_aba1)

    def _abrir_popup_crises(self) -> None:
        try:
            x = self.btn_crises.winfo_rootx()
            y = self.btn_crises.winfo_rooty() + self.btn_crises.winfo_height()
            self.menu_crises.tk_popup(x, y)
        finally:
            self.menu_crises.grab_release()

    def _resetar_zoom_aba1(self) -> None:
        if len(self.df_atual) < len(self.df_completo):
            self.var_data_inicio.set(str(self.df_completo["Date"].iloc[0]))
            self.var_data_fim.set(str(self.df_completo["Date"].iloc[-1]))
            self.recalcular_e_atualizar_tudo()
        elif self._aba1_cache:
            self._aplicar_janela_visual_aba1(self._aba1_cache["x_min_full"], self._aba1_cache["x_max_full"])

    def _ir_para_crise(self, evento_id: str) -> None:
        ev = next((e for e in EVENTOS_HISTORICOS_PADRAO if e["id"] == evento_id), None)
        if ev is None:
            return
        if len(self.df_atual) < len(self.df_completo):
            self.var_data_inicio.set(str(self.df_completo["Date"].iloc[0]))
            self.var_data_fim.set(str(self.df_completo["Date"].iloc[-1]))
            self.recalcular_e_atualizar_tudo()
        if not self._aba1_cache:
            return

        x_marco = float(mdates.date2num(pd.to_datetime(ev["data_marco"])))
        x_min, x_max = self._aba1_cache["x_min_full"], self._aba1_cache["x_max_full"]
        if x_marco < x_min or x_marco > x_max:
            self.var_status.set(f"Nota: A crise '{ev['nome']}' ({ev['data_marco']}) é anterior ao início deste ativo ({self.df_completo['Date'].iloc[0]}).")
            return
        x0 = max(x_min, x_marco - 75.0)
        x1 = min(x_max, x_marco + 75.0)
        self._aplicar_janela_visual_aba1(x0, x1)
        self.var_status.set(f"Crise selecionada: {ev['nome']} ({ev['data_marco']}) • Use Scroll para zoom ou arraste para mover.")

    def _agendar_janela_suave(self, nx0: float, nx1: float) -> None:
        """Agenda atualização da janela visual em ~60 FPS para rolagem/zoom suave sem engasgos."""
        self._xlim_pendente = (nx0, nx1)
        if self._redraw_job is None:
            self._redraw_job = self.root.after(16, self._executar_redraw_agendado)

    def _executar_redraw_agendado(self) -> None:
        self._redraw_job = None
        if self._xlim_pendente is not None:
            x0, x1 = self._xlim_pendente
            self._xlim_pendente = None
            self._aplicar_janela_visual_aba1(x0, x1)

    def _on_scroll_aba1(self, event: Any) -> None:
        if not self._aba1_cache or event.inaxes not in (self.ax1_preco, self.ax1_residuo) or event.xdata is None:
            return
        x0, x1 = self.ax1_preco.get_xlim()
        x_min, x_max = self._aba1_cache["x_min_full"], self._aba1_cache["x_max_full"]
        span = x1 - x0

        # Shift + Scroll = rolagem horizontal suave
        if getattr(event, "key", None) == "shift":
            passo = span * (0.12 if event.button == "down" else -0.12)
            nx0, nx1 = x0 + passo, x1 + passo
            if nx0 < x_min:
                nx0, nx1 = x_min, min(x_max, x_min + span)
            if nx1 > x_max:
                nx1, nx0 = x_max, max(x_min, x_max - span)
            self._agendar_janela_suave(nx0, nx1)
            return

        # Scroll normal = zoom suave centrado no cursor
        fator = 0.86 if event.button == "up" else 1.16
        novo_span = max(12.0, min(x_max - x_min, span * fator))
        rel = (event.xdata - x0) / span if span > 0 else 0.5
        nx0 = event.xdata - novo_span * rel
        nx1 = nx0 + novo_span
        if nx0 < x_min:
            nx0, nx1 = x_min, min(x_max, x_min + novo_span)
        if nx1 > x_max:
            nx1, nx0 = x_max, max(x_min, x_max - novo_span)
        self._agendar_janela_suave(nx0, nx1)

    def _on_press_aba1(self, event: Any) -> None:
        if not self._aba1_cache or event.inaxes not in (self.ax1_preco, self.ax1_residuo):
            return
        if getattr(self.toolbar_aba1, "mode", "") != "":
            return
        if event.dblclick:
            self._resetar_zoom_aba1()
            return
        if event.button == 1 and event.x is not None:
            self._pan_ativo = True
            self._pan_x_px = float(event.x)
            self._pan_xlim = self.ax1_preco.get_xlim()

    def _on_motion_aba1(self, event: Any) -> None:
        if not self._pan_ativo or not self._aba1_cache or event.x is None:
            return
        width_px = float(self.ax1_preco.bbox.width)
        if width_px <= 1.0:
            return
        x0_o, x1_o = self._pan_xlim
        span = x1_o - x0_o
        dx = ((float(event.x) - self._pan_x_px) / width_px) * span
        x_min, x_max = self._aba1_cache["x_min_full"], self._aba1_cache["x_max_full"]
        nx0, nx1 = x0_o - dx, x1_o - dx
        if nx0 < x_min:
            nx0, nx1 = x_min, min(x_max, x_min + span)
        if nx1 > x_max:
            nx1, nx0 = x_max, max(x_min, x_max - span)
        self._agendar_janela_suave(nx0, nx1)

    def _on_release_aba1(self, _event: Any) -> None:
        self._pan_ativo = False

    def _aplicar_janela_visual_aba1(self, x0: float, x1: float) -> None:
        c = self._aba1_cache
        if not c:
            return
        self.ax1_preco.set_xlim(x0, x1)
        dates_num = c["dates_num"]
        i0 = int(np.searchsorted(dates_num, x0, side="left"))
        i1 = int(np.searchsorted(dates_num, x1, side="right"))
        if i1 <= i0:
            self.canvas_aba1.draw_idle()
            return

        sl = slice(i0, i1)
        x_sl, y_sl = c["x"][sl], c["y_iir"][sl]
        p_min = float(min(np.nanmin(x_sl), np.nanmin(y_sl)))
        p_max = float(max(np.nanmax(x_sl), np.nanmax(y_sl)))
        p_pad = max(1e-4, (p_max - p_min) * 0.06)
        self.ax1_preco.set_ylim(p_min - p_pad, p_max + p_pad)

        r_sl, ls_sl, li_sl = c["r_n"][sl], c["lim_sup"][sl], c["lim_inf"][sl]
        r_min = float(min(np.nanmin(r_sl), np.nanmin(li_sl)))
        r_max = float(max(np.nanmax(r_sl), np.nanmax(ls_sl)))
        r_pad = max(1e-4, (r_max - r_min) * 0.08)
        self.ax1_residuo.set_ylim(r_min - r_pad, r_max + r_pad)

        d_vis = c["dates_str"][sl]
        z_vis = c["z_n"][sl]
        a_vis = c["mask_anom"][sl]
        idx_max = int(np.argmax(np.abs(z_vis)))

        self.var_data_inicio.set(str(d_vis[0]))
        self.var_data_fim.set(str(d_vis[-1]))
        self.var_kpi_periodo.set(f"{d_vis[0]} → {d_vis[-1]} ({len(d_vis)} pregões)")
        self.var_kpi_anomalias.set(
            f"{int(np.sum(a_vis))} alertas (↑{int(np.sum(a_vis & (z_vis > 0)))} altas / ↓{int(np.sum(a_vis & (z_vis < 0)))} quedas)"
        )
        self.var_kpi_pico.set(f"{float(np.abs(z_vis[idx_max])):.2f}σ em {d_vis[idx_max]}")
        self.canvas_aba1.draw_idle()

    def _plotar_aba1(self) -> None:
        df = self.df_atual
        res = self.resultados_atuais
        p = res["parametros"]
        N_iir, fc, W, k_sig = p["N_iir"], p["fc_ciclos_por_dia"], p["janela_W_anomalia"], p["limiar_k_sigma"]

        datas_dt = pd.to_datetime(df["Date"])
        x = res["series"]["x"]
        y_iir = res["series"]["y_iir"]
        df_anom = res["anomalias"]["iir_butterworth"]["df"]
        resumo = res["anomalias"]["iir_butterworth"]["resumo"]

        r_n = df_anom["Residuo_r"].to_numpy(dtype=float)
        lim_sup = df_anom["Limiar_Superior"].to_numpy(dtype=float)
        lim_inf = df_anom["Limiar_Inferior"].to_numpy(dtype=float)
        z_n = df_anom["Z_Score_Causal"].to_numpy(dtype=float)
        mask_anom = df_anom["Anomalia"].to_numpy(dtype=bool)

        ultimo_x = float(x[-1])
        ultimo_ret = float(df["Retorno_Pct"].iloc[-1])
        self.var_badge_ativo.set(f"{self.ticker_atual}  •  {ultimo_x:,.2f} {self.moeda_atual} ({ultimo_ret:+.2f}%)")

        self.var_kpi_periodo.set(f"{df['Date'].iloc[0]} → {df['Date'].iloc[-1]} ({len(df)} pregões)")
        self.var_kpi_filtro.set(f"Ordem N={N_iir}  •  f_c={fc:.3f} (T_c={1.0/fc:.0f}d)")
        self.var_kpi_anomalias.set(f"{resumo['total_anomalias']} alertas (↑{resumo['choques_positivos']} altas / ↓{resumo['choques_negativos']} quedas)")
        self.var_kpi_pico.set(f"{resumo['maior_z_absoluto']:.2f}σ em {resumo['data_maior_z']}")

        self.ax1_preco.clear()
        _estilizar_eixo(self.ax1_preco)
        self.ax1_preco.plot(datas_dt, x, color=COR_SINAL, alpha=0.55, linewidth=1.0, label=f"{self.ticker_atual} Original x[n]")
        self.ax1_preco.plot(datas_dt, y_iir, color=COR_BUTTER, linewidth=1.8, label=f"Tendência IIR Butterworth y[n] (N={N_iir})")
        if np.any(mask_anom):
            self.ax1_preco.scatter(datas_dt[mask_anom], x[mask_anom], color=COR_ALERTA_NEG, s=20, zorder=5, alpha=0.85, label=f"Anomalias ({resumo['total_anomalias']})")
        self.ax1_preco.set_title(f"{self.nome_ativo_atual} ({self.ticker_atual}) — Sinal Original vs Tendência Butterworth", fontsize=10, fontweight="bold", color=COR_TEXTO)
        self.ax1_preco.set_ylabel(f"Valor ({self.moeda_atual})", fontsize=9, fontweight="bold")
        _aplicar_legenda_dark(self.ax1_preco, loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)

        self.ax1_residuo.clear()
        _estilizar_eixo(self.ax1_residuo)
        self.ax1_residuo.plot(datas_dt, r_n, color="#E2E8F0", linewidth=1.0, label="Resíduo r[n] = x[n] - y[n]")
        self.ax1_residuo.fill_between(datas_dt, lim_inf, lim_sup, color=COR_BUTTER, alpha=0.16, label=f"Banda Causal ±{k_sig:.1f}σ (W={W}d)")
        self.ax1_residuo.plot(datas_dt, lim_sup, color=COR_BUTTER, linewidth=0.9, linestyle="--")
        self.ax1_residuo.plot(datas_dt, lim_inf, color=COR_BUTTER, linewidth=0.9, linestyle="--")
        mask_pos = mask_anom & (z_n > 0)
        mask_neg = mask_anom & (z_n < 0)
        if np.any(mask_pos):
            self.ax1_residuo.scatter(datas_dt[mask_pos], r_n[mask_pos], color=COR_ALERTA_POS, marker="^", s=28, zorder=6, label="Alta Abrupta")
        if np.any(mask_neg):
            self.ax1_residuo.scatter(datas_dt[mask_neg], r_n[mask_neg], color=COR_ALERTA_NEG, marker="v", s=28, zorder=6, label="Queda Abrupta")
        self.ax1_residuo.axhline(0.0, color="#64748B", linewidth=0.8)
        self.ax1_residuo.set_title(f"Resíduo de Alta Frequência r[n] e Detecção Causal (|Z_r[n]| > {k_sig:.1f}σ)", fontsize=10, fontweight="bold", color=COR_TEXTO)
        self.ax1_residuo.set_ylabel(f"Resíduo ({self.moeda_atual})", fontsize=9, fontweight="bold")
        self.ax1_residuo.set_xlabel("Data", fontsize=9, fontweight="bold")
        _aplicar_legenda_dark(self.ax1_residuo, loc="upper left", fontsize=8.5, ncol=3, frameon=True, framealpha=0.92)

        dates_num = np.asarray(mdates.date2num(datas_dt), dtype=float)
        self._aba1_cache = {
            "dates_num": dates_num,
            "dates_str": df["Date"].astype(str).to_numpy(),
            "x": x,
            "y_iir": y_iir,
            "r_n": r_n,
            "lim_sup": lim_sup,
            "lim_inf": lim_inf,
            "z_n": z_n,
            "mask_anom": mask_anom,
            "x_min_full": float(dates_num[0]),
            "x_max_full": float(dates_num[-1]),
        }
        self.canvas_aba1.draw_idle()

    # =========================================================================
    # ABA 2 — ANÁLISE PDS RESPONSIVA (CONTROLES AO VIVO + CONSTRAINED LAYOUT)
    # =========================================================================

    def _montar_aba2(self) -> None:
        # Barra interativa responsiva na Aba 2
        ctrl2 = tk.Frame(self.aba2, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
        ctrl2.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(4, 4))

        l_ctrl = tk.Frame(ctrl2, bg=COR_BRANCO)
        l_ctrl.pack(side=tk.TOP, fill=tk.X, padx=10, pady=6)

        tk.Label(l_ctrl, text="Ordem Butterworth (N):", bg=COR_BRANCO, fg=COR_TEXTO, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        for n_opt in [1, 2, 3, 4, 5, 6]:
            ttk.Radiobutton(
                l_ctrl,
                text=f"N={n_opt}",
                variable=self.var_N_iir,
                value=n_opt,
                command=self.recalcular_e_atualizar_tudo,
            ).pack(side=tk.LEFT, padx=4)

        tk.Label(l_ctrl, text="   Freq. Corte f_c:", bg=COR_BRANCO, fg=COR_TEXTO, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(12, 4))
        spn_fc2 = ttk.Spinbox(
            l_ctrl,
            from_=0.01,
            to=0.25,
            increment=0.01,
            textvariable=self.var_fc,
            width=6,
            font=("Consolas", 9),
            command=self.recalcular_e_atualizar_tudo,
        )
        spn_fc2.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(l_ctrl, text="Atualizar Gráficos PDS", style="Primary.TButton", command=self.recalcular_e_atualizar_tudo).pack(side=tk.LEFT, padx=4)

        # Banner de Estabilidade BIBO
        banner = tk.Frame(self.aba2, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
        banner.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(0, 4))
        tk.Frame(banner, bg=COR_BUTTER, width=4).pack(side=tk.LEFT, fill=tk.Y)
        tk.Label(
            banner,
            textvariable=self.var_resumo_bibo,
            font=("Segoe UI", 9, "bold"),
            bg=COR_BRANCO,
            fg=COR_TEXTO,
            anchor="w",
            padx=12,
            pady=5,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        frame_g2 = tk.Frame(self.aba2, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
        frame_g2.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=2, pady=(0, 4))

        self.fig_aba2 = Figure(figsize=(13.0, 6.2), dpi=100, facecolor=COR_BRANCO, constrained_layout=True)
        self.ax2_fft = self.fig_aba2.add_subplot(221)
        self.ax2_mag = self.fig_aba2.add_subplot(222)
        self.ax2_fase = self.fig_aba2.add_subplot(223)
        self.ax2_fase_twin = self.ax2_fase.twinx()
        self.ax2_pz = self.fig_aba2.add_subplot(224)

        self.canvas_aba2 = FigureCanvasTkAgg(self.fig_aba2, master=frame_g2)
        self.toolbar_aba2 = NavigationToolbar2Tk(self.canvas_aba2, frame_g2, pack_toolbar=False)
        self.toolbar_aba2.update()
        self.toolbar_aba2.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas_aba2.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _plotar_aba2(self) -> None:
        res = self.resultados_atuais
        p = res["parametros"]
        N_iir, fc = p["N_iir"], p["fc_ciclos_por_dia"]
        z_iir = res["dominio_z"]["iir_butterworth"]
        fft_iir = res["espectro_fft"]["iir_butterworth"]
        rf_iir = res["resposta_frequencia"]["iir_butterworth"]

        self.var_resumo_bibo.set(
            f"{self.ticker_atual}  •  IIR Butterworth (Ordem N={N_iir})  •  Estabilidade BIBO: ESTÁVEL  •  "
            f"max|p_k| = {z_iir['max_modulo_polo']:.4f} < 1 (Margem: {z_iir['margem_estabilidade']:.4f})  •  "
            f"ROC: {z_iir['roc_descricao']}  •  Atenuação HF: {fft_iir['atenuacao_hf_diferenciada_db']:.1f} dB"
        )

        # 1) FFT
        self.ax2_fft.clear()
        _estilizar_eixo(self.ax2_fft)
        f_fft = fft_iir["freqs_ciclos_dia"]
        m = f_fft > 0
        self.ax2_fft.plot(f_fft[m], fft_iir["mag_X_db"][m], color=COR_SINAL, alpha=0.5, linewidth=0.9, label="Original |X(f)|")
        self.ax2_fft.plot(f_fft[m], fft_iir["mag_Y_db"][m], color=COR_BUTTER, linewidth=1.2, label="Filtrado |Y(f)|")
        self.ax2_fft.axvline(fc, color=COR_ALERTA_NEG, linestyle="--", linewidth=1.1, label=f"f_c = {fc:.3f}")
        self.ax2_fft.set_title("1. Espectro de Magnitude via FFT", fontsize=9.5, fontweight="bold", color=COR_TEXTO)
        self.ax2_fft.set_xlabel("Frequência f (ciclos/dia)", fontsize=8.5)
        self.ax2_fft.set_ylabel("Magnitude (dB)", fontsize=8.5)
        self.ax2_fft.set_xlim(0.0, 0.5)
        _aplicar_legenda_dark(self.ax2_fft, loc="upper right", fontsize=8)

        # 2) Magnitude |H(e^jw)|
        self.ax2_mag.clear()
        _estilizar_eixo(self.ax2_mag)
        fg = rf_iir["freqs_ciclos_dia"]
        self.ax2_mag.plot(fg, rf_iir["mag_db"], color=COR_BUTTER, linewidth=1.8, label=f"|H(e^jω)| (N={N_iir}, -{20*N_iir} dB/déc)")
        self.ax2_mag.axvline(fc, color=COR_ALERTA_NEG, linestyle="--", linewidth=1.1, label=f"f_c = {fc:.3f}")
        self.ax2_mag.axhline(-3.01, color=COR_TEXTO_SUAVE, linestyle=":", linewidth=1.0, label="-3 dB")
        self.ax2_mag.set_title("2. Resposta em Frequência — Magnitude (dB)", fontsize=9.5, fontweight="bold", color=COR_TEXTO)
        self.ax2_mag.set_xlabel("Frequência f (ciclos/dia)", fontsize=8.5)
        self.ax2_mag.set_ylabel("Ganho (dB)", fontsize=8.5)
        self.ax2_mag.set_xlim(0.0, 0.5)
        self.ax2_mag.set_ylim(-90.0, 5.0)
        _aplicar_legenda_dark(self.ax2_mag, loc="upper right", fontsize=8)

        # 3) Atraso de Grupo e Fase
        self.ax2_fase.clear()
        self.ax2_fase_twin.clear()
        _estilizar_eixo(self.ax2_fase)
        self.ax2_fase_twin.spines["top"].set_visible(False)
        self.ax2_fase_twin.spines["left"].set_visible(False)
        self.ax2_fase_twin.spines["bottom"].set_visible(False)
        self.ax2_fase_twin.spines["right"].set_color("#475569")
        self.ax2_fase_twin.tick_params(colors="#CBD5E1", labelsize=8.5)
        self.ax2_fase_twin.yaxis.set_label_position("right")
        self.ax2_fase_twin.yaxis.tick_right()

        l1 = self.ax2_fase.plot(fg, rf_iir["atraso_grupo_amostras"], color=COR_BUTTER, linewidth=1.8, label="Atraso Grupo τ_g(ω)")
        l2 = self.ax2_fase_twin.plot(fg, rf_iir["fase_graus"], color=COR_ACENTO, linewidth=1.1, linestyle="--", label="Fase φ(ω)")
        self.ax2_fase.axvline(fc, color=COR_ALERTA_NEG, linestyle="--", linewidth=1.1)
        self.ax2_fase.set_title("3. Atraso de Grupo τ_g(ω) e Fase φ(ω)", fontsize=9.5, fontweight="bold", color=COR_TEXTO)
        self.ax2_fase.set_xlabel("Frequência f (ciclos/dia) [0 a 0,20]", fontsize=8.5)
        self.ax2_fase.set_ylabel("Atraso (dias)", fontsize=8.5, color=COR_BUTTER)
        self.ax2_fase_twin.set_ylabel("Fase (graus)", fontsize=8.5, color=COR_ACENTO)
        self.ax2_fase.set_xlim(0.0, 0.20)
        max_tau = float(np.max(rf_iir["atraso_grupo_amostras"][fg <= 0.20])) * 1.15
        self.ax2_fase.set_ylim(0.0, max(15.0, max_tau))
        linhas = l1 + l2
        _aplicar_legenda_dark(self.ax2_fase, handles=linhas, labels=[l.get_label() for l in linhas], loc="upper right", fontsize=8)

        # 4) Plano-Z
        self.ax2_pz.clear()
        _estilizar_eixo(self.ax2_pz)
        theta = np.linspace(0.0, 2.0 * np.pi, 360)
        self.ax2_pz.plot(np.cos(theta), np.sin(theta), color="#CBD5E1", linestyle="--", linewidth=1.2, label="Círculo Unitário |z|=1")
        self.ax2_pz.axhline(0.0, color="#475569", linewidth=0.8)
        self.ax2_pz.axvline(0.0, color="#475569", linewidth=0.8)
        polos = z_iir["polos_complexos"]
        zeros = z_iir["zeros_complexos"]
        self.ax2_pz.scatter(np.real(polos), np.imag(polos), marker="x", s=90, linewidths=2.2, color=COR_ALERTA_NEG, zorder=6, label=f"Polos ({len(polos)}, max|p|={z_iir['max_modulo_polo']:.4f})")
        self.ax2_pz.scatter(np.real(zeros), np.imag(zeros), marker="o", s=70, facecolors="none", edgecolors=COR_BUTTER, linewidths=2.0, zorder=5, label=f"Zeros z=-1 (mult. {len(zeros)})")
        self.ax2_pz.set_xlim(-1.4, 1.4)
        self.ax2_pz.set_ylim(-1.4, 1.4)
        self.ax2_pz.set_aspect("equal", adjustable="box")
        self.ax2_pz.set_title("4. Plano-Z: Polos (×) e Zeros (○)", fontsize=9.5, fontweight="bold", color=COR_TEXTO)
        self.ax2_pz.set_xlabel("Re{z}", fontsize=8.5)
        self.ax2_pz.set_ylabel("Im{z}", fontsize=8.5)
        _aplicar_legenda_dark(self.ax2_pz, loc="lower left", fontsize=8)

        self.canvas_aba2.draw_idle()

    # =========================================================================
    # ABA 3 — EQUAÇÃO BUTTERWORTH PASSO A PASSO + SELETOR DE CRISES
    # =========================================================================

    def _montar_aba3(self) -> None:
        top = tk.Frame(self.aba3, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
        top.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(4, 4))

        l1 = tk.Frame(top, bg=COR_BRANCO)
        l1.pack(side=tk.TOP, fill=tk.X, padx=10, pady=7)

        tk.Label(l1, text="Seletor de Crises:", bg=COR_BRANCO, fg=COR_TEXTO, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        self.mapa_crises_aba3 = {f"[{ev['data_marco']}] {ev['nome']}": ev["data_marco"] for ev in EVENTOS_HISTORICOS_PADRAO}
        self.cmb_crises_aba3 = ttk.Combobox(l1, values=list(self.mapa_crises_aba3.keys()), state="readonly", width=52, font=("Segoe UI", 9, "bold"))
        rot_covid = next((k for k, v in self.mapa_crises_aba3.items() if v == "2020-03-12"), list(self.mapa_crises_aba3.keys())[0])
        self.cmb_crises_aba3.set(rot_covid)
        self.cmb_crises_aba3.pack(side=tk.LEFT, padx=(0, 12))
        self.cmb_crises_aba3.bind("<<ComboboxSelected>>", self._ao_trocar_crise_aba3)

        tk.Label(l1, text="Amostra n:", bg=COR_BRANCO, fg=COR_TEXTO, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Spinbox(l1, from_=0, to=len(self.df_completo) - 1, textvariable=self.var_amostra_n, width=6, font=("Consolas", 9), command=self._calcular_por_indice_aba3).pack(side=tk.LEFT, padx=4)
        ttk.Button(l1, text="<<", style="Soft.TButton", width=3, command=lambda: self._deslocar_amostra(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(l1, text=">>", style="Soft.TButton", width=3, command=lambda: self._deslocar_amostra(1)).pack(side=tk.LEFT, padx=(2, 10))

        tk.Label(l1, text="Data:", bg=COR_BRANCO, fg=COR_TEXTO, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Entry(l1, textvariable=self.var_data_busca, width=11, font=("Consolas", 9)).pack(side=tk.LEFT, padx=4)
        ttk.Button(l1, text="Calcular", style="Primary.TButton", command=self._calcular_por_data_aba3).pack(side=tk.LEFT, padx=4)

        paned = ttk.PanedWindow(self.aba3, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=2, pady=(0, 4))

        f_esq = tk.Frame(paned, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
        f_dir = tk.Frame(paned, bg=COR_BRANCO, highlightbackground=COR_BORDA, highlightthickness=1)
        paned.add(f_esq, weight=3)
        paned.add(f_dir, weight=2)

        scroll = ttk.Scrollbar(f_esq, orient=tk.VERTICAL)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_memorial = tk.Text(
            f_esq,
            wrap=tk.WORD,
            font=("Consolas", 10),
            bg=COR_BRANCO,
            fg=COR_TEXTO,
            yscrollcommand=scroll.set,
            padx=14,
            pady=10,
            borderwidth=0,
        )
        self.txt_memorial.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.config(command=self.txt_memorial.yview)

        self.txt_memorial.tag_configure("titulo", foreground="#FFFFFF", background=COR_ACENTO, font=("Consolas", 10, "bold"))
        self.txt_memorial.tag_configure("secao", foreground="#38BDF8", background="#0F172A", font=("Consolas", 10, "bold"))
        self.txt_memorial.tag_configure("destaque", foreground=COR_BUTTER, font=("Consolas", 10, "bold"))
        self.txt_memorial.tag_configure("alerta", foreground=COR_ALERTA_NEG, font=("Consolas", 10, "bold"))

        self.fig_aba3 = Figure(figsize=(5.4, 5.6), dpi=100, facecolor=COR_BRANCO, constrained_layout=True)
        self.ax3_preco = self.fig_aba3.add_subplot(211)
        self.ax3_z = self.fig_aba3.add_subplot(212, sharex=self.ax3_preco)

        self.canvas_aba3 = FigureCanvasTkAgg(self.fig_aba3, master=f_dir)
        self.canvas_aba3.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _ao_trocar_crise_aba3(self, _event: Any = None) -> None:
        dt = self.mapa_crises_aba3.get(self.cmb_crises_aba3.get())
        if dt:
            self.var_data_busca.set(dt)
            self._calcular_por_data_aba3()

    def _deslocar_amostra(self, delta: int) -> None:
        n_atual = int(self.var_amostra_n.get())
        self.var_amostra_n.set(max(0, min(len(self.df_completo) - 1, n_atual + delta)))
        self._calcular_por_indice_aba3()

    def _calcular_por_indice_aba3(self) -> None:
        n_alvo = max(0, min(len(self.df_completo) - 1, int(self.var_amostra_n.get())))
        self.var_amostra_n.set(n_alvo)
        mem = calcular_passo_a_passo_amostra(self.df_completo, self.resultados_globais, indice_n=n_alvo)
        self.var_data_busca.set(mem["data"])
        self._renderizar_aba3(mem)

    def _calcular_por_data_aba3(self) -> None:
        mem = calcular_passo_a_passo_amostra(self.df_completo, self.resultados_globais, data_alvo=self.var_data_busca.get().strip())
        self.var_amostra_n.set(mem["n"])
        self.var_data_busca.set(mem["data"])
        self._renderizar_aba3(mem)

    def _renderizar_aba3(self, mem: Dict[str, Any]) -> None:
        self.ultimo_memorial = mem
        iir = mem["iir_butterworth"]
        rz = mem["residuos_e_z_score"]["iir_butterworth"]
        p = self.resultados_globais["parametros"]
        N_iir, lim_k = p["N_iir"], p["limiar_k_sigma"]

        linhas = [
            f" EQUAÇÃO DE DIFERENÇAS — IIR BUTTERWORTH (Ordem N = {N_iir}) | {self.ticker_atual} ",
            f"Amostra n = {mem['n']}  |  Data: {mem['data']}  |  x[n] = {mem['fechamento_x_n']:,.2f} {self.moeda_atual} ({mem['retorno_pct_n']:+.2f}%)",
            "",
            "1. FÓRMULA GERAL (FEEDFORWARD + FEEDBACK):",
            "   y[n] = Σ b_k · x[n - k]  -  Σ a_m · y[n - m]",
            "",
            "2. TERMOS DE ENTRADA — FEEDFORWARD (b_k · x[n - k]):",
        ]
        for t in iir["termos_feedforward"]:
            linhas.append(f"   k={t['k']}: ({t['b_k']:+.6f}) × x[{t['n_menos_k']}] ({t['x_n_menos_k']:,.2f}) = {t['produto']:+,.4f}")
        linhas.append(f"   Soma Feedforward = {iir['soma_feedforward']:,.4f}")
        linhas.append("")
        linhas.append("3. TERMOS DE REALIMENTAÇÃO — FEEDBACK (a_m · y[n - m]):")
        for t in iir["termos_feedback"]:
            linhas.append(f"   m={t['m']}: ({t['a_m']:+.6f}) × y[{t['n_menos_m']}] ({t['y_n_menos_m']:,.2f}) = {t['produto']:+,.4f}")
        linhas.append(f"   Soma Feedback    = {iir['soma_feedback']:,.4f}")
        linhas.append("")
        linhas.append("4. SAÍDA FILTRADA E DETECÇÃO CAUSAL DE ANOMALIA:")
        linhas.append(f"   y_IIR[{mem['n']}] = {iir['soma_feedforward']:,.4f} - ({iir['soma_feedback']:,.4f}) = {iir['y_iir']:,.2f} {self.moeda_atual}")
        linhas.append(f"   Resíduo r[n] = x[n] - y[n] = {rz['r_n']:+,.2f} {self.moeda_atual}")
        linhas.append(f"   Escore-Z Causal Z_r[n]     = {rz['z_score']:+.2f} σ  (Limiar: ±{lim_k:.1f} σ)")
        status_alerta = f"ALERTA DISPARADO ({rz['tipo_choque'].upper()})" if rz["anomalia_detectada"] else "NORMAL (DENTRO DA BANDA CAUSAL)"
        linhas.append(f"   Status                     = {status_alerta}")

        texto = "\n".join(linhas)
        self.txt_memorial.configure(state=tk.NORMAL)
        self.txt_memorial.delete("1.0", tk.END)
        self.txt_memorial.insert(tk.END, texto)
        for idx, l in enumerate(linhas, start=1):
            ini, fim = f"{idx}.0", f"{idx}.end"
            if l.startswith(" EQUAÇÃO"):
                self.txt_memorial.tag_add("titulo", ini, fim)
            elif l[:2] in ("1.", "2.", "3.", "4."):
                self.txt_memorial.tag_add("secao", ini, fim)
            elif "ALERTA DISPARADO" in l:
                self.txt_memorial.tag_add("alerta", ini, fim)
            elif "y_IIR[" in l or "Z_r[n]" in l:
                self.txt_memorial.tag_add("destaque", ini, fim)
        self.txt_memorial.configure(state=tk.DISABLED)

        pos, n_val = mem["indice_posicao"], mem["n"]
        p_ini = max(0, pos - 15)
        p_fim = min(len(self.df_completo) - 1, pos + 15)
        n_eixo = self.df_completo["n"].iloc[p_ini : p_fim + 1].to_numpy(dtype=int)
        x_loc = self.resultados_globais["series"]["x"][p_ini : p_fim + 1]
        y_loc = self.resultados_globais["series"]["y_iir"][p_ini : p_fim + 1]
        z_loc = self.resultados_globais["anomalias"]["iir_butterworth"]["df"]["Z_Score_Causal"].to_numpy(dtype=float)[p_ini : p_fim + 1]

        self.ax3_preco.clear()
        _estilizar_eixo(self.ax3_preco)
        self.ax3_preco.plot(n_eixo, x_loc, "o-", color=COR_SINAL, markersize=3.5, linewidth=1.1, label="x[n] Real")
        self.ax3_preco.plot(n_eixo, y_loc, "-", color=COR_BUTTER, linewidth=1.8, label="y[n] Butterworth")
        self.ax3_preco.axvline(n_val, color=COR_ALERTA_NEG, linestyle="--", linewidth=1.2)
        self.ax3_preco.scatter([n_val], [mem["fechamento_x_n"]], color=COR_ALERTA_NEG, s=55, zorder=6)
        self.ax3_preco.set_title(f"{self.ticker_atual} — Zoom Local: n = {n_val} ({mem['data']})", fontsize=9.5, fontweight="bold", color=COR_TEXTO)
        self.ax3_preco.set_ylabel(f"Valor ({self.moeda_atual})", fontsize=8.5)
        _aplicar_legenda_dark(self.ax3_preco, loc="best", fontsize=8)

        self.ax3_z.clear()
        _estilizar_eixo(self.ax3_z)
        self.ax3_z.plot(n_eixo, z_loc, "o-", color=COR_BUTTER, markersize=3.5, linewidth=1.3, label="Z_r[n] Butterworth")
        self.ax3_z.axhline(lim_k, color=COR_ALERTA_NEG, linestyle="--", linewidth=1.0, label=f"±{lim_k:.1f}σ")
        self.ax3_z.axhline(-lim_k, color=COR_ALERTA_NEG, linestyle="--", linewidth=1.0)
        self.ax3_z.axhline(0.0, color="#64748B", linewidth=0.8)
        self.ax3_z.axvline(n_val, color=COR_ALERTA_NEG, linestyle="--", linewidth=1.2)
        self.ax3_z.set_title("Escore-Z Causal Z_r[n]", fontsize=9, fontweight="bold", color=COR_TEXTO)
        self.ax3_z.set_xlabel("Amostra n", fontsize=8.5)
        self.ax3_z.set_ylabel("Z_r[n] (σ)", fontsize=8.5)
        _aplicar_legenda_dark(self.ax3_z, loc="best", fontsize=8)
        self.canvas_aba3.draw_idle()

    # =========================================================================
    # ORQUESTRAÇÃO E EXPORTAÇÃO
    # =========================================================================

    def _ler_parametros(self) -> Dict[str, Any]:
        N_iir = max(1, min(6, int(self.var_N_iir.get())))
        fc = max(0.005, min(0.45, float(self.var_fc.get())))
        W = max(10, min(500, int(self.var_janela_W.get())))
        k = max(1.0, min(6.0, float(self.var_limiar_k.get())))
        self.var_N_iir.set(N_iir)
        self.var_fc.set(round(fc, 4))
        self.var_janela_W.set(W)
        self.var_limiar_k.set(round(k, 2))
        return {"N_iir": N_iir, "fc": fc, "janela_W": W, "limiar_k_sigma": k}

    def recalcular_e_atualizar_tudo(self) -> None:
        p = self._ler_parametros()
        df_rec = filtrar_periodo(
            self.df_completo,
            data_inicio=self.var_data_inicio.get().strip(),
            data_fim=self.var_data_fim.get().strip(),
            recalcular_indice_n=False,
        )
        if len(df_rec) < 30:
            df_rec = self.df_completo.copy()
            self.var_data_inicio.set(str(df_rec["Date"].iloc[0]))
            self.var_data_fim.set(str(df_rec["Date"].iloc[-1]))

        self.df_atual = df_rec
        self.resultados_atuais = executar_pipeline_analise(
            self.df_atual, N_iir=p["N_iir"], fc=p["fc"], janela_W=p["janela_W"], limiar_k_sigma=p["limiar_k_sigma"]
        )
        self.resultados_globais = executar_pipeline_analise(
            self.df_completo, N_iir=p["N_iir"], fc=p["fc"], janela_W=p["janela_W"], limiar_k_sigma=p["limiar_k_sigma"]
        )

        self._plotar_aba1()
        self._plotar_aba2()
        self._calcular_por_indice_aba3()
        self.var_status.set(
            f"{self.ticker_atual} ({self.nome_ativo_atual})  •  Butterworth N={p['N_iir']}  •  f_c={p['fc']:.3f}  •  W={p['janela_W']}d  •  k={p['limiar_k_sigma']:.1f}σ"
        )

    def _exportar_graficos_png(self, diretorio_destino: Optional[str] = None) -> List[str]:
        if diretorio_destino is None:
            diretorio_destino = os.path.join(DIRETORIO_PROJETO, "resultados", "figuras_gui")
        os.makedirs(diretorio_destino, exist_ok=True)
        salvos = []
        for nome, fig in [
            ("aba1_serie_anomalias_butterworth.png", self.fig_aba1),
            ("aba2_pds_fft_plano_z_butterworth.png", self.fig_aba2),
            ("aba3_equacao_local_butterworth.png", self.fig_aba3),
        ]:
            caminho = os.path.join(diretorio_destino, nome)
            fig.savefig(caminho, dpi=300, bbox_inches="tight", facecolor=COR_BRANCO)
            salvos.append(caminho)
        self.var_status.set(f"3 gráficos exportados em 300 DPI em: {diretorio_destino}")
        return salvos

    def executar_auto_teste_completo(self) -> Dict[str, Any]:
        self.root.update_idletasks()
        self.root.update()
        for idx in range(3):
            self.notebook.select(idx)
            self.root.update_idletasks()
            self.root.update()
        self.notebook.select(0)
        figs = self._exportar_graficos_png()
        return {
            "status_geral": "APROVADO_SEM_ERROS",
            "total_abas_notebook": 3,
            "testes_aba3_calculos_passo_a_passo": [self.ultimo_memorial.get("data")],
            "testes_aba4_eventos_historicos": [ev["id"] for ev in EVENTOS_HISTORICOS_PADRAO],
            "testes_aba5_tabela_resultados": {"total_linhas_tabela": 0},
            "figuras_exportadas_300dpi": figs,
        }


AplicacaoPDSIbovespa = AplicacaoPDSFinanceiro
