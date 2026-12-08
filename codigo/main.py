"""
Módulo Principal: main.py
Projeto Final de Processamento Digital de Sinais (PDS) - UNIFESSPA
Profa. Aline Farias (Coordenadora IEEE)

Ponto de entrada oficial da aplicação gráfica interativa em Tkinter/ttk + Matplotlib.
Uso:
  - Modo Interativo (Demonstração ao Vivo):
      python codigo/main.py
  - Modo de Auditoria e Teste Real Automatizado das 5 Abas:
      python codigo/main.py --auto-test
"""

import os
import sys
import argparse
import tkinter as tk

# Garantir que o diretório `codigo` esteja no sys.path
DIRETORIO_CODIGO = os.path.dirname(os.path.abspath(__file__))
if DIRETORIO_CODIGO not in sys.path:
    sys.path.insert(0, DIRETORIO_CODIGO)

from interface import AplicacaoPDSFinanceiro


def main() -> int:
    parser = argparse.ArgumentParser(
        description="UNIFESSPA — Sistema de Processamento Digital de Sinais (PDS) aplicado a Séries Financeiras"
    )
    parser.add_argument(
        "--auto-test",
        action="store_true",
        help="Executa a bateria automatizada de testes reais em todas as 5 abas da interface Tkinter, exporta gráficos 300 DPI e gera resultados/teste_interface_fase2.json.",
    )
    args = parser.parse_args()

    root = tk.Tk()
    app = AplicacaoPDSFinanceiro(root)

    if args.auto_test:
        print("[main.py] Iniciando auditoria automatizada real (--auto-test) das 5 abas da interface Tkinter...")
        relatorio = app.executar_auto_teste_completo()
        print(f"[main.py] Status da validação GUI: {relatorio['status_geral']}")
        print(f"[main.py] Total de abas renderizadas e verificadas: {relatorio['total_abas_notebook']}")
        print(f"[main.py] Amostras testadas na Aba 3: {len(relatorio['testes_aba3_calculos_passo_a_passo'])}")
        print(f"[main.py] Eventos históricos testados na Aba 4: {len(relatorio['testes_aba4_eventos_historicos'])}")
        print(f"[main.py] Métricas na Tabela Comparativa da Aba 5: {relatorio['testes_aba5_tabela_resultados']['total_linhas_tabela']}")
        print(f"[main.py] Figuras 300 DPI exportadas: {len(relatorio['figuras_exportadas_300dpi'])}")
        root.destroy()
        return 0

    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
