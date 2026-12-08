"""
Módulo: analise.py
Projeto Final de Processamento Digital de Sinais (PDS) - UNIFESSPA
Profa. Aline Farias (Coordenadora IEEE)

Implementação 100% fundamentada em Matemática Clássica de Processamento Digital de Sinais (PDS),
independente de interface gráfica (GUI) e estritamente isenta de Machine Learning ou IA.

Contempla:
1. Filtro Média Móvel (FIR Simples) via equação de diferenças causal explícita com estado estacionário inicial.
2. Filtro FIR Passa-Baixas (Método da Janela de Hamming) via convolução discreta causal explícita.
3. Filtro IIR Passa-Baixas (Butterworth via Transformação Bilinear) via equação de diferenças recursiva causal.
4. Extração de Resíduo Passa-Altas Causal: r[n] = x[n] - y[n], com H_res(z) = 1 - H(z).
5. Análise no Domínio Z: função de transferência H(z), zeros, polos, módulos, margem e estabilidade BIBO.
6. Análise no Domínio da Frequência: FFT unilateral (scipy.fft.rfft), Atenuação Espectral HF (dB),
   Resposta em Frequência H(e^{jw}) (Magnitude em dB e Fase desenrolada) e Atraso de Grupo tau_g(w).
7. Experimento Controlado Obrigatório com Ground Truth Sintético Calibrado (semente=42) para cálculo
   rigoroso de RMSE e SNR (em regime causal direto e em regime compensado pelo atraso de grupo nominal).
8. Detecção Causal de Oscilações Anormais (Zero Look-Ahead Bias) via estatísticas móveis causais (janela W)
   e Escore-Z causal |Z_r[n]| > k.
9. Memorial Algébrico Passo a Passo para uma amostra específica n (Média Móvel didática M=3, Média Móvel
   operacional M, FIR Hamming, IIR Butterworth, Resíduos e Escore-Z Causal).
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from scipy import signal, fft


# =============================================================================
# 1. PROJETO DOS COEFICIENTES DOS FILTROS DIGITAIS (FIR E IIR)
# =============================================================================

def projetar_filtro_media_movel(M: int = 21) -> Tuple[np.ndarray, np.ndarray]:
    """
    Projeta os coeficientes do Filtro Média Móvel (FIR Simples) de comprimento M.

    Equação de diferenças causal:
        y_{MM}[n] = (1 / M) * sum_{k=0}^{M-1} x[n - k]

    Função de transferência no Domínio Z:
        H_{MM}(z) = (1 / M) * sum_{k=0}^{M-1} z^{-k}
                  = (1 / M) * (1 - z^{-M}) / (1 - z^{-1})

    Parâmetros:
        M (int): Comprimento da janela (número de amostras/taps, ordem N = M - 1). Padrão: 21 dias úteis.

    Retorna:
        (b, a): Tupla de arrays numpy com coeficientes do numerador b e denominador a = [1.0].
    """
    if int(M) < 2:
        raise ValueError(f"O comprimento M da Média Móvel deve ser >= 2 (recebido M={M}).")
    M = int(M)
    b = np.full(M, 1.0 / M, dtype=float)
    a = np.array([1.0], dtype=float)
    return b, a


def projetar_filtro_fir_hamming(
    N_fir: int = 20,
    fc: float = 0.05,
    fs: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Projeta um Filtro FIR Passa-Baixas de Fase Linear pelo Método da Janela de Hamming.

    Formulação Matemática:
    ----------------------
    - Ordem do filtro: N_{FIR} (número de coeficientes M_{FIR} = N_{FIR} + 1)
    - Frequência de corte discreta normalizada: f_c in (0, f_s/2) ciclos/dia útil
    - Frequência angular de corte: omega_c = 2 * pi * (f_c / f_s) rad/amostra
    - Frequência normalizada de Nyquist: W_n = f_c / (f_s / 2) = 2 * f_c / f_s in (0, 1)
    - Resposta ao impulso ideal deslocada causalmente (simétrica em torno de alpha = N_{FIR} / 2):
        h_d[k] = sin(omega_c * (k - alpha)) / (pi * (k - alpha)), para k != alpha
        h_d[alpha] = omega_c / pi = W_n
    - Janela de Hamming de comprimento N_{FIR} + 1:
        w[k] = 0.54 - 0.46 * cos(2 * pi * k / N_{FIR}), k = 0, 1, ..., N_{FIR}
    - Coeficientes normalizados para ganho DC unitário (H(e^{j0}) = 1):
        b[k] = (h_d[k] * w[k]) / sum_{m=0}^{N_{FIR}} (h_d[m] * w[m])

    Valida a construção analítica explícita contra `scipy.signal.firwin`.
    """
    N_fir = int(N_fir)
    if N_fir < 2:
        raise ValueError(f"A ordem N_fir deve ser >= 2 (recebido N_fir={N_fir}).")
    f_nyq = fs / 2.0
    if not (0.0 < fc < f_nyq):
        raise ValueError(f"A frequência de corte fc deve estar em (0, {f_nyq}) (recebido fc={fc}).")

    Wn = fc / f_nyq
    omega_c = 2.0 * np.pi * (fc / fs)
    alpha = N_fir / 2.0
    k = np.arange(N_fir + 1, dtype=float)

    # Resposta ao impulso ideal deslocada h_d[k]
    h_d = np.zeros(N_fir + 1, dtype=float)
    for idx, ki in enumerate(k):
        desloc = ki - alpha
        if abs(desloc) < 1e-12:
            h_d[idx] = omega_c / np.pi
        else:
            h_d[idx] = np.sin(omega_c * desloc) / (np.pi * desloc)

    # Janela de Hamming explícita
    w_hamming = 0.54 - 0.46 * np.cos(2.0 * np.pi * k / float(N_fir))

    # Produto e normalização para ganho DC unitário
    h_bruto = h_d * w_hamming
    b_explicito = h_bruto / np.sum(h_bruto)
    a = np.array([1.0], dtype=float)

    # Validação cruzada com scipy.signal.firwin
    b_scipy = signal.firwin(numtaps=N_fir + 1, cutoff=Wn, window="hamming", pass_zero="lowpass", scale=True)
    erro_max_scipy = float(np.max(np.abs(b_explicito - b_scipy)))

    detalhes = {
        "N_fir": N_fir,
        "num_taps": N_fir + 1,
        "fc_ciclos_por_dia": float(fc),
        "periodo_corte_dias_uteis": float(1.0 / fc),
        "omega_c_rad_por_amostra": float(omega_c),
        "Wn_nyquist": float(Wn),
        "atraso_grupo_exato_amostras": float(alpha),
        "h_d_ideal": h_d.tolist(),
        "w_hamming": w_hamming.tolist(),
        "b_coeficientes": b_explicito.tolist(),
        "soma_b_ganho_dc": float(np.sum(b_explicito)),
        "erro_max_vs_scipy_firwin": erro_max_scipy,
    }
    return b_explicito, a, detalhes


def projetar_filtro_iir_butterworth(
    N_iir: int = 4,
    fc: float = 0.05,
    fs: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Projeta um Filtro IIR Passa-Baixas Digital de Butterworth via Transformação Bilinear.

    Formulação Matemática:
    ----------------------
    - Mapeamento do plano-s para o plano-z via Transformação Bilinear ($T_s = 1$):
        s = (2 / T_s) * ((1 - z^{-1}) / (1 + z^{-1}))
    - Pré-deformação (pre-warping) da frequência analógica de corte:
        Omega_c = (2 / T_s) * tan(omega_c / 2), onde omega_c = 2 * pi * (f_c / f_s)
    - Função de transferência digital:
        H(z) = (sum_{k=0}^{N} b_k z^{-k}) / (1 + sum_{m=1}^{N} a_m z^{-m})
    """
    N_iir = int(N_iir)
    if N_iir < 1 or N_iir > 12:
        raise ValueError(f"A ordem N_iir do Butterworth deve estar entre 1 e 12 (recebido N_iir={N_iir}).")
    f_nyq = fs / 2.0
    if not (0.0 < fc < f_nyq):
        raise ValueError(f"A frequência de corte fc deve estar em (0, {f_nyq}) (recebido fc={fc}).")

    Wn = fc / f_nyq
    omega_c = 2.0 * np.pi * (fc / fs)
    Ts = 1.0 / fs
    omega_analog_prewarped = (2.0 / Ts) * np.tan(omega_c / 2.0)

    b, a = signal.butter(N=N_iir, Wn=Wn, btype="low", analog=False, output="ba")
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)

    # Normalizar por a[0] caso necessário
    if abs(a[0] - 1.0) > 1e-14:
        b = b / a[0]
        a = a / a[0]

    ganho_dc = float(np.sum(b) / np.sum(a))

    detalhes = {
        "N_iir": N_iir,
        "fc_ciclos_por_dia": float(fc),
        "periodo_corte_dias_uteis": float(1.0 / fc),
        "omega_c_rad_por_amostra": float(omega_c),
        "Wn_nyquist": float(Wn),
        "Omega_c_prewarped_rad_por_dia": float(omega_analog_prewarped),
        "b_coeficientes": b.tolist(),
        "a_coeficientes": a.tolist(),
        "ganho_dc": ganho_dc,
    }
    return b, a, detalhes


# =============================================================================
# 2. APLICAÇÃO EXPLÍCITA DAS EQUAÇÕES DE DIFERENÇAS CAUSAIS
# =============================================================================

def aplicar_equacao_diferencas_fir_causal(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Implementa explicitamente a equação de diferenças não-recursiva (convolução discreta causal)
    para um filtro FIR com coeficientes b = [b_0, b_1, ..., b_{M-1}]:

        y[n] = sum_{k=0}^{M-1} b_k * x[n - k]

    Condição Inicial de Estado Estacionário:
        Para n < k (primeiras M-1 amostras), adota-se x[-1] = x[-2] = ... = x[-(M-1)] = x[0],
        evitando salto transiente artificial de zero até ~100.000 pontos do Ibovespa.
    """
    x_arr = np.asarray(x, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    N_amostras = len(x_arr)
    M_taps = len(b_arr)
    y = np.zeros(N_amostras, dtype=float)

    if N_amostras == 0:
        return y

    x0 = x_arr[0]
    for n in range(N_amostras):
        acc = 0.0
        for k in range(M_taps):
            idx = n - k
            val_x = x_arr[idx] if idx >= 0 else x0
            acc += b_arr[k] * val_x
        y[n] = acc

    return y


def aplicar_equacao_diferencas_iir_causal(
    x: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
) -> np.ndarray:
    """
    Implementa explicitamente a equação de diferenças recursiva causal para um filtro IIR
    com coeficientes b = [b_0, ..., b_N] e a = [1.0, a_1, ..., a_N]:

        y[n] = sum_{k=0}^{N} b_k * x[n - k] - sum_{m=1}^{N} a_m * y[n - m]

    Condição Inicial de Estado Estacionário:
        Em regime permanente DC constante com entrada x[-k] = x[0] e ganho DC unitário
        (sum(b) / sum(a) = 1), a saída anterior em equilíbrio é y[-m] = x[0] * (sum(b)/sum(a)).
        Isso é matematicamente equivalente a inicializar o filtro com `scipy.signal.lfilter_zi(b, a) * x[0]`.
    """
    x_arr = np.asarray(x, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    a_arr = np.asarray(a, dtype=float)

    if abs(a_arr[0] - 1.0) > 1e-14:
        b_arr = b_arr / a_arr[0]
        a_arr = a_arr / a_arr[0]

    N_amostras = len(x_arr)
    M_b = len(b_arr)
    N_a = len(a_arr)
    y = np.zeros(N_amostras, dtype=float)

    if N_amostras == 0:
        return y

    x0 = x_arr[0]
    ganho_dc = float(np.sum(b_arr) / np.sum(a_arr))
    y0_eq = x0 * ganho_dc

    for n in range(N_amostras):
        # Parcela não-recursiva (feedforward): sum_{k=0}^{M_b - 1} b_k * x[n - k]
        soma_ff = 0.0
        for k in range(M_b):
            idx_x = n - k
            val_x = x_arr[idx_x] if idx_x >= 0 else x0
            soma_ff += b_arr[k] * val_x

        # Parcela recursiva (feedback): sum_{m=1}^{N_a - 1} a_m * y[n - m]
        soma_fb = 0.0
        for m in range(1, N_a):
            idx_y = n - m
            val_y = y[idx_y] if idx_y >= 0 else y0_eq
            soma_fb += a_arr[m] * val_y

        y[n] = soma_ff - soma_fb

    return y


def extrair_residuo_alta_frequencia(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Extrai o componente de alta frequência (oscilação rápida / resíduo passa-altas causal):
        r[n] = x[n] - y[n]

    Propriedade no Domínio Z:
        R(z) = X(z) - Y(z) = X(z) * (1 - H(z))  ==>  H_{res}(z) = 1 - H(z)
        Como o filtro passa-baixas tem ganho DC unitário H(e^{j0}) = 1, tem-se
        H_{res}(e^{j0}) = 0 (rejeição total do nível DC e da tendência lenta).
    """
    return np.asarray(x, dtype=float) - np.asarray(y, dtype=float)


# =============================================================================
# 3. DOMÍNIO Z E ESTABILIDADE BIBO
# =============================================================================

def analisar_dominio_z_estabilidade(
    b: np.ndarray,
    a: np.ndarray,
    nome_filtro: str = "Filtro",
) -> Dict[str, Any]:
    """
    Realiza a análise algébrica completa no Domínio Z e verifica a Estabilidade BIBO
    (Bounded-Input, Bounded-Output) para um sistema LTI causal racional:

        H(z) = (sum_{k=0}^{M} b_k z^{-k}) / (1 + sum_{m=1}^{N} a_m z^{-m})

    Teorema da Estabilidade BIBO:
        Um sistema LTI discreto causal com função de transferência racional H(z) é
        BIBO-estável se e somente se todos os seus polos p_k estiverem estritamente
        dentro do círculo unitário do plano-z:
            max_k |p_k| < 1
        (A Região de Convergência ROC = {z in C : |z| > max_k |p_k|} inclui |z| = 1).
    """
    b_arr = np.asarray(b, dtype=float)
    a_arr = np.asarray(a, dtype=float)
    M_ordem_num = len(b_arr) - 1
    N_ordem_den = len(a_arr) - 1
    ordem_max = max(M_ordem_num, N_ordem_den)

    # Multiplicando numerador e denominador por z^{ordem_max} para obter todas as raízes no plano-z
    # Limpar coeficientes analiticamente nulos (< 1e-14) para evitar raízes numéricas espúrias no infinito/origem
    b_clean = np.where(np.abs(b_arr) < 1e-14, 0.0, b_arr)
    a_clean = np.where(np.abs(a_arr) < 1e-14, 0.0, a_arr)
    b_poly = np.pad(b_clean, (0, ordem_max - M_ordem_num), mode="constant")
    a_poly = np.pad(a_clean, (0, ordem_max - N_ordem_den), mode="constant")

    zeros = np.roots(b_poly) if len(b_poly) > 1 else np.array([], dtype=complex)
    polos = np.roots(a_poly) if len(a_poly) > 1 else np.array([], dtype=complex)

    modulos_zeros = np.abs(zeros)
    modulos_polos = np.abs(polos)
    angulos_polos_graus = np.degrees(np.angle(polos))

    max_modulo_polo = float(np.max(modulos_polos)) if len(modulos_polos) > 0 else 0.0
    margem_estabilidade = float(1.0 - max_modulo_polo)
    bibo_estavel = bool(max_modulo_polo < 1.0 - 1e-12)

    lista_polos_formatada = [
        {
            "indice": int(i + 1),
            "real": float(np.real(p)),
            "imag": float(np.imag(p)),
            "modulo": float(np.abs(p)),
            "angulo_graus": float(np.degrees(np.angle(p))),
            "angulo_rad": float(np.angle(p)),
        }
        for i, p in enumerate(polos)
    ]

    lista_zeros_formatada = [
        {
            "indice": int(i + 1),
            "real": float(np.real(z)),
            "imag": float(np.imag(z)),
            "modulo": float(np.abs(z)),
            "angulo_graus": float(np.degrees(np.angle(z))),
            "angulo_rad": float(np.angle(z)),
        }
        for i, z in enumerate(zeros)
    ]

    return {
        "nome_filtro": nome_filtro,
        "tipo_sistema": "FIR (Polos apenas na origem z = 0)" if N_ordem_den == 0 else "IIR Recursivo",
        "ordem_numerador_M": int(M_ordem_num),
        "ordem_denominador_N": int(N_ordem_den),
        "zeros_complexos": zeros,
        "polos_complexos": polos,
        "modulos_zeros": modulos_zeros,
        "modulos_polos": modulos_polos,
        "angulos_polos_graus": angulos_polos_graus,
        "max_modulo_polo": max_modulo_polo,
        "margem_estabilidade": margem_estabilidade,
        "bibo_estavel": bibo_estavel,
        "roc_descricao": f"|z| > {max_modulo_polo:.6f} (inclui o círculo unitário |z| = 1)",
        "polos_detalhados": lista_polos_formatada,
        "zeros_detalhados": lista_zeros_formatada,
    }


# =============================================================================
# 4. DOMÍNIO DA FREQUÊNCIA, ATENUAÇÃO ESPECTRAL E ATRASO DE GRUPO
# =============================================================================

def calcular_resposta_frequencia_e_atraso_grupo(
    b: np.ndarray,
    a: np.ndarray,
    fs: float = 1.0,
    worN: int = 2048,
) -> Dict[str, np.ndarray]:
    """
    Calcula a Resposta em Frequência H(e^{j*omega}) e o Atraso de Grupo tau_g(omega):
    - Magnitude linear |H(e^{j*omega})| e em decibéis: 20 * log10(|H(e^{j*omega})|)
    - Fase desenrolada phi(omega) = unwrap(angle(H(e^{j*omega}))) em radianos e graus
    - Atraso de Grupo: tau_g(omega) = - d(phi(omega)) / d(omega) em amostras (dias úteis)
    """
    b_arr = np.asarray(b, dtype=float)
    a_arr = np.asarray(a, dtype=float)

    w_rad, H = signal.freqz(b_arr, a_arr, worN=worN)
    freqs_ciclos_dia = (w_rad / (2.0 * np.pi)) * fs

    mag_linear = np.abs(H)
    mag_db = 20.0 * np.log10(np.maximum(mag_linear, 1e-12))
    fase_rad = np.unwrap(np.angle(H))
    fase_graus = np.degrees(fase_rad)

    # Atraso de grupo
    if len(a_arr) == 1 and np.allclose(b_arr, b_arr[::-1]):
        # Filtro FIR de Tipo I / Tipo II simétrico de fase linear: atraso de grupo constante exato = (M - 1) / 2
        tau_g = np.full_like(w_rad, (len(b_arr) - 1) / 2.0, dtype=float)
    else:
        _, tau_g = signal.group_delay((b_arr, a_arr), w=w_rad)
        tau_g = np.asarray(tau_g, dtype=float)

    return {
        "w_rad": w_rad,
        "freqs_ciclos_dia": freqs_ciclos_dia,
        "H_complex": H,
        "mag_linear": mag_linear,
        "mag_db": mag_db,
        "fase_rad": fase_rad,
        "fase_graus": fase_graus,
        "atraso_grupo_amostras": tau_g,
    }


def calcular_espectro_fft_e_atenuacao_hf(
    x: np.ndarray,
    y: np.ndarray,
    fc: float = 0.05,
    fs: float = 1.0,
    remover_dc_visualizacao: bool = True,
) -> Dict[str, Any]:
    """
    Calcula a Transformada Rápida de Fourier (FFT unilateral via scipy.fft.rfft) do sinal
    original x[n] e do sinal filtrado y[n], bem como a Atenuação Espectral na Banda de Rejeição (f > fc):

        Atenuacao_{HF (dB)} = 10 * log10( (sum_{f > fc} |X(f)|^2) / (sum_{f > fc} |Y(f)|^2) )

    Observação: Como para f > fc > 0 a componente DC (f = 0) não pertence à banda f > fc,
    a energia de alta frequência em f > fc é invariante ao nível DC médio, mas a remoção
    da média para visualização espectral evita que o pico em f=0 (~100.000 pts) domine a escala gráfica.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    N = len(x_arr)

    freqs = fft.rfftfreq(N, d=1.0 / fs)

    # FFT sem nível DC da média do sinal original para análise espectral limpa
    media_x = float(np.mean(x_arr)) if remover_dc_visualizacao else 0.0
    X_fft = fft.rfft(x_arr - media_x)
    Y_fft = fft.rfft(y_arr - media_x)

    mag_X = np.abs(X_fft) / N
    mag_Y = np.abs(Y_fft) / N

    # Energia na banda de alta frequência (banda de rejeição f > fc)
    mascara_hf = freqs > fc
    energia_hf_X = float(np.sum(np.abs(X_fft[mascara_hf]) ** 2))
    energia_hf_Y = float(np.sum(np.abs(Y_fft[mascara_hf]) ** 2))

    atenuacao_hf_db = float(10.0 * np.log10(max(energia_hf_X, 1e-20) / max(energia_hf_Y, 1e-20)))
    reducao_energia_hf_pct = float((1.0 - (energia_hf_Y / max(energia_hf_X, 1e-20))) * 100.0)

    # Energia na banda passante (0 < f <= fc)
    mascara_lf = (freqs > 0.0) & (freqs <= fc)
    energia_lf_X = float(np.sum(np.abs(X_fft[mascara_lf]) ** 2))
    energia_lf_Y = float(np.sum(np.abs(Y_fft[mascara_lf]) ** 2))
    preservacao_lf_pct = float((energia_lf_Y / max(energia_lf_X, 1e-20)) * 100.0)

    # Calcular também sobre a série de retornos R[n] (ou diferenças de 1ª ordem dx[n] = x[n] - x[n-1])
    # onde a tendência random-walk 1/f^2 é pré-diferenciada para medir a atenuação pura de oscilações diárias
    dx_orig = np.diff(x_arr, prepend=x_arr[0])
    dx_filt = np.diff(y_arr, prepend=y_arr[0])
    DX_fft = fft.rfft(dx_orig - np.mean(dx_orig))
    DY_fft = fft.rfft(dx_filt - np.mean(dx_filt))
    e_hf_dx = float(np.sum(np.abs(DX_fft[mascara_hf]) ** 2))
    e_hf_dy = float(np.sum(np.abs(DY_fft[mascara_hf]) ** 2))
    atenuacao_hf_diferenciada_db = float(10.0 * np.log10(max(e_hf_dx, 1e-20) / max(e_hf_dy, 1e-20)))
    reducao_hf_diferenciada_pct = float((1.0 - (e_hf_dy / max(e_hf_dx, 1e-20))) * 100.0)

    return {
        "freqs_ciclos_dia": freqs,
        "mag_X": mag_X,
        "mag_Y": mag_Y,
        "mag_X_db": 20.0 * np.log10(np.maximum(mag_X, 1e-12)),
        "mag_Y_db": 20.0 * np.log10(np.maximum(mag_Y, 1e-12)),
        "energia_hf_original": energia_hf_X,
        "energia_hf_filtrada": energia_hf_Y,
        "atenuacao_hf_db": atenuacao_hf_db,
        "reducao_energia_hf_pct": reducao_energia_hf_pct,
        "atenuacao_hf_diferenciada_db": atenuacao_hf_diferenciada_db,
        "reducao_hf_diferenciada_pct": reducao_hf_diferenciada_pct,
        "preservacao_energia_lf_pct": preservacao_lf_pct,
    }


# =============================================================================
# 5. EXPERIMENTO CONTROLADO OBRIGATÓRIO PARA RMSE E SNR (GROUND TRUTH CALIBRADO)
# =============================================================================

def experimento_controlado_snr_rmse(
    M_mm: int = 21,
    N_fir: int = 20,
    N_iir: int = 4,
    fc: float = 0.05,
    N_exp: int = 1000,
    semente: int = 42,
) -> Dict[str, Any]:
    """
    Experimento Controlado Obrigatório com Ground Truth Sintético Calibrado (semente=42)
    para avaliação rigorosa de RMSE (Root Mean Square Error) e SNR (Signal-to-Noise Ratio).

    Justificativa Metodológica:
    ---------------------------
    Uma série econômica real como o Ibovespa x[n] não possui um "sinal limpo verdadeiro" s[n]
    separado da volatilidade de mercado. Portanto, em conformidade com a teoria clássica de
    instrumentação e PDS, constrói-se um sinal de referência determinístico s[n] que modela a
    dinâmica estrutural de baixa frequência do Ibovespa (tendência secular + ciclos econômicos
    com frequências f_0=0.0012, f_1=0.005, f_2=0.015 e f_3=0.025 ciclos/dia < f_c=0.05) em torno de 100.000 pontos,
    contaminado por ruído de alta frequência eta[n] (oscilações rápidas f > 0.12 ciclos/dia + ruído
    gaussiano branco):
        x_{sint}[n] = s[n] + eta[n]

    Duas modalidades de avaliação são reportadas com total transparência científica:
    1) Regime Causal Direto (Tempo Real): compara y[n] diretamente com s[n]. Neste regime, o
       atraso de fase/grupo tau_g introduz erro quadrático de defasagem temporal.
    2) Regime Compensado pelo Atraso de Grupo Nominal: alinha y[n + tau_nom] com s[n] para medir
       exclusivamente a fidelidade morfológica na banda passante e a rejeição de ruído fora da banda.

    Equações:
        RMSE = sqrt( (1 / L) * sum_{n} (s[n] - y[n])^2 )
        SNR_{out (dB)} = 10 * log10( sum_{n} s_{ac}[n]^2 / sum_{n} (s[n] - y[n])^2 )
    onde s_{ac}[n] = s[n] - mean(s) é a componente dinâmica AC do sinal limpo (evitando inflar a SNR
    com o nível DC de 100.000 pontos).
    """
    rng = np.random.default_rng(semente)
    n = np.arange(N_exp, dtype=float)

    # Sinal limpo de referência s[n] (100% contido na banda passante f <= 0.03 < fc = 0.05)
    nivel_base = 100000.0
    tendencia_suave = 12000.0 * np.sin(2.0 * np.pi * 0.0012 * n)
    ciclo_macro_1 = 8000.0 * np.sin(2.0 * np.pi * 0.005 * n + 0.3)
    ciclo_macro_2 = 4500.0 * np.cos(2.0 * np.pi * 0.015 * n - 0.5)
    ciclo_intermediario = 2500.0 * np.sin(2.0 * np.pi * 0.025 * n + 0.8)
    s_limpo = nivel_base + tendencia_suave + ciclo_macro_1 + ciclo_macro_2 + ciclo_intermediario

    # Ruído de alta frequência eta[n] (banda de rejeição f > 0.12 ciclos/dia + ruído branco)
    ruido_hf_harm = (
        2800.0 * np.sin(2.0 * np.pi * 0.14 * n + 0.2)
        + 2200.0 * np.cos(2.0 * np.pi * 0.23 * n - 0.7)
        + 1800.0 * np.sin(2.0 * np.pi * 0.37 * n + 1.1)
    )
    ruido_branco = rng.normal(loc=0.0, scale=2600.0, size=N_exp)
    eta_ruido = ruido_hf_harm + ruido_branco

    x_sint = s_limpo + eta_ruido

    # Energia AC do sinal limpo de referência (sem offset DC de 100.000 pts)
    s_ac = s_limpo - np.mean(s_limpo)
    rmse_entrada = float(np.sqrt(np.mean((s_limpo - x_sint) ** 2)))
    snr_in_db = float(10.0 * np.log10(np.sum(s_ac ** 2) / np.sum(eta_ruido ** 2)))

    # Projetar e aplicar os 3 filtros
    b_mm, a_mm = projetar_filtro_media_movel(M=M_mm)
    b_fir, a_fir, _ = projetar_filtro_fir_hamming(N_fir=N_fir, fc=fc)
    b_iir, a_iir, _ = projetar_filtro_iir_butterworth(N_iir=N_iir, fc=fc)

    y_mm = aplicar_equacao_diferencas_fir_causal(x_sint, b_mm)
    y_fir = aplicar_equacao_diferencas_fir_causal(x_sint, b_fir)
    y_iir = aplicar_equacao_diferencas_iir_causal(x_sint, b_iir, a_iir)

    # Atraso de grupo médio na banda passante (f <= fc) para compensação de fase
    rf_mm = calcular_resposta_frequencia_e_atraso_grupo(b_mm, a_mm)
    rf_fir = calcular_resposta_frequencia_e_atraso_grupo(b_fir, a_fir)
    rf_iir = calcular_resposta_frequencia_e_atraso_grupo(b_iir, a_iir)

    mascara_bp = rf_iir["freqs_ciclos_dia"] <= fc
    atraso_nom_mm = int(round((M_mm - 1) / 2.0))
    atraso_nom_fir = int(round(N_fir / 2.0))
    atraso_nom_iir = int(round(float(np.mean(rf_iir["atraso_grupo_amostras"][mascara_bp]))))

    # Descartar bordas iniciais (margem = 50 amostras) para avaliação em regime permanente
    margem = 50

    def _calcular_metricas_filtro(y_f: np.ndarray, tau_nom: int, tau_exato_bp: float) -> Dict[str, float]:
        # 1) Regime causal direto (tempo real sem deslocamento)
        s_dir = s_limpo[margem:]
        y_dir = y_f[margem:]
        s_ac_dir = s_dir - np.mean(s_dir)
        erro_dir = s_dir - y_dir
        rmse_causal = float(np.sqrt(np.mean(erro_dir ** 2)))
        snr_out_causal = float(10.0 * np.log10(np.sum(s_ac_dir ** 2) / np.sum(erro_dir ** 2)))
        ganho_snr_causal = float(snr_out_causal - snr_in_db)

        # 2) Regime compensado pelo atraso de grupo nominal tau_nom
        if tau_nom > 0:
            s_comp = s_limpo[margem : N_exp - tau_nom]
            y_comp = y_f[margem + tau_nom : N_exp]
        else:
            s_comp = s_dir
            y_comp = y_dir
        s_ac_comp = s_comp - np.mean(s_comp)
        erro_comp = s_comp - y_comp
        rmse_compensado = float(np.sqrt(np.mean(erro_comp ** 2)))
        snr_out_compensado = float(10.0 * np.log10(np.sum(s_ac_comp ** 2) / np.sum(erro_comp ** 2)))
        ganho_snr_compensado = float(snr_out_compensado - snr_in_db)

        # Atenuação espectral HF no experimento
        esp = calcular_espectro_fft_e_atenuacao_hf(x_sint, y_f, fc=fc)

        return {
            "atraso_grupo_banda_passante_amostras": float(tau_exato_bp),
            "atraso_compensado_inteiro_amostras": int(tau_nom),
            "rmse_causal_direto": rmse_causal,
            "snr_out_causal_direto_db": snr_out_causal,
            "ganho_snr_causal_direto_db": ganho_snr_causal,
            "rmse_compensado_atraso": rmse_compensado,
            "snr_out_compensado_atraso_db": snr_out_compensado,
            "ganho_snr_compensado_atraso_db": ganho_snr_compensado,
            "atenuacao_hf_experimento_db": float(esp["atenuacao_hf_db"]),
        }

    metricas_mm = _calcular_metricas_filtro(y_mm, atraso_nom_mm, (M_mm - 1) / 2.0)
    metricas_fir = _calcular_metricas_filtro(y_fir, atraso_nom_fir, N_fir / 2.0)
    metricas_iir = _calcular_metricas_filtro(
        y_iir,
        atraso_nom_iir,
        float(np.mean(rf_iir["atraso_grupo_amostras"][mascara_bp])),
    )

    return {
        "n_amostras_experimento": int(N_exp),
        "semente": int(semente),
        "fc_ciclos_por_dia": float(fc),
        "rmse_entrada_ruidosa": rmse_entrada,
        "snr_entrada_db": snr_in_db,
        "media_movel": metricas_mm,
        "fir_hamming": metricas_fir,
        "iir_butterworth": metricas_iir,
        "series": {
            "n": n,
            "s_limpo": s_limpo,
            "x_sint": x_sint,
            "eta_ruido": eta_ruido,
            "y_mm": y_mm,
            "y_fir": y_fir,
            "y_iir": y_iir,
        },
    }


# =============================================================================
# 6. DETECÇÃO CAUSAL DE OSCILAÇÕES ANORMAIS (ZERO LOOK-AHEAD BIAS)
# =============================================================================

def detectar_anomalias_causais(
    df: pd.DataFrame,
    y_filtrado: np.ndarray,
    janela_W: int = 63,
    limiar_k_sigma: float = 2.0,
    nome_filtro: str = "FIR_Hamming",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Detecta oscilações abruptas anormais no resíduo causal r[n] = x[n] - y[n]
    utilizando exclusivamente estatísticas móveis causais (Zero Look-Ahead Bias):

        mu_r[n] = (1 / W_n) * sum_{i=0}^{W_n - 1} r[n - i]
        sigma_r[n] = sqrt( (1 / (W_n - 1)) * sum_{i=0}^{W_n - 1} (r[n - i] - mu_r[n])^2 )
        Z_r[n] = (r[n] - mu_r[n]) / sigma_r[n]

    onde W_n = min(n + 1, W) para n >= min(10, W) (período mínimo de aquecimento estatístico = 10 pregões).
    Um alerta de oscilação anormal é disparado no instante n se e somente se:
        |Z_r[n]| > k   (equivale a |r[n] - mu_r[n]| > k * sigma_r[n])
    """
    janela_W = max(int(janela_W), 5)
    limiar_k_sigma = float(limiar_k_sigma)

    x = df["Close"].to_numpy(dtype=float)
    y = np.asarray(y_filtrado, dtype=float)
    r = extrair_residuo_alta_frequencia(x, y)
    N = len(r)

    mu_r = np.zeros(N, dtype=float)
    sigma_r = np.zeros(N, dtype=float)
    z_score = np.zeros(N, dtype=float)
    anomalia_flag = np.zeros(N, dtype=bool)
    tipo_choque = np.full(N, "Normal", dtype=object)

    min_aquecimento = min(10, janela_W)

    for n in range(N):
        inicio = max(0, n - janela_W + 1)
        fatia = r[inicio : n + 1]
        mu_atual = float(np.mean(fatia))
        mu_r[n] = mu_atual

        if len(fatia) >= 2:
            std_atual = float(np.std(fatia, ddof=1))
        else:
            std_atual = 0.0
        sigma_r[n] = std_atual

        if n >= min_aquecimento and std_atual > 1e-9:
            z_val = (r[n] - mu_atual) / std_atual
            z_score[n] = z_val
            if abs(z_val) > limiar_k_sigma:
                anomalia_flag[n] = True
                tipo_choque[n] = "Choque Positivo (Alta Abrupta)" if z_val > 0 else "Choque Negativo (Queda Abrupta)"

    limiar_sup = mu_r + limiar_k_sigma * sigma_r
    limiar_inf = mu_r - limiar_k_sigma * sigma_r

    df_res = df.copy()
    df_res["Filtro_Nome"] = nome_filtro
    df_res["Tendencia_y"] = y
    df_res["Residuo_r"] = r
    df_res["Media_Movel_Residuo_mu"] = mu_r
    df_res["Desvio_Movel_Residuo_sigma"] = sigma_r
    df_res["Limiar_Superior"] = limiar_sup
    df_res["Limiar_Inferior"] = limiar_inf
    df_res["Z_Score_Causal"] = z_score
    df_res["Anomalia"] = anomalia_flag
    df_res["Tipo_Choque"] = tipo_choque

    df_alertas = df_res[df_res["Anomalia"]].copy().reset_index(drop=True)

    n_positivos = int(np.sum(z_score[anomalia_flag] > 0))
    n_negativos = int(np.sum(z_score[anomalia_flag] < 0))
    idx_max_z = int(np.argmax(np.abs(z_score))) if N > 0 else 0

    resumo = {
        "nome_filtro": nome_filtro,
        "janela_W_dias_uteis": janela_W,
        "limiar_k_sigma": limiar_k_sigma,
        "total_amostras": int(N),
        "total_anomalias": int(len(df_alertas)),
        "percentual_anomalias": float((len(df_alertas) / max(N, 1)) * 100.0),
        "choques_positivos": n_positivos,
        "choques_negativos": n_negativos,
        "maior_z_absoluto": float(np.abs(z_score[idx_max_z])) if N > 0 else 0.0,
        "z_extremo_com_sinal": float(z_score[idx_max_z]) if N > 0 else 0.0,
        "data_maior_z": str(df_res["Date"].iloc[idx_max_z]) if N > 0 else "",
    }
    return df_res, df_alertas, resumo


# =============================================================================
# 7. PIPELINE COMPLETO DE EXECUÇÃO E COMPARAÇÃO DOS 3 FILTROS
# =============================================================================

def executar_pipeline_analise(
    df: pd.DataFrame,
    M_mm: int = 21,
    N_fir: int = 20,
    N_iir: int = 4,
    fc: float = 0.05,
    janela_W: int = 63,
    limiar_k_sigma: float = 2.0,
) -> Dict[str, Any]:
    """
    Executa todo o pipeline matemático de PDS sobre o DataFrame do Ibovespa fornecido:
    - Projeto dos 3 filtros (Média Móvel, FIR Hamming, IIR Butterworth)
    - Filtragem via equações de diferenças causais explícitas
    - Extração dos resíduos passa-altas r[n] = x[n] - y[n]
    - Análise no Domínio Z (polos, zeros, módulos, margem e estabilidade BIBO)
    - Análise no Domínio da Frequência (FFT, atenuação espectral HF, resposta em frequência e atraso de grupo)
    - Detecção causal de anomalias (|Z_r[n]| > k) para cada filtro
    - Experimento controlado com ground truth calibrado para RMSE e SNR
    """
    x = df["Close"].to_numpy(dtype=float)

    # 1. Projeto dos filtros
    b_mm, a_mm = projetar_filtro_media_movel(M=M_mm)
    b_fir, a_fir, info_fir = projetar_filtro_fir_hamming(N_fir=N_fir, fc=fc)
    b_iir, a_iir, info_iir = projetar_filtro_iir_butterworth(N_iir=N_iir, fc=fc)

    # Média Móvel curta didática M=3 (para verificação algébrica imediata)
    b_mm3, a_mm3 = projetar_filtro_media_movel(M=3)
    y_mm3 = aplicar_equacao_diferencas_fir_causal(x, b_mm3)

    # 2. Aplicação das equações de diferenças causais
    y_mm = aplicar_equacao_diferencas_fir_causal(x, b_mm)
    y_fir = aplicar_equacao_diferencas_fir_causal(x, b_fir)
    y_iir = aplicar_equacao_diferencas_iir_causal(x, b_iir, a_iir)

    # 3. Resíduos passa-altas causais r[n] = x[n] - y[n]
    r_mm = extrair_residuo_alta_frequencia(x, y_mm)
    r_fir = extrair_residuo_alta_frequencia(x, y_fir)
    r_iir = extrair_residuo_alta_frequencia(x, y_iir)

    # 4. Domínio Z e Estabilidade BIBO
    z_mm = analisar_dominio_z_estabilidade(b_mm, a_mm, nome_filtro=f"Média Móvel (M={M_mm})")
    z_fir = analisar_dominio_z_estabilidade(b_fir, a_fir, nome_filtro=f"FIR Hamming (N={N_fir})")
    z_iir = analisar_dominio_z_estabilidade(b_iir, a_iir, nome_filtro=f"IIR Butterworth (N={N_iir})")

    # 5. Resposta em Frequência e Atraso de Grupo
    rf_mm = calcular_resposta_frequencia_e_atraso_grupo(b_mm, a_mm)
    rf_fir = calcular_resposta_frequencia_e_atraso_grupo(b_fir, a_fir)
    rf_iir = calcular_resposta_frequencia_e_atraso_grupo(b_iir, a_iir)

    # 6. FFT da série real e Atenuação Espectral na Banda de Rejeição (f > fc)
    fft_mm = calcular_espectro_fft_e_atenuacao_hf(x, y_mm, fc=fc)
    fft_fir = calcular_espectro_fft_e_atenuacao_hf(x, y_fir, fc=fc)
    fft_iir = calcular_espectro_fft_e_atenuacao_hf(x, y_iir, fc=fc)

    # 7. Detecção Causal de Oscilações Anormais
    df_mm, alertas_mm, res_anom_mm = detectar_anomalias_causais(
        df, y_mm, janela_W=janela_W, limiar_k_sigma=limiar_k_sigma, nome_filtro="Media_Movel"
    )
    df_fir, alertas_fir, res_anom_fir = detectar_anomalias_causais(
        df, y_fir, janela_W=janela_W, limiar_k_sigma=limiar_k_sigma, nome_filtro="FIR_Hamming"
    )
    df_iir, alertas_iir, res_anom_iir = detectar_anomalias_causais(
        df, y_iir, janela_W=janela_W, limiar_k_sigma=limiar_k_sigma, nome_filtro="IIR_Butterworth"
    )

    # 8. Experimento controlado (Ground Truth Sintético Calibrado) para RMSE e SNR
    exp_snr_rmse = experimento_controlado_snr_rmse(
        M_mm=M_mm, N_fir=N_fir, N_iir=N_iir, fc=fc, N_exp=1000, semente=42
    )

    return {
        "parametros": {
            "M_mm": int(M_mm),
            "N_fir": int(N_fir),
            "N_iir": int(N_iir),
            "fc_ciclos_por_dia": float(fc),
            "periodo_corte_dias_uteis": float(1.0 / fc),
            "Wn_nyquist": float(2.0 * fc),
            "omega_c_rad_por_amostra": float(2.0 * np.pi * fc),
            "janela_W_anomalia": int(janela_W),
            "limiar_k_sigma": float(limiar_k_sigma),
        },
        "coeficientes": {
            "mm3": {"b": b_mm3, "a": a_mm3},
            "media_movel": {"b": b_mm, "a": a_mm},
            "fir_hamming": {"b": b_fir, "a": a_fir, "detalhes": info_fir},
            "iir_butterworth": {"b": b_iir, "a": a_iir, "detalhes": info_iir},
        },
        "series": {
            "x": x,
            "y_mm3": y_mm3,
            "y_mm": y_mm,
            "y_fir": y_fir,
            "y_iir": y_iir,
            "r_mm": r_mm,
            "r_fir": r_fir,
            "r_iir": r_iir,
        },
        "dominio_z": {
            "media_movel": z_mm,
            "fir_hamming": z_fir,
            "iir_butterworth": z_iir,
        },
        "resposta_frequencia": {
            "media_movel": rf_mm,
            "fir_hamming": rf_fir,
            "iir_butterworth": rf_iir,
        },
        "espectro_fft": {
            "media_movel": fft_mm,
            "fir_hamming": fft_fir,
            "iir_butterworth": fft_iir,
        },
        "anomalias": {
            "media_movel": {"df": df_mm, "alertas": alertas_mm, "resumo": res_anom_mm},
            "fir_hamming": {"df": df_fir, "alertas": alertas_fir, "resumo": res_anom_fir},
            "iir_butterworth": {"df": df_iir, "alertas": alertas_iir, "resumo": res_anom_iir},
        },
        "experimento_snr_rmse": exp_snr_rmse,
    }


# =============================================================================
# 8. MEMORIAL DE CÁLCULO PASSO A PASSO PARA UMA AMOSTRA n (ABA 3 GUI & PDF)
# =============================================================================

def calcular_passo_a_passo_amostra(
    df: pd.DataFrame,
    resultados_pipeline: Dict[str, Any],
    indice_n: Optional[int] = None,
    data_alvo: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Gera a demonstração algébrica e aritmética completa passo a passo para uma amostra n
    (ou uma data específica como '2020-03-12'), substituindo os valores reais do Ibovespa
    nas equações de diferenças de todos os filtros, nos resíduos e no escore-Z causal.

    Utilizado diretamente pela Aba 3 da interface gráfica (GUI) e pelo Gerador do PDF
    Exclusivo de Cálculos Passo a Passo.
    """
    if df.empty:
        raise ValueError("DataFrame vazio ao gerar cálculo passo a passo.")

    # Resolver índice local na tabela
    if data_alvo is not None and str(data_alvo).strip() != "":
        data_busca = str(data_alvo).strip()
        sub = df[df["Date"] >= data_busca]
        if sub.empty:
            idx_pos = len(df) - 1
        else:
            idx_pos = int(sub.index[0])
    elif indice_n is not None:
        sub = df[df["n"] == int(indice_n)]
        if not sub.empty:
            idx_pos = int(sub.index[0])
        else:
            idx_pos = max(0, min(int(indice_n), len(df) - 1))
    else:
        idx_pos = len(df) - 1

    # Garantir que idx_pos seja posição inteira 0..len(df)-1
    df_reset = df.reset_index(drop=True)
    if idx_pos < 0 or idx_pos >= len(df_reset):
        idx_pos = len(df_reset) - 1

    n_val = int(df_reset["n"].iloc[idx_pos])
    data_val = str(df_reset["Date"].iloc[idx_pos])
    x = resultados_pipeline["series"]["x"]
    x0 = float(x[0])

    def _obter_x(pos: int) -> float:
        return float(x[pos]) if pos >= 0 else x0

    def _obter_data(pos: int) -> str:
        return str(df_reset["Date"].iloc[pos]) if pos >= 0 else f"Estado Inicial (n=0: {df_reset['Date'].iloc[0]})"

    params = resultados_pipeline["parametros"]
    M_mm = int(params["M_mm"])
    N_fir = int(params["N_fir"])
    N_iir = int(params["N_iir"])
    limiar_k = float(params["limiar_k_sigma"])

    b_mm = resultados_pipeline["coeficientes"]["media_movel"]["b"]
    b_fir = resultados_pipeline["coeficientes"]["fir_hamming"]["b"]
    b_iir = resultados_pipeline["coeficientes"]["iir_butterworth"]["b"]
    a_iir = resultados_pipeline["coeficientes"]["iir_butterworth"]["a"]

    y_mm = resultados_pipeline["series"]["y_mm"]
    y_fir = resultados_pipeline["series"]["y_fir"]
    y_iir = resultados_pipeline["series"]["y_iir"]

    # 1. Média Móvel Didática Curta (M = 3)
    x_n0 = _obter_x(idx_pos)
    x_n1 = _obter_x(idx_pos - 1)
    x_n2 = _obter_x(idx_pos - 2)
    soma_mm3 = x_n0 + x_n1 + x_n2
    y_mm3_val = soma_mm3 / 3.0

    # 2. Média Móvel Operacional (M = M_mm)
    termos_mm: List[Dict[str, Any]] = []
    soma_mm = 0.0
    for k in range(M_mm):
        xk = _obter_x(idx_pos - k)
        bk = float(b_mm[k])
        prod = bk * xk
        soma_mm += xk
        termos_mm.append({
            "k": int(k),
            "n_menos_k": int(n_val - k),
            "data": _obter_data(idx_pos - k),
            "b_k": bk,
            "x_n_menos_k": xk,
            "produto": prod,
        })
    y_mm_calc = soma_mm / float(M_mm)

    # 3. Filtro FIR Passa-Baixas (Janela de Hamming, N_fir + 1 coeficientes)
    termos_fir: List[Dict[str, Any]] = []
    y_fir_calc = 0.0
    for k in range(len(b_fir)):
        xk = _obter_x(idx_pos - k)
        bk = float(b_fir[k])
        prod = bk * xk
        y_fir_calc += prod
        termos_fir.append({
            "k": int(k),
            "n_menos_k": int(n_val - k),
            "data": _obter_data(idx_pos - k),
            "b_k": bk,
            "x_n_menos_k": xk,
            "produto": prod,
        })

    # 4. Filtro IIR Passa-Baixas (Butterworth de ordem N_iir)
    ganho_dc_iir = float(np.sum(b_iir) / np.sum(a_iir))
    y0_eq = x0 * ganho_dc_iir

    def _obter_y_iir(pos: int) -> float:
        return float(y_iir[pos]) if pos >= 0 else y0_eq

    termos_iir_ff: List[Dict[str, Any]] = []
    soma_ff = 0.0
    for k in range(len(b_iir)):
        xk = _obter_x(idx_pos - k)
        bk = float(b_iir[k])
        prod = bk * xk
        soma_ff += prod
        termos_iir_ff.append({
            "k": int(k),
            "n_menos_k": int(n_val - k),
            "data": _obter_data(idx_pos - k),
            "b_k": bk,
            "x_n_menos_k": xk,
            "produto": prod,
        })

    termos_iir_fb: List[Dict[str, Any]] = []
    soma_fb = 0.0
    for m in range(1, len(a_iir)):
        ym = _obter_y_iir(idx_pos - m)
        am = float(a_iir[m])
        prod = am * ym
        soma_fb += prod
        termos_iir_fb.append({
            "m": int(m),
            "n_menos_m": int(n_val - m),
            "data": _obter_data(idx_pos - m),
            "a_m": am,
            "y_n_menos_m": ym,
            "produto": prod,
        })

    y_iir_calc = soma_ff - soma_fb

    # 5. Resíduos e Escore-Z Causal nos 3 filtros
    residuos_z: Dict[str, Dict[str, Any]] = {}
    for chave, rotulo in [
        ("media_movel", f"Média Móvel (M={M_mm})"),
        ("fir_hamming", f"FIR Hamming (N={N_fir})"),
        ("iir_butterworth", f"IIR Butterworth (N={N_iir})"),
    ]:
        df_anom = resultados_pipeline["anomalias"][chave]["df"].reset_index(drop=True)
        linha = df_anom.iloc[idx_pos]
        y_val = float(linha["Tendencia_y"])
        r_val = float(linha["Residuo_r"])
        mu_val = float(linha["Media_Movel_Residuo_mu"])
        sig_val = float(linha["Desvio_Movel_Residuo_sigma"])
        z_val = float(linha["Z_Score_Causal"])
        anom_val = bool(linha["Anomalia"])
        residuos_z[chave] = {
            "rotulo": rotulo,
            "y_n": y_val,
            "r_n": r_val,
            "mu_r_n": mu_val,
            "sigma_r_n": sig_val,
            "limiar_sup": float(linha["Limiar_Superior"]),
            "limiar_inf": float(linha["Limiar_Inferior"]),
            "z_score": z_val,
            "anomalia_detectada": anom_val,
            "tipo_choque": str(linha["Tipo_Choque"]),
        }

    # Montar texto explicativo detalhado para a Aba 3 da GUI
    linhas_txt: List[str] = []
    linhas_txt.append("=" * 88)
    linhas_txt.append(f"MEMORIAL DE CÁLCULO ALGÉBRICO PASSO A PASSO — AMOSTRA n = {n_val} (Data: {data_val})")
    linhas_txt.append("=" * 88)
    linhas_txt.append(
        f"Sinal de Entrada (Fechamento Ibovespa): x[{n_val}] = {x_n0:,.2f} pts | "
        f"Retorno Diário: R[{n_val}] = {float(df_reset['Retorno_Pct'].iloc[idx_pos]):+.2f}%"
    )
    linhas_txt.append("")

    # Bloco 1: MM3
    linhas_txt.append("-" * 88)
    linhas_txt.append("1. FILTRO MÉDIA MÓVEL CURTO DIDÁTICO (M = 3 amostras)")
    linhas_txt.append("-" * 88)
    linhas_txt.append("Fórmula da Equação de Diferenças Causal:")
    linhas_txt.append("  y_MM3[n] = (1/3) * (x[n] + x[n-1] + x[n-2])")
    linhas_txt.append("Substituição explícita com os dados reais do Ibovespa:")
    linhas_txt.append(f"  x[{n_val}]   ({ _obter_data(idx_pos) }) = {x_n0:,.2f}")
    linhas_txt.append(f"  x[{n_val-1}] ({ _obter_data(idx_pos-1) }) = {x_n1:,.2f}")
    linhas_txt.append(f"  x[{n_val-2}] ({ _obter_data(idx_pos-2) }) = {x_n2:,.2f}")
    linhas_txt.append(f"  y_MM3[{n_val}] = ({x_n0:,.2f} + {x_n1:,.2f} + {x_n2:,.2f}) / 3")
    linhas_txt.append(f"  y_MM3[{n_val}] = {soma_mm3:,.2f} / 3 = {y_mm3_val:,.4f} pts")
    linhas_txt.append("")

    # Bloco 2: MM Operacional
    linhas_txt.append("-" * 88)
    linhas_txt.append(f"2. FILTRO MÉDIA MÓVEL OPERACIONAL (M = {M_mm} dias úteis, b_k = 1/{M_mm} = {1.0/M_mm:.6f})")
    linhas_txt.append("-" * 88)
    linhas_txt.append(f"Fórmula: y_MM[{n_val}] = (1/{M_mm}) * sum_{{k=0}}^{{{M_mm-1}}} x[{n_val} - k]")
    for t in termos_mm[:5]:
        linhas_txt.append(
            f"  k={t['k']:02d}: b_{t['k']} * x[{t['n_menos_k']}] ({t['data']}) = "
            f"{t['b_k']:.6f} * {t['x_n_menos_k']:,.2f} = {t['produto']:,.4f}"
        )
    if M_mm > 6:
        linhas_txt.append(f"  ... ({M_mm - 6} termos intermediários somados exatamente) ...")
    t_ult = termos_mm[-1]
    linhas_txt.append(
        f"  k={t_ult['k']:02d}: b_{t_ult['k']} * x[{t_ult['n_menos_k']}] ({t_ult['data']}) = "
        f"{t_ult['b_k']:.6f} * {t_ult['x_n_menos_k']:,.2f} = {t_ult['produto']:,.4f}"
    )
    linhas_txt.append(f"  Soma das {M_mm} amostras = {soma_mm:,.2f}")
    linhas_txt.append(f"  y_MM[{n_val}] = {soma_mm:,.2f} / {M_mm} = {y_mm_calc:,.4f} pts")
    linhas_txt.append("")

    # Bloco 3: FIR Hamming
    linhas_txt.append("-" * 88)
    linhas_txt.append(f"3. FILTRO FIR PASSA-BAIXAS (JANELA DE HAMMING, Ordem N_FIR = {N_fir}, {len(b_fir)} taps)")
    linhas_txt.append("-" * 88)
    linhas_txt.append(f"Fórmula da Convolução Discreta Causal: y_FIR[{n_val}] = sum_{{k=0}}^{{{N_fir}}} b_k * x[{n_val} - k]")
    for t in termos_fir:
        linhas_txt.append(
            f"  k={t['k']:02d}: b_{t['k']:02d} ({t['b_k']:.6f}) * x[{t['n_menos_k']}] ({t['x_n_menos_k']:,.2f}) = {t['produto']:,.4f}"
        )
    linhas_txt.append(f"  y_FIR[{n_val}] = {y_fir_calc:,.4f} pts")
    linhas_txt.append("")

    # Bloco 4: IIR Butterworth
    linhas_txt.append("-" * 88)
    linhas_txt.append(f"4. FILTRO IIR PASSA-BAIXAS (BUTTERWORTH via Transformação Bilinear, Ordem N_IIR = {N_iir})")
    linhas_txt.append("-" * 88)
    linhas_txt.append(
        f"Equação de Diferenças Recursiva: y_IIR[{n_val}] = "
        f"sum_{{k=0}}^{{{N_iir}}} b_k * x[{n_val}-k] - sum_{{m=1}}^{{{N_iir}}} a_m * y_IIR[{n_val}-m]"
    )
    linhas_txt.append("  [A] Parcela Não-Recursiva (Feedforward - Entradas x[n-k]):")
    for t in termos_iir_ff:
        linhas_txt.append(
            f"      k={t['k']}: b_{t['k']} ({t['b_k']:+.8f}) * x[{t['n_menos_k']}] ({t['x_n_menos_k']:,.2f}) = {t['produto']:+,.4f}"
        )
    linhas_txt.append(f"      Soma Feedforward (FF) = {soma_ff:+,.4f}")
    linhas_txt.append("  [B] Parcela Recursiva (Feedback - Saídas Anteriores y_IIR[n-m]):")
    for t in termos_iir_fb:
        linhas_txt.append(
            f"      m={t['m']}: a_{t['m']} ({t['a_m']:+.8f}) * y_IIR[{t['n_menos_m']}] ({t['y_n_menos_m']:,.4f}) = {t['produto']:+,.4f}"
        )
    linhas_txt.append(f"      Soma Feedback (FB) = {soma_fb:+,.4f}")
    linhas_txt.append(f"  [C] Resultado Recursivo Final:")
    linhas_txt.append(f"      y_IIR[{n_val}] = FF - FB = ({soma_ff:+,.4f}) - ({soma_fb:+,.4f}) = {y_iir_calc:,.4f} pts")
    linhas_txt.append("")

    # Bloco 5: Resíduos e Escore-Z Causal
    linhas_txt.append("-" * 88)
    linhas_txt.append(f"5. EXTRAÇÃO DO RESÍDUO PASSA-ALTAS r[n] = x[n] - y[n] E ESCORE-Z CAUSAL (|Z_r[n]| > {limiar_k:.2f})")
    linhas_txt.append("-" * 88)
    for chave, info in residuos_z.items():
        status_str = f"ALERTA DISPARADO ({info['tipo_choque']})" if info["anomalia_detectada"] else "Normal (Dentro da Banda Causal)"
        linhas_txt.append(f"  * {info['rotulo']}:")
        linhas_txt.append(f"      r[{n_val}] = x[{n_val}] - y[{n_val}] = {x_n0:,.2f} - {info['y_n']:,.4f} = {info['r_n']:+,.4f} pts")
        linhas_txt.append(f"      Média Causal mu_r[{n_val}] = {info['mu_r_n']:+,.4f} pts | Desvio Causal sigma_r[{n_val}] = {info['sigma_r_n']:,.4f} pts")
        linhas_txt.append(
            f"      Z_r[{n_val}] = (r[{n_val}] - mu_r[{n_val}]) / sigma_r[{n_val}] = "
            f"({info['r_n']:+,.4f} - ({info['mu_r_n']:+,.4f})) / {info['sigma_r_n']:,.4f} = {info['z_score']:+.4f} sigma"
        )
        linhas_txt.append(f"      Verificação |{info['z_score']:+.4f}| > {limiar_k:.2f}: {status_str}")
    linhas_txt.append("=" * 88)

    return {
        "indice_posicao": int(idx_pos),
        "n": int(n_val),
        "data": data_val,
        "fechamento_x_n": float(x_n0),
        "retorno_pct_n": float(df_reset["Retorno_Pct"].iloc[idx_pos]),
        "mm3_didatico": {
            "x_n": float(x_n0),
            "x_n_1": float(x_n1),
            "x_n_2": float(x_n2),
            "soma": float(soma_mm3),
            "y_mm3": float(y_mm3_val),
        },
        "media_movel_operacional": {
            "M": int(M_mm),
            "termos": termos_mm,
            "soma_x": float(soma_mm),
            "y_mm": float(y_mm_calc),
        },
        "fir_hamming": {
            "N_fir": int(N_fir),
            "termos": termos_fir,
            "y_fir": float(y_fir_calc),
        },
        "iir_butterworth": {
            "N_iir": int(N_iir),
            "termos_feedforward": termos_iir_ff,
            "termos_feedback": termos_iir_fb,
            "soma_feedforward": float(soma_ff),
            "soma_feedback": float(soma_fb),
            "y_iir": float(y_iir_calc),
        },
        "residuos_e_z_score": residuos_z,
        "texto_formatado": "\n".join(linhas_txt),
    }


if __name__ == "__main__":
    from dados import carregar_dados_ibovespa

    df_base = carregar_dados_ibovespa(forcar_download=False)
    res = executar_pipeline_analise(df_base)

    print("\n=== VALIDAÇÃO DO MÓDULO analise.py ===")
    for nome_f, dz in res["dominio_z"].items():
        print(
            f"  [{nome_f}] Ordem Num={dz['ordem_numerador_M']}, Ordem Den={dz['ordem_denominador_N']}, "
            f"max|p_k|={dz['max_modulo_polo']:.6f}, Margem={dz['margem_estabilidade']:.6f}, BIBO={dz['bibo_estavel']}"
        )

    print("\n=== ATENUAÇÃO ESPECTRAL HF (f > fc) NA SÉRIE REAL DO IBOVESPA ===")
    for nome_f, esp in res["espectro_fft"].items():
        print(
            f"  [{nome_f}] Atenuação HF = {esp['atenuacao_hf_db']:.2f} dB "
            f"(Redução de energia HF = {esp['reducao_energia_hf_pct']:.2f}%)"
        )

    print("\n=== EXPERIMENTO CONTROLADO (RMSE E SNR COM GROUND TRUTH CALIBRADO) ===")
    exp = res["experimento_snr_rmse"]
    print(f"  Entrada Ruidosa: RMSE_in = {exp['rmse_entrada_ruidosa']:.2f} pts | SNR_in = {exp['snr_entrada_db']:.2f} dB")
    for nome_f in ["media_movel", "fir_hamming", "iir_butterworth"]:
        m = exp[nome_f]
        print(
            f"  [{nome_f}] Causal Direto: RMSE={m['rmse_causal_direto']:.2f}, SNR_out={m['snr_out_causal_direto_db']:.2f} dB | "
            f"Compensado (tau={m['atraso_compensado_inteiro_amostras']}d): RMSE={m['rmse_compensado_atraso']:.2f}, "
            f"SNR_out={m['snr_out_compensado_atraso_db']:.2f} dB (Ganho={m['ganho_snr_compensado_atraso_db']:+.2f} dB)"
        )

    passo = calcular_passo_a_passo_amostra(df_base, res, data_alvo="2020-03-12")
    print("\n" + passo["texto_formatado"])
