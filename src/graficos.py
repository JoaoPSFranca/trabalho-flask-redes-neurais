"""Geração de gráficos Matplotlib convertidos em base64 PNG para exibição no Flask."""

from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dados import ConjuntoDados
from modelos import ResultadoTreino

# Tipografia e estilo global limpo para tema claro moderno
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial", "Helvetica"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#334155",
        "axes.titlecolor": "#0F172A",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "grid.color": "#CBD5E1",
        "figure.facecolor": "#FFFFFF",
    }
)

COR_TITULO = "#0F172A"
COR_SUBTITULO = "#475569"
COR_FUNDO_EIXO = "#FAFBFD"
COR_PERDA = "#DC2626"
COR_ACC_TREINO = "#2563EB"
COR_ACC_TESTE = "#059669"

CORES_CURVAS = [
    "#2563EB",  # Azul royal
    "#059669",  # Esmeralda
    "#D97706",  # Âmbar
    "#DC2626",  # Carmesim
    "#7C3AED",  # Violeta
    "#0891B2",  # Ciano
    "#DB2777",  # Rosa
    "#4F46E5",  # Índigo
    "#475569",  # Ardósia
]


def _estilizar_eixo(ax: plt.Axes, remover_topo_dir: bool = True, grade: bool = True) -> None:
    """Aplica acabamento visual limpo com margens suaves e bordas discretas."""
    ax.set_facecolor(COR_FUNDO_EIXO)
    if remover_topo_dir:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for lado in ("left", "bottom", "top", "right"):
        if lado in ax.spines and ax.spines[lado].get_visible():
            ax.spines[lado].set_color("#CBD5E1")
            ax.spines[lado].set_linewidth(0.9)
    ax.tick_params(axis="both", labelsize=8.8, colors="#475569", length=3.5, width=0.8)
    if grade:
        ax.grid(True, linestyle="--", linewidth=0.75, alpha=0.5, color="#CBD5E1")
        ax.set_axisbelow(True)


def _fig_para_base64(fig: plt.Figure) -> str:
    """Converte uma figura Matplotlib em string PNG base64 e libera memória."""
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", pad_inches=0.18, facecolor="#FFFFFF")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("ascii")
    finally:
        plt.close(fig)


def grafico_perda_acuracia(resultado: ResultadoTreino) -> str:
    """Gráfico lado a lado com perda e acurácia (treino e teste) por época."""
    epocas = resultado.epocas_eixo
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    marcador = "o" if len(epocas) <= 20 else None

    ax1.plot(
        epocas,
        resultado.historico_perda,
        color=COR_PERDA,
        lw=2.3,
        marker=marcador,
        markersize=4.5,
        markerfacecolor="#FFFFFF",
        markeredgewidth=1.6,
    )
    ax1.fill_between(epocas, resultado.historico_perda, min(resultado.historico_perda), color=COR_PERDA, alpha=0.07)
    ax1.set_title("Perda ao longo das épocas", fontsize=11.5, fontweight="bold", color=COR_TITULO, pad=10)
    ax1.set_xlabel("Época (0 = inicial)", fontsize=9.5, labelpad=6)
    ax1.set_ylabel(resultado.nome_perda, fontsize=9.5, labelpad=6)
    _estilizar_eixo(ax1)

    acc_tr_pct = [a * 100.0 for a in resultado.historico_acc_treino]
    acc_te_pct = [a * 100.0 for a in resultado.historico_acc_teste]
    ax2.plot(
        epocas,
        acc_tr_pct,
        color=COR_ACC_TREINO,
        lw=2.3,
        marker=marcador,
        markersize=4.5,
        markerfacecolor="#FFFFFF",
        markeredgewidth=1.6,
        label="Treino",
    )
    ax2.plot(
        epocas,
        acc_te_pct,
        color=COR_ACC_TESTE,
        lw=2.3,
        linestyle="--",
        marker=marcador,
        markersize=4.5,
        markerfacecolor="#FFFFFF",
        markeredgewidth=1.6,
        label="Teste",
    )
    ax2.set_title("Acurácia por época", fontsize=11.5, fontweight="bold", color=COR_TITULO, pad=10)
    ax2.set_xlabel("Época (0 = inicial)", fontsize=9.5, labelpad=6)
    ax2.set_ylabel("Acurácia (%)", fontsize=9.5, labelpad=6)
    ax2.set_ylim(-3, 105)
    _estilizar_eixo(ax2)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.95, fontsize=9, loc="lower right")

    fig.tight_layout(w_pad=2.4)
    return _fig_para_base64(fig)


def grafico_matriz_confusao(cm: np.ndarray, nomes_classes: list[str]) -> str:
    """Matriz de confusão do conjunto de teste com valores anotados."""
    n = len(nomes_classes)
    lado = max(4.5, min(7.8, 3.5 + 0.46 * n))
    fig, ax = plt.subplots(figsize=(lado + 0.7, lado))

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_edgecolor("#E2E8F0")
    cbar.ax.tick_params(labelsize=8.5, colors="#475569")

    rotulos = [c if len(c) <= 14 else c[:12] + "…" for c in nomes_classes]
    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=rotulos,
        yticklabels=rotulos,
    )
    ax.set_xlabel("Classe prevista", fontsize=9.5, labelpad=8, color="#334155")
    ax.set_ylabel("Classe real", fontsize=9.5, labelpad=8, color="#334155")
    ax.set_title("Matriz de confusão (conjunto de teste)", fontsize=11.2, fontweight="bold", color=COR_TITULO, pad=10)

    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(0.9)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    if n > 4:
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

    limiar = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="#FFFFFF" if cm[i, j] > limiar else "#0F172A",
                fontsize=9 if n >= 8 else 11,
                fontweight="bold",
            )

    fig.tight_layout()
    return _fig_para_base64(fig)


def grafico_evolucao_parametros(resultado: ResultadoTreino) -> str:
    """Gráfico de linhas com a trajetória dos primeiros pesos e do bias ao longo das épocas."""
    hist = resultado.historico_foco
    epocas = [r["epoca"] for r in hist]
    biases = [r["bias"] for r in hist]
    matriz_pesos = np.array([r["pesos"] for r in hist])  # (E+1, d)

    max_curvas = min(9, matriz_pesos.shape[1])
    fig, ax = plt.subplots(figsize=(10.8, 4.4))
    marcador = "o" if len(epocas) <= 18 else None

    for j in range(max_curvas):
        nome = resultado.nomes_pesos_foco[j]
        rotulo = f"w[{nome}]" if len(nome) <= 22 else f"w{j + 1} [{nome[:19]}…]"
        ax.plot(
            epocas,
            matriz_pesos[:, j],
            color=CORES_CURVAS[j % len(CORES_CURVAS)],
            lw=2.1,
            marker=marcador,
            markersize=4,
            label=rotulo,
        )

    ax.plot(
        epocas,
        biases,
        color="#0F172A",
        lw=2.3,
        linestyle="--",
        marker=marcador,
        markersize=4,
        label="bias",
    )

    ax.axhline(0.0, color="#94A3B8", lw=0.9, linestyle=":")
    ax.set_title(
        f"Ajuste dos parâmetros — {resultado.unidade_foco_titulo}",
        fontsize=11.5,
        fontweight="bold",
        color=COR_TITULO,
        pad=10,
    )
    ax.set_xlabel("Época (0 = valores iniciais)", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Valor do parâmetro", fontsize=9.5, labelpad=6)
    _estilizar_eixo(ax)
    ax.legend(
        ncol=2 if max_curvas > 3 else 1,
        fontsize=8.5,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        framealpha=0.94,
    )

    fig.tight_layout()
    return _fig_para_base64(fig)


def grafico_norma_camadas(resultado: ResultadoTreino) -> str:
    """Gráfico da norma L2 da variação dos pesos por época em cada camada."""
    fig, ax = plt.subplots(figsize=(10.8, 4.0))
    for idx, (camada, valores) in enumerate(resultado.normas_variacao_camadas.items()):
        epocas = list(range(1, len(valores) + 1))
        marcador = "o" if len(epocas) <= 20 else None
        cor = CORES_CURVAS[idx % len(CORES_CURVAS)]
        ax.plot(
            epocas,
            valores,
            color=cor,
            lw=2.2,
            marker=marcador,
            markersize=4.2,
            markerfacecolor="#FFFFFF",
            markeredgewidth=1.4,
            label=camada,
        )

    ax.set_title(
        "Norma da variação dos pesos por época (||W(t) − W(t−1)||₂)",
        fontsize=11.5,
        fontweight="bold",
        color=COR_TITULO,
        pad=10,
    )
    ax.set_xlabel("Época", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Norma L2 da variação", fontsize=9.5, labelpad=6)
    _estilizar_eixo(ax)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.94, fontsize=9)

    fig.tight_layout()
    return _fig_para_base64(fig)


def grafico_fronteira_perceptron(dados: ConjuntoDados, resultado: ResultadoTreino) -> str | None:
    """Desenha a reta da fronteira de decisão do Perceptron em épocas selecionadas sobre o treino."""
    info = resultado.fronteira_perceptron
    if not info:
        return None

    ix = info["attr_x_idx"]
    iy = info["attr_y_idx"]
    retas = info["retas"]
    n_paineis = len(retas)

    X_tr = dados.X_treino
    y_tr = dados.y_treino
    x_vals = X_tr[:, ix]
    y_vals = X_tr[:, iy]
    pad_x = max(0.35, 0.1 * float(x_vals.max() - x_vals.min()))
    pad_y = max(0.35, 0.1 * float(y_vals.max() - y_vals.min()))
    xlim = (float(x_vals.min()) - pad_x, float(x_vals.max()) + pad_x)
    ylim = (float(y_vals.min()) - pad_y, float(y_vals.max()) + pad_y)
    xs_grid = np.linspace(xlim[0], xlim[1], 250)

    fig, axes = plt.subplots(1, n_paineis, figsize=(4.2 * n_paineis, 4.25), sharex=True, sharey=True)
    if n_paineis == 1:
        axes = [axes]

    marcadores = ["o", "s", "^", "D", "v", "P", "*", "X", "<", ">"]
    n_classes = len(dados.nomes_classes)

    for idx_ax, (ax, reta) in enumerate(zip(axes, retas)):
        for c in range(n_classes):
            mascara = y_tr == c
            if not np.any(mascara):
                continue
            rotulo = dados.nomes_classes[c] if idx_ax == 0 and n_classes <= 6 else None
            ax.scatter(
                x_vals[mascara],
                y_vals[mascara],
                s=30,
                alpha=0.84,
                color=CORES_CURVAS[c % len(CORES_CURVAS)],
                marker=marcadores[c % len(marcadores)],
                edgecolors="#FFFFFF",
                linewidths=0.6,
                label=rotulo,
                zorder=3,
            )

        wx, wy, b = reta["w_x"], reta["w_y"], reta["bias"]
        if abs(wy) > 1e-8:
            ys_linha = -(wx * xs_grid + b) / wy
            ax.plot(
                xs_grid,
                ys_linha,
                color="#0F172A",
                lw=2.2,
                linestyle="--",
                label="Fronteira" if idx_ax == 0 else None,
                zorder=4,
            )
        elif abs(wx) > 1e-8:
            x_vert = -b / wx
            ax.axvline(
                x_vert,
                color="#0F172A",
                lw=2.2,
                linestyle="--",
                label="Fronteira" if idx_ax == 0 else None,
                zorder=4,
            )
        else:
            ax.text(
                0.5,
                0.5,
                "wx = wy = 0\n(sem reta definida)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8.8,
                color="#475569",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92),
            )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(f"{info['attr_x_nome']} (padron.)", fontsize=8.8, labelpad=5)
        if idx_ax == 0:
            ax.set_ylabel(f"{info['attr_y_nome']} (padron.)", fontsize=8.8, labelpad=5)
        titulo_ep = "Inicial (época 0)" if reta["epoca"] == 0 else f"Época {reta['epoca']}"
        ax.set_title(
            f"{titulo_ep}\nAcur. treino: {reta['acc_treino']:.1%}",
            fontsize=10.2,
            fontweight="bold",
            color=COR_TITULO,
            pad=8,
        )
        _estilizar_eixo(ax)

    if n_classes <= 6:
        axes[0].legend(fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.94, loc="best")

    fig.suptitle(info["subtitulo"], fontsize=10.5, y=1.03, color=COR_SUBTITULO)
    fig.tight_layout(w_pad=1.6)
    return _fig_para_base64(fig)


def grafico_mapa_pesos(mapas_pesos: dict[str, Any] | None) -> str | None:
    """Compara mapa de calor dos pesos iniciais, finais e variação (Δ)."""
    if not mapas_pesos:
        return None

    W_ini = np.asarray(mapas_pesos["W_inicial"], dtype=float)
    W_fim = np.asarray(mapas_pesos["W_final"], dtype=float)
    W_delta = W_fim - W_ini

    lim = max(float(np.max(np.abs(W_ini))), float(np.max(np.abs(W_fim))), 1e-6)
    lim_d = max(float(np.max(np.abs(W_delta))), 1e-6)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13.2, max(3.8, min(6.2, 2.3 + 0.36 * W_ini.shape[0])))
    )

    labels_x = mapas_pesos.get("labels_x") or []
    labels_y = mapas_pesos.get("labels_y") or []

    for ax, mat, titulo, vlim, cmap in (
        (ax1, W_ini, "Inicial (Época 0)", lim, "RdBu_r"),
        (ax2, W_fim, "Final", lim, "RdBu_r"),
        (ax3, W_delta, "Variação (Δ = Final − Inicial)", lim_d, "PiYG"),
    ):
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-vlim, vmax=vlim)
        ax.set_title(titulo, fontsize=10.5, fontweight="bold", color=COR_TITULO, pad=9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(0.8)
        if 0 < len(labels_x) <= 10 and len(labels_x) == mat.shape[1]:
            ax.set_xticks(range(len(labels_x)))
            ax.set_xticklabels(
                [l[:12] + "…" if len(l) > 12 else l for l in labels_x],
                rotation=30,
                ha="right",
                fontsize=8.2,
            )
        else:
            ax.set_xlabel("Entradas / Atributos", fontsize=8.8)
        if ax is ax1:
            if 0 < len(labels_y) <= 12 and len(labels_y) == mat.shape[0]:
                ax.set_yticks(range(len(labels_y)))
                ax.set_yticklabels(labels_y, fontsize=8.2)
            else:
                ax.set_ylabel("Neurônios", fontsize=8.8)
        if mat.shape[0] <= 10 and mat.shape[1] <= 10:
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    ax.text(
                        c,
                        r,
                        f"{mat[r, c]:+.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        fontweight="normal",
                        color="#FFFFFF" if abs(mat[r, c]) > 0.58 * vlim else "#0F172A",
                    )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.outline.set_edgecolor("#E2E8F0")
        cbar.ax.tick_params(labelsize=8, colors="#475569")

    fig.suptitle(
        mapas_pesos.get("titulo", "Mapa de pesos inicial x final"),
        fontsize=11.6,
        fontweight="bold",
        y=1.03,
        color=COR_TITULO,
    )
    fig.tight_layout(w_pad=1.8)
    return _fig_para_base64(fig)


def grafico_filtros_cnn(filtros_cnn: dict[str, Any] | None) -> str | None:
    """Visualiza todos os kernels da CNN antes (época 0), depois e sua variação (Δ)."""
    if not filtros_cnn:
        return None

    k_ini = np.asarray(filtros_cnn["kernels_iniciais"], dtype=float)
    k_fim = np.asarray(filtros_cnn["kernels_finais"], dtype=float)
    k_del = k_fim - k_ini
    n_filtros, kh, kw = k_ini.shape

    vlim = max(float(np.max(np.abs(k_ini))), float(np.max(np.abs(k_fim))), 1e-6)
    vlim_d = max(float(np.max(np.abs(k_del))), 1e-6)

    fig, axes = plt.subplots(3, n_filtros, figsize=(max(6.8, 1.9 * n_filtros), 6.2))
    if n_filtros == 1:
        axes = axes.reshape(3, 1)

    linhas_info = [
        ("Inicial\n(Época 0)", k_ini, vlim, "RdBu_r"),
        ("Final\n(Treinado)", k_fim, vlim, "RdBu_r"),
        ("Variação\n(Δ)", k_del, vlim_d, "PiYG"),
    ]

    anotar = kh <= 5 and kw <= 5 and n_filtros <= 12
    for row_idx, (rotulo_linha, bloco, lim_cur, cmap) in enumerate(linhas_info):
        for col_idx in range(n_filtros):
            ax = axes[row_idx, col_idx]
            mat = bloco[col_idx]
            ax.imshow(mat, cmap=cmap, vmin=-lim_cur, vmax=lim_cur, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")
                spine.set_linewidth(0.8)
            if row_idx == 0:
                ax.set_title(f"Filtro {col_idx + 1}", fontsize=9.5, fontweight="bold", color=COR_TITULO, pad=6)
            if col_idx == 0:
                ax.set_ylabel(rotulo_linha, fontsize=9, fontweight="bold", color=COR_TITULO, labelpad=8)
            if anotar:
                for r in range(kh):
                    for c in range(kw):
                        ax.text(
                            c,
                            r,
                            f"{mat[r, c]:+.2f}",
                            ha="center",
                            va="center",
                            fontsize=6.6 if n_filtros > 8 else 7.4,
                            color="#FFFFFF" if abs(mat[r, c]) > 0.56 * lim_cur else "#0F172A",
                        )

    fig.suptitle(
        "Filtros (kernels) da CNN — Antes vs Depois do Treinamento e Variação (Δ)",
        fontsize=11.6,
        fontweight="bold",
        color=COR_TITULO,
        y=1.02,
    )
    fig.tight_layout()
    return _fig_para_base64(fig)


def grafico_mapas_ativacao_cnn(filtros_cnn: dict[str, Any] | None) -> str | None:
    """Mostra uma imagem real do teste e os mapas de características após a convolução treinada."""
    if not filtros_cnn or "mapas_ativacao" not in filtros_cnn:
        return None

    img = np.asarray(filtros_cnn["amostra_imagem"], dtype=float)
    mapas = np.asarray(filtros_cnn["mapas_ativacao"], dtype=float)
    n_mostrar = min(len(mapas), 8)

    fig, axes = plt.subplots(1, n_mostrar + 1, figsize=(max(7.8, 1.7 * (n_mostrar + 1)), 2.6))
    axes[0].imshow(img, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title(
        f"Teste\nReal: {filtros_cnn['amostra_real']} | Prev: {filtros_cnn['amostra_prevista']}",
        fontsize=8.6,
        fontweight="bold",
        color=COR_TITULO,
        pad=6,
    )
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for spine in axes[0].spines.values():
        spine.set_edgecolor("#94A3B8")
        spine.set_linewidth(1.0)

    for i in range(n_mostrar):
        ax = axes[i + 1]
        ax.imshow(mapas[i], cmap="viridis", interpolation="nearest")
        ax.set_title(f"Mapa F{i + 1}", fontsize=8.8, fontweight="bold", color=COR_SUBTITULO, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(0.8)

    fig.suptitle(
        "Exemplo de resposta dos filtros treinados (mapas de características após ativação)",
        fontsize=10.8,
        fontweight="bold",
        color=COR_TITULO,
        y=1.06,
    )
    fig.tight_layout()
    return _fig_para_base64(fig)


def montar_todos_graficos(dados: ConjuntoDados, resultado: ResultadoTreino) -> dict[str, str | None]:
    """Gera todos os gráficos pertinentes ao modelo treinado."""
    return {
        "perda_acuracia": grafico_perda_acuracia(resultado),
        "matriz_confusao": grafico_matriz_confusao(resultado.matriz_confusao, dados.nomes_classes),
        "evolucao_parametros": grafico_evolucao_parametros(resultado),
        "norma_camadas": grafico_norma_camadas(resultado),
        "fronteira_perceptron": grafico_fronteira_perceptron(dados, resultado),
        "mapa_pesos": grafico_mapa_pesos(resultado.mapas_pesos),
        "filtros_cnn": grafico_filtros_cnn(resultado.filtros_cnn),
        "mapas_ativacao_cnn": grafico_mapas_ativacao_cnn(resultado.filtros_cnn),
    }
