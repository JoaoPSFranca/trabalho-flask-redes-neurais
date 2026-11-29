"""Aplicação web Flask para treinamento e análise interativa de redes neurais."""

from __future__ import annotations

import json
import math
import uuid
from collections import OrderedDict
from typing import Any

import numpy as np
from flask import Flask, Response, render_template, request

from dados import (
    BASES_EMBUTIDAS,
    ConjuntoDados,
    ErroValidacaoDados,
    carregar_e_preparar_dados,
    listar_atributos_embutidos,
    parse_csv_upload,
)
from graficos import montar_todos_graficos
from modelos import (
    NOMES_ATIVACOES,
    ErroValidacaoModelo,
    ResultadoTreino,
    calcular_passo_manual,
    executar_treinamento,
    prever_amostra,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

# Cache em memória para manter a base CSV enviada entre requisições sem reiniciar o servidor (RF2)
_CSV_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_CACHE_CSV = 8

# Cache LRU de execuções treinadas para suportar /api/prever e /api/passo-manual
_RUN_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_CACHE_RUNS = 8

_ATRIBUTOS_EMBUTIDOS = listar_atributos_embutidos()


def _guardar_csv_cache(dados_csv: dict[str, Any]) -> str:
    token = uuid.uuid4().hex[:12]
    _CSV_CACHE[token] = dados_csv
    _CSV_CACHE.move_to_end(token)
    while len(_CSV_CACHE) > _MAX_CACHE_CSV:
        _CSV_CACHE.popitem(last=False)
    return token


def _obter_csv_cache(token: str | None) -> dict[str, Any] | None:
    if token and token in _CSV_CACHE:
        _CSV_CACHE.move_to_end(token)
        return _CSV_CACHE[token]
    if _CSV_CACHE:
        ultima_chave = next(reversed(_CSV_CACHE))
        return _CSV_CACHE[ultima_chave]
    return None


def _guardar_run_cache(dados: ConjuntoDados, resultado: ResultadoTreino) -> str:
    run_id = uuid.uuid4().hex[:12]
    _RUN_CACHE[run_id] = {"dados": dados, "resultado": resultado}
    _RUN_CACHE.move_to_end(run_id)
    while len(_RUN_CACHE) > _MAX_CACHE_RUNS:
        _RUN_CACHE.popitem(last=False)
    return run_id


def _obter_run_cache(run_id: str | None) -> dict[str, Any] | None:
    if run_id and run_id in _RUN_CACHE:
        _RUN_CACHE.move_to_end(run_id)
        return _RUN_CACHE[run_id]
    return None


def _estado_inicial_formulario() -> dict[str, Any]:
    return {
        "modelo": "perceptron",
        "base": "iris",
        "ativacao": "sigmoide",
        "taxa_aprendizado": "0.1",
        "epocas": "50",
        "tamanho_lote": "16",
        "prop_teste": "25",
        "semente": "42",
        "attr_x": "0",
        "attr_y": "1",
        "n_camadas_ocultas": "2",
        "neuronios_ocultos": "16, 8",
        "num_filtros": "8",
        "tamanho_kernel": "3",
        "csv_token": "",
        "csv_nome": "",
    }


def _converter_int(valor: str, campo: str) -> int:
    try:
        return int(str(valor).strip())
    except (TypeError, ValueError) as exc:
        raise ErroValidacaoModelo(f"Valor inválido para '{campo}': informe um número inteiro.") from exc


def _converter_float(valor: str, campo: str) -> float:
    try:
        texto = str(valor).strip().replace(",", ".")
        num = float(texto)
    except (TypeError, ValueError) as exc:
        raise ErroValidacaoModelo(f"Valor inválido para '{campo}': informe um número válido.") from exc
    if not math.isfinite(num):
        raise ErroValidacaoModelo(f"Valor inválido para '{campo}': informe um número finito.")
    return num


def _sanitizar_json(obj: Any) -> Any:
    """Converte recursivamente arrays/escalares NumPy para tipos Python puros sem NaN/Inf."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitizar_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitizar_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitizar_json(v) for v in obj]
    return obj


def _resposta_json(payload: dict[str, Any], status: int = 200) -> Response:
    """Retorna resposta JSON estrita (sem NaN/Infinity) com charset UTF-8."""
    corpo = json.dumps(_sanitizar_json(payload), ensure_ascii=False, allow_nan=False)
    return Response(corpo, status=status, mimetype="application/json")


def _montar_payload_api(
    run_id: str,
    form_state: dict[str, Any],
    csv_atributos: list[str],
    dados: ConjuntoDados,
    resultado: ResultadoTreino,
    graficos: dict[str, str | None],
) -> dict[str, Any]:
    """Serializa o resultado completo de treinamento no contrato JSON da aplicação."""
    return _sanitizar_json(
        {
            "ok": True,
            "run_id": run_id,
            "csv_token": form_state.get("csv_token", ""),
            "csv_nome": form_state.get("csv_nome", ""),
            "csv_atributos": list(csv_atributos),
            "dados": {
                "nome": dados.nome,
                "chave": dados.chave,
                "tipo": dados.tipo,
                "total_amostras": int(dados.total_amostras),
                "n_treino": int(len(dados.X_treino)),
                "n_teste": int(len(dados.X_teste)),
                "nomes_atributos": list(dados.nomes_atributos),
                "nomes_classes": list(dados.nomes_classes),
                "escala_info": dados.escala_info,
                "subconjunto_info": dados.subconjunto_info,
                "estatisticas_atributos": dados.estatisticas_atributos,
            },
            "resultado": {
                "modelo": resultado.modelo,
                "modelo_nome": resultado.modelo_nome,
                "ativacao": resultado.ativacao,
                "ativacao_nome": resultado.ativacao_nome,
                "arquitetura_resumo": resultado.arquitetura_resumo,
                "total_parametros": int(resultado.total_parametros),
                "epocas_solicitadas": int(resultado.epocas_solicitadas),
                "epocas_executadas": int(resultado.epocas_executadas),
                "convergiu": resultado.convergiu,
                "tempo_treino_seg": float(resultado.tempo_treino_seg),
                "acuracia_treino": float(resultado.acuracia_treino),
                "acuracia_teste": float(resultado.acuracia_teste),
                "perda_final": float(resultado.perda_final),
                "nome_perda": resultado.nome_perda,
                "matriz_confusao": resultado.matriz_confusao,
                "epocas_eixo": resultado.epocas_eixo,
                "historico_perda": resultado.historico_perda,
                "historico_acc_treino": resultado.historico_acc_treino,
                "historico_acc_teste": resultado.historico_acc_teste,
                "unidade_foco_titulo": resultado.unidade_foco_titulo,
                "nomes_pesos_foco": resultado.nomes_pesos_foco,
                "historico_foco": resultado.historico_foco,
                "tabela_epocas_foco": resultado.tabela_epocas_foco,
                "tabela_inicial_final": resultado.tabela_inicial_final,
                "normas_variacao_camadas": resultado.normas_variacao_camadas,
                "resumo_normas_camadas": resultado.resumo_normas_camadas,
                "observacoes": resultado.observacoes,
                "fronteira_interativa": resultado.fronteira_interativa,
                "filtros_interativos": resultado.filtros_interativos,
                "passo_manual_disponivel": bool(resultado.passo_manual_disponivel),
            },
            "graficos": graficos,
        }
    )


def _processar_treino(
    form_data: Any,
    files_data: Any,
) -> tuple[dict[str, Any], list[str], ConjuntoDados, ResultadoTreino, dict[str, str | None], dict[str, Any]]:
    """Valida formulário, gerencia cache CSV, treina o modelo e registra a execução no cache LRU."""
    form_state = _estado_inicial_formulario()
    for chave in list(form_state.keys()):
        if chave in form_data:
            form_state[chave] = str(form_data[chave]).strip()

    csv_atributos: list[str] = []
    token_atual = form_state.get("csv_token") or ""
    csv_atual = _obter_csv_cache(token_atual) if token_atual else None
    if csv_atual is not None:
        form_state["csv_nome"] = csv_atual["nome"]
        csv_atributos = list(csv_atual["nomes_atributos"])

    arquivo = files_data.get("arquivo_csv") if files_data else None
    if arquivo and arquivo.filename:
        conteudo = arquivo.read()
        csv_atual = parse_csv_upload(conteudo, arquivo.filename)
        token_atual = _guardar_csv_cache(csv_atual)
        form_state["csv_token"] = token_atual
        form_state["csv_nome"] = csv_atual["nome"]
        csv_atributos = list(csv_atual["nomes_atributos"])
    elif form_state["base"] == "csv" and csv_atual is None:
        csv_atual = _obter_csv_cache(None)
        if csv_atual is not None:
            form_state["csv_nome"] = csv_atual["nome"]
            csv_atributos = list(csv_atual["nomes_atributos"])

    taxa = _converter_float(form_state["taxa_aprendizado"], "Taxa de aprendizado")
    epocas = _converter_int(form_state["epocas"], "Épocas")
    lote = _converter_int(form_state["tamanho_lote"], "Tamanho do lote")
    prop_teste_pct = _converter_float(form_state["prop_teste"], "Proporção de teste (%)")
    semente = _converter_int(form_state["semente"], "Semente aleatória")
    attr_x = _converter_int(form_state.get("attr_x", "0"), "Atributo X")
    attr_y = _converter_int(form_state.get("attr_y", "1"), "Atributo Y")
    n_camadas_ocultas = _converter_int(
        form_state.get("n_camadas_ocultas", "2"), "Camadas ocultas do MLP"
    )
    num_filtros = _converter_int(
        form_state.get("num_filtros", "8"), "Número de filtros da CNN"
    )
    tamanho_kernel = _converter_int(
        form_state.get("tamanho_kernel", "3"), "Tamanho do kernel da CNN"
    )

    dados = carregar_e_preparar_dados(
        chave_base=form_state["base"],
        prop_teste=prop_teste_pct / 100.0,
        semente=semente,
        csv_cache=csv_atual,
    )

    config = {
        "modelo": form_state["modelo"],
        "ativacao": form_state["ativacao"],
        "taxa_aprendizado": taxa,
        "epocas": epocas,
        "tamanho_lote": lote,
        "semente": semente,
        "attr_x": attr_x,
        "attr_y": attr_y,
        "n_camadas_ocultas": n_camadas_ocultas,
        "neuronios_ocultos": form_state.get("neuronios_ocultos", "16, 8"),
        "num_filtros": num_filtros,
        "tamanho_kernel": tamanho_kernel,
    }
    resultado = executar_treinamento(dados, config)
    graficos = montar_todos_graficos(dados, resultado)
    run_id = _guardar_run_cache(dados, resultado)
    payload_api = _montar_payload_api(run_id, form_state, csv_atributos, dados, resultado, graficos)

    return form_state, csv_atributos, dados, resultado, graficos, payload_api


@app.errorhandler(413)
def erro_arquivo_grande(_exc: Any):
    mensagem = "O arquivo enviado excede o limite máximo de 16 MB."
    if request.path.startswith("/api/"):
        return _resposta_json({"ok": False, "erro": mensagem}, status=413)
    return (
        render_template(
            "index.html",
            form_state=_estado_inicial_formulario(),
            bases=BASES_EMBUTIDAS,
            ativacoes=NOMES_ATIVACOES,
            atributos_json=json.dumps(_ATRIBUTOS_EMBUTIDOS, ensure_ascii=False),
            csv_atributos_json="[]",
            erro=mensagem,
            dados=None,
            resultado=None,
            graficos=None,
            resultado_json="null",
        ),
        413,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    form_state = _estado_inicial_formulario()
    erro: str | None = None
    resultado = None
    graficos = None
    dados = None
    csv_atributos: list[str] = []
    resultado_json = "null"

    if request.method == "POST":
        for chave in list(form_state.keys()):
            if chave in request.form:
                form_state[chave] = request.form[chave].strip()

        token_atual = form_state.get("csv_token") or ""
        csv_atual = _obter_csv_cache(token_atual) if token_atual else None
        if csv_atual is not None:
            form_state["csv_nome"] = csv_atual["nome"]
            csv_atributos = list(csv_atual["nomes_atributos"])

        try:
            form_state, csv_atributos, dados, resultado, graficos, payload_api = _processar_treino(
                request.form, request.files
            )
            resultado_json = json.dumps(payload_api, ensure_ascii=False, allow_nan=False).replace(
                "</", "<\\/"
            )
        except (ErroValidacaoDados, ErroValidacaoModelo) as exc:
            erro = str(exc)
        except Exception as exc:
            erro = f"Erro inesperado ao processar o treinamento: {exc}"

    return render_template(
        "index.html",
        form_state=form_state,
        bases=BASES_EMBUTIDAS,
        ativacoes=NOMES_ATIVACOES,
        atributos_json=json.dumps(_ATRIBUTOS_EMBUTIDOS, ensure_ascii=False),
        csv_atributos_json=json.dumps(csv_atributos, ensure_ascii=False),
        erro=erro,
        dados=dados,
        resultado=resultado,
        graficos=graficos,
        resultado_json=resultado_json,
    )


@app.route("/api/treinar", methods=["POST"])
def api_treinar() -> Response:
    """Treina um modelo e retorna métricas, históricos, dados interativos e gráficos em JSON."""
    try:
        _, _, _, _, _, payload_api = _processar_treino(request.form, request.files)
        return _resposta_json(payload_api, status=200)
    except (ErroValidacaoDados, ErroValidacaoModelo) as exc:
        return _resposta_json({"ok": False, "erro": str(exc)}, status=400)
    except Exception as exc:
        return _resposta_json(
            {"ok": False, "erro": f"Erro inesperado ao processar o treinamento: {exc}"},
            status=400,
        )


@app.route("/api/prever", methods=["POST"])
def api_prever() -> Response:
    """Executa inferência ao vivo sobre o modelo treinado identificado por run_id."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _resposta_json(
            {"ok": False, "erro": "Corpo JSON inválido. Envie run_id e valores (ou amostra_teste_idx)."},
            status=400,
        )

    run_id = payload.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        return _resposta_json({"ok": False, "erro": "Campo 'run_id' é obrigatório."}, status=400)

    entrada = _obter_run_cache(run_id.strip())
    if entrada is None:
        return _resposta_json(
            {
                "ok": False,
                "erro": "Execução não encontrada no cache (ou expirada). Treine o modelo novamente.",
            },
            status=400,
        )

    try:
        pred = prever_amostra(entrada["dados"], entrada["resultado"], payload)
        return _resposta_json({"ok": True, **pred}, status=200)
    except (ErroValidacaoDados, ErroValidacaoModelo, ValueError, TypeError) as exc:
        return _resposta_json({"ok": False, "erro": str(exc)}, status=400)
    except Exception as exc:
        return _resposta_json({"ok": False, "erro": f"Erro ao calcular previsão: {exc}"}, status=400)


@app.route("/api/passo-manual", methods=["POST"])
def api_passo_manual() -> Response:
    """Retorna o passo a passo da 1ª atualização do Perceptron a partir dos pesos iniciais (Seção 7.1)."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _resposta_json(
            {"ok": False, "erro": "Corpo JSON inválido. Envie run_id e amostra_idx."},
            status=400,
        )

    run_id = payload.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        return _resposta_json({"ok": False, "erro": "Campo 'run_id' é obrigatório."}, status=400)

    entrada = _obter_run_cache(run_id.strip())
    if entrada is None:
        return _resposta_json(
            {
                "ok": False,
                "erro": "Execução não encontrada no cache (ou expirada). Treine o modelo novamente.",
            },
            status=400,
        )

    try:
        amostra_idx = payload.get("amostra_idx", 0)
        passo = calcular_passo_manual(entrada["dados"], entrada["resultado"], amostra_idx)
        return _resposta_json({"ok": True, **passo}, status=200)
    except (ErroValidacaoDados, ErroValidacaoModelo, ValueError, TypeError) as exc:
        return _resposta_json({"ok": False, "erro": str(exc)}, status=400)
    except Exception as exc:
        return _resposta_json(
            {"ok": False, "erro": f"Erro ao calcular passo manual: {exc}"},
            status=400,
        )


if __name__ == "__main__":
    app.run(debug=True)
