"""Testes automatizados para validar todos os requisitos RF1 a RF12 da aplicação Flask."""

from __future__ import annotations

import io
import json
import os
import sys
import unittest

import numpy as np

PASTA_APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PASTA_APP not in sys.path:
    sys.path.insert(0, PASTA_APP)

from app import app  # noqa: E402
from dados import carregar_e_preparar_dados, parse_csv_upload  # noqa: E402
from modelos import executar_treinamento  # noqa: E402


def _gerar_csv_teste(sep: str = ",", classes_texto: bool = False, n_linhas: int = 40) -> bytes:
    rng = np.random.default_rng(7)
    linhas = [f"f1{sep}f2{sep}f3{sep}classe"]
    for i in range(n_linhas):
        c = i % 2
        f1 = rng.normal(loc=2.0 if c else -2.0, scale=0.7)
        f2 = rng.normal(loc=1.0 if c else -1.0, scale=0.8)
        f3 = rng.normal(loc=0.0, scale=1.0)
        if sep == ";":
            s1, s2, s3 = f"{f1:.3f}".replace(".", ","), f"{f2:.3f}".replace(".", ","), f"{f3:.3f}".replace(".", ",")
        else:
            s1, s2, s3 = f"{f1:.3f}", f"{f2:.3f}", f"{f3:.3f}"
        rotulo = ("Positivo" if c else "Negativo") if classes_texto else str(c)
        linhas.append(f"{s1}{sep}{s2}{sep}{s3}{sep}{rotulo}")
    return "\n".join(linhas).encode("utf-8")


class TestesAplicacaoRedesNeurais(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()

    def test_get_inicial(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode("utf-8")
        self.assertIn("Configuração do Experimento", html)
        self.assertIn("Treinar modelo e analisar parâmetros", html)

    def test_rf5_sem_vazamento_dados(self) -> None:
        dados_tab = carregar_e_preparar_dados("iris", prop_teste=0.25, semente=42)
        self.assertEqual(dados_tab.tipo, "tabular")
        # Média e desvio do conjunto de treino padronizado devem ser ~0 e ~1
        self.assertTrue(np.allclose(dados_tab.X_treino.mean(axis=0), 0.0, atol=1e-7))
        self.assertTrue(np.allclose(dados_tab.X_treino.std(axis=0), 1.0, atol=1e-7))

        dados_img = carregar_e_preparar_dados("digits", prop_teste=0.25, semente=42)
        self.assertEqual(dados_img.tipo, "imagem")
        self.assertGreaterEqual(float(dados_img.X_treino_img.min()), 0.0)
        self.assertLessEqual(float(dados_img.X_treino_img.max()), 1.0)
        self.assertGreaterEqual(float(dados_img.X_teste_img.min()), 0.0)
        self.assertLessEqual(float(dados_img.X_teste_img.max()), 1.0)

    def test_reprodutibilidade_semente(self) -> None:
        d1 = carregar_e_preparar_dados("iris", 0.25, 42)
        d2 = carregar_e_preparar_dados("iris", 0.25, 42)
        cfg = {
            "modelo": "perceptron",
            "ativacao": "sigmoide",
            "taxa_aprendizado": 0.1,
            "epocas": 25,
            "tamanho_lote": 16,
            "semente": 42,
            "attr_x": 0,
            "attr_y": 2,
        }
        r1 = executar_treinamento(d1, cfg)
        r2 = executar_treinamento(d2, cfg)
        self.assertEqual(r1.acuracia_teste, r2.acuracia_teste)
        self.assertAlmostEqual(r1.perda_final, r2.perda_final, places=10)
        self.assertAlmostEqual(r1.tabela_inicial_final[0]["final"], r2.tabela_inicial_final[0]["final"], places=10)

    def test_perceptron_binario_e_multiclasse(self) -> None:
        for base, ativ in [("iris", "degrau"), ("iris", "sigmoide"), ("iris", "tanh"), ("breast_cancer", "sigmoide")]:
            resp = self.client.post(
                "/",
                data={
                    "modelo": "perceptron",
                    "base": base,
                    "ativacao": ativ,
                    "taxa_aprendizado": "0.1",
                    "epocas": "30",
                    "tamanho_lote": "16",
                    "prop_teste": "25",
                    "semente": "42",
                    "attr_x": "0",
                    "attr_y": "1",
                },
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.data.decode("utf-8")
            self.assertNotIn('role="alert"', html)
            self.assertIn("Fronteira de Decisão do Perceptron", html)
            self.assertIn("Δ total", html)
            self.assertIn("Norma da variação dos pesos", html)

    def test_mlp_configuravel(self) -> None:
        for ativ, camadas, neuronios in [
            ("relu", "2", "16, 8"),
            ("leaky_relu", "2", "12"),
            ("tanh", "1", "10"),
            ("sigmoide", "2", "8, 4"),
        ]:
            resp = self.client.post(
                "/",
                data={
                    "modelo": "mlp",
                    "base": "iris",
                    "ativacao": ativ,
                    "taxa_aprendizado": "0.1",
                    "epocas": "25",
                    "tamanho_lote": "16",
                    "prop_teste": "25",
                    "semente": "42",
                    "n_camadas_ocultas": camadas,
                    "neuronios_ocultos": neuronios,
                },
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.data.decode("utf-8")
            self.assertNotIn('role="alert"', html)
            self.assertIn("Mapa de Pesos — Inicial vs Final", html)

    def test_cnn_com_visualizacao_filtros(self) -> None:
        resp = self.client.post(
            "/",
            data={
                "modelo": "cnn",
                "base": "digits",
                "ativacao": "relu",
                "taxa_aprendizado": "0.1",
                "epocas": "10",
                "tamanho_lote": "32",
                "prop_teste": "25",
                "semente": "42",
                "num_filtros": "6",
                "tamanho_kernel": "3",
            },
        )
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode("utf-8")
        self.assertNotIn('role="alert"', html)
        self.assertIn("Visualização dos Filtros da CNN", html)
        self.assertIn("Filtro 1", html)

    def test_upload_csv_exclusivo_e_reuso_sem_reiniciar(self) -> None:
        csv_bytes = _gerar_csv_teste(sep=";", classes_texto=True)
        resp1 = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "csv",
                "ativacao": "sigmoide",
                "taxa_aprendizado": "0.1",
                "epocas": "20",
                "tamanho_lote": "8",
                "prop_teste": "25",
                "semente": "42",
                "attr_x": "0",
                "attr_y": "1",
                "arquivo_csv": (io.BytesIO(csv_bytes), "minha_base_exclusiva.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp1.status_code, 200)
        html1 = resp1.data.decode("utf-8")
        self.assertNotIn('role="alert"', html1)
        self.assertIn("minha_base_exclusiva.csv", html1)

        # Troca para MLP usando o CSV já em cache sem reenviar arquivo nem reiniciar servidor (RF2)
        resp2 = self.client.post(
            "/",
            data={
                "modelo": "mlp",
                "base": "csv",
                "ativacao": "relu",
                "taxa_aprendizado": "0.1",
                "epocas": "20",
                "tamanho_lote": "8",
                "prop_teste": "25",
                "semente": "42",
                "n_camadas_ocultas": "2",
                "neuronios_ocultos": "10, 6",
            },
        )
        self.assertEqual(resp2.status_code, 200)
        html2 = resp2.data.decode("utf-8")
        self.assertNotIn('role="alert"', html2)
        self.assertIn("minha_base_exclusiva.csv", html2)

    def test_rf12_tratamento_erros_sem_derrubar(self) -> None:
        casos_invalidos = [
            # CNN com base tabular
            {"modelo": "cnn", "base": "iris", "ativacao": "relu", "epocas": "10"},
            # Perceptron com ReLU
            {"modelo": "perceptron", "base": "iris", "ativacao": "relu", "epocas": "20"},
            # MLP com degrau
            {"modelo": "mlp", "base": "iris", "ativacao": "degrau", "epocas": "20"},
            # CNN com degrau
            {"modelo": "cnn", "base": "digits", "ativacao": "degrau", "epocas": "10"},
            # Atributos iguais na fronteira do Perceptron
            {"modelo": "perceptron", "base": "iris", "ativacao": "sigmoide", "epocas": "20", "attr_x": "1", "attr_y": "1"},
            # Épocas acima do limite da CNN
            {"modelo": "cnn", "base": "digits", "ativacao": "relu", "epocas": "35"},
            # Kernel grande demais para 8x8
            {"modelo": "cnn", "base": "digits", "ativacao": "relu", "epocas": "5", "tamanho_kernel": "8"},
            # Camadas e neurônios inconsistentes no MLP
            {"modelo": "mlp", "base": "iris", "ativacao": "relu", "epocas": "10", "n_camadas_ocultas": "3", "neuronios_ocultos": "16, 8"},
        ]
        base_padrao = {
            "taxa_aprendizado": "0.1",
            "tamanho_lote": "16",
            "prop_teste": "25",
            "semente": "42",
            "attr_x": "0",
            "attr_y": "1",
            "n_camadas_ocultas": "2",
            "neuronios_ocultos": "16, 8",
            "num_filtros": "8",
            "tamanho_kernel": "3",
        }
        for caso in casos_invalidos:
            payload = {**base_padrao, **caso}
            resp = self.client.post("/", data=payload)
            self.assertEqual(resp.status_code, 200)
            self.assertIn('role="alert"', resp.data.decode("utf-8"), f"Esperava erro para {caso}")

    def test_rf12_csv_mal_formatado(self) -> None:
        csvs_ruins = [
            (b"", "vazio.csv"),
            (b"a,b,c\n1,2,0\n3,4,1\n", "poucas_linhas.csv"),
            (b"a,b,c\n1,x,0\n" * 12, "nao_numerico.csv"),
            (b"a,b,c\n1,2,0\n1,2\n" * 6, "colunas_inconsistentes.csv"),
            (b"a,b,c\n1,2,0\n" * 12, "uma_classe.csv"),
            (_gerar_csv_teste(), "arquivo.txt"),
        ]
        for conteudo, nome in csvs_ruins:
            with self.assertRaises(ValueError, msg=f"Deveria falhar para {nome}"):
                parse_csv_upload(conteudo, nome)

        # Também testa pela rota HTTP sem derrubar o servidor
        resp = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "csv",
                "ativacao": "sigmoide",
                "taxa_aprendizado": "0.1",
                "epocas": "10",
                "tamanho_lote": "8",
                "prop_teste": "25",
                "semente": "42",
                "arquivo_csv": (io.BytesIO(b"a,b,c\n1,texto,0\n" * 12), "quebrado.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn('role="alert"', resp.data.decode("utf-8"))

    def test_api_treinar_perceptron_e_fronteira_interativa(self) -> None:
        for ativ in ("sigmoide", "degrau"):
            resp = self.client.post(
                "/api/treinar",
                data={
                    "modelo": "perceptron",
                    "base": "iris",
                    "ativacao": ativ,
                    "taxa_aprendizado": "0.1",
                    "epocas": "20",
                    "tamanho_lote": "16",
                    "prop_teste": "25",
                    "semente": "42",
                    "attr_x": "0",
                    "attr_y": "2",
                },
            )
            self.assertEqual(resp.status_code, 200)
            body = json.loads(resp.data.decode("utf-8"))
            self.assertTrue(body["ok"])
            self.assertTrue(body["run_id"])
            self.assertEqual(body["dados"]["chave"], "iris")
            self.assertEqual(body["dados"]["tipo"], "tabular")
            self.assertEqual(len(body["dados"]["estatisticas_atributos"]), 4)

            res = body["resultado"]
            self.assertEqual(res["modelo"], "perceptron")
            self.assertEqual(res["ativacao"], ativ)
            self.assertTrue(res["passo_manual_disponivel"])
            self.assertIsNotNone(res["fronteira_interativa"])
            fronteira = res["fronteira_interativa"]
            pontos = fronteira["pontos_treino"]
            self.assertEqual(len(pontos["x"]), body["dados"]["n_treino"])
            self.assertEqual(len(pontos["y"]), body["dados"]["n_treino"])
            self.assertEqual(len(pontos["classe"]), body["dados"]["n_treino"])
            self.assertEqual(len(fronteira["retas_por_epoca"]), res["epocas_executadas"] + 1)
            self.assertEqual(fronteira["retas_por_epoca"][0]["epoca"], 0)
            self.assertEqual(fronteira["retas_por_epoca"][-1]["epoca"], res["epocas_executadas"])
            for chave_reta in ("epoca", "w_x", "w_y", "bias", "acc_treino"):
                self.assertIn(chave_reta, fronteira["retas_por_epoca"][0])

            self.assertIn("perda_acuracia", body["graficos"])
            self.assertIn("fronteira_perceptron", body["graficos"])
            self.assertIsNotNone(body["graficos"]["fronteira_perceptron"])

    def test_api_treinar_mlp(self) -> None:
        resp = self.client.post(
            "/api/treinar",
            data={
                "modelo": "mlp",
                "base": "breast_cancer",
                "ativacao": "relu",
                "taxa_aprendizado": "0.1",
                "epocas": "15",
                "tamanho_lote": "16",
                "prop_teste": "25",
                "semente": "42",
                "n_camadas_ocultas": "2",
                "neuronios_ocultos": "16, 8",
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data.decode("utf-8"))
        self.assertTrue(body["ok"])
        self.assertTrue(body["run_id"])
        res = body["resultado"]
        self.assertEqual(res["modelo"], "mlp")
        self.assertFalse(res["passo_manual_disponivel"])
        self.assertIsNone(res["fronteira_interativa"])
        self.assertIsNone(res["filtros_interativos"])
        self.assertEqual(len(res["normas_variacao_camadas"]), 3)
        self.assertIsNotNone(body["graficos"]["mapa_pesos"])

    def test_api_treinar_cnn_e_filtros_interativos(self) -> None:
        resp = self.client.post(
            "/api/treinar",
            data={
                "modelo": "cnn",
                "base": "digits",
                "ativacao": "relu",
                "taxa_aprendizado": "0.1",
                "epocas": "5",
                "tamanho_lote": "32",
                "prop_teste": "25",
                "semente": "42",
                "num_filtros": "6",
                "tamanho_kernel": "3",
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data.decode("utf-8"))
        self.assertTrue(body["ok"])
        self.assertEqual(body["dados"]["tipo"], "imagem")
        res = body["resultado"]
        self.assertEqual(res["modelo"], "cnn")
        self.assertFalse(res["passo_manual_disponivel"])
        filtros = res["filtros_interativos"]
        self.assertIsNotNone(filtros)
        self.assertEqual(filtros["num_filtros"], 6)
        self.assertEqual(filtros["tamanho_kernel"], 3)
        self.assertEqual(len(filtros["kernels_iniciais"]), 6)
        self.assertEqual(len(filtros["kernels_finais"]), 6)
        self.assertEqual(len(filtros["bias_iniciais"]), 6)
        self.assertEqual(len(filtros["bias_finais"]), 6)
        self.assertGreaterEqual(len(filtros["amostras_teste"]), 1)
        self.assertLessEqual(len(filtros["amostras_teste"]), 6)
        amostra0 = filtros["amostras_teste"][0]
        for chave in ("indice", "imagem", "real", "prevista", "confianca", "mapas_ativacao"):
            self.assertIn(chave, amostra0)
        self.assertEqual(len(amostra0["mapas_ativacao"]), 6)

    def test_api_treinar_csv_e_reuso_token(self) -> None:
        csv_bytes = _gerar_csv_teste(sep=",", classes_texto=True)
        resp1 = self.client.post(
            "/api/treinar",
            data={
                "modelo": "perceptron",
                "base": "csv",
                "ativacao": "sigmoide",
                "taxa_aprendizado": "0.1",
                "epocas": "15",
                "tamanho_lote": "8",
                "prop_teste": "25",
                "semente": "42",
                "attr_x": "0",
                "attr_y": "1",
                "arquivo_csv": (io.BytesIO(csv_bytes), "api_base.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp1.status_code, 200)
        body1 = json.loads(resp1.data.decode("utf-8"))
        self.assertTrue(body1["ok"])
        token = body1["csv_token"]
        self.assertTrue(token)
        self.assertIn("api_base.csv", body1["csv_nome"])
        self.assertEqual(body1["csv_atributos"], ["f1", "f2", "f3"])

        # Reutiliza via csv_token sem reenviar arquivo
        resp2 = self.client.post(
            "/api/treinar",
            data={
                "modelo": "mlp",
                "base": "csv",
                "csv_token": token,
                "ativacao": "relu",
                "taxa_aprendizado": "0.1",
                "epocas": "15",
                "tamanho_lote": "8",
                "prop_teste": "25",
                "semente": "42",
                "n_camadas_ocultas": "1",
                "neuronios_ocultos": "8",
            },
        )
        self.assertEqual(resp2.status_code, 200)
        body2 = json.loads(resp2.data.decode("utf-8"))
        self.assertTrue(body2["ok"])
        self.assertIn("api_base.csv", body2["csv_nome"])
        self.assertEqual(body2["resultado"]["modelo"], "mlp")

    def test_api_treinar_rf12_erros_http_400(self) -> None:
        casos = [
            {"modelo": "cnn", "base": "iris", "ativacao": "relu", "epocas": "10"},
            {"modelo": "perceptron", "base": "iris", "ativacao": "relu", "epocas": "20"},
            {"modelo": "mlp", "base": "iris", "ativacao": "degrau", "epocas": "20"},
            {"modelo": "cnn", "base": "digits", "ativacao": "degrau", "epocas": "10"},
            {"modelo": "perceptron", "base": "iris", "ativacao": "sigmoide", "epocas": "20", "attr_x": "1", "attr_y": "1"},
            {"modelo": "cnn", "base": "digits", "ativacao": "relu", "epocas": "35"},
        ]
        padrao = {
            "taxa_aprendizado": "0.1",
            "tamanho_lote": "16",
            "prop_teste": "25",
            "semente": "42",
            "attr_x": "0",
            "attr_y": "1",
            "n_camadas_ocultas": "2",
            "neuronios_ocultos": "16, 8",
            "num_filtros": "8",
            "tamanho_kernel": "3",
        }
        for caso in casos:
            resp = self.client.post("/api/treinar", data={**padrao, **caso})
            self.assertEqual(resp.status_code, 400, f"Esperava HTTP 400 para {caso}")
            body = json.loads(resp.data.decode("utf-8"))
            self.assertFalse(body["ok"])
            self.assertTrue(body.get("erro"))

        # CSV mal formatado via /api/treinar
        resp_csv = self.client.post(
            "/api/treinar",
            data={
                "modelo": "perceptron",
                "base": "csv",
                "ativacao": "sigmoide",
                "taxa_aprendizado": "0.1",
                "epocas": "10",
                "tamanho_lote": "8",
                "prop_teste": "25",
                "semente": "42",
                "arquivo_csv": (io.BytesIO(b"a,b,c\n1,texto,0\n" * 12), "ruim.csv"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp_csv.status_code, 400)
        body_csv = json.loads(resp_csv.data.decode("utf-8"))
        self.assertFalse(body_csv["ok"])
        self.assertTrue(body_csv.get("erro"))

    def test_api_prever_tabular_cnn_e_erros(self) -> None:
        # 1) Perceptron (Iris)
        r_perc = self.client.post(
            "/api/treinar",
            data={
                "modelo": "perceptron",
                "base": "iris",
                "ativacao": "sigmoide",
                "taxa_aprendizado": "0.1",
                "epocas": "20",
                "tamanho_lote": "16",
                "prop_teste": "25",
                "semente": "42",
                "attr_x": "0",
                "attr_y": "1",
            },
        )
        b_perc = json.loads(r_perc.data.decode("utf-8"))
        run_perc = b_perc["run_id"]

        p_perc = self.client.post(
            "/api/prever",
            json={"run_id": run_perc, "valores": [5.1, 3.5, 1.4, 0.2]},
        )
        self.assertEqual(p_perc.status_code, 200)
        bp = json.loads(p_perc.data.decode("utf-8"))
        self.assertTrue(bp["ok"])
        self.assertIn(bp["classe_prevista"], b_perc["dados"]["nomes_classes"])
        self.assertEqual(len(bp["probabilidades"]), 3)
        self.assertAlmostEqual(sum(item["valor"] for item in bp["probabilidades"]), 1.0, places=5)
        self.assertEqual(len(bp["entrada_padronizada"]), 4)
        self.assertEqual(len(bp["z_saida"]), 3)

        # 2) MLP (Breast Cancer)
        r_mlp = self.client.post(
            "/api/treinar",
            data={
                "modelo": "mlp",
                "base": "breast_cancer",
                "ativacao": "relu",
                "taxa_aprendizado": "0.1",
                "epocas": "10",
                "tamanho_lote": "16",
                "prop_teste": "25",
                "semente": "42",
                "n_camadas_ocultas": "1",
                "neuronios_ocultos": "8",
            },
        )
        b_mlp = json.loads(r_mlp.data.decode("utf-8"))
        valores_medios = [st["media"] for st in b_mlp["dados"]["estatisticas_atributos"]]
        p_mlp = self.client.post(
            "/api/prever",
            json={"run_id": b_mlp["run_id"], "valores": valores_medios},
        )
        self.assertEqual(p_mlp.status_code, 200)
        bm = json.loads(p_mlp.data.decode("utf-8"))
        self.assertTrue(bm["ok"])
        self.assertEqual(len(bm["probabilidades"]), 2)
        self.assertAlmostEqual(sum(item["valor"] for item in bm["probabilidades"]), 1.0, places=5)

        # 3) CNN (Digits)
        r_cnn = self.client.post(
            "/api/treinar",
            data={
                "modelo": "cnn",
                "base": "digits",
                "ativacao": "relu",
                "taxa_aprendizado": "0.1",
                "epocas": "5",
                "tamanho_lote": "32",
                "prop_teste": "25",
                "semente": "42",
                "num_filtros": "4",
                "tamanho_kernel": "3",
            },
        )
        b_cnn = json.loads(r_cnn.data.decode("utf-8"))
        p_cnn = self.client.post(
            "/api/prever",
            json={"run_id": b_cnn["run_id"], "amostra_teste_idx": 0},
        )
        self.assertEqual(p_cnn.status_code, 200)
        bc = json.loads(p_cnn.data.decode("utf-8"))
        self.assertTrue(bc["ok"])
        self.assertEqual(len(bc["probabilidades"]), 10)
        self.assertAlmostEqual(sum(item["valor"] for item in bc["probabilidades"]), 1.0, places=5)
        self.assertEqual(len(bc["mapas_ativacao"]), 4)
        self.assertIn("imagem", bc)
        self.assertIn("amostra_real", bc)

        # 4) Erros de validação em /api/prever
        erros_payloads = [
            {"run_id": "inexistente", "valores": [1, 2, 3, 4]},
            {"valores": [1, 2, 3, 4]},
            {"run_id": run_perc, "valores": [1.0, 2.0]},
            {"run_id": b_cnn["run_id"], "amostra_teste_idx": 99999},
        ]
        for pl in erros_payloads:
            re = self.client.post("/api/prever", json=pl)
            self.assertEqual(re.status_code, 400, f"Esperava HTTP 400 para {pl}")
            self.assertFalse(json.loads(re.data.decode("utf-8"))["ok"])

        re_raw = self.client.post("/api/prever", data="nao-json", content_type="text/plain")
        self.assertEqual(re_raw.status_code, 400)

    def test_api_passo_manual_perceptron_e_erros(self) -> None:
        r_perc = self.client.post(
            "/api/treinar",
            data={
                "modelo": "perceptron",
                "base": "iris",
                "ativacao": "sigmoide",
                "taxa_aprendizado": "0.1",
                "epocas": "15",
                "tamanho_lote": "16",
                "prop_teste": "25",
                "semente": "42",
                "attr_x": "0",
                "attr_y": "1",
            },
        )
        b_perc = json.loads(r_perc.data.decode("utf-8"))
        run_perc = b_perc["run_id"]

        resp = self.client.post(
            "/api/passo-manual",
            json={"run_id": run_perc, "amostra_idx": 0},
        )
        self.assertEqual(resp.status_code, 200)
        passo = json.loads(resp.data.decode("utf-8"))
        self.assertTrue(passo["ok"])
        campos = (
            "x_original",
            "x_padronizado",
            "nomes_atributos",
            "classe_real",
            "alvo_t",
            "ativacao",
            "taxa",
            "bias_inicial",
            "w_inicial",
            "z",
            "saida_y",
            "erro",
            "derivada",
            "delta",
            "delta_bias",
            "delta_w",
            "bias_novo",
            "w_novo",
            "regra_descricao",
            "n_treino",
        )
        for campo in campos:
            self.assertIn(campo, passo)

        # Coerência matemática da 1ª atualização
        self.assertAlmostEqual(passo["delta_bias"], passo["taxa"] * passo["delta"], places=9)
        self.assertAlmostEqual(passo["bias_novo"], passo["bias_inicial"] + passo["delta_bias"], places=9)
        for wi, dwi, wn, xj in zip(
            passo["w_inicial"], passo["delta_w"], passo["w_novo"], passo["x_padronizado"]
        ):
            self.assertAlmostEqual(dwi, passo["taxa"] * passo["delta"] * xj, places=9)
            self.assertAlmostEqual(wn, wi + dwi, places=9)

        # Deve rejeitar modelos que não são Perceptron (MLP)
        r_mlp = self.client.post(
            "/api/treinar",
            data={
                "modelo": "mlp",
                "base": "iris",
                "ativacao": "relu",
                "taxa_aprendizado": "0.1",
                "epocas": "10",
                "tamanho_lote": "16",
                "prop_teste": "25",
                "semente": "42",
                "n_camadas_ocultas": "1",
                "neuronios_ocultos": "6",
            },
        )
        run_mlp = json.loads(r_mlp.data.decode("utf-8"))["run_id"]
        r_err_mlp = self.client.post("/api/passo-manual", json={"run_id": run_mlp, "amostra_idx": 0})
        self.assertEqual(r_err_mlp.status_code, 400)
        self.assertFalse(json.loads(r_err_mlp.data.decode("utf-8"))["ok"])

        # Índice fora dos limites e run_id desconhecido
        r_err_idx = self.client.post("/api/passo-manual", json={"run_id": run_perc, "amostra_idx": 9999})
        self.assertEqual(r_err_idx.status_code, 400)
        r_err_run = self.client.post("/api/passo-manual", json={"run_id": "nao_existe", "amostra_idx": 0})
        self.assertEqual(r_err_run.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
