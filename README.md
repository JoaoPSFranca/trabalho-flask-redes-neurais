# Aplicação Flask — Perceptron, MLP e CNN

Aplicação web interativa desenvolvida em **Flask** para treinar, inspecionar e comparar o funcionamento interno de três arquiteturas de redes neurais (**Perceptron**, **MLP** e **CNN**), com foco no acompanhamento época a época dos pesos, bias, normas de atualização ($\|\Delta W\|_2$), fronteiras de decisão 2D, mapas de calor de pesos e filtros convolucionais antes e depois do treinamento.

---

## 📁 Estrutura do Projeto

```text
trabalho-flask-redes-neurais/
├── README.md                                           # Guia geral do repositório
├── requirements.txt                                    # Atalho para as dependências em src/
└── atividades/
    └── atividade_redes_neurais/
        ├── enunciado_flask_redes_neurais.pdf           # Enunciado do trabalho
        ├── relatorio_redes_neurais.pdf                 # Relatório completo (3 a 5 páginas)
        ├── dados/
        │   ├── dbxv2_limpo.csv                         # Base exclusiva original (DBXV2)
        │   └── dbxv2_limpo_numerico.csv                # Base exclusiva pronta para upload (atributos numéricos + classe)
        └── src/
            ├── app.py                                  # Rotas Flask (GET/POST /, /api/treinar, /api/prever, /api/passo-manual)
            ├── modelos.py                              # Perceptron (NumPy do zero), MLP e CNN (PyTorch) com histórico por época
            ├── dados.py                                # Bases embutidas, parser CSV e pré-processamento sem vazamento
            ├── graficos.py                             # Gráficos Matplotlib (PNG base64) e dados interativos
            ├── requirements.txt                        # Dependências Python do projeto
            ├── README.md                               # Instruções locais de instalação e execução
            ├── templates/
            │   └── index.html                          # Interface web interativa organizada em 5 abas
            ├── static/
            │   ├── css/style.css                       # Estilos responsivos (tema claro/escuro)
            │   └── js/app.js                           # Interatividade, Chart.js (com fallback Matplotlib), slider e laboratório
            └── tests/
                └── test_app.py                         # Suíte com 16 testes automatizados (RF1 a RF12 + APIs)
```

---

## ⚙️ Instalação e Execução (Máquina Limpa)

1. Acesse a pasta do código-fonte:

```bash
cd atividades/atividade_redes_neurais/src
```

2. (Opcional, recomendado) Crie e ative um ambiente virtual Python:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
```

4. Inicie a aplicação Flask:

```bash
python app.py
```

5. Abra no navegador o endereço exibido no terminal (por padrão `http://127.0.0.1:5000`).

---

## 🧭 Interface em 5 Abas

1. **Configurar**: escolha do modelo (`Perceptron`, `MLP`, `CNN`), base de dados (embutidas ou upload de CSV), função de ativação, hiperparâmetros, semente aleatória e diagrama SVG ao vivo da arquitetura.
2. **Resultados**: KPIs (acurácia de treino/teste, perda final, tempo), curvas interativas de perda e acurácia por época (com alternância para Matplotlib), e matriz de confusão do teste.
3. **Pesos & Épocas**: tabela inicial × final × $\Delta$, evolução época a época do neurônio/filtro em foco, trajetória de pesos/bias e normas $\|\Delta W\|_2$ por camada.
4. **Visualização**: fronteira de decisão 2D do Perceptron em múltiplas épocas (com player/slider), mapas de calor de pesos do MLP (inicial × final) e filtros convolucionais (kernels) antes e depois na CNN.
5. **Laboratório**: preditor interativo ao vivo (`/api/prever`), cálculo manual passo a passo de 1 atualização do Perceptron (`/api/passo-manual`) e comparador de experimentos.

---

## 🧠 Modelos e Ativações Suportados

| Modelo | Implementação | Ativações Permitidas | Observações |
| :--- | :--- | :--- | :--- |
| **Perceptron** | NumPy do zero | `degrau`, `sigmoide`, `tanh` | Binário (1 neurônio) ou multiclasse (Um-contra-Todos). Regra clássica com `degrau` e regra delta com `sigmoide`/`tanh`. |
| **MLP** | PyTorch (`SGD`) | `sigmoide`, `tanh`, `relu`, `leaky_relu` | 1 a 5 camadas ocultas e neurônios configuráveis (ex.: `32, 16`). Rejeita `degrau` por ter derivada nula. |
| **CNN** | PyTorch (`SGD`) | `relu`, `leaky_relu`, `sigmoide`, `tanh` | `Conv2D → Ativação → MaxPool2D(2×2) → Flatten → Densa (Softmax)`. Exige base de imagens e até 30 épocas. |

---

## 📊 Bases de Dados e Base Exclusiva (DBXV2)

- **Iris**: 150 amostras, 4 atributos tabulares, 3 classes.
- **Câncer de mama (`Breast Cancer`)**: 569 amostras, 30 atributos tabulares, 2 classes.
- **Dígitos 8×8 (`load_digits`)**: 1.797 imagens 8×8 em escala de cinza, 10 classes (compatível com CNN, MLP e Perceptron).
- **MNIST 28×28 (opcional)**: subconjunto estratificado de 1.500 imagens baixado sob demanda.
- **Base CSV exclusiva (`dados/dbxv2_limpo_numerico.csv`)**: derivada diretamente de `dbxv2_limpo.csv` (3.000 patrulheiros, 11 atributos numéricos após remoção do ID e codificação One-Hot de `raca`, última coluna = `mentor_atual` com 34 classes). A troca de base ou modelo não exige reiniciar o servidor.

### Prevenção de Vazamento de Dados (RF5)

- A padronização (`StandardScaler`) ajusta média e desvio padrão **exclusivamente no conjunto de treino** e aplica a transformação ao conjunto de teste.
- As imagens são escaladas para o intervalo `[0, 1]`.

---

## 🧪 Como Executar os Testes Automatizados

Na pasta `atividades/atividade_redes_neurais/src/`:

```bash
python -m unittest discover -s tests -v
```
