# Aplicação Flask — Perceptron, MLP e CNN (`src/`)

Código-fonte da aplicação web em **Flask** para treinamento e análise interna de redes neurais (**Perceptron** em NumPy do zero, **MLP** e **CNN** em PyTorch).

---

## 📁 Arquivos em `src/`

```text
src/
├── app.py                  # Rotas Flask (GET/POST /, /api/treinar, /api/prever, /api/passo-manual)
├── modelos.py              # Perceptron (NumPy), MLP (PyTorch) e CNN (PyTorch) com histórico completo
├── dados.py                # Carregamento das bases embutidas, parser CSV e pré-processamento sem vazamento
├── graficos.py             # Gráficos Matplotlib em PNG base64
├── requirements.txt        # Dependências do projeto
├── templates/
│   └── index.html          # Interface web interativa dividida em 5 abas
├── static/
│   ├── css/style.css       # Estilização responsiva com tema claro e escuro
│   └── js/app.js           # Controlador de abas, gráficos Chart.js (fallback Matplotlib) e laboratório
└── tests/
    └── test_app.py         # 16 testes automatizados cobrindo RF1 a RF12 e endpoints JSON
```

---

## ⚙️ Instalação e Execução

A partir desta pasta (`atividades/atividade_redes_neurais/src`):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

Acesse `http://127.0.0.1:5000` no navegador. Para testar a base exclusiva, faça upload do arquivo `../dados/dbxv2_limpo_numerico.csv` diretamente na aba **Configurar**.

---

## 🧪 Testes Automatizados

```bash
python -m unittest discover -s tests -v
```
