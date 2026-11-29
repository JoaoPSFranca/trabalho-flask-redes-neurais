/* ==========================================================================
   Estúdio Interativo de Redes Neurais — Frontend Controller (app.js)
   Arquitetura em 5 Abas Principais com Sincronização por Hash de URL
   ========================================================================== */

(function () {
  "use strict";

  const BOOT = window.APP_BOOT || {};
  const ATRIBUTOS_POR_BASE = BOOT.atributosPorBase || {};
  let csvAtributos = Array.isArray(BOOT.csvAtributos) ? BOOT.csvAtributos : [];

  const MAIN_TABS = ["configurar", "resultados", "pesos", "visualizacao", "laboratorio"];

  // Metadados conhecidos de classes/dimensões para o diagrama SVG em tempo real
  const BASE_META = {
    iris: { tipo: "tabular", nIn: 4, nOut: 3, img: null, imgSide: 0 },
    breast_cancer: { tipo: "tabular", nIn: 30, nOut: 2, img: null, imgSide: 0 },
    digits: { tipo: "imagem", nIn: 64, nOut: 10, img: "8×8", imgSide: 8 },
    mnist_amostra: { tipo: "imagem", nIn: 784, nOut: 10, img: "28×28", imgSide: 28 },
    csv: { tipo: "tabular", nIn: 4, nOut: 2, img: null, imgSide: 0 },
  };

  // Presets de 1 clique
  const PRESETS = {
    iris_perc_sig: {
      modelo: "perceptron",
      base: "iris",
      ativacao: "sigmoide",
      taxa_aprendizado: "0.1",
      epocas: "50",
      tamanho_lote: "16",
      prop_teste: "25",
      semente: "42",
      attr_x: "0",
      attr_y: "1",
    },
    iris_perc_degrau: {
      modelo: "perceptron",
      base: "iris",
      ativacao: "degrau",
      taxa_aprendizado: "0.1",
      epocas: "50",
      tamanho_lote: "16",
      prop_teste: "25",
      semente: "42",
      attr_x: "0",
      attr_y: "1",
    },
    bc_mlp_relu: {
      modelo: "mlp",
      base: "breast_cancer",
      ativacao: "relu",
      taxa_aprendizado: "0.05",
      epocas: "60",
      tamanho_lote: "16",
      prop_teste: "25",
      semente: "42",
      n_camadas_ocultas: "2",
      neuronios_ocultos: "16, 8",
    },
    digits_cnn_relu: {
      modelo: "cnn",
      base: "digits",
      ativacao: "relu",
      taxa_aprendizado: "0.05",
      epocas: "12",
      tamanho_lote: "32",
      prop_teste: "25",
      semente: "42",
      num_filtros: "8",
      tamanho_kernel: "3",
    },
    rf12_cnn_iris: {
      modelo: "cnn",
      base: "iris",
      ativacao: "relu",
      taxa_aprendizado: "0.1",
      epocas: "10",
      tamanho_lote: "16",
      prop_teste: "25",
      semente: "42",
      num_filtros: "8",
      tamanho_kernel: "3",
    },
  };

  // Estado global da aplicação
  const state = {
    payload: null,
    abaAtual: BOOT.initialTab || "configurar",
    pesosSubAba: "epocas",
    labSubAba: "predicao",
    charts: {
      perda: null,
      acuracia: null,
      trajetoria: null,
      normas: null,
    },
    tabelaSort: { col: null, asc: true },
    epTimer: null,
    frTimer: null,
    cnnFiltroIdx: 0,
    cnnAmostraIdx: 0,
    predDebounce: null,
    historico: [],
    contadorHist: 0,
  };

  // Referências DOM
  const $ = (id) => document.getElementById(id);

  const dom = {
    btnTema: $("btn-tema"),
    temaIcone: $("tema-icone"),
    temaRotulo: $("tema-rotulo"),
    headerStatusTexto: $("header-status-texto"),
    dotResultados: $("dot-resultados"),
    contextBar: $("context-bar"),
    btnNovoAjustar: $("btn-novo-ajustar"),

    form: $("form-treino"),
    csvToken: $("csv_token"),
    selModelo: $("modelo"),
    selBase: $("base"),
    selAtiv: $("ativacao"),
    inTaxa: $("taxa_aprendizado"),
    inEpocas: $("epocas"),
    inLote: $("tamanho_lote"),
    inPropTeste: $("prop_teste"),
    inSemente: $("semente"),
    selAttrX: $("attr_x"),
    selAttrY: $("attr_y"),
    inMlpCamadas: $("n_camadas_ocultas"),
    inMlpNeuronios: $("neuronios_ocultos"),
    inCnnFiltros: $("num_filtros"),
    inCnnKernel: $("tamanho_kernel"),
    inCsv: $("arquivo_csv"),

    blocoCsv: $("bloco-csv"),
    csvDropzone: $("csv-dropzone"),
    csvCacheInfo: $("csv-cache-info"),
    csvCacheNome: $("csv-cache-nome"),
    csvPreviewCols: $("csv-preview-cols"),
    blocoPerceptron: $("bloco-perceptron"),
    blocoMlp: $("bloco-mlp"),
    blocoCnn: $("bloco-cnn"),
    dicaModelo: $("dica-modelo"),
    dicaAtivacao: $("dica-ativacao"),
    avisoCompat: $("aviso-compat"),
    avisoCompatTexto: $("aviso-compat-texto"),
    archSummary: $("arch-summary-text"),
    archSvgWrap: $("svg-arquitetura-wrap"),
    archParamsEst: $("arch-params-est"),
    archEngineBadge: $("arch-engine-badge"),
    btnTreinar: $("btn-treinar"),
    btnTreinarTexto: $("btn-treinar-texto"),

    alertaErroBox: $("alerta-erro-box"),
    alertaErroTexto: $("alerta-erro-texto"),
    btnFecharErro: $("btn-fechar-erro"),
    progressoTreino: $("progresso-treino"),
    progressoDetalhe: $("progresso-detalhe"),
    toast: $("toast-msg"),
  };

  // ========================================================================
  // Utilitários
  // ========================================================================
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtSigned(num, dec = 4) {
    const n = Number(num);
    if (!Number.isFinite(n)) return "—";
    return (n >= 0 ? "+" : "") + n.toFixed(dec);
  }

  function fmtNum(num, dec = 4) {
    const n = Number(num);
    if (!Number.isFinite(n)) return "—";
    return n.toFixed(dec);
  }

  function fmtPct(val, dec = 1) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    const pct = n <= 1.0001 ? n * 100 : n;
    return pct.toFixed(dec) + "%";
  }

  function normalizarMatriz2D(mat) {
    if (!Array.isArray(mat)) return [];
    if (mat.length === 1 && Array.isArray(mat[0]) && Array.isArray(mat[0][0])) {
      return mat[0];
    }
    return mat;
  }

  function showToast(msg) {
    if (!dom.toast) return;
    dom.toast.textContent = msg;
    dom.toast.classList.add("visivel");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => dom.toast.classList.remove("visivel"), 2600);
  }

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function baixarPngBase64(b64, nomeArquivo) {
    if (!b64) {
      showToast("Imagem PNG indisponível para este gráfico.");
      return;
    }
    const a = document.createElement("a");
    a.href = b64.startsWith("data:") ? b64 : "data:image/png;base64," + b64;
    a.download = nomeArquivo;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // Paleta de cores para gráficos / classes
  const PALETTE = [
    "#2563eb",
    "#059669",
    "#d97706",
    "#dc2626",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#65a30d",
    "#ea580c",
    "#4f46e5",
  ];

  // ========================================================================
  // Navegação Principal em 5 Abas + Hash de URL + Faixa de Contexto
  // ========================================================================
  function atualizarVisibilidadeContextBar() {
    if (!dom.contextBar) return;
    const temDados = Boolean(state.payload && state.payload.resultado);
    const mostrar = temDados && state.abaAtual !== "configurar";
    dom.contextBar.classList.toggle("oculto", !mostrar);
  }

  function ativarAbaPrincipal(nome, opts = {}) {
    const alvo = MAIN_TABS.includes(nome) ? nome : "configurar";
    state.abaAtual = alvo;

    document.querySelectorAll(".primary-tab").forEach((btn) => {
      const ativo = btn.dataset.mainTab === alvo;
      btn.classList.toggle("ativo", ativo);
      btn.setAttribute("aria-selected", ativo ? "true" : "false");
    });

    document.querySelectorAll(".main-panel").forEach((panel) => {
      panel.classList.toggle("ativo", panel.id === "main-panel-" + alvo);
    });

    atualizarVisibilidadeContextBar();

    if (opts.atualizarHash !== false) {
      const novoHash = "#" + alvo;
      if (window.location.hash !== novoHash) {
        try {
          window.history.replaceState(null, "", novoHash);
        } catch (e) {
          window.location.hash = novoHash;
        }
      }
    }

    // Redimensionar gráficos Chart.js ou redesenhar canvas quando a aba fica visível
    if (alvo === "visualizacao" && state.payload && state.payload.resultado && state.payload.resultado.fronteira_interativa) {
      desenharFronteiraCanvas(Number($("slider-fronteira").value || 0));
    }
    if (alvo === "resultados" || alvo === "pesos") {
      requestAnimationFrame(() => {
        Object.values(state.charts).forEach((ch) => {
          if (ch && typeof ch.resize === "function") ch.resize();
        });
      });
    }

    if (opts.scrollTop) {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  function ativarSubAbaPesos(sub) {
    state.pesosSubAba = sub === "completa" ? "completa" : "epocas";
    document.querySelectorAll("[data-pesos-sub]").forEach((btn) => {
      const ativo = btn.dataset.pesosSub === state.pesosSubAba;
      btn.classList.toggle("ativo", ativo);
      btn.setAttribute("aria-selected", ativo ? "true" : "false");
    });
    $("subpanel-pesos-epocas").classList.toggle("oculto", state.pesosSubAba !== "epocas");
    $("subpanel-pesos-completa").classList.toggle("oculto", state.pesosSubAba !== "completa");
  }

  function ativarSubAbaLab(sub) {
    const alvo = ["predicao", "passo", "comparador"].includes(sub) ? sub : "predicao";
    state.labSubAba = alvo;
    document.querySelectorAll("[data-lab-sub]").forEach((btn) => {
      const ativo = btn.dataset.labSub === alvo;
      btn.classList.toggle("ativo", ativo);
      btn.setAttribute("aria-selected", ativo ? "true" : "false");
    });
    $("subpanel-lab-predicao").classList.toggle("oculto", alvo !== "predicao");
    $("subpanel-lab-passo").classList.toggle("oculto", alvo !== "passo");
    $("subpanel-lab-comparador").classList.toggle("oculto", alvo !== "comparador");
  }

  // ========================================================================
  // Tema Claro / Escuro
  // ========================================================================
  function sincronizarBotaoTema() {
    const dark = isDark();
    if (dom.temaIcone) dom.temaIcone.textContent = dark ? "☀️" : "🌙";
    if (dom.temaRotulo) dom.temaRotulo.textContent = dark ? "Claro" : "Escuro";
  }

  function alternarTema() {
    const proximo = isDark() ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", proximo);
    try {
      localStorage.setItem("nn_studio_theme", proximo);
    } catch (e) {}
    sincronizarBotaoTema();
    renderizarArquiteturaSVG();
    if (state.payload) {
      renderizarGraficosChartJS(state.payload);
      renderizarMatrizConfusao(
        (state.payload.resultado && state.payload.resultado.matriz_confusao) || [],
        (state.payload.dados && state.payload.dados.nomes_classes) || []
      );
      if (state.payload.resultado && state.payload.resultado.fronteira_interativa) {
        desenharFronteiraCanvas(Number($("slider-fronteira").value || 0));
      }
    }
  }

  // ========================================================================
  // Alertas (respeitando role="alert" somente quando visível)
  // ========================================================================
  function mostrarErro(msg) {
    if (!dom.alertaErroBox) return;
    ativarAbaPrincipal("configurar", { scrollTop: true });
    dom.alertaErroTexto.textContent = msg;
    dom.alertaErroBox.setAttribute("role", "alert");
    dom.alertaErroBox.classList.remove("oculto");
    dom.alertaErroBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function esconderErro() {
    if (!dom.alertaErroBox) return;
    dom.alertaErroBox.classList.add("oculto");
    dom.alertaErroBox.removeAttribute("role");
    dom.alertaErroTexto.textContent = "";
  }

  // ========================================================================
  // Configuração do Formulário, Validação Visual & CSV Dropzone
  // ========================================================================
  function atualizarDicas() {
    const m = dom.selModelo.value;
    const b = dom.selBase.value;
    const a = dom.selAtiv.value;
    const ep = Number(dom.inEpocas.value || 0);

    dom.blocoCsv.classList.toggle("oculto", b !== "csv");
    dom.blocoPerceptron.classList.toggle("oculto", m !== "perceptron");
    dom.blocoMlp.classList.toggle("oculto", m !== "mlp");
    dom.blocoCnn.classList.toggle("oculto", m !== "cnn");

    if (m === "perceptron") {
      dom.dicaModelo.textContent = "Camada única em NumPy • bases tabulares ou pixels • até 200 épocas.";
      dom.dicaAtivacao.textContent = "Compatíveis: Degrau, Sigmoide ou Tanh.";
    } else if (m === "mlp") {
      dom.dicaModelo.textContent = "PyTorch • 1 a 5 camadas ocultas • até 200 épocas.";
      dom.dicaAtivacao.textContent = "Compatíveis: Sigmoide, Tanh, ReLU ou Leaky ReLU.";
    } else {
      dom.dicaModelo.textContent = "PyTorch Conv2D • exige base de imagens (Dígitos 8×8 ou MNIST) • até 30 épocas.";
      dom.dicaAtivacao.textContent = "Compatíveis: ReLU, Leaky ReLU, Sigmoide ou Tanh.";
    }

    const avisos = [];
    if (m === "cnn" && b !== "digits" && b !== "mnist_amostra") {
      avisos.push("CNN exige uma base de imagens (Dígitos 8×8 ou MNIST). Ao enviar, a validação RF12 explicará a incompatibilidade.");
    }
    if (m === "perceptron" && (a === "relu" || a === "leaky_relu")) {
      avisos.push("Perceptron não aceita ReLU/Leaky ReLU (use Degrau, Sigmoide ou Tanh). Você ainda pode enviar para testar RF12.");
    }
    if ((m === "mlp" || m === "cnn") && a === "degrau") {
      avisos.push("MLP e CNN usam backpropagation e não aceitam função Degrau (derivada nula). Você pode enviar para testar RF12.");
    }
    if (m === "cnn" && ep > 30) {
      avisos.push("CNN aceita no máximo 30 épocas para manter o tempo de resposta interativo.");
    }
    if (m === "perceptron" && dom.selAttrX.value && dom.selAttrX.value === dom.selAttrY.value) {
      avisos.push("Selecione dois atributos distintos nos eixos X e Y para a fronteira 2D.");
    }

    if (avisos.length > 0) {
      dom.avisoCompatTexto.textContent = avisos[0];
      dom.avisoCompat.classList.remove("oculto");
    } else {
      dom.avisoCompat.classList.add("oculto");
    }

    renderizarArquiteturaSVG();
  }

  function preencherAtributos(preservarSelecao) {
    const base = dom.selBase.value;
    let attrs = ATRIBUTOS_POR_BASE[base] || csvAtributos || [];
    if (base === "csv" && (!attrs || attrs.length < 2)) {
      attrs = ["Atributo 1", "Atributo 2"];
    }
    const prevX = preservarSelecao ? String(BOOT.initialAttrX ?? "0") : dom.selAttrX.value;
    const prevY = preservarSelecao ? String(BOOT.initialAttrY ?? "1") : dom.selAttrY.value;

    dom.selAttrX.innerHTML = "";
    dom.selAttrY.innerHTML = "";

    const limite = Math.min(attrs.length, 64);
    for (let i = 0; i < limite; i++) {
      const texto = `${i + 1}. ${attrs[i]}`;
      const opt1 = document.createElement("option");
      opt1.value = String(i);
      opt1.textContent = texto;
      dom.selAttrX.appendChild(opt1);

      const opt2 = document.createElement("option");
      opt2.value = String(i);
      opt2.textContent = texto;
      dom.selAttrY.appendChild(opt2);
    }

    dom.selAttrX.value = Number(prevX) < limite && prevX !== "" ? prevX : "0";
    if (Number(prevY) < limite && prevY !== "" && prevY !== dom.selAttrX.value) {
      dom.selAttrY.value = prevY;
    } else {
      dom.selAttrY.value = limite > 1 ? (dom.selAttrX.value === "0" ? "1" : "0") : "0";
    }
  }

  function lerPreviewCsv(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const primeiraLinha = String(reader.result || "").split(/\r?\n/)[0] || "";
      const sep = primeiraLinha.split(";").length > primeiraLinha.split(",").length ? ";" : ",";
      const cols = primeiraLinha
        .split(sep)
        .map((c) => c.trim())
        .filter(Boolean);
      if (cols.length >= 2) {
        csvAtributos = cols.slice(0, -1);
        BASE_META.csv.nIn = csvAtributos.length;
        preencherAtributos(false);
        renderizarArquiteturaSVG();
        dom.csvCacheInfo.classList.remove("oculto");
        dom.csvCacheNome.textContent = `${file.name} (${csvAtributos.length} atributos, sep "${sep}")`;
        dom.csvPreviewCols.innerHTML =
          cols
            .slice(0, 12)
            .map((c, idx) => {
              const ehClasse = idx === cols.length - 1;
              return `<span class="csv-col-chip ${ehClasse ? "classe-chip" : ""}">${escapeHtml(c)}${ehClasse ? " (classe)" : ""}</span>`;
            })
            .join("") + (cols.length > 12 ? `<span class="csv-col-chip">+${cols.length - 12} cols</span>` : "");
        dom.csvPreviewCols.classList.remove("oculto");
      }
    };
    reader.readAsText(file.slice(0, 8192));
  }

  // ========================================================================
  // Diagrama SVG Dinâmico da Arquitetura
  // ========================================================================
  function parseMlpLayers() {
    const nCam = Math.max(1, Math.min(5, parseInt(dom.inMlpCamadas.value, 10) || 2));
    const bruto = String(dom.inMlpNeuronios.value || "16, 8")
      .split(",")
      .map((s) => parseInt(s.trim(), 10))
      .filter((n) => Number.isFinite(n) && n > 0);
    if (bruto.length === 0) return Array(nCam).fill(8);
    if (bruto.length === 1) return Array(nCam).fill(bruto[0]);
    const res = [];
    for (let i = 0; i < nCam; i++) {
      res.push(bruto[i] ?? bruto[bruto.length - 1]);
    }
    return res;
  }

  function renderizarArquiteturaSVG() {
    if (!dom.archSvgWrap) return;
    const m = dom.selModelo.value;
    const b = dom.selBase.value;
    const meta = BASE_META[b] || BASE_META.iris;
    const nIn = b === "csv" && csvAtributos.length > 0 ? csvAtributos.length : meta.nIn;
    const nOut = meta.nOut;

    const strokeLine = isDark() ? "rgba(148,163,184,0.28)" : "rgba(100,116,139,0.28)";
    const textCol = isDark() ? "#cbd5e1" : "#334155";
    const accent = isDark() ? "#60a5fa" : "#2563eb";
    const accent2 = isDark() ? "#a78bfa" : "#7c3aed";
    const green = isDark() ? "#34d399" : "#059669";
    const cardBg = isDark() ? "#111827" : "#ffffff";

    if (dom.archEngineBadge) {
      dom.archEngineBadge.textContent = m === "perceptron" ? "NumPy" : "PyTorch";
    }

    const W = 360;
    const H = 132;

    if (m === "cnn") {
      const filtros = Math.max(1, Math.min(32, parseInt(dom.inCnnFiltros.value, 10) || 8));
      const k = Math.max(2, Math.min(7, parseInt(dom.inCnnKernel.value, 10) || 3));
      const imgTxt = meta.img || "Img";
      dom.archSummary.textContent = `${imgTxt} → Conv(${filtros}×${k}×${k}) → Pool → ${nOut}`;

      const side = meta.imgSide || 8;
      const convOut = Math.max(1, side - k + 1);
      const poolOut = Math.max(1, Math.floor(convOut / 2));
      const convParams = filtros * (k * k + 1);
      const fcParams = filtros * poolOut * poolOut * nOut + nOut;
      if (dom.archParamsEst) {
        dom.archParamsEst.textContent = meta.imgSide
          ? `~${(convParams + fcParams).toLocaleString("pt-BR")} parâmetros estimados`
          : "Requer base de imagens (8×8 ou 28×28)";
      }

      const stackVis = Math.min(filtros, 5);
      let stacks = "";
      for (let i = stackVis - 1; i >= 0; i--) {
        const dx = i * 5;
        const dy = i * 4;
        stacks += `<rect x="${98 + dx}" y="${22 + dy}" width="40" height="46" rx="4" fill="${cardBg}" stroke="${accent}" stroke-width="1.6"/>`;
      }
      let pools = "";
      for (let i = Math.min(stackVis, 4) - 1; i >= 0; i--) {
        const dx = i * 4;
        const dy = i * 3;
        pools += `<rect x="${184 + dx}" y="${30 + dy}" width="28" height="32" rx="4" fill="${cardBg}" stroke="${accent2}" stroke-width="1.5"/>`;
      }

      dom.archSvgWrap.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="${accent}"/>
            </marker>
          </defs>
          <rect x="14" y="24" width="46" height="46" rx="6" fill="${cardBg}" stroke="${textCol}" stroke-width="1.6"/>
          <line x1="14" y1="39" x2="60" y2="39" stroke="${strokeLine}"/>
          <line x1="14" y1="54" x2="60" y2="54" stroke="${strokeLine}"/>
          <line x1="29" y1="24" x2="29" y2="70" stroke="${strokeLine}"/>
          <line x1="45" y1="24" x2="45" y2="70" stroke="${strokeLine}"/>
          <text x="37" y="102" text-anchor="middle" font-size="9.5" fill="${textCol}" font-weight="600">Entrada</text>
          <text x="37" y="116" text-anchor="middle" font-size="8.5" fill="${accent}">${imgTxt}</text>

          <line x1="65" y1="47" x2="90" y2="47" stroke="${accent}" stroke-width="1.5" marker-end="url(#arr)"/>
          ${stacks}
          <text x="124" y="102" text-anchor="middle" font-size="9.5" fill="${textCol}" font-weight="600">Conv2D</text>
          <text x="124" y="116" text-anchor="middle" font-size="8.5" fill="${accent}">${filtros}×(${k}×${k})</text>

          <line x1="160" y1="47" x2="178" y2="47" stroke="${accent}" stroke-width="1.5" marker-end="url(#arr)"/>
          ${pools}
          <text x="202" y="102" text-anchor="middle" font-size="9.5" fill="${textCol}" font-weight="600">MaxPool</text>
          <text x="202" y="116" text-anchor="middle" font-size="8.5" fill="${accent2}">2×2</text>

          <line x1="228" y1="47" x2="250" y2="47" stroke="${accent}" stroke-width="1.5" marker-end="url(#arr)"/>
          <rect x="255" y="20" width="20" height="56" rx="5" fill="${accent2}" opacity="0.22" stroke="${accent2}" stroke-width="1.5"/>
          <text x="265" y="102" text-anchor="middle" font-size="9.5" fill="${textCol}" font-weight="600">FC</text>

          <line x1="280" y1="47" x2="302" y2="47" stroke="${accent}" stroke-width="1.5" marker-end="url(#arr)"/>
          <rect x="307" y="24" width="36" height="46" rx="8" fill="${green}" opacity="0.18" stroke="${green}" stroke-width="1.7"/>
          <text x="325" y="51" text-anchor="middle" font-size="11.5" font-weight="700" fill="${green}">${nOut}</text>
          <text x="325" y="102" text-anchor="middle" font-size="9.5" fill="${textCol}" font-weight="600">Classes</text>
        </svg>`;
      return;
    }

    // Perceptron ou MLP: desenhar camadas de nós conectadas
    const nSaidaEff = nOut === 2 ? 1 : nOut;
    const layers =
      m === "perceptron"
        ? [
            { label: "Entrada", count: nIn, color: textCol },
            { label: "Saída", count: nSaidaEff, color: green },
          ]
        : [
            { label: "Entrada", count: nIn, color: textCol },
            ...parseMlpLayers().map((n, idx) => ({ label: `H${idx + 1}`, count: n, color: accent2 })),
            { label: "Saída", count: nSaidaEff, color: green },
          ];

    dom.archSummary.textContent = layers.map((l) => l.count).join(" → ");

    let totalParamsEst = 0;
    for (let i = 0; i < layers.length - 1; i++) {
      totalParamsEst += (layers[i].count + 1) * layers[i + 1].count;
    }
    if (dom.archParamsEst) {
      dom.archParamsEst.textContent = `~${totalParamsEst.toLocaleString("pt-BR")} parâmetros estimados`;
    }

    const cols = layers.length;
    const padX = 36;
    const usableW = W - padX * 2;
    const xs = layers.map((_, i) => (cols === 1 ? W / 2 : padX + (usableW * i) / (cols - 1)));
    const topY = 16;
    const botY = 88;

    const coords = layers.map((layer, ci) => {
      const vis = Math.min(layer.count, 5);
      const pts = [];
      for (let i = 0; i < vis; i++) {
        const y = vis === 1 ? (topY + botY) / 2 : topY + ((botY - topY) * i) / (vis - 1);
        pts.push({ x: xs[ci], y });
      }
      return pts;
    });

    let edgesSvg = "";
    for (let c = 0; c < cols - 1; c++) {
      for (const a of coords[c]) {
        for (const p of coords[c + 1]) {
          edgesSvg += `<line x1="${a.x}" y1="${a.y}" x2="${p.x}" y2="${p.y}" stroke="${strokeLine}" stroke-width="1"/>`;
        }
      }
    }

    let nodesSvg = "";
    layers.forEach((layer, ci) => {
      coords[ci].forEach((pt) => {
        nodesSvg += `<circle cx="${pt.x}" cy="${pt.y}" r="5.5" fill="${cardBg}" stroke="${layer.color}" stroke-width="2"/>`;
      });
      nodesSvg += `<text x="${xs[ci]}" y="108" text-anchor="middle" font-size="9.5" fill="${textCol}" font-weight="600">${layer.label}</text>`;
      nodesSvg += `<text x="${xs[ci]}" y="122" text-anchor="middle" font-size="9" fill="${accent}" font-weight="700">${layer.count}</text>`;
    });

    dom.archSvgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${edgesSvg}${nodesSvg}</svg>`;
  }

  // ========================================================================
  // Presets
  // ========================================================================
  function aplicarPreset(chave) {
    const p = PRESETS[chave];
    if (!p) return;

    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("ativo", b.dataset.preset === chave);
    });

    dom.selModelo.value = p.modelo;
    dom.selBase.value = p.base;
    dom.selAtiv.value = p.ativacao;
    dom.inTaxa.value = p.taxa_aprendizado;
    dom.inEpocas.value = p.epocas;
    dom.inLote.value = p.tamanho_lote;
    dom.inPropTeste.value = p.prop_teste;
    dom.inSemente.value = p.semente;

    if (p.n_camadas_ocultas) dom.inMlpCamadas.value = p.n_camadas_ocultas;
    if (p.neuronios_ocultos) dom.inMlpNeuronios.value = p.neuronios_ocultos;
    if (p.num_filtros) dom.inCnnFiltros.value = p.num_filtros;
    if (p.tamanho_kernel) dom.inCnnKernel.value = p.tamanho_kernel;

    preencherAtributos(false);
    if (p.attr_x !== undefined) dom.selAttrX.value = p.attr_x;
    if (p.attr_y !== undefined) dom.selAttrY.value = p.attr_y;
    atualizarDicas();

    executarTreinoAsync();
  }

  // ========================================================================
  // Submissão Assíncrona (/api/treinar)
  // ========================================================================
  async function executarTreinoAsync() {
    pararAnimacoes();
    esconderErro();

    const modeloLabel = dom.selModelo.options[dom.selModelo.selectedIndex]?.text || dom.selModelo.value;
    const baseLabel = dom.selBase.options[dom.selBase.selectedIndex]?.text || dom.selBase.value;

    dom.progressoDetalhe.textContent = `Executando ${modeloLabel.split("—")[0].trim()} em ${baseLabel.split("(")[0].trim()} (${dom.inEpocas.value} épocas)...`;
    dom.progressoTreino.classList.remove("oculto");
    dom.btnTreinar.disabled = true;
    dom.btnTreinarTexto.textContent = "Treinando modelo...";
    if (dom.headerStatusTexto) dom.headerStatusTexto.textContent = "Treinando...";

    const metaForm = {
      taxa: dom.inTaxa.value,
      epocas: dom.inEpocas.value,
      lote: dom.inLote.value,
    };

    try {
      const fd = new FormData(dom.form);
      const resp = await fetch("/api/treinar", {
        method: "POST",
        body: fd,
        headers: { Accept: "application/json" },
      });

      const contentType = resp.headers.get("content-type") || "";
      if (!contentType.includes("application/json")) {
        throw new Error(`Resposta inesperada do servidor (HTTP ${resp.status}).`);
      }

      const payload = await resp.json();
      if (!resp.ok || !payload.ok) {
        if (dom.headerStatusTexto) dom.headerStatusTexto.textContent = "Validação RF12";
        mostrarErro(payload.erro || "Não foi possível concluir o treinamento.");
        return;
      }

      if (payload.csv_token) dom.csvToken.value = payload.csv_token;
      if (payload.csv_nome) {
        dom.csvCacheInfo.classList.remove("oculto");
        dom.csvCacheNome.textContent = payload.csv_nome;
      }
      if (Array.isArray(payload.csv_atributos) && payload.csv_atributos.length > 0) {
        csvAtributos = payload.csv_atributos;
        if (dom.selBase.value === "csv") preencherAtributos(false);
      }

      aplicarPayloadResultado(payload, { salvarHistorico: true, metaForm });
      ativarAbaPrincipal("resultados", { scrollTop: true });
      showToast(`Treino concluído: ${payload.resultado.modelo_nome} (${fmtPct(payload.resultado.acuracia_teste)} teste)`);
    } catch (err) {
      if (dom.headerStatusTexto) dom.headerStatusTexto.textContent = "Erro de conexão";
      mostrarErro(err && err.message ? err.message : "Falha de comunicação com o servidor Flask.");
    } finally {
      dom.progressoTreino.classList.add("oculto");
      dom.btnTreinar.disabled = false;
      dom.btnTreinarTexto.textContent = "Treinar modelo e analisar parâmetros";
    }
  }

  // ========================================================================
  // Renderização Completa de um Resultado
  // ========================================================================
  function pararAnimacoes() {
    if (state.epTimer) {
      clearInterval(state.epTimer);
      state.epTimer = null;
      const b = $("btn-ep-play");
      if (b) b.textContent = "▶ Play";
    }
    if (state.frTimer) {
      clearInterval(state.frTimer);
      state.frTimer = null;
      const b = $("btn-fr-play");
      if (b) b.textContent = "▶ Animar";
    }
  }

  function atualizarFaixaContexto(dados, res) {
    const tagEl = $("ctx-modelo");
    if (tagEl) {
      tagEl.textContent = res.modelo_nome || res.modelo || "—";
      tagEl.className =
        "preset-tag " +
        (res.modelo === "mlp" ? "tag-mlp" : res.modelo === "cnn" ? "tag-cnn" : "tag-perc");
    }
    if ($("ctx-base")) $("ctx-base").textContent = dados.nome || "—";
    if ($("ctx-ativacao")) $("ctx-ativacao").textContent = res.ativacao_nome || "—";
    if ($("ctx-acc-treino")) $("ctx-acc-treino").textContent = fmtPct(res.acuracia_treino);
    if ($("ctx-acc-teste")) $("ctx-acc-teste").textContent = fmtPct(res.acuracia_teste);
    if ($("ctx-tempo")) $("ctx-tempo").textContent = `${fmtNum(res.tempo_treino_seg, 2)}s`;

    if (dom.headerStatusTexto) {
      dom.headerStatusTexto.textContent = `${res.modelo_nome || res.modelo} • ${fmtPct(res.acuracia_teste)} teste`;
    }
    if (dom.dotResultados) dom.dotResultados.classList.remove("oculto");
    document.querySelectorAll(".primary-tab.sem-dados").forEach((t) => t.classList.remove("sem-dados"));
    atualizarVisibilidadeContextBar();
  }

  function aplicarPayloadResultado(payload, opts = {}) {
    pararAnimacoes();
    state.payload = payload;
    const dados = payload.dados || {};
    const res = payload.resultado || {};
    const graf = payload.graficos || {};

    // Trocar estados vazios pelo conteúdo nas abas 2, 3, 4 e 5
    $("empty-resultados").classList.add("oculto");
    $("content-resultados").classList.remove("oculto");
    $("empty-pesos").classList.add("oculto");
    $("content-pesos").classList.remove("oculto");
    $("empty-visualizacao").classList.add("oculto");
    $("content-visualizacao").classList.remove("oculto");
    $("empty-lab-pred").classList.add("oculto");
    $("card-predicao").classList.remove("oculto");

    // Faixa enxuta de contexto (1 linha)
    atualizarFaixaContexto(dados, res);

    // 1. Aba 2: KPIs, RF5 e Observações
    $("res-titulo-header").textContent = `${res.modelo_nome || res.modelo} — ${dados.nome || ""}`;
    $("res-meta-pills").innerHTML = `
      <span class="meta-pill"><strong>Modelo:</strong> ${escapeHtml(res.modelo_nome)}</span>
      <span class="meta-pill"><strong>Base:</strong> ${escapeHtml(dados.nome)} (${dados.total_amostras} amostras)</span>
      <span class="meta-pill"><strong>Ativação:</strong> ${escapeHtml(res.ativacao_nome)}</span>
      <span class="meta-pill"><strong>Arquitetura:</strong> ${escapeHtml(res.arquitetura_resumo)} (${res.total_parametros} parâmetros)</span>
    `;

    $("kpi-acc-treino").textContent = fmtPct(res.acuracia_treino);
    $("kpi-n-treino").textContent = `${dados.n_treino ?? "—"} amostras`;
    $("kpi-acc-teste").textContent = fmtPct(res.acuracia_teste);
    $("kpi-n-teste").textContent = `${dados.n_teste ?? "—"} amostras`;
    $("kpi-perda-nome").textContent = res.nome_perda || "Perda Final";
    $("kpi-perda-val").textContent = fmtNum(res.perda_final, 4);
    $("kpi-perda-sub").textContent = `Época ${res.epocas_executadas}`;
    $("kpi-epocas").textContent = `${res.epocas_executadas}/${res.epocas_solicitadas}`;

    const convEl = $("kpi-convergiu");
    if (res.convergiu === true) {
      convEl.innerHTML = `<span class="badge badge-ok">Convergiu (0 erros)</span>`;
    } else if (res.convergiu === false) {
      convEl.innerHTML = `<span class="badge badge-aviso">Não zerou erros</span>`;
    } else {
      convEl.textContent = "Treino concluído";
    }

    $("kpi-tempo").textContent = `${fmtNum(res.tempo_treino_seg, 2)}s`;
    $("kpi-params").textContent = `${res.total_parametros} params`;

    $("res-escala-info").textContent = dados.escala_info || "";
    $("res-subconjunto-info").innerHTML = dados.subconjunto_info
      ? ` • <strong>Amostragem:</strong> ${escapeHtml(dados.subconjunto_info)}`
      : "";

    const obsEl = $("res-observacoes");
    if (Array.isArray(res.observacoes) && res.observacoes.length > 0) {
      obsEl.innerHTML = res.observacoes.map((o) => `<li>${escapeHtml(o)}</li>`).join("");
      obsEl.classList.remove("oculto");
    } else {
      obsEl.innerHTML = "";
      obsEl.classList.add("oculto");
    }

    // 2. Atualizar imagens base64 Matplotlib
    atualizarImagem("img-perda-acuracia", graf.perda_acuracia);
    atualizarImagem("img-matriz-confusao", graf.matriz_confusao);
    atualizarImagem("img-evolucao-params", graf.evolucao_parametros);
    atualizarImagem("img-norma-camadas", graf.norma_camadas);
    atualizarImagem("img-fronteira-perceptron", graf.fronteira_perceptron);
    atualizarImagem("img-mapa-pesos", graf.mapa_pesos);
    atualizarImagem("img-mapa-pesos-mlp", graf.mapa_pesos);
    atualizarImagem("img-filtros-cnn", graf.filtros_cnn);
    atualizarImagem("img-mapas-cnn", graf.mapas_ativacao_cnn);

    $("card-mapa-pesos-tab2").classList.toggle("oculto", !graf.mapa_pesos);
    $("img-mapas-cnn").classList.toggle("oculto", !graf.mapas_ativacao_cnn);

    // 3. Aba 2: Gráficos interativos + Matriz de Confusão
    renderizarGraficosChartJS(payload);
    renderizarMatrizConfusao(res.matriz_confusao || [], dados.nomes_classes || []);

    // 4. Aba 3: Pesos & Bias (RF9)
    $("pesos-foco-titulo").textContent = `${res.unidade_foco_titulo || "Unidade em Foco"} — Pesos e Bias (RF9)`;
    configurarInspetorEpocas(res);
    renderizarTabelaEpocas(res);
    state.tabelaSort = { col: null, asc: true };
    $("filtro-tabela-params").value = "";
    renderizarTabelaInicialFinal(res);
    renderizarTabelaNormas(res);

    // 5. Aba 4: Fronteira / Filtros / MLP
    const modelo = res.modelo;
    $("visual-perceptron").classList.toggle("oculto", modelo !== "perceptron");
    $("visual-cnn").classList.toggle("oculto", modelo !== "cnn");
    $("visual-mlp").classList.toggle("oculto", modelo !== "mlp");

    if (modelo === "perceptron") {
      $("tab-visual-label").textContent = "Fronteira 2D (RF10)";
      configurarFronteiraInterativa(res, dados);
    } else if (modelo === "cnn") {
      $("tab-visual-label").textContent = "Filtros CNN (RF11)";
      configurarInspetorCNN(res, dados);
    } else {
      $("tab-visual-label").textContent = "Camadas MLP";
      $("mlp-ativ-nome").textContent = res.ativacao_nome || "";
      $("mlp-arq-info").textContent = `${res.arquitetura_resumo || ""} (${res.total_parametros || 0} parâmetros)`;
    }

    // 6. Aba 5: Laboratório (Predição ao Vivo, Passo Manual, Comparador)
    configurarPredicaoAoVivo(payload);
    const temPasso = Boolean(res.passo_manual_disponivel && payload.run_id);
    $("card-passo-manual").classList.toggle("oculto", !temPasso);
    $("empty-lab-passo").classList.toggle("oculto", temPasso);
    if (temPasso) {
      $("input-passo-idx").value = "0";
      $("input-passo-idx").max = String(Math.max(0, (dados.n_treino || 1) - 1));
      carregarPassoManual(0);
    }

    if (opts.salvarHistorico) {
      registrarNoHistorico(payload, opts.metaForm || {});
    }
  }

  function atualizarImagem(imgId, b64) {
    const el = $(imgId);
    if (!el) return;
    if (b64) {
      el.src = b64.startsWith("data:") ? b64 : "data:image/png;base64," + b64;
    } else {
      el.removeAttribute("src");
    }
  }

  // ========================================================================
  // Gráficos Chart.js (com fallback automático para Matplotlib)
  // ========================================================================
  function destruirChart(key) {
    if (state.charts[key]) {
      try {
        state.charts[key].destroy();
      } catch (e) {}
      state.charts[key] = null;
    }
  }

  function chartBaseOptions(yTitle, xTitle = "Época") {
    const gridColor = isDark() ? "rgba(148, 163, 184, 0.14)" : "rgba(15, 23, 42, 0.08)";
    const textColor = isDark() ? "#cbd5e1" : "#334155";
    return {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: { color: textColor, boxWidth: 12, font: { size: 11.5 } },
        },
        tooltip: {
          backgroundColor: isDark() ? "#0f172a" : "rgba(15, 23, 42, 0.92)",
          titleColor: "#f8fafc",
          bodyColor: "#e2e8f0",
          padding: 9,
          cornerRadius: 8,
        },
      },
      scales: {
        x: {
          title: { display: true, text: xTitle, color: textColor, font: { size: 11, weight: "600" } },
          ticks: { color: textColor, maxTicksLimit: 10 },
          grid: { color: gridColor },
        },
        y: {
          title: { display: true, text: yTitle, color: textColor, font: { size: 11, weight: "600" } },
          ticks: { color: textColor },
          grid: { color: gridColor },
        },
      },
    };
  }

  function renderizarGraficosChartJS(payload) {
    const res = payload.resultado || {};
    const temChartJS = typeof window.Chart !== "undefined";

    $("curvas-interativas-wrap").classList.toggle("oculto", !temChartJS);
    $("curvas-mpl-wrap").classList.toggle("oculto", temChartJS);
    $("btn-toggle-mpl-curvas").textContent = "Ver Matplotlib";

    $("traj-interativa-wrap").classList.toggle("oculto", !temChartJS);
    $("traj-mpl-wrap").classList.toggle("oculto", temChartJS);
    $("btn-toggle-mpl-traj").textContent = "Ver Matplotlib";

    $("norma-interativa-wrap").classList.toggle("oculto", !temChartJS);
    $("norma-mpl-wrap").classList.toggle("oculto", temChartJS);
    $("btn-toggle-mpl-norma").textContent = "Ver Matplotlib";

    if (!temChartJS) return;

    const epocas = res.epocas_eixo || [];

    // 1. Gráfico de Perda
    destruirChart("perda");
    const ctxPerda = $("chart-perda");
    if (ctxPerda && epocas.length > 0) {
      state.charts.perda = new window.Chart(ctxPerda, {
        type: "line",
        data: {
          labels: epocas,
          datasets: [
            {
              label: res.nome_perda || "Perda",
              data: res.historico_perda || [],
              borderColor: "#dc2626",
              backgroundColor: "rgba(220, 38, 38, 0.12)",
              fill: true,
              tension: 0.25,
              pointRadius: epocas.length > 40 ? 0 : 2.5,
              borderWidth: 2.2,
            },
          ],
        },
        options: chartBaseOptions(res.nome_perda || "Perda"),
      });
    }

    // 2. Gráfico de Acurácia
    destruirChart("acuracia");
    const ctxAcc = $("chart-acuracia");
    if (ctxAcc && epocas.length > 0) {
      const optAcc = chartBaseOptions("Acurácia (%)");
      optAcc.scales.y.min = 0;
      optAcc.scales.y.max = 105;
      state.charts.acuracia = new window.Chart(ctxAcc, {
        type: "line",
        data: {
          labels: epocas,
          datasets: [
            {
              label: "Treino (%)",
              data: (res.historico_acc_treino || []).map((v) => Number((v * 100).toFixed(2))),
              borderColor: "#2563eb",
              backgroundColor: "rgba(37, 99, 235, 0.08)",
              tension: 0.25,
              pointRadius: epocas.length > 40 ? 0 : 2.5,
              borderWidth: 2.2,
            },
            {
              label: "Teste (%)",
              data: (res.historico_acc_teste || []).map((v) => Number((v * 100).toFixed(2))),
              borderColor: "#059669",
              backgroundColor: "rgba(5, 150, 105, 0.08)",
              borderDash: [5, 3],
              tension: 0.25,
              pointRadius: epocas.length > 40 ? 0 : 2.5,
              borderWidth: 2.2,
            },
          ],
        },
        options: optAcc,
      });
    }

    // 3. Trajetória dos pesos & bias
    destruirChart("trajetoria");
    const ctxTraj = $("chart-trajetoria");
    const histFoco = res.historico_foco || [];
    if (ctxTraj && histFoco.length > 0) {
      const labelsFoco = histFoco.map((r) => r.epoca);
      const nomesW = res.nomes_pesos_foco || [];
      const nW = Math.min((histFoco[0].pesos || []).length, 9);
      const datasets = [
        {
          label: "bias",
          data: histFoco.map((r) => Number(r.bias)),
          borderColor: isDark() ? "#f8fafc" : "#0f172a",
          borderDash: [6, 3],
          borderWidth: 2.4,
          pointRadius: histFoco.length > 40 ? 0 : 2,
          tension: 0.2,
        },
      ];
      for (let i = 0; i < nW; i++) {
        const nomeCurto = nomesW[i] ? (nomesW[i].length > 16 ? nomesW[i].slice(0, 16) + "…" : nomesW[i]) : `w${i + 1}`;
        datasets.push({
          label: `w${i + 1} (${nomeCurto})`,
          data: histFoco.map((r) => Number(r.pesos[i])),
          borderColor: PALETTE[i % PALETTE.length],
          borderWidth: 2,
          pointRadius: histFoco.length > 40 ? 0 : 2,
          tension: 0.2,
        });
      }

      state.charts.trajetoria = new window.Chart(ctxTraj, {
        type: "line",
        data: { labels: labelsFoco, datasets },
        options: chartBaseOptions("Valor do parâmetro"),
      });
    }

    // 4. Norma da variação dos pesos por camada
    destruirChart("normas");
    const ctxNorm = $("chart-normas");
    const normasMap = res.normas_variacao_camadas || {};
    const chavesCamadas = Object.keys(normasMap);
    if (ctxNorm && chavesCamadas.length > 0) {
      const maxLen = Math.max(...chavesCamadas.map((k) => (normasMap[k] || []).length));
      const labelsNorm = Array.from({ length: maxLen }, (_, i) => i + 1);
      const datasets = chavesCamadas.map((cam, idx) => ({
        label: cam,
        data: normasMap[cam],
        borderColor: PALETTE[idx % PALETTE.length],
        borderWidth: 2.2,
        pointRadius: maxLen > 40 ? 0 : 2.5,
        tension: 0.2,
      }));
      state.charts.normas = new window.Chart(ctxNorm, {
        type: "line",
        data: { labels: labelsNorm, datasets },
        options: chartBaseOptions("||ΔW||₂"),
      });
    }
  }

  // ========================================================================
  // Matriz de Confusão Interativa
  // ========================================================================
  function renderizarMatrizConfusao(cm, nomesClasses) {
    const container = $("cm-grid-container");
    const hoverBox = $("cm-hover-stats");
    if (!container) return;

    if (!Array.isArray(cm) || cm.length === 0) {
      container.innerHTML = `<p class="dica">Matriz de confusão indisponível.</p>`;
      return;
    }

    const n = cm.length;
    const labels = nomesClasses.length === n ? nomesClasses : cm.map((_, i) => `C${i}`);
    let maxVal = 1;
    let total = 0;
    let acertos = 0;
    const rowSums = cm.map((row) => row.reduce((a, b) => a + Number(b), 0));

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const v = Number(cm[r][c]);
        if (v > maxVal) maxVal = v;
        total += v;
        if (r === c) acertos += v;
      }
    }

    let html = `<table class="cm-table"><thead><tr><th class="cm-row-header">Real \\ Prev.</th>`;
    labels.forEach((lbl) => {
      html += `<th title="${escapeHtml(lbl)}">${escapeHtml(lbl.length > 10 ? lbl.slice(0, 10) + "…" : lbl)}</th>`;
    });
    html += `</tr></thead><tbody>`;

    for (let r = 0; r < n; r++) {
      html += `<tr><th class="cm-row-header" title="${escapeHtml(labels[r])}">${escapeHtml(labels[r].length > 12 ? labels[r].slice(0, 12) + "…" : labels[r])}</th>`;
      for (let c = 0; c < n; c++) {
        const v = Number(cm[r][c]);
        const pct = rowSums[r] > 0 ? (v / rowSums[r]) * 100 : 0;
        const alpha = v === 0 ? 0.05 : 0.16 + 0.68 * (v / maxVal);
        const bg =
          r === c
            ? `rgba(16, 185, 129, ${alpha.toFixed(2)})`
            : v > 0
            ? `rgba(239, 68, 68, ${alpha.toFixed(2)})`
            : isDark()
            ? "rgba(148,163,184,0.06)"
            : "rgba(15,23,42,0.03)";
        const textStyle = alpha > 0.5 ? "color:#ffffff;" : "";
        html += `
          <td class="cm-cell" style="background:${bg};${textStyle}" data-r="${r}" data-c="${c}" data-v="${v}" data-pct="${pct.toFixed(1)}" data-rowsum="${rowSums[r]}">
            <span class="cm-cell-val">${v}</span>
            <span class="cm-cell-pct">${pct.toFixed(0)}%</span>
          </td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;
    container.innerHTML = html;

    hoverBox.innerHTML = `
      <div style="display:flex; flex-direction:column; gap:0.35rem;">
        <div><strong>Total no teste:</strong> ${total} amostras</div>
        <div><strong>Acertos (diagonal):</strong> <span class="num-pos">${acertos}</span> (${total > 0 ? ((acertos / total) * 100).toFixed(1) : "0.0"}%)</div>
        <div><strong>Erros (fora da diagonal):</strong> <span class="num-neg">${total - acertos}</span></div>
      </div>`;

    container.querySelectorAll(".cm-cell").forEach((cell) => {
      cell.addEventListener("mouseenter", () => {
        const r = Number(cell.dataset.r);
        const c = Number(cell.dataset.c);
        const v = Number(cell.dataset.v);
        const pct = cell.dataset.pct;
        const rowsum = cell.dataset.rowsum;
        const tipo = r === c ? `<span class="badge badge-ok">Acerto</span>` : `<span class="badge badge-erro">Erro de classificação</span>`;
        hoverBox.innerHTML = `
          <div style="display:flex; flex-direction:column; gap:0.4rem;">
            <div>${tipo}</div>
            <div><strong>Classe real:</strong> ${escapeHtml(labels[r])}</div>
            <div><strong>Classe prevista:</strong> ${escapeHtml(labels[c])}</div>
            <div><strong>Quantidade:</strong> <span class="mono">${v} / ${rowsum}</span> (${pct}% da classe real)</div>
          </div>`;
      });
    });
  }

  // ========================================================================
  // Aba 3: Inspetor Interativo de Épocas, Tabelas & Exportar CSV (RF9)
  // ========================================================================
  function configurarInspetorEpocas(res) {
    const hist = res.historico_foco || [];
    const slider = $("slider-epoca-pesos");
    if (!hist.length) {
      $("inspetor-epoca-wrap").classList.add("oculto");
      return;
    }
    $("inspetor-epoca-wrap").classList.remove("oculto");
    slider.min = "0";
    slider.max = String(hist.length - 1);
    slider.value = String(hist.length - 1);
    renderizarBarrasEpoca(hist.length - 1);
  }

  function renderizarBarrasEpoca(idx) {
    if (!state.payload || !state.payload.resultado) return;
    const res = state.payload.resultado;
    const hist = res.historico_foco || [];
    if (!hist.length) return;

    const safeIdx = Math.max(0, Math.min(hist.length - 1, idx));
    const atual = hist[safeIdx];
    const ini = hist[0];
    const nomes = res.nomes_pesos_foco || [];

    $("slider-epoca-pesos").value = String(safeIdx);
    $("label-epoca-pesos").textContent = `Época ${atual.epoca} / ${hist[hist.length - 1].epoca}`;

    let maxAbs = 0.25;
    hist.forEach((h) => {
      maxAbs = Math.max(maxAbs, Math.abs(h.bias || 0));
      (h.pesos || []).slice(0, 12).forEach((w) => {
        maxAbs = Math.max(maxAbs, Math.abs(w || 0));
      });
    });

    const itens = [
      {
        nome: "bias (viés)",
        val: Number(atual.bias),
        delta: Number(atual.bias) - Number(ini.bias),
      },
    ];
    const maxMostrar = Math.min((atual.pesos || []).length, 11);
    for (let i = 0; i < maxMostrar; i++) {
      itens.push({
        nome: `w${i + 1}: ${nomes[i] || `param_${i + 1}`}`,
        val: Number(atual.pesos[i]),
        delta: Number(atual.pesos[i]) - Number(ini.pesos[i]),
      });
    }

    $("pesos-barras-vivas").innerHTML = itens
      .map((it) => {
        const frac = Math.min(1, Math.abs(it.val) / maxAbs) * 50;
        const left = it.val >= 0 ? 50 : 50 - frac;
        const clsFill = it.val >= 0 ? "pos" : "neg";
        const clsDelta = it.delta >= 0 ? "num-pos" : "num-neg";
        return `
          <div class="weight-bar-card">
            <div class="weight-bar-top">
              <span class="weight-bar-name" title="${escapeHtml(it.nome)}">${escapeHtml(it.nome)}</span>
              <span class="weight-bar-nums">
                <strong>${fmtSigned(it.val, 3)}</strong>
                <span class="${clsDelta}" style="margin-left:4px;">(Δ${fmtSigned(it.delta, 3)})</span>
              </span>
            </div>
            <div class="weight-bar-track">
              <div class="weight-bar-zero"></div>
              <div class="weight-bar-fill ${clsFill}" style="left:${left.toFixed(1)}%; width:${frac.toFixed(1)}%;"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderizarTabelaEpocas(res) {
    const tbl = $("tabela-epocas");
    const nomes = (res.nomes_pesos_foco || []).slice(0, 9);
    const linhas = res.tabela_epocas_foco || [];

    const thCols = nomes
      .map((n, i) => `<th title="${escapeHtml(n)}">w${i + 1} (${escapeHtml(n.length > 13 ? n.slice(0, 13) + "…" : n)})</th>`)
      .join("");
    tbl.querySelector("thead").innerHTML = `<tr><th>Época</th><th>bias</th>${thCols}</tr>`;

    tbl.querySelector("tbody").innerHTML = linhas
      .map((l) => {
        const cls = l.eh_delta ? "linha-delta" : "";
        const tds = (l.pesos || []).map((v) => `<td>${fmtSigned(v, 3)}</td>`).join("");
        return `<tr class="${cls}"><td>${escapeHtml(l.epoca)}</td><td>${fmtSigned(l.bias, 3)}</td>${tds}</tr>`;
      })
      .join("");
  }

  function renderizarTabelaInicialFinal(res) {
    const tbody = $("tabela-inicial-final").querySelector("tbody");
    const filtro = ($("filtro-tabela-params").value || "").trim().toLowerCase();
    let itens = (res.tabela_inicial_final || []).map((it) => ({
      ...it,
      abs_delta: Math.abs(Number(it.delta)),
    }));

    if (filtro) {
      itens = itens.filter(
        (it) =>
          String(it.parametro).toLowerCase().includes(filtro) ||
          String(it.nome).toLowerCase().includes(filtro)
      );
    }

    if (state.tabelaSort.col) {
      const col = state.tabelaSort.col;
      const mult = state.tabelaSort.asc ? 1 : -1;
      itens.sort((a, b) => {
        if (col === "parametro" || col === "nome") {
          return String(a[col]).localeCompare(String(b[col])) * mult;
        }
        return (Number(a[col]) - Number(b[col])) * mult;
      });
    }

    $("contagem-tabela-params").textContent = `Exibindo ${itens.length} de ${(res.tabela_inicial_final || []).length} parâmetros`;

    tbody.innerHTML = itens
      .map((it) => {
        const cls = Number(it.delta) >= 0 ? "num-pos" : "num-neg";
        return `
          <tr>
            <td>${escapeHtml(it.parametro)}</td>
            <td class="td-left">${escapeHtml(it.nome)}</td>
            <td>${fmtSigned(it.inicial, 4)}</td>
            <td>${fmtSigned(it.final, 4)}</td>
            <td class="${cls}">${fmtSigned(it.delta, 4)}</td>
            <td>${fmtNum(it.abs_delta, 4)}</td>
          </tr>`;
      })
      .join("");
  }

  function renderizarTabelaNormas(res) {
    const tbody = $("tabela-normas").querySelector("tbody");
    const itens = res.resumo_normas_camadas || [];
    tbody.innerHTML = itens
      .map(
        (it) => `
        <tr>
          <td>${escapeHtml(it.camada)}</td>
          <td>${fmtNum(it.norma_epoca_1, 4)}</td>
          <td>${fmtNum(it.norma_ultima_epoca, 4)}</td>
          <td>${fmtNum(it.norma_media, 4)}</td>
          <td><strong>${fmtNum(it.norma_delta_total, 4)}</strong></td>
        </tr>`
      )
      .join("");
  }

  function exportarTabelaCSV() {
    if (!state.payload || !state.payload.resultado) return;
    const res = state.payload.resultado;
    const nomes = (res.nomes_pesos_foco || []).slice(0, 9);
    const cab = ["Epoca", "bias", ...nomes.map((n, i) => `w${i + 1}_${n.replace(/;/g, "_")}`)];
    const linhas = [cab.join(";")];
    (res.tabela_epocas_foco || []).forEach((l) => {
      const vals = [l.epoca, Number(l.bias).toFixed(6), ...(l.pesos || []).map((v) => Number(v).toFixed(6))];
      linhas.push(vals.join(";"));
    });
    const blob = new Blob(["\uFEFF" + linhas.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `pesos_${res.modelo}_epocas.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast("CSV exportado com sucesso!");
  }

  // ========================================================================
  // Aba 4A: Fronteira Interativa do Perceptron (Canvas HTML5 — RF10)
  // ========================================================================
  function configurarFronteiraInterativa(res, dados) {
    const fr = res.fronteira_interativa;
    const slider = $("slider-fronteira");
    if (!fr || !Array.isArray(fr.retas_por_epoca) || fr.retas_por_epoca.length === 0) {
      $("fronteira-subtitulo").textContent = "Dados interativos da fronteira não disponíveis; veja o painel comparativo abaixo.";
      return;
    }

    $("fronteira-subtitulo").textContent =
      fr.subtitulo || `Atributos padronizados: ${fr.attr_x_nome} × ${fr.attr_y_nome}`;
    slider.min = "0";
    slider.max = String(fr.retas_por_epoca.length - 1);
    slider.value = String(fr.retas_por_epoca.length - 1);

    const classes = dados.nomes_classes || [];
    const classesUnicas = Array.from(new Set((fr.pontos_treino && fr.pontos_treino.classe) || [])).sort((a, b) => a - b);
    $("fronteira-legenda").innerHTML = classesUnicas
      .map((c, idx) => {
        const nome = classes[c] !== undefined ? classes[c] : `Classe ${c}`;
        const cor = PALETTE[idx % PALETTE.length];
        return `<span><span class="legend-dot" style="background:${cor}"></span>${escapeHtml(nome)}</span>`;
      })
      .join("");

    desenharFronteiraCanvas(fr.retas_por_epoca.length - 1);
  }

  function calcularLimitesFronteira(fr) {
    const xs = (fr.pontos_treino && fr.pontos_treino.x) || [-2, 2];
    const ys = (fr.pontos_treino && fr.pontos_treino.y) || [-2, 2];
    let xMin = Math.min(...xs);
    let xMax = Math.max(...xs);
    let yMin = Math.min(...ys);
    let yMax = Math.max(...ys);
    const dx = Math.max(0.5, (xMax - xMin) * 0.16);
    const dy = Math.max(0.5, (yMax - yMin) * 0.16);
    return { xMin: xMin - dx, xMax: xMax + dx, yMin: yMin - dy, yMax: yMax + dy };
  }

  function desenharFronteiraCanvas(idx) {
    if (!state.payload || !state.payload.resultado || !state.payload.resultado.fronteira_interativa) return;
    const fr = state.payload.resultado.fronteira_interativa;
    const retas = fr.retas_por_epoca || [];
    if (!retas.length) return;

    const safeIdx = Math.max(0, Math.min(retas.length - 1, idx));
    const reta = retas[safeIdx];
    $("slider-fronteira").value = String(safeIdx);
    $("label-fronteira-epoca").textContent = `Época ${reta.epoca} / ${retas[retas.length - 1].epoca}`;

    const wx = Number(reta.w_x || 0);
    const wy = Number(reta.w_y || 0);
    const b = Number(reta.bias || 0);
    $("fronteira-equacao").textContent = `${fmtSigned(wx, 3)}·x ${wy >= 0 ? "+" : "−"} ${Math.abs(wy).toFixed(3)}·y ${b >= 0 ? "+" : "−"} ${Math.abs(b).toFixed(3)} = 0`;
    $("fronteira-acc").textContent = reta.acc_treino !== null && reta.acc_treino !== undefined ? fmtPct(reta.acc_treino) : "—";
    $("fronteira-coefs").innerHTML = `w_x = ${fmtSigned(wx, 4)} &nbsp;|&nbsp; w_y = ${fmtSigned(wy, 4)} &nbsp;|&nbsp; b = ${fmtSigned(b, 4)}`;

    const canvas = $("canvas-fronteira");
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = 740;
    const cssH = 470;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const dark = isDark();
    const pad = { l: 60, r: 24, t: 22, b: 50 };
    const pw = cssW - pad.l - pad.r;
    const ph = cssH - pad.t - pad.b;

    const lim = calcularLimitesFronteira(fr);
    const toPx = (x) => pad.l + ((x - lim.xMin) / (lim.xMax - lim.xMin)) * pw;
    const toPy = (y) => pad.t + ph - ((y - lim.yMin) / (lim.yMax - lim.yMin)) * ph;

    // Fundo
    ctx.fillStyle = dark ? "#0f172a" : "#ffffff";
    ctx.fillRect(0, 0, cssW, cssH);

    // Regiões de decisão (semiplanos sutis)
    if (Math.hypot(wx, wy) > 1e-8) {
      const gridN = 32;
      const cellW = pw / gridN;
      const cellH = ph / gridN;
      for (let gx = 0; gx < gridN; gx++) {
        for (let gy = 0; gy < gridN; gy++) {
          const cx = lim.xMin + ((gx + 0.5) / gridN) * (lim.xMax - lim.xMin);
          const cy = lim.yMax - ((gy + 0.5) / gridN) * (lim.yMax - lim.yMin);
          const z = wx * cx + wy * cy + b;
          ctx.fillStyle =
            z >= 0
              ? dark
                ? "rgba(59, 130, 246, 0.13)"
                : "rgba(37, 99, 235, 0.08)"
              : dark
              ? "rgba(16, 185, 129, 0.11)"
              : "rgba(16, 185, 129, 0.07)";
          ctx.fillRect(pad.l + gx * cellW, pad.t + gy * cellH, cellW + 0.5, cellH + 0.5);
        }
      }
    }

    // Grade e eixos
    ctx.strokeStyle = dark ? "rgba(148, 163, 184, 0.16)" : "rgba(15, 23, 42, 0.09)";
    ctx.lineWidth = 1;
    ctx.font = "11px Consolas, monospace";
    ctx.fillStyle = dark ? "#94a3b8" : "#475569";

    for (let i = 0; i <= 5; i++) {
      const vx = lim.xMin + (i / 5) * (lim.xMax - lim.xMin);
      const px = toPx(vx);
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + ph);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(vx.toFixed(1), px, pad.t + ph + 16);

      const vy = lim.yMin + (i / 5) * (lim.yMax - lim.yMin);
      const py = toPy(vy);
      ctx.beginPath();
      ctx.moveTo(pad.l, py);
      ctx.lineTo(pad.l + pw, py);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(vy.toFixed(1), pad.l - 8, py + 4);
    }

    ctx.strokeStyle = dark ? "#334155" : "#cbd5e1";
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    ctx.fillStyle = dark ? "#e2e8f0" : "#1e293b";
    ctx.font = "600 12.5px 'Segoe UI', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(fr.attr_x_nome || "Eixo X", pad.l + pw / 2, cssH - 12);
    ctx.save();
    ctx.translate(16, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(fr.attr_y_nome || "Eixo Y", 0, 0);
    ctx.restore();

    // Pontos de treino
    const pts = fr.pontos_treino || { x: [], y: [], classe: [] };
    const classesUnicas = Array.from(new Set(pts.classe || [])).sort((a, b) => a - b);
    for (let i = 0; i < (pts.x || []).length; i++) {
      const px = toPx(pts.x[i]);
      const py = toPy(pts.y[i]);
      const cIdx = Math.max(0, classesUnicas.indexOf(pts.classe[i]));
      ctx.beginPath();
      ctx.arc(px, py, 5.2, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE[cIdx % PALETTE.length];
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = dark ? "#0f172a" : "#ffffff";
      ctx.stroke();
    }

    // Reta da fronteira de decisão
    if (Math.hypot(wx, wy) > 1e-8) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.l, pad.t, pw, ph);
      ctx.clip();

      let x1, y1, x2, y2;
      if (Math.abs(wy) > 1e-6) {
        x1 = lim.xMin;
        y1 = -(wx * x1 + b) / wy;
        x2 = lim.xMax;
        y2 = -(wx * x2 + b) / wy;
      } else {
        x1 = x2 = -b / wx;
        y1 = lim.yMin;
        y2 = lim.yMax;
      }

      ctx.beginPath();
      ctx.moveTo(toPx(x1), toPy(y1));
      ctx.lineTo(toPx(x2), toPy(y2));
      ctx.strokeStyle = dark ? "#fbbf24" : "#dc2626";
      ctx.lineWidth = 3;
      ctx.setLineDash([]);
      ctx.stroke();
      ctx.restore();
    }

    canvas._frMeta = { lim, pad, pw, ph, cssW, cssH, pts, classesUnicas };
  }

  function configurarHoverFronteira() {
    const canvas = $("canvas-fronteira");
    const tip = $("fronteira-tooltip");
    if (!canvas || !tip) return;

    canvas.addEventListener("mousemove", (ev) => {
      if (!canvas._frMeta || !state.payload) return;
      const rect = canvas.getBoundingClientRect();
      const { lim, pad, pw, ph, cssW, cssH, pts } = canvas._frMeta;
      const mx = ((ev.clientX - rect.left) / rect.width) * cssW;
      const my = ((ev.clientY - rect.top) / rect.height) * cssH;

      if (mx < pad.l || mx > pad.l + pw || my < pad.t || my > pad.t + ph) {
        tip.classList.add("oculto");
        return;
      }

      const xVal = lim.xMin + ((mx - pad.l) / pw) * (lim.xMax - lim.xMin);
      const yVal = lim.yMax - ((my - pad.t) / ph) * (lim.yMax - lim.yMin);

      let bestDist = 14;
      let bestTxt = `x=${xVal.toFixed(2)}, y=${yVal.toFixed(2)}`;
      const classes = (state.payload.dados && state.payload.dados.nomes_classes) || [];
      for (let i = 0; i < (pts.x || []).length; i++) {
        const px = pad.l + ((pts.x[i] - lim.xMin) / (lim.xMax - lim.xMin)) * pw;
        const py = pad.t + ph - ((pts.y[i] - lim.yMin) / (lim.yMax - lim.yMin)) * ph;
        const d = Math.hypot(px - mx, py - my);
        if (d < bestDist) {
          bestDist = d;
          const cname = classes[pts.classe[i]] ?? `Classe ${pts.classe[i]}`;
          bestTxt = `${cname} • (${pts.x[i].toFixed(2)}, ${pts.y[i].toFixed(2)})`;
        }
      }

      tip.textContent = bestTxt;
      tip.style.left = Math.min(rect.width - 170, Math.max(8, ev.clientX - rect.left + 12)) + "px";
      tip.style.top = Math.max(8, ev.clientY - rect.top - 28) + "px";
      tip.classList.remove("oculto");
    });

    canvas.addEventListener("mouseleave", () => tip.classList.add("oculto"));
  }

  // ========================================================================
  // Aba 4B: Inspetor Interativo de Filtros CNN (RF11)
  // ========================================================================
  function corDivergente(val, maxAbs) {
    const t = maxAbs > 1e-8 ? Math.max(-1, Math.min(1, val / maxAbs)) : 0;
    if (t >= 0) {
      const r = Math.round(255 - t * 218);
      const g = Math.round(255 - t * 156);
      const b = Math.round(255 - t * 20);
      return { bg: `rgb(${r},${g},${b})`, darkText: t < 0.55 };
    } else {
      const a = -t;
      const r = Math.round(255 - a * 35);
      const g = Math.round(255 - a * 217);
      const b = Math.round(255 - a * 217);
      return { bg: `rgb(${r},${g},${b})`, darkText: a < 0.55 };
    }
  }

  function desenharMatrizEmCanvas(canvas, mat2d, modo = "divergente") {
    const m = normalizarMatriz2D(mat2d);
    const h = m.length;
    const w = h > 0 ? m[0].length : 0;
    if (!h || !w) return;

    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    const imgData = ctx.createImageData(w, h);

    let minV = Infinity;
    let maxV = -Infinity;
    let maxAbs = 1e-6;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const v = Number(m[r][c]);
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
        if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
      }
    }

    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const v = Number(m[r][c]);
        const idx = (r * w + c) * 4;
        let R, G, B;
        if (modo === "cinza") {
          const norm = maxV > minV ? (v - minV) / (maxV - minV) : 0;
          const g = Math.round(norm * 255);
          R = G = B = g;
        } else if (modo === "mapa") {
          const norm = maxV > minV ? (v - minV) / (maxV - minV) : 0;
          R = Math.round(68 + norm * 185);
          G = Math.round(1 + norm * (norm < 0.5 ? 240 : 230));
          B = Math.round(84 + (1 - Math.abs(norm - 0.45) * 2) * 110);
          B = Math.max(20, Math.min(255, B));
        } else {
          const t = Math.max(-1, Math.min(1, v / maxAbs));
          if (t >= 0) {
            R = Math.round(248 - t * 211);
            G = Math.round(250 - t * 151);
            B = Math.round(252 - t * 17);
          } else {
            const a = -t;
            R = Math.round(248 - a * 28);
            G = Math.round(250 - a * 212);
            B = Math.round(252 - a * 214);
          }
        }
        imgData.data[idx] = R;
        imgData.data[idx + 1] = G;
        imgData.data[idx + 2] = B;
        imgData.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function configurarInspetorCNN(res) {
    const fi = res.filtros_interativos;
    const grade = $("cnn-filtros-grade");
    if (!fi || !Array.isArray(fi.kernels_finais) || fi.kernels_finais.length === 0) {
      grade.innerHTML = `<p class="dica">Inspetor interativo indisponível; veja os gráficos Matplotlib abaixo.</p>`;
      return;
    }

    state.cnnFiltroIdx = 0;
    state.cnnAmostraIdx = 0;

    grade.innerHTML = "";
    fi.kernels_finais.forEach((kfRaw, idx) => {
      const ki = normalizarMatriz2D(fi.kernels_iniciais[idx]);
      const kf = normalizarMatriz2D(kfRaw);
      let somaSq = 0;
      for (let r = 0; r < kf.length; r++) {
        for (let c = 0; c < kf[r].length; c++) {
          const d = Number(kf[r][c]) - Number(ki[r][c]);
          somaSq += d * d;
        }
      }
      const normD = Math.sqrt(somaSq);

      const tile = document.createElement("button");
      tile.type = "button";
      tile.className = "cnn-filter-tile" + (idx === 0 ? " ativo" : "");
      tile.dataset.fidx = String(idx);
      tile.innerHTML = `
        <span class="cnn-filter-title">Filtro ${idx + 1}</span>
        <canvas width="3" height="3" style="width:54px; height:54px;"></canvas>
        <span class="cnn-filter-norm">||Δ||₂ = ${normD.toFixed(3)}</span>
      `;
      desenharMatrizEmCanvas(tile.querySelector("canvas"), kf, "divergente");
      tile.addEventListener("click", () => {
        state.cnnFiltroIdx = idx;
        grade.querySelectorAll(".cnn-filter-tile").forEach((t) => t.classList.toggle("ativo", Number(t.dataset.fidx) === idx));
        renderizarDetalheFiltroCNN(fi);
        renderizarPalcoAtivacaoCNN(fi);
      });
      grade.appendChild(tile);
    });

    const strip = $("cnn-amostras-strip");
    strip.innerHTML = "";
    const amostras = fi.amostras_teste || [];
    amostras.forEach((am, idx) => {
      const acertou = String(am.real) === String(am.prevista);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cnn-sample-btn" + (idx === 0 ? " ativo" : "");
      btn.dataset.aidx = String(idx);
      btn.innerHTML = `
        <canvas width="8" height="8" style="width:48px; height:48px;"></canvas>
        <span style="font-size:0.75rem; font-weight:700;">Real: ${escapeHtml(am.real)} • Prev: ${escapeHtml(am.prevista)}</span>
        <span class="badge ${acertou ? "badge-ok" : "badge-erro"}" style="font-size:0.68rem;">${acertou ? "✓" : "✕"} ${fmtPct(am.confianca, 0)}</span>
      `;
      desenharMatrizEmCanvas(btn.querySelector("canvas"), am.imagem, "cinza");
      btn.addEventListener("click", () => {
        state.cnnAmostraIdx = idx;
        strip.querySelectorAll(".cnn-sample-btn").forEach((b) => b.classList.toggle("ativo", Number(b.dataset.aidx) === idx));
        renderizarPalcoAtivacaoCNN(fi);
      });
      strip.appendChild(btn);
    });

    renderizarDetalheFiltroCNN(fi);
    renderizarPalcoAtivacaoCNN(fi);
  }

  function montarCardMatrizNumerica(titulo, mat2d, subtitulo) {
    const m = normalizarMatriz2D(mat2d);
    const k = m.length || 3;
    let maxAbs = 1e-6;
    m.forEach((row) => row.forEach((v) => { maxAbs = Math.max(maxAbs, Math.abs(Number(v))); }));

    const cells = m
      .flat()
      .map((v) => {
        const { bg, darkText } = corDivergente(Number(v), maxAbs);
        const corTxt = darkText ? "#0f172a" : "#ffffff";
        return `<div class="kernel-cell" style="background:${bg}; color:${corTxt};">${fmtSigned(v, 2)}</div>`;
      })
      .join("");

    return `
      <div class="kernel-matrix-card">
        <h4>${escapeHtml(titulo)}</h4>
        <div class="kernel-grid" style="grid-template-columns: repeat(${k}, 1fr);">${cells}</div>
        <span class="dica mono">${escapeHtml(subtitulo)}</span>
      </div>`;
  }

  function renderizarDetalheFiltroCNN(fi) {
    const idx = state.cnnFiltroIdx;
    const ki = normalizarMatriz2D(fi.kernels_iniciais[idx]);
    const kf = normalizarMatriz2D(fi.kernels_finais[idx]);
    const kd = kf.map((row, r) => row.map((v, c) => Number(v) - Number(ki[r][c])));

    const bi = Array.isArray(fi.bias_iniciais) ? Number(fi.bias_iniciais[idx]) : 0;
    const bf = Array.isArray(fi.bias_finais) ? Number(fi.bias_finais[idx]) : 0;

    $("cnn-filtro-sel-titulo").textContent = `Detalhes do Filtro ${idx + 1} (Kernel ${fi.tamanho_kernel}×${fi.tamanho_kernel})`;
    $("cnn-filtro-detalhes").innerHTML =
      montarCardMatrizNumerica("Kernel Inicial (Época 0)", ki, `bias inicial: ${fmtSigned(bi, 4)}`) +
      montarCardMatrizNumerica("Kernel Final (Aprendido)", kf, `bias final: ${fmtSigned(bf, 4)}`) +
      montarCardMatrizNumerica("Variação (Δ = Final − Inicial)", kd, `Δ bias: ${fmtSigned(bf - bi, 4)}`);
  }

  function renderizarPalcoAtivacaoCNN(fi) {
    const palco = $("cnn-ativacao-palco");
    const amostras = fi.amostras_teste || [];
    if (!amostras.length) {
      palco.innerHTML = `<p class="dica">Nenhuma amostra de teste disponível.</p>`;
      return;
    }
    const am = amostras[state.cnnAmostraIdx] || amostras[0];
    const fIdx = state.cnnFiltroIdx;
    const kf = normalizarMatriz2D(fi.kernels_finais[fIdx]);
    const mapa = am.mapas_ativacao ? normalizarMatriz2D(am.mapas_ativacao[fIdx]) : [];

    palco.innerHTML = `
      <div class="cnn-stage-box">
        <strong>Imagem de Entrada (Teste #${am.indice})</strong>
        <canvas id="cnn-cv-entrada"></canvas>
        <span class="dica">Real: <strong>${escapeHtml(am.real)}</strong> • Prevista: <strong>${escapeHtml(am.prevista)}</strong> (${fmtPct(am.confianca, 1)})</span>
      </div>
      <div class="cnn-stage-box">
        <strong>Kernel Aprendido — Filtro ${fIdx + 1}</strong>
        <canvas id="cnn-cv-kernel"></canvas>
        <span class="dica">Convolução ${fi.tamanho_kernel}×${fi.tamanho_kernel} (azul +, vermelho −)</span>
      </div>
      <div class="cnn-stage-box">
        <strong>Mapa de Ativação Resultante</strong>
        <canvas id="cnn-cv-mapa"></canvas>
        <span class="dica" id="cnn-mapa-stats">Resposta após ativação</span>
      </div>`;

    desenharMatrizEmCanvas($("cnn-cv-entrada"), am.imagem, "cinza");
    desenharMatrizEmCanvas($("cnn-cv-kernel"), kf, "divergente");
    if (mapa.length) {
      desenharMatrizEmCanvas($("cnn-cv-mapa"), mapa, "mapa");
      const flat = mapa.flat().map(Number);
      const mn = Math.min(...flat);
      const mx = Math.max(...flat);
      $("cnn-mapa-stats").textContent = `Dimensão ${mapa.length}×${mapa[0].length} • min ${mn.toFixed(2)} / máx ${mx.toFixed(2)}`;
    }
  }

  // ========================================================================
  // Aba 5A: Simulador de Predição ao Vivo (/api/prever)
  // ========================================================================
  function configurarPredicaoAoVivo(payload) {
    const dados = payload.dados || {};
    const res = payload.resultado || {};
    const ehImagem = dados.tipo === "imagem";

    $("pred-inputs-tabular").classList.toggle("oculto", ehImagem);
    $("pred-inputs-imagem").classList.toggle("oculto", !ehImagem);
    $("btn-pred-reset").classList.toggle("oculto", ehImagem);
    $("btn-pred-aleatorio").classList.toggle("oculto", ehImagem);

    if (!payload.run_id) {
      $("pred-classe-out").textContent = "Treine via interface para habilitar";
      $("pred-probs-list").innerHTML = "";
      return;
    }

    if (ehImagem) {
      const strip = $("pred-img-strip");
      strip.innerHTML = "";
      const inputIdx = $("pred-img-idx");
      inputIdx.max = String(Math.max(0, (dados.n_teste || 1) - 1));
      inputIdx.value = "0";

      const amostras = (res.filtros_interativos && res.filtros_interativos.amostras_teste) || [];
      amostras.forEach((am, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cnn-sample-btn" + (idx === 0 ? " ativo" : "");
        btn.innerHTML = `
          <canvas width="8" height="8" style="width:44px; height:44px;"></canvas>
          <span style="font-size:0.72rem; font-weight:700;">#${am.indice} (Real ${escapeHtml(am.real)})</span>`;
        desenharMatrizEmCanvas(btn.querySelector("canvas"), am.imagem, "cinza");
        btn.addEventListener("click", () => {
          strip.querySelectorAll(".cnn-sample-btn").forEach((b) => b.classList.remove("ativo"));
          btn.classList.add("ativo");
          inputIdx.value = String(am.indice);
          executarPredicao();
        });
        strip.appendChild(btn);
      });
      executarPredicao();
    } else {
      const stats = dados.estatisticas_atributos || [];
      const wrap = $("pred-inputs-tabular");
      wrap.innerHTML = "";

      stats.forEach((st, idx) => {
        const mn = Number(st.min);
        const mx = Number(st.max);
        const med = Number(st.media);
        const span = Math.max(1e-4, mx - mn);
        const step = span < 1 ? 0.01 : span < 20 ? 0.1 : 1;

        const div = document.createElement("div");
        div.className = "slider-field";
        div.innerHTML = `
          <div class="slider-field-top">
            <label for="pred-num-${idx}" title="${escapeHtml(st.nome)}">${escapeHtml(st.nome)}</label>
            <input type="number" id="pred-num-${idx}" class="slider-num-input" data-pidx="${idx}" step="${step}" value="${med.toFixed(2)}" />
          </div>
          <input type="range" id="pred-rng-${idx}" data-pidx="${idx}" min="${mn.toFixed(3)}" max="${mx.toFixed(3)}" step="${step}" value="${med.toFixed(3)}" />
        `;
        const numIn = div.querySelector('input[type="number"]');
        const rngIn = div.querySelector('input[type="range"]');

        rngIn.addEventListener("input", () => {
          numIn.value = Number(rngIn.value).toFixed(2);
          agendarPredicao();
        });
        numIn.addEventListener("input", () => {
          rngIn.value = numIn.value;
          agendarPredicao();
        });
        wrap.appendChild(div);
      });

      executarPredicao();
    }
  }

  function agendarPredicao() {
    clearTimeout(state.predDebounce);
    state.predDebounce = setTimeout(executarPredicao, 160);
  }

  async function executarPredicao() {
    if (!state.payload || !state.payload.run_id) return;
    const dados = state.payload.dados || {};
    let body;

    if (dados.tipo === "imagem") {
      const idx = Math.max(0, parseInt($("pred-img-idx").value, 10) || 0);
      body = { run_id: state.payload.run_id, amostra_teste_idx: idx };
    } else {
      const inputs = $("pred-inputs-tabular").querySelectorAll('input[type="number"]');
      const valores = Array.from(inputs).map((el) => Number(el.value || 0));
      body = { run_id: state.payload.run_id, valores };
    }

    try {
      const resp = await fetch("/api/prever", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const out = await resp.json();
      if (!resp.ok || !out.ok) {
        $("pred-classe-out").textContent = out.erro || "Erro na predição";
        return;
      }

      $("pred-classe-out").textContent = out.classe_prevista;
      if (out.imagem) {
        const prevBox = $("pred-img-preview-box");
        const prevCv = $("pred-img-canvas");
        const prevInfo = $("pred-img-real-info");
        if (prevBox && prevCv) {
          prevBox.classList.remove("oculto");
          desenharMatrizEmCanvas(prevCv, out.imagem, "cinza");
          if (prevInfo && out.amostra_real !== undefined) {
            const acertou = String(out.amostra_real) === String(out.classe_prevista);
            prevInfo.innerHTML = `<div><strong>Real:</strong> ${escapeHtml(out.amostra_real)}</div><span class="badge ${acertou ? "badge-ok" : "badge-erro"}">${acertou ? "✓ Acertou" : "✕ Errou"}</span>`;
          }
        }
      }
      const probs = out.probabilidades || [];
      $("pred-probs-list").innerHTML = probs
        .map((p) => {
          const val = Number(p.valor);
          const pct = Math.max(0, Math.min(100, val <= 1.0001 ? val * 100 : val));
          return `
            <div class="prob-row">
              <div class="prob-row-top">
                <span>${escapeHtml(p.classe)}</span>
                <span class="mono">${pct.toFixed(1)}%</span>
              </div>
              <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:${pct.toFixed(1)}%;"></div>
              </div>
            </div>`;
        })
        .join("");

      const zTxt = Array.isArray(out.z_saida) ? out.z_saida.map((v) => Number(v).toFixed(4)).join(", ") : "—";
      const xPadTxt = Array.isArray(out.entrada_padronizada)
        ? out.entrada_padronizada.slice(0, 12).map((v) => Number(v).toFixed(3)).join(", ") +
          (out.entrada_padronizada.length > 12 ? ", …" : "")
        : "—";
      $("pred-detalhes-tec").textContent = `z_saida = [${zTxt}]\nentrada_padronizada = [${xPadTxt}]`;
    } catch (err) {
      $("pred-classe-out").textContent = "Erro de conexão";
    }
  }

  function resetarMediasPredicao() {
    if (!state.payload || !state.payload.dados) return;
    const stats = state.payload.dados.estatisticas_atributos || [];
    stats.forEach((st, idx) => {
      const n = $("pred-num-" + idx);
      const r = $("pred-rng-" + idx);
      if (n) n.value = Number(st.media).toFixed(2);
      if (r) r.value = Number(st.media).toFixed(3);
    });
    executarPredicao();
  }

  function sortearAmostraPredicao() {
    if (!state.payload || !state.payload.dados) return;
    const stats = state.payload.dados.estatisticas_atributos || [];
    stats.forEach((st, idx) => {
      const mn = Number(st.min);
      const mx = Number(st.max);
      const v = mn + Math.random() * (mx - mn);
      const n = $("pred-num-" + idx);
      const r = $("pred-rng-" + idx);
      if (n) n.value = v.toFixed(2);
      if (r) r.value = v.toFixed(3);
    });
    executarPredicao();
  }

  // ========================================================================
  // Aba 5B: Calculadora Passo a Passo da 1ª Atualização (/api/passo-manual)
  // ========================================================================
  async function carregarPassoManual(idx) {
    if (!state.payload || !state.payload.run_id) return;
    const box = $("passo-manual-conteudo");
    try {
      const resp = await fetch("/api/passo-manual", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: state.payload.run_id, amostra_idx: idx }),
      });
      const d = await resp.json();
      if (!resp.ok || !d.ok) {
        box.innerHTML = `<p class="dica">${escapeHtml(d.erro || "Indisponível para este modelo.")}</p>`;
        return;
      }

      $("input-passo-idx").value = String(d.amostra_idx);
      $("input-passo-idx").max = String(Math.max(0, (d.n_treino || 1) - 1));

      const termos =
        (d.w_inicial || [])
          .slice(0, 6)
          .map((w, i) => `(${fmtSigned(w, 3)})·(${fmtSigned(d.x_padronizado[i], 3)})`)
          .join(" + ") + ((d.w_inicial || []).length > 6 ? " + …" : "");

      const linhasTabela = [
        `<tr>
          <td><strong>bias</strong></td>
          <td class="td-left">Viés (Época 0)</td>
          <td>1.0000</td>
          <td>${fmtSigned(d.bias_inicial, 4)}</td>
          <td class="${Number(d.delta_bias) >= 0 ? "num-pos" : "num-neg"}">${fmtSigned(d.delta_bias, 4)}</td>
          <td><strong>${fmtSigned(d.bias_novo, 4)}</strong></td>
        </tr>`,
        ...(d.w_inicial || []).map((w0, i) => {
          const dw = Number(d.delta_w[i]);
          const wn = Number(d.w_novo[i]);
          const nome = (d.nomes_atributos && d.nomes_atributos[i]) || `x${i + 1}`;
          return `
            <tr>
              <td>w${i + 1}</td>
              <td class="td-left">${escapeHtml(nome)}</td>
              <td>${fmtSigned(d.x_padronizado[i], 4)}</td>
              <td>${fmtSigned(w0, 4)}</td>
              <td class="${dw >= 0 ? "num-pos" : "num-neg"}">${fmtSigned(dw, 4)}</td>
              <td><strong>${fmtSigned(wn, 4)}</strong></td>
            </tr>`;
        }),
      ].join("");

      box.innerHTML = `
        <div class="dica" style="margin-bottom: 0.8rem;">
          Amostra de treino <strong>#${d.amostra_idx}</strong> (de ${d.n_treino}) • Classe real: <strong>${escapeHtml(d.classe_real)}</strong> • Alvo t = <strong class="mono">${fmtNum(d.alvo_t, 1)}</strong> • Taxa η = <strong class="mono">${d.taxa}</strong> • Regra: <strong>${escapeHtml(d.regra_descricao)}</strong>
        </div>
        <div class="step-cards-grid">
          <div class="step-card">
            <span class="step-num">Passo 1 • Combinação Linear</span>
            <div class="step-formula">z = ${fmtSigned(d.bias_inicial, 3)} + ${termos}</div>
            <div class="step-big-val">z = ${fmtSigned(d.z, 4)}</div>
          </div>
          <div class="step-card">
            <span class="step-num">Passo 2 • Ativação (${escapeHtml(d.ativacao)})</span>
            <div class="step-formula">y = φ(z) &nbsp;|&nbsp; φ'(z) = ${fmtNum(d.derivada, 4)}</div>
            <div class="step-big-val">y = ${fmtSigned(d.saida_y, 4)}</div>
          </div>
          <div class="step-card">
            <span class="step-num">Passo 3 • Erro e Fator δ</span>
            <div class="step-formula">e = t − y = ${fmtNum(d.alvo_t, 2)} − (${fmtSigned(d.saida_y, 4)})</div>
            <div class="step-big-val">e = ${fmtSigned(d.erro, 4)} &nbsp;|&nbsp; δ = ${fmtSigned(d.delta, 4)}</div>
          </div>
        </div>
        <div class="tabela-wrap tabela-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Parâmetro</th>
                <th class="td-left">Atributo</th>
                <th>x_pad</th>
                <th>Inicial (Ép. 0)</th>
                <th>Δ = η·δ·x</th>
                <th>Novo Valor</th>
              </tr>
            </thead>
            <tbody>${linhasTabela}</tbody>
          </table>
        </div>`;
    } catch (err) {
      box.innerHTML = `<p class="dica">Erro ao calcular passo manual.</p>`;
    }
  }

  // ========================================================================
  // Aba 5C: Histórico & Comparador de Experimentos
  // ========================================================================
  function registrarNoHistorico(payload, metaForm) {
    state.contadorHist += 1;
    const res = payload.resultado || {};
    const dados = payload.dados || {};
    state.historico.unshift({
      id: state.contadorHist,
      modelo: res.modelo_nome || res.modelo,
      base: dados.nome || "",
      ativacao: res.ativacao_nome || res.ativacao,
      taxa: metaForm.taxa || dom.inTaxa.value || "—",
      epocas: `${res.epocas_executadas}/${res.epocas_solicitadas}`,
      accTreino: Number(res.acuracia_treino || 0),
      accTeste: Number(res.acuracia_teste || 0),
      perda: Number(res.perda_final || 0),
      tempo: Number(res.tempo_treino_seg || 0),
      payload,
    });
    renderizarHistorico();
  }

  function renderizarHistorico() {
    const tbody = $("tbody-historico");
    const totalStr = String(state.historico.length);
    if ($("tab-hist-count")) $("tab-hist-count").textContent = totalStr;
    if ($("sub-hist-count")) $("sub-hist-count").textContent = totalStr;

    if (state.historico.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="11" style="text-align: center; color: var(--text-muted); padding: 1.4rem;">
            Nenhum experimento registrado ainda nesta sessão. Treine um modelo para comparar lado a lado aqui.
          </td>
        </tr>`;
      return;
    }

    const melhorAcc = Math.max(...state.historico.map((h) => h.accTeste));

    tbody.innerHTML = state.historico
      .map((h) => {
        const ehMelhor = state.historico.length > 1 && Math.abs(h.accTeste - melhorAcc) < 1e-9;
        return `
          <tr class="${ehMelhor ? "linha-melhor" : ""}">
            <td>#${h.id}${ehMelhor ? " ★" : ""}</td>
            <td class="td-left">${escapeHtml(h.modelo)}</td>
            <td class="td-left">${escapeHtml(h.base)}</td>
            <td class="td-left">${escapeHtml(h.ativacao)}</td>
            <td>${escapeHtml(h.taxa)}</td>
            <td>${escapeHtml(h.epocas)}</td>
            <td>${fmtPct(h.accTreino)}</td>
            <td><strong>${fmtPct(h.accTeste)}</strong></td>
            <td>${fmtNum(h.perda, 4)}</td>
            <td>${fmtNum(h.tempo, 2)}s</td>
            <td>
              <button type="button" class="btn-sec" data-hist-open="${h.id}">Reabrir</button>
              <button type="button" class="btn-sec btn-perigo" data-hist-del="${h.id}" title="Remover">✕</button>
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-hist-open]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = Number(btn.dataset.histOpen);
        const item = state.historico.find((x) => x.id === id);
        if (item) {
          aplicarPayloadResultado(item.payload, { salvarHistorico: false });
          ativarAbaPrincipal("resultados", { scrollTop: true });
          showToast(`Experimento #${id} restaurado!`);
        }
      });
    });

    tbody.querySelectorAll("[data-hist-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = Number(btn.dataset.histDel);
        state.historico = state.historico.filter((x) => x.id !== id);
        renderizarHistorico();
      });
    });
  }

  // ========================================================================
  // Binding de Eventos & Bootstrap Inicial
  // ========================================================================
  function bindEvents() {
    // Tema
    if (dom.btnTema) dom.btnTema.addEventListener("click", alternarTema);
    sincronizarBotaoTema();

    // Fechar alerta
    if (dom.btnFecharErro) dom.btnFecharErro.addEventListener("click", esconderErro);

    // Navegação principal em 5 abas
    document.querySelectorAll(".primary-tab").forEach((btn) => {
      btn.addEventListener("click", () => ativarAbaPrincipal(btn.dataset.mainTab, { scrollTop: true }));
    });

    // Botão rápido na faixa de contexto
    if (dom.btnNovoAjustar) {
      dom.btnNovoAjustar.addEventListener("click", () => ativarAbaPrincipal("configurar", { scrollTop: true }));
    }

    // Botões de navegação nos estados vazios
    document.querySelectorAll("[data-goto-tab]").forEach((btn) => {
      btn.addEventListener("click", () => ativarAbaPrincipal(btn.dataset.gotoTab, { scrollTop: true }));
    });

    // Sincronização com hash do navegador (Voltar / Avançar)
    window.addEventListener("hashchange", () => {
      const h = window.location.hash.replace(/^#/, "");
      if (MAIN_TABS.includes(h) && h !== state.abaAtual) {
        ativarAbaPrincipal(h, { atualizarHash: false });
      }
    });

    // Sub-abas da Aba 3 (Tabelas de Parâmetros)
    document.querySelectorAll("[data-pesos-sub]").forEach((btn) => {
      btn.addEventListener("click", () => ativarSubAbaPesos(btn.dataset.pesosSub));
    });

    // Sub-abas da Aba 5 (Laboratório)
    document.querySelectorAll("[data-lab-sub]").forEach((btn) => {
      btn.addEventListener("click", () => ativarSubAbaLab(btn.dataset.labSub));
    });

    // Presets (Aba 1 + estados vazios)
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => aplicarPreset(btn.dataset.preset));
    });

    // Formulário e inputs dinâmicos
    dom.selModelo.addEventListener("change", () => {
      if (dom.selModelo.value === "cnn" && Number(dom.inEpocas.value) > 30) {
        dom.inEpocas.value = "15";
      }
      atualizarDicas();
    });
    dom.selBase.addEventListener("change", () => {
      preencherAtributos(false);
      atualizarDicas();
    });
    dom.selAtiv.addEventListener("change", atualizarDicas);
    dom.selAttrX.addEventListener("change", atualizarDicas);
    dom.selAttrY.addEventListener("change", atualizarDicas);
    dom.inEpocas.addEventListener("input", atualizarDicas);
    dom.inMlpCamadas.addEventListener("input", renderizarArquiteturaSVG);
    dom.inMlpNeuronios.addEventListener("input", renderizarArquiteturaSVG);
    dom.inCnnFiltros.addEventListener("input", renderizarArquiteturaSVG);
    dom.inCnnKernel.addEventListener("input", renderizarArquiteturaSVG);

    // Dropzone CSV
    if (dom.inCsv) {
      dom.inCsv.addEventListener("change", (ev) => lerPreviewCsv(ev.target.files[0]));
    }
    if (dom.csvDropzone) {
      ["dragenter", "dragover"].forEach((evt) => {
        dom.csvDropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          dom.csvDropzone.classList.add("dragover");
        });
      });
      ["dragleave", "drop"].forEach((evt) => {
        dom.csvDropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          dom.csvDropzone.classList.remove("dragover");
        });
      });
      dom.csvDropzone.addEventListener("drop", (e) => {
        const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (file && dom.inCsv) {
          try {
            const dt = new DataTransfer();
            dt.items.add(file);
            dom.inCsv.files = dt.files;
          } catch (err) {}
          lerPreviewCsv(file);
        }
      });
    }

    // Submit assíncrono via /api/treinar
    dom.form.addEventListener("submit", (ev) => {
      ev.preventDefault();
      executarTreinoAsync();
    });

    // Toggles Matplotlib
    const togglePair = (btnId, interId, mplId) => {
      const btn = $(btnId);
      if (!btn) return;
      btn.addEventListener("click", () => {
        const mpl = $(mplId);
        const inter = $(interId);
        const mostrandoMpl = !mpl.classList.contains("oculto");
        mpl.classList.toggle("oculto", mostrandoMpl);
        if (inter && typeof window.Chart !== "undefined") {
          inter.classList.toggle("oculto", !mostrandoMpl);
        }
        btn.textContent = mostrandoMpl ? "Ver Matplotlib" : "Ver Interativo";
      });
    };
    togglePair("btn-toggle-mpl-curvas", "curvas-interativas-wrap", "curvas-mpl-wrap");
    togglePair("btn-toggle-mpl-cm", "cm-interativa-wrap", "cm-mpl-wrap");
    togglePair("btn-toggle-mpl-traj", "traj-interativa-wrap", "traj-mpl-wrap");
    togglePair("btn-toggle-mpl-norma", "norma-interativa-wrap", "norma-mpl-wrap");

    // Botões Baixar PNG
    const bindDownload = (btnId, grafKey, fname) => {
      const btn = $(btnId);
      if (!btn) return;
      btn.addEventListener("click", () => {
        const b64 = state.payload && state.payload.graficos ? state.payload.graficos[grafKey] : null;
        baixarPngBase64(b64, fname);
      });
    };
    bindDownload("btn-baixar-curvas", "perda_acuracia", "curvas_perda_acuracia.png");
    bindDownload("btn-baixar-cm", "matriz_confusao", "matriz_confusao.png");
    bindDownload("btn-baixar-traj", "evolucao_parametros", "trajetoria_pesos_bias.png");
    bindDownload("btn-baixar-norma", "norma_camadas", "norma_variacao_camadas.png");
    bindDownload("btn-baixar-mapa-pesos", "mapa_pesos", "mapa_pesos_inicial_final.png");
    bindDownload("btn-baixar-mapa-mlp", "mapa_pesos", "mapa_pesos_mlp.png");
    bindDownload("btn-baixar-fronteira", "fronteira_perceptron", "fronteira_decisao_perceptron.png");
    bindDownload("btn-baixar-filtros-cnn", "filtros_cnn", "filtros_cnn_antes_depois.png");
    bindDownload("btn-baixar-mapas-cnn", "mapas_ativacao_cnn", "mapas_ativacao_cnn.png");

    // Controles do Slider de Épocas (Pesos & Bias)
    $("slider-epoca-pesos").addEventListener("input", (e) => renderizarBarrasEpoca(Number(e.target.value)));
    $("btn-ep-prev").addEventListener("click", () => renderizarBarrasEpoca(Number($("slider-epoca-pesos").value) - 1));
    $("btn-ep-next").addEventListener("click", () => renderizarBarrasEpoca(Number($("slider-epoca-pesos").value) + 1));
    $("btn-ep-play").addEventListener("click", () => {
      const btn = $("btn-ep-play");
      if (state.epTimer) {
        clearInterval(state.epTimer);
        state.epTimer = null;
        btn.textContent = "▶ Play";
        return;
      }
      const slider = $("slider-epoca-pesos");
      if (Number(slider.value) >= Number(slider.max)) slider.value = "0";
      btn.textContent = "⏸ Pausar";
      state.epTimer = setInterval(() => {
        const cur = Number(slider.value);
        if (cur >= Number(slider.max)) {
          clearInterval(state.epTimer);
          state.epTimer = null;
          btn.textContent = "▶ Play";
        } else {
          renderizarBarrasEpoca(cur + 1);
        }
      }, 220);
    });

    // Exportar CSV e filtro/ordenação da tabela Inicial x Final
    $("btn-exportar-csv").addEventListener("click", exportarTabelaCSV);
    $("filtro-tabela-params").addEventListener("input", () => {
      if (state.payload && state.payload.resultado) renderizarTabelaInicialFinal(state.payload.resultado);
    });
    document.querySelectorAll("#tabela-inicial-final thead th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (state.tabelaSort.col === col) {
          state.tabelaSort.asc = !state.tabelaSort.asc;
        } else {
          state.tabelaSort = { col, asc: col === "parametro" || col === "nome" };
        }
        if (state.payload && state.payload.resultado) renderizarTabelaInicialFinal(state.payload.resultado);
      });
    });

    // Controles do Slider de Fronteira (Perceptron)
    $("slider-fronteira").addEventListener("input", (e) => desenharFronteiraCanvas(Number(e.target.value)));
    $("btn-fr-prev").addEventListener("click", () => desenharFronteiraCanvas(Number($("slider-fronteira").value) - 1));
    $("btn-fr-next").addEventListener("click", () => desenharFronteiraCanvas(Number($("slider-fronteira").value) + 1));
    $("btn-fr-play").addEventListener("click", () => {
      const btn = $("btn-fr-play");
      if (state.frTimer) {
        clearInterval(state.frTimer);
        state.frTimer = null;
        btn.textContent = "▶ Animar";
        return;
      }
      const slider = $("slider-fronteira");
      if (Number(slider.value) >= Number(slider.max)) slider.value = "0";
      btn.textContent = "⏸ Pausar";
      state.frTimer = setInterval(() => {
        const cur = Number(slider.value);
        if (cur >= Number(slider.max)) {
          clearInterval(state.frTimer);
          state.frTimer = null;
          btn.textContent = "▶ Animar";
        } else {
          desenharFronteiraCanvas(cur + 1);
        }
      }, 240);
    });
    configurarHoverFronteira();

    // Laboratório: Predição ao Vivo
    $("btn-pred-executar").addEventListener("click", executarPredicao);
    $("btn-pred-reset").addEventListener("click", resetarMediasPredicao);
    $("btn-pred-aleatorio").addEventListener("click", sortearAmostraPredicao);
    $("pred-img-idx").addEventListener("change", executarPredicao);

    // Laboratório: Passo Manual (Seção 7.1)
    $("btn-passo-calc").addEventListener("click", () => carregarPassoManual(Number($("input-passo-idx").value || 0)));
    $("btn-passo-prev").addEventListener("click", () => {
      const n = Math.max(0, Number($("input-passo-idx").value || 0) - 1);
      carregarPassoManual(n);
    });
    $("btn-passo-next").addEventListener("click", () => {
      const maxV = Number($("input-passo-idx").max || 0);
      const n = Math.min(maxV, Number($("input-passo-idx").value || 0) + 1);
      carregarPassoManual(n);
    });

    // Histórico
    $("btn-limpar-historico").addEventListener("click", () => {
      state.historico = [];
      renderizarHistorico();
      showToast("Histórico limpo.");
    });
  }

  // ========================================================================
  // Inicialização
  // ========================================================================
  function init() {
    preencherAtributos(true);
    atualizarDicas();
    bindEvents();

    const temErroSsr = Boolean(dom.alertaErroBox && dom.alertaErroBox.getAttribute("role") === "alert");
    const hashInicial = window.location.hash.replace(/^#/, "");

    if (BOOT.initialPayload && BOOT.initialPayload.ok) {
      aplicarPayloadResultado(BOOT.initialPayload, { salvarHistorico: true });
      const abaAlvo = MAIN_TABS.includes(hashInicial) ? hashInicial : "resultados";
      ativarAbaPrincipal(abaAlvo, { atualizarHash: true });
    } else if (temErroSsr) {
      ativarAbaPrincipal("configurar", { atualizarHash: true });
    } else if (MAIN_TABS.includes(hashInicial)) {
      ativarAbaPrincipal(hashInicial, { atualizarHash: false });
    } else {
      ativarAbaPrincipal(BOOT.initialTab || "configurar", { atualizarHash: false });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
