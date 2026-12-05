# 🍳 Sistema Inteligente de Recomendação de Receitas

**Projeto Integrador — Inteligência Artificial & Hiperautomação**  
Faculdade Nova Roma · Ciência da Computação  
Responsável Técnica: Luísa de Andrade Deschamps  
Versão: 1.1 | 2026

---

## 📌 Visão Geral

Sistema inteligente que analisa os ingredientes disponíveis informados pelo usuário (em **português ou inglês**) e recomenda até **5 receitas compatíveis**, ordenadas por grau de compatibilidade, utilizando **TF-IDF + Similaridade de Cosseno** e **cobertura de ingredientes**, orquestrado via **n8n**.

### Arquitetura da Solução

```
Usuário (Navegador Web)
   │  http://127.0.0.1:8000/
   ▼
[Interface Web — HTML/JS]
   │  POST http://localhost:5678/webhook/receitas
   ▼
[n8n — Orquestrador de Hiperautomação]
   ├─► Webhook (CORS habilitado)
   ├─► Validação de Ingredientes (Code Node + IF)
   ├─► Motor de IA via HTTP Request (POST http://127.0.0.1:8000/recomendar)
   ├─► Formatação e Contingência
   └─► Respond to Webhook
   ▼
[Motor de IA — Python (api/server.py + model/recommender.py)]
   └─► TF-IDF + Similaridade de Cosseno sobre 30.000 receitas (data/recipes_clean.csv)
```

---

## 🗂️ Estrutura do Projeto

```
Projeto Integrador - IA/
├── api/
│   ├── server.py               # Servidor HTTP da API de IA + interface web (porta 8000)
│   └── recommend.py            # Interface CLI para chamadas diretas via linha de comando
├── data/
│   ├── recipes_raw.csv         # Base bruta do Kaggle (Food.com)
│   └── recipes_clean.csv       # Base tratada (30.000 receitas amostradas deterministicamente)
├── interface/
│   └── index.html              # Interface web com autocomplete PT-BR/EN e modo de preparo
├── model/
│   ├── preprocess.py           # Limpeza, normalização e amostragem reprodutível
│   ├── recommender.py          # Motor TF-IDF + Cosseno + Regras RN-01..RN-04
│   └── model_cache.pkl         # Cache do vetorizador/matriz para resposta em < 0,1s
├── n8n/
│   └── workflow.json           # Workflow exportado e publicado no n8n
├── tests/
│   ├── test_recommender.py     # Validação de Precisão@5, tempo, determinismo e regras
│   └── relatorio_testes.json   # Relatório gerado pela execução dos testes
├── iniciar.bat                 # Script de inicialização rápida (API + n8n + navegador)
├── requirements.txt            # Dependências Python
└── README.md
```

---

## 🚀 Como Executar

### Execução Rápida (Windows)
Dê um duplo clique em `iniciar.bat` (ou execute no terminal):
```bat
iniciar.bat
```
Isso inicia automaticamente a API Python (`http://127.0.0.1:8000`), o n8n (`http://localhost:5678`) e abre a interface web no navegador.

### Execução Manual Passo a Passo

1. **Instalar dependências (caso ainda não estejam instaladas):**
   ```bash
   pip install -r requirements.txt
   npm install -g n8n
   ```

2. **Pré-processar a base (já executado — rode apenas se atualizar `data/recipes_raw.csv`):**
   ```bash
   python model/preprocess.py
   ```

3. **Iniciar o servidor da API de IA + Interface:**
   ```bash
   python api/server.py
   ```

4. **Iniciar o n8n (em outro terminal):**
   ```bash
   n8n start
   ```
   *(O workflow `n8n/workflow.json` já foi importado e publicado no ambiente local; caso importe em outra máquina, importe o arquivo `n8n/workflow.json` e publique/ative-o em `http://localhost:5678`.)*

5. **Acessar a interface:**
   Abra `http://127.0.0.1:8000/` no navegador.

---

## 🧪 Testes e Critérios de Aceitação

Execute a suíte de validação:
```bash
python tests/test_recommender.py
```

| Indicador (Seção 12) | Meta | Resultado Obtido |
|---|---|---|
| Precisão@5 média | ≥ 70% | **91,7%** ✅ |
| Tempo médio de resposta (modelo) | ≤ 5s | **0,080s** ✅ |
| Tempo ponta a ponta (via n8n) | ≤ 5s | **< 1s** ✅ |
| Taxa de consultas válidas | ≥ 90% | **100,0%** ✅ |
| Reprodutibilidade (RNF-03) | Determinístico | **Verificado** ✅ |
| Regras RN-01 a RN-04 e Exceções | Conforme | **Verificado** ✅ |
