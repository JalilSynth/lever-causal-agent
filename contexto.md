# contexto.md — Lever (analista causal agéntico)

Archivo vivo de contexto del proyecto. Actualizarlo en cada sesión de trabajo.

## Qué es
Lever es un agente que hace análisis causales de punta a punta: lee el diccionario de datos,
decide qué variables controlar (y cuáles NO: mediadores, colisionadores, variables
post-tratamiento, instrumentos), estima el efecto promedio y por cliente, intenta refutar su
propio resultado y recomienda a quién aplicar el tratamiento (cupón, anuncio, etc.) según
valor y costo. Lo distintivo: se califica contra datos sintéticos con efecto real conocido
(LeverBench), así que hay métricas duras en vez de capturas.

Proyecto de portafolio de Jalil (JalilSynth) para posicionarse como "agentic data scientist"
en 2027. Complementa a Sentinel (fraude): Sentinel predice, Lever decide a quién intervenir.

## Decisiones
- 11 dic 2026: elegido entre 6 ideas (reporte: https://claude.ai/artifact/FHNdEiBbrB49hnjMgEoRAx).
  Segunda opción para después: Watt (pronóstico de precios eléctricos CENACE).
- Presupuesto $0: Ollama local en desarrollo; Groq/Gemini free tier en demo; Kaggle para datos
  grandes (Criteo); Streamlit Community Cloud para la demo.
- Código, README y demo en inglés. Este archivo en español.
- Commits solo a nombre de JalilSynth; nunca agregar a Claude como co-autor.
- Estimadores escritos desde cero (S/T/X/DR-learner) para mostrar dominio; EconML/DoWhy como
  extra opcional (`.[causal]`).

## Estructura
- `src/lever/data/synthetic.py`: generador de escenarios con verdad conocida y trampas.
- `src/lever/estimators.py`: meta-learners, AIPW, selección de modelo CATE por pérdida DR.
- `src/lever/metrics.py`: PEHE, error de ATE, Qini, uplift@k, regret de política.
- `src/lever/refute.py`: placebo, causa común aleatoria, subconjuntos, control negativo.
- `src/lever/agent/`: planners (heurístico y LLM), pipeline por nodos, grafo LangGraph,
  proveedores LLM intercambiables.
- `src/lever/bench/run.py`: LeverBench (`lever-bench`).
- `src/lever/real/criteo.py` + `notebooks/01_criteo_kaggle.py`: datos reales.
- `app/streamlit_app.py`: demo, publicada el 22 dic 2026 en https://lever-causal-agent.streamlit.app/
  (rama `main`, Python 3.13, OpenMP a 2 hilos). Sin `LEVER_LLM_PROVIDER` solo ofrece el planner heurístico.

## Estado (11 dic 2026)
- Fase 1 (núcleo causal) hecha, con 16 tests pasando.
- Fase 2 (agente) con esqueleto funcional; falta probar el LLMPlanner con Ollama/Groq reales.
- Benchmark inicial (14 escenarios, sin LLM): ver README.

## Siguientes pasos
1. Correr `lever-bench --analysts naive,adjust_all,heuristic,llm` con Ollama (qwen3) y Groq.
2. Escenarios más difíciles para el LLM: descripciones ambiguas, sin palabras clave obvias.
3. Modo replay (guardar respuestas del LLM) para demo gratis sin API key.
4. Notebook de Criteo en Kaggle y Hillstrom; pegar resultados reales en el README.
5. Servidor MCP `lever-mcp`, video corto.
6. Análisis de sensibilidad (E-value) cuando hay confusor oculto.
