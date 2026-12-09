# E4 – Entrega Final

**Fecha límite:** 13 de enero de 2027, 23:55 · **Peso:** 30 %
Enunciado: [`../E4-Entrega Final.pdf`](../E4-Entrega%20Final.pdf)

## Qué pide la entrega

1. **Segunda iteración con Transformers**: resolver la misma tarea de E1 (clasificar tickets por `queue`, `type` y `priority`) con el dataset de E2, usando al menos un modelo Transformer de HuggingFace, y comparar con los resultados de E3.
2. **Otro modelo de NLP para otra tarea** (resumen, generación…): analizar cuál podría usarse con nuestro dataset. Grupo de 1 → basta el análisis; grupo de 2 → hay que usarlo.
3. **Memoria final**: portada, índice, bibliografía, una sección por entrega (E1–E4) relacionándolas y con lecciones aprendidas al final de cada una, y una sección sincera sobre el uso de IA generativa.
4. **Código comentado** compartido en GitHub (este repo).

## Decisiones

### Modelo principal: `answerdotai/ModernBERT-base`

- Encoder tipo BERT moderno, ~149M parámetros, 22 capas, contexto de hasta 8.192 tokens (BERT/DistilBERT: 512), solo inglés (nuestros tickets están en inglés).
- Se usará con `AutoModelForSequenceClassification` + `Trainer` de `transformers` (requiere `transformers >= 4.48`).
- Mismas particiones y métricas que el SVM de E3 para que la comparación sea directa.

**Descartado:** `convaiinnovations/laya` (ModernBERT-large + cabeza de decisión, ~421M). Usa una clase propia y su paquete `laya` (no funciona con `AutoModelForSequenceClassification`/`Trainer`), el checkpoint base rinde por debajo de la clase mayoritaria sin ajustar, y sus métricas son autoreportadas. Puede mencionarse en el análisis como arquitectura alternativa.

### Segundo modelo (otra tarea): resumen de conversaciones de soporte

Tarea secundaria planteada en E1 y recogida en los siguientes pasos del informe E3:

> Segunda tarea del proyecto: resumen de conversaciones de TweetSumm con un seq2seq con atención, evaluado con ROUGE.

- **Tarea:** resumen (summarization) de conversaciones de atención al cliente.
- **Datos:** TweetSumm (conversaciones de soporte en Twitter entre clientes y agentes, con resúmenes escritos a mano).
- **Modelo:** un seq2seq (encoder-decoder) con atención; en E4, un Transformer de HuggingFace para resumen (modelo concreto pendiente de elegir).
- **Evaluación:** ROUGE.

El informe E3 también propone usar TweetSumm como datos parecidos para pre-entrenar el clasificador.

## Pendiente

- [x] Fine-tuning de ModernBERT-base y comparación con E3
  - Hecho en Colab (lr 8e-5, 3 semillas): `queue` 0,672 ± 0,016 F1 test (SVM E3: 0,680) y `priority` 0,663 ± 0,021 (CNN E3: 0,691). Copia en `artifacts/copia_e4_parcial.json`, métricas en `artifacts/resultados_e4.csv`, cuaderno con salidas en `Entrega_4_NLP_colab_parcial.ipynb`.
  - `type` (3 semillas): 0,898 ± 0,000 (CNN E3: 0,894). Resultados completos en `artifacts/resultados_e4.csv`/`.json` y figuras `artifacts/figuras/e4_*.png`; notebook con salidas en `src/Entrega_4_NLP.ipynb`.
  - Análisis de errores (`src/analisis_errores_e4.py` → `artifacts/analisis_errores_e4.json`): SVM y ModernBERT fallan en los mismos tickets. El 44 % del test tiene una paráfrasis en train (coseno TF-IDF ≥ 0,6) con la misma etiqueta casi siempre; ahí aciertan ~90 %, y en el resto ~50 % en cola y prioridad. Un 1-NN sobre TF-IDF supera a todos (cola 0,730, prioridad 0,787, tipo 0,899): el techo viene de los datos sintéticos, no del modelo, y las métricas de E3/E4 están algo infladas por esta fuga.
  - Posible mejora: partición por familias de paráfrasis (GroupShuffleSplit) para medir sin fuga.
  - Opcional si sobra GPU: ajustar el umbral de `high` en prioridad para subir su recall.
- [ ] Elegir el modelo de resumen y analizarlo/usarlo con TweetSumm (ROUGE)
- [ ] Memoria final
- [ ] Revisar que el código esté comentado
