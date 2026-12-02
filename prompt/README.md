# Prompts de clasificación con LLM

Consultas para comprobar si una LLM clasifica bien un ticket en inglés del dataset (`data/tickets/raw/dataraw.csv`).

| Fichero | Estrategia |
|---|---|
| `zero_shot.txt` | Solo las etiquetas permitidas, sin ejemplos |
| `few_shot.txt` | Las mismas instrucciones más 5 ejemplos etiquetados del dataset |

## Ticket evaluado

- **Subject:** Frequent Loading Problems with Project Dashboard
- **Etiqueta real:** `queue = Product Support`, `type = Problem`, `priority = medium`

## Notas

- El ejemplo 5 del few-shot (`Technical Support`) se parece mucho al ticket evaluado. Sirve para ver si la LLM copia el ejemplo más parecido en vez de generalizar.
- En los ejemplos del few-shot no aparecen `priority = medium` ni `type = Change`.
- Algunas etiquetas del dataset son ruidosas. Un fallo de la LLM puede deberse a la etiqueta y no al modelo.
