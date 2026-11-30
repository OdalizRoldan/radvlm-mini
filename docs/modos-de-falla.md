# Modos de falla clínicos

Se llena el día 5. La pregunta guía: ¿en qué falla el modelo de una forma que importaría a un radiólogo?

## Taxonomía

| Código | Error | Ejemplo | Por qué importa clínicamente |
|---|---|---|---|
| LAT | Lateralidad equivocada | dice "izquierdo" cuando es derecho | cirugía o procedimiento en el lado equivocado |
| NEG | Negación invertida | "hay derrame" vs "sin derrame" | falso positivo o falso negativo |
| YN | Sí/no invertido | responde "no" cuando es "sí" | igual que NEG en preguntas cerradas |
| MOD | Modalidad equivocada | dice CT cuando es MRI | señal de que no entiende la imagen |
| ORG | Órgano o región equivocada | dice tórax cuando es abdomen | idem |
| HAL | Hallazgo inventado | menciona nódulo inexistente | lo más peligroso en informes |
| OMI | Hallazgo omitido | no menciona cardiomegalia | falso negativo |
| FMT | Formato inválido | respuesta larga a pregunta sí/no | problema de producto, no clínico |

## Resultados por modelo

| Código | Base | SFT | SFT + GRPO |
|---|---|---|---|
| LAT | | | |
| NEG | | | |
| YN | | | |
| MOD | | | |
| ORG | | | |
| HAL | | | |
| OMI | | | |
| FMT | | | |

## Revisión manual

(50 a 100 casos; anotar id, pregunta, respuesta esperada, respuesta del modelo, código, comentario)

## Revisión con médico

(si se consigue: quién revisó, cuántos casos, qué dijo que no vimos nosotros)

## Conclusiones
