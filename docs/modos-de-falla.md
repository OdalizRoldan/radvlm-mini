# Modos de falla clínicos

La pregunta guía: ¿en qué falla el modelo de una forma que importaría a un radiólogo?

Modelos comparados (todos Qwen2.5-VL-3B, test de VQA-RAD + SLAKE con 1512 preguntas y test de Open-i con 366 informes):
**base** (sin entrenar), **SFT** (fine tuning completo, 2 épocas) y **GRPO** (SFT + GRPO en preguntas cerradas).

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

Códigos agregados en la revisión manual (no los detecta `failure_taxonomy.py`):

| Código | Qué es |
|---|---|
| PRIOR | La respuesta es la más frecuente en train para esa pregunta y no coincide con la imagen: el modelo respondió por estadística, no mirando |
| CONV | La referencia usa el lado de la imagen y el modelo el lado del paciente (o al revés); la etiqueta es ambigua |
| STRICT | La respuesta es correcta o casi, pero la métrica de coincidencia exacta la cuenta como error |

## Resultados por modelo (códigos automáticos)

VQA (errores de 1512):

| Código | Base | SFT | SFT + GRPO |
|---|---|---|---|
| Errores totales | 822 | 546 | 539 |
| LAT | 49 | 37 | 37 |
| NEG | 136 | 5 | 5 |
| YN | 155 | 158 | 165 |
| MOD | 1 | 8 | 7 |
| ORG | 88 | 41 | 36 |
| FMT | 5 | 3 | 1 |
| OTHER | 393 | 294 | 288 |

Informes (de 366; GRPO no se entrenó en informes):

| Código | Base | SFT |
|---|---|---|
| Informes con error | 265 | 118 |
| HAL | 207 | 0 |
| OMI | 111 | 118 |
| LAT | 73 | 0 |

## Análisis cuantitativo

**1. Casi toda la ganancia del SFT está en preguntas que ya vio.** 1073 de las 1512 preguntas de test aparecen textuales en train (con otra imagen).

| | Base | SFT | GRPO |
|---|---|---|---|
| Pregunta vista en train (1073) | 46,1% | 70,2% | 70,3% |
| Pregunta nueva (439) | 44,4% | 48,5% | 49,9% |

En preguntas nuevas el fine tuning ganó solo 4 a 5 puntos. En 684 de las 1073 preguntas vistas, el GRPO respondió exactamente la respuesta más común de train. Parte de lo aprendido es "qué se suele responder a esta pregunta", no "qué hay en esta imagen".

**2. Lo que el SFT arregló y lo que rompió** (patrón correcto/incorrecto en base, SFT, GRPO):

| Patrón | Preguntas | Lectura |
|---|---|---|
| bien en los tres | 535 | |
| mal en los tres | 397 | ningún entrenamiento las resolvió |
| arregladas por SFT (mal, bien, bien) | 394 | |
| rotas por SFT (bien, mal, mal) | 105 | el base acertaba y el SFT no |
| arregladas por GRPO | 44 | |
| rotas por GRPO | 37 | |

GRPO dio la misma respuesta que el SFT en 1381 de 1512 preguntas (91%): cambió poco y casi en equilibrio.

**3. Lateralidad.** En las 127 preguntas cuya respuesta incluye "left" o "right", la exactitud es 10% (base), 28% (SFT), 29% (GRPO). En 29 de los errores del GRPO el modelo nombra el lado contrario. Es el modo de falla más grave en VQA.

**4. Presencia de órganos** ("Does the picture contain kidney?", 131 preguntas): 73,3% base, 66,4% SFT, 63,4% GRPO. Empeoró con cada entrenamiento; es una tarea que el modelo base resolvía mirando y el fine tuning sesgó.

**5. La métrica exacta subestima un poco.** De 352 errores del GRPO en preguntas abiertas, 108 comparten alguna palabra con la referencia. No todas son correctas, pero varias lo son (ver STRICT abajo).

**6. Imágenes filtradas.** Las 52 preguntas cuya imagen también aparece en train tienen 88,5% de acierto contra 63,5% del resto; por eso el README reporta también la exactitud sin ellas (63,5%).

## Revisión manual

Revisé 66 errores del GRPO en VQA, sorteados con semilla fija por categoría (14 YN, 8 LAT, 8 ORG o MOD, 22 abiertas OTHER, 6 cerradas OTHER, 8 donde el base acertaba y el GRPO no) y 6 informes de estudios anormales. Abajo los casos representativos; B, S y G son las respuestas de base, SFT y GRPO.

| id | Pregunta | Referencia | B | S | G | Código manual | Comentario |
|---|---|---|---|---|---|---|---|
| vqarad_test_00107 | is there an acute infarction? | yes | no | no | no | YN | falso negativo de infarto agudo en los tres modelos; el caso más grave de la muestra |
| slake_12478 | Where is the pneumonia in the lung? | Lower Right Lung | Right lower lobe | Lower Left Lung | Lower Left Lung | LAT | el base acertaba; el fine tuning cambió el lado |
| slake_12268 | What part of the lung is the pneumothorax located in? | Upper Right Lung | Right lower lobe | Lower Left Lung | Lower Left Lung | LAT | lado y altura equivocados en un neumotórax |
| vqarad_test_00049 | where is the tip of the line? | mid left subclavian vein | Right shoulder | right subclavian vein | right subclavian vein | LAT | posición de catéter del lado contrario |
| slake_12617 | Which hemisphere is abnormal, left or right? | Right | Right | Left | Left | LAT | el base acertaba |
| slake_12751 | Where is the brain non-enhancing tumor? | Left Lobe | right hemisphere | Upper Right Lobe | Upper Right Lobe | LAT | |
| slake_12847 | Where is the stomach in this image? | Upper Right | (no responde) | Upper Left | Upper Left | CONV | el estómago está a la izquierda del paciente, que en la imagen se ve a la derecha; la referencia usa el lado de la imagen |
| slake_12127 | Where is the liver? | Left and top | Left side of the image | Left | Left | STRICT | lado correcto (de la imagen), falta "top"; el modelo usa a veces una convención y a veces la otra |
| vqarad_test_00226 | is the heart enlarged? | yes | Yes | no | no | PRIOR | en train esta pregunta es "no" 8 de 12 veces; el base acertaba |
| slake_12156 | What is the mr weighting in this image? | T1 | T2 | T2 | T2 | PRIOR | train: T2 53 veces, T1 23 |
| slake_12703 | t1 or t2? | T1 | t1 | T2 | T2 | PRIOR | el base acertaba; el SFT aprendió el prior |
| slake_12651 | Is this a T1 or T2 weighted MRI image? | T2 | T2 | T1 | T1 | PRIOR | aquí el prior de esta pregunta es T1 (5 a 3): responde por la frase, no por la imagen |
| slake_12150 | Which is bigger, liver or spleen? | Spleen | Liver | Liver | Liver | PRIOR | prior anatómico (el hígado suele ser mayor) contra lo que muestra este corte |
| slake_11947 | What is the main organ in the image? | Lung | Lungs | Brain | Brain | PRIOR, ORG | train: brain 31, lung 22; el base acertaba |
| slake_12860 | What is the organ system visualized? | Abdomen | Abdomen | Head | Head | PRIOR, ORG | el base acertaba |
| slake_12974 | What is the largest organ in the picture? | Liver | Liver | Lung | Lung | PRIOR, ORG | train: lung 99 veces |
| slake_12534 | Which modality, MRI, CT or X-Ray? | CT | CT | MRI | MRI | MOD | el base acertaba |
| vqarad_test_00310 | what modality was used for this image? | mri | MRI | ct | ct | MOD | el base acertaba |
| vqarad_test_00118 | is this a ct of the abdomen? | no | No | yes | yes | MOD, YN | |
| slake_12096 | Does the picture contain kidney? | No | No | No | Yes | YN | lo rompió el GRPO |
| slake_12177 | Does the picture contain lung? | Yes | Yes | No | No | YN | presencia de órganos empeora con el entrenamiento |
| vqarad_test_00038 | are the lateral ventricles visible? | yes | Yes | yes | no | YN | lo rompió el GRPO |
| vqarad_test_00257 | has the midline of the mediastinum shifted? | no | No | no | yes | YN | lo rompió el GRPO: falso positivo de desplazamiento |
| slake_12498 | Can infiltration be observed on the lower left lung? | Yes | Yes | No | No | YN | falso negativo; el base acertaba |
| slake_12043 | What diseases are included in the picture? | Atelectasis | (ninguna) | Pneumothorax | Pneumothorax | HAL | diagnóstico equivocado y clínicamente distinto |
| vqarad_test_00370 | what pathology is seen in this image? | soft tissue mass, terminal ileum, mesenteric lymphadenopathy | (ninguna) | pancreatitis | pancreatitis | HAL | diagnóstico inventado |
| vqarad_test_00133 | the hemorrhage is adjacent to what structures? | left thalamus and basal ganglia | ventricles | lateral ventricles | brainstem and fourth ventricle | ORG | |
| vqarad_test_00106 | where is the pleural effusion located? | right side | Right side | right sided pleural effusion | right sided pleural effusion | STRICT | correcta, la métrica exacta la cuenta mal |
| vqarad_test_00228 | what are the bright specks in the gallbladder | gallstones | Bile stones | contrast | stones | STRICT | GRPO correcto en sustancia; el SFT decía "contrast" |
| vqarad_test_00360 | hyperdense lesions at the edges of the aorta? | calcified atherosclerosis | (larga) | calcifications | calcifications | STRICT | parcialmente correcta |
| slake_12963 | What is the main organ in the image? | Lung | Lungs | Lung, Heart | Lung, Heart | STRICT | incluye la respuesta más un órgano extra |
| slake_12372 | Where is the abnormality in this image? | Lower Left Lung | (ninguna) | Left Lung | Left Lung | STRICT | lado correcto, menos específica |

Conteo de los 66 casos VQA por código manual (un caso puede tener dos): YN 21, PRIOR 14, ORG 11, LAT 7, STRICT 7, MOD 4, HAL 4, CONV 1, otros errores de contenido sin patrón claro 8.

**Informes (6 estudios anormales, modelo base).** En los seis el base escribió una plantilla genérica con campos vacíos ("[Patient Name]") y describió pulmones y corazón normales:
- openi_2512: derrame pleural izquierdo en la referencia; el base dice campos pulmonares limpios.
- openi_1661: fractura de escápula en curación; el base dice "ribs intact" y no menciona la escápula.
- openi_666 y openi_3983: cardiomegalia leve y opacidad basal izquierda; el base dice corazón normal.
- openi_2688: la referencia describe cardiomegalia y opacidades intersticiales difusas; el base inventa una consolidación grande en el lóbulo superior derecho (HAL y OMI a la vez).

El SFT da el mismo informe normal para los 366 estudios, así que **cada estudio anormal es una omisión**: un sistema que siempre dice "normal" tiene buen ROUGE porque la mayoría de Open-i es normal, y es justo el error más peligroso en la práctica.

## Revisión con médico

Pendiente. Si se consigue: 10 a 20 casos de la tabla anterior, en especial los de lateralidad y los CONV, para saber cuál es la convención correcta en cada pregunta de SLAKE.

## Conclusiones

1. **El fine tuning enseñó formato y priors más que lectura de imagen.** Ganó 18 puntos en general, pero solo 4 a 5 en preguntas nuevas, y en 14 de 66 errores revisados la respuesta es el prior de train. Para afirmar que un modelo mira la imagen hay que separar preguntas vistas y nuevas y comparar contra una línea ciega.
2. **La lateralidad es el error clínico más serio y no se arregló:** 29% de acierto en preguntas con izquierda o derecha, con casos de neumonía, neumotórax y catéteres del lado contrario. Parte del problema puede estar en los datos: SLAKE parece mezclar el lado de la imagen y el del paciente.
3. **El fine tuning también rompió cosas que el base hacía bien:** 105 preguntas, sobre todo modalidad, órgano principal y presencia de órganos. Una evaluación solo del promedio no lo muestra.
4. **GRPO casi no cambió el modelo** (91% de respuestas idénticas al SFT); arregló 44 preguntas y rompió 37.
5. **En informes, el base inventa y el SFT omite.** Ninguno sirve; el SFT es más peligroso porque parece mejor en ROUGE.

Qué haría después, en orden: (a) aumentar datos con volteo horizontal intercambiando "left" y "right" en la respuesta, para que la lateralidad dependa de la imagen (con cuidado: el volteo pone el corazón del otro lado, una anatomía poco común que el modelo podría aprender como normal); (b) sobremuestrear informes anormales y medir la cantidad de informes distintos; (c) GRPO solo con preguntas donde el SFT da respuestas mixtas; (d) una métrica de VQA con sinónimos o un juez, revisada a mano, para los casos STRICT.
