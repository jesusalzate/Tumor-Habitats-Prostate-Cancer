# Flujo de trabajo recomendado para identificar hábitats tumorales en cáncer de próstata

**Proyecto:** Tumor-Habitats-Prostate-Cancer  
**Fecha de revisión:** 22 de julio de 2026  
**Alcance:** auditoría del repositorio, propuesta metodológica y hoja de ruta científica para descubrir, representar y validar hábitats intratumorales en RM biparamétrica de próstata.

## 1. Resumen ejecutivo

El repositorio constituye un buen punto de partida para extraer radiómica por lesión y mapas radiómicos voxel-wise de T2W, ADC y HBV/DWI. Sin embargo, **todavía no encuentra hábitats tumorales**: el flujo actual termina creando un CSV y no contiene clustering, reconstrucción de mapas, selección del número de hábitats ni validación técnica o clínica.

Además, el dataset voxel-wise actual no debe utilizarse para clustering multimodal. T2W, ADC y HBV se procesan en rejillas distintas, sus mapas se aplanan independientemente y después se concatenan por índice de fila. Ese índice no identifica una misma posición anatómica. El problema es especialmente importante porque la documentación oficial de PI-CAI indica que las secuencias del conjunto público no están co-registradas y que existen casos con desviaciones sustanciales.

La prioridad científica es, por tanto:

1. definir la unidad de análisis y conservar cada lesión por separado;
2. co-registrar todas las modalidades a una rejilla común y verificar la alineación;
3. conservar coordenadas, geometría, máscara y procedencia de cada voxel;
4. construir hábitats reproducibles con clustering global entrenado solo en la cohorte de desarrollo;
5. reconstruir mapas 3D y convertirlos en descriptores por lesión;
6. comprobar estabilidad, reproducibilidad y asociación con agresividad en pacientes no vistos.

Mientras no exista validación con anatomía patológica espacial, los resultados deben denominarse **hábitats de imagen** o **fenotipos intratumorales de RM**, no subregiones biológicas demostradas.

## 2. Pregunta científica y objetivo recomendado

### Pregunta principal

> ¿Se pueden identificar en T2W, ADC y HBV hábitats voxel-wise estables, espacialmente coherentes y comparables entre pacientes, y aportan estos hábitats información sobre la agresividad del cáncer de próstata más allá de la radiómica de lesión completa y las variables clínicas?

### Objetivo primario

Descubrir, en lesiones conocidas de cáncer de próstata, un vocabulario poblacional de hábitats de imagen mediante clustering no supervisado de información multimodal co-registrada.

### Objetivos secundarios

- Cuantificar la heterogeneidad de cada lesión mediante proporciones, entropía, conectividad y distribución espacial de los hábitats.
- Evaluar su asociación con ISUP, PSA, PSAD, volumen prostático y localización zonal.
- Comparar cuatro baselines: variables clínicas, lesión completa, intensidades voxel-wise sin texturas y hábitats.
- Medir estabilidad ante cambios de segmentación, preprocesamiento, semilla, resolución y centro/escáner.
- Preparar mapas exportables en NIfTI/NRRD que puedan compararse visualmente con RM y, en una fase posterior, con histopatología.

### Objetivo que los datos actuales no permiten sostener

El pipeline no puede evaluar de forma limpia la discriminación entre csPCa y no-csPCa dentro de una lesión porque las máscaras negativas de PI-CAI son vacías. Para ese objetivo harían falta ROIs de lesiones benignas/no significativas. Con el material actual es más defendible estudiar únicamente lesiones positivas y usar como resultado de agresividad, por ejemplo, **ISUP 2 frente a ISUP ≥ 3**; ISUP ≥ 4 puede quedar como análisis secundario por su menor tamaño muestral.

## 3. Estado actual del proyecto

### 3.1 Componentes existentes

- [Extracción radiómica por lesión](scripts/radiomics/extract_radiomics_lesion.py).
- [Extracción de mapas radiómicos voxel-wise](scripts/radiomics/extract_radiomics_lesion_voxel.py).
- Configuraciones PyRadiomics separadas para [lesión](configs/radiomics/lesion) y [voxel](configs/radiomics/voxel).
- [Construcción del CSV para clustering](scripts/habitats/build_dataset_clustering.py).
- Scripts SLURM para las tres etapas.
- Dependencias fijadas en `requirements.txt` y `pyproject.toml`.

### 3.2 Cohorte descrita por `artifacts/dataset_prostate.csv`

La auditoría del CSV muestra:

| Elemento | Resultado |
|---|---:|
| Registros | 1.658 |
| Identificadores de paciente distintos | 1.634 |
| Estudios PI-CAI | 1.500 |
| Registros Prostate158 | 158 |
| `case_csPCa = 1` | 526 |
| `case_csPCa = 0` | 1.132 |
| PI-CAI csPCa positivos | 425 |
| Prostate158 marcados positivos en el CSV | 101 |
| Pacientes PI-CAI con examen repetido | 23 pacientes; 24 estudios adicionales |
| Delineaciones humanas PI-CAI legacy | 1.295, de ellas 220 positivas |
| Delineaciones humanas Pooch25 | 205, todas en casos positivos, binarias |
| Registros sin `study_id`, ISUP ni variables clínicas | 158, correspondientes a Prostate158 |

Los 425 casos positivos PI-CAI se distribuyen en ISUP 2: 234, ISUP 3: 99, ISUP 4: 40 e ISUP 5: 52. Las 220 máscaras humanas legacy conservan valores 2–5; las 205 máscaras Pooch25 también son delineaciones humanas, pero están codificadas en binario. Los flags `human_delineation` y `AI_delineation` están desactualizados para estas últimas, por lo que la procedencia debe derivarse de `csPCa_lesion_delineation_path`.

### 3.3 Fortalezas

- Usa tres secuencias complementarias de RM biparamétrica.
- Diferencia configuración de radiómica global y voxel-wise.
- Mantiene ADC sin la normalización automática de PyRadiomics.
- Emplea interpolación nearest-neighbor para remuestrear máscaras.
- Dispone de una cohorte multicéntrica grande y una segunda fuente pública.
- La ejecución en SLURM y las versiones fijadas favorecen la reproducibilidad computacional.

## 4. Problemas detectados y su impacto

### P0 — bloqueantes científicos

#### 4.1 No existe correspondencia voxel a voxel entre modalidades

Cada máscara se remuestrea por separado a la imagen de su modalidad ([líneas 320–324](scripts/radiomics/extract_radiomics_lesion_voxel.py#L320)), pero las imágenes no se registran entre sí. T2W se remuestrea a 0,4217 mm en plano ([configuración T2W](configs/radiomics/voxel/Params_T2w_voxel.yaml#L16)), mientras ADC y HBV se remuestrean a 1,8542 mm ([ADC](configs/radiomics/voxel/Params_ADC_voxel.yaml#L15), [HBV](configs/radiomics/voxel/Params_DWI_voxel.yaml#L16)).

Después, cada mapa se aplana con `ravel()` ([líneas 376–394](scripts/radiomics/extract_radiomics_lesion_voxel.py#L376)) y los tres CSV se concatenan por índice ([líneas 103–122](scripts/habitats/build_dataset_clustering.py#L103)). Por ello, `T2_fila_i`, `ADC_fila_i` y `DWI_fila_i` no representan necesariamente el mismo voxel físico.

**Consecuencia:** cualquier cluster multimodal producido por ese CSV mezclaría posiciones anatómicas distintas y no sería interpretable como hábitat.

#### 4.2 El pipeline aún no implementa hábitats

No hay K-means, mezcla gaussiana, clustering espacial, elección de `k`, reconstrucción del mapa, métricas de estabilidad ni asociación clínica. El nombre “clustering-ready” del CSV no equivale a un análisis de hábitats terminado.

#### 4.3 Se pierde la identidad de estudio y lesión

Los resultados se guardan como `OUTPUT_ROOT/patient_id/modalidad.csv` ([líneas 554–607](scripts/radiomics/extract_radiomics_lesion_voxel.py#L554)). PI-CAI tiene 1.500 estudios de 1.476 pacientes; por tanto, los estudios repetidos de un mismo paciente pueden sobrescribirse o competir al ejecutarse en paralelo.

La máscara se binariza con `mask > 0` ([líneas 140–149](scripts/radiomics/extract_radiomics_lesion_voxel.py#L140)). Esto fusiona todos los focos y elimina los valores ISUP 2–5 de las máscaras humanas. Una lesión multifocal pasa a tratarse como una sola ROI, aunque los focos puedan tener grados y hábitats diferentes.

#### 4.4 Se elimina la geometría necesaria para reconstruir el mapa

Los CSV no conservan índice `i,j,k`, coordenadas físicas `x,y,z`, `origin`, `spacing`, `direction`, transformación de registro, `study_id`, `lesion_id` ni máscara válida. No se puede demostrar que un cluster corresponde a una región 3D ni devolverlo con seguridad al espacio de la imagen.

### P1 — riesgos metodológicos altos

#### 4.5 Ceros tratados como datos ausentes

La construcción del dataset reemplaza todo valor cero por `NaN` y elimina la fila ([líneas 125–134](scripts/habitats/build_dataset_clustering.py#L125)). Aunque PyRadiomics utiliza por defecto cero fuera de la ROI o cuando falla el cálculo voxel-wise, cero también puede ser un valor válido de determinadas características. Debe emplearse una máscara explícita y `initValue: nan`, no inferir validez a partir del valor numérico.

#### 4.6 Preprocesamiento idéntico para señales con distinta física

N4 y difusión anisotrópica se aplican a T2W, ADC y HBV ([líneas 177–235](scripts/radiomics/extract_radiomics_lesion_voxel.py#L177)). N4 puede ser razonable para T2W si se valida, pero no debería aplicarse por defecto a mapas ADC cuantitativos; el suavizado también modifica las texturas que posteriormente se pretenden medir. Cada modalidad necesita un protocolo justificado y un análisis de sensibilidad.

#### 4.7 Validación geométrica demasiado permisiva

Las tres configuraciones utilizan `geometryTolerance: 1.0e+03` y `correctMask: True`. Una tolerancia tan alta puede ocultar incompatibilidades de origen, orientación o spacing en lugar de detectarlas. El registro y sus controles de calidad deben ocurrir antes de PyRadiomics.

#### 4.8 Parámetros voxel-wise incompletos

No se declaran `kernelRadius`, `maskedKernel`, `initValue` ni `voxelBatch`, por lo que se depende de defaults. PyRadiomics define `kernelRadius=1`, es decir, una ventana cuyo tamaño físico cambia con el spacing. Además, las características de forma no generan mapas voxel-wise útiles; `SurfaceVolumeRatio` en la configuración T2W no es un descriptor local de hábitat.

#### 4.9 Selección arbitraria y desequilibrada de variables

T2W genera esencialmente un mapa GLSZM, ADC usa combinaciones Wavelet/Logarithm y HBV usa numerosos filtros y clases. No existe una justificación de por qué cada modalidad aporta familias distintas, ni un estudio de estabilidad. HBV puede dominar la distancia de clustering por número de columnas, escala o redundancia.

#### 4.10 Muestreo y fuga de información

El script selecciona 50 filas positivas al azar ([líneas 62–70](scripts/habitats/build_dataset_clustering.py#L62)), no pacientes agrupados ni lesiones equilibradas. Las lesiones grandes aportan muchos más vóxeles y dominan los centroides. Tampoco existe separación desarrollo/validación, ajuste del scaler solo en entrenamiento o agrupamiento por paciente para los exámenes repetidos.

### P2 — ingeniería y reproducibilidad

- No existe manifiesto por caso con checksum, versiones, parámetros, estado y motivo de exclusión.
- Los `except Exception` permiten que el proceso termine con casos incompletos sin un resumen estructurado.
- `pd.concat(dataset)` falla si no hay casos válidos.
- El CSV es ineficiente para mapas de alta dimensión y pierde metadatos de imagen; NIfTI/NRRD más Parquet o Zarr son alternativas más seguras.
- No hay pruebas unitarias, smoke tests, validación de YAML, QC visual automatizado ni reporte de exclusiones.
- El README describe extracción, pero no fija hipótesis, endpoint, particiones, criterios de éxito o protocolo estadístico.

## 5. Flujo de trabajo propuesto

```mermaid
flowchart TD
    A["Inventario y control de calidad"] --> B["Identidad única: cohorte + paciente + estudio + lesión"]
    B --> C["Separación por paciente: desarrollo, validación y prueba"]
    C --> D["Registro ADC/HBV hacia T2W y rejilla común"]
    D --> E["QC geométrico y visual; excluir o marcar fallos"]
    E --> F["Preprocesamiento específico por modalidad"]
    F --> G["Panel A: intensidades locales"]
    F --> H["Panel B: mapas radiómicos locales estables"]
    G --> I["Escalado y reducción ajustados solo en desarrollo"]
    H --> I
    I --> J["Clustering global y selección no supervisada de k"]
    J --> K["Mapa 3D de hábitats por lesión"]
    K --> L["Descriptores de proporción, entropía, forma y vecindad"]
    L --> M["Validación técnica, clínica y externa"]
    M --> N["Reporte IBSI/CLEAR y artefactos reproducibles"]
```

### Fase 0. Congelar el protocolo

**Estado:** completada en [`PROTOCOLO_CIENTIFICO_HABITATS_V1.md`](PROTOCOLO_CIENTIFICO_HABITATS_V1.md), con configuración ejecutable congelada en [`configs/habitats/protocol_v1.yaml`](configs/habitats/protocol_v1.yaml).

Antes de ejecutar experimentos, registrar:

- hipótesis primaria;
- población, inclusiones y exclusiones;
- unidad de análisis: lesión, con agrupamiento estadístico por paciente;
- endpoint primario y secundarios;
- particiones de pacientes;
- paneles de variables y algoritmos permitidos;
- rango de `k` y regla de selección;
- métricas y análisis de sensibilidad;
- criterio de éxito frente a los baselines.

Esto evita elegir retrospectivamente el pipeline que mejor se ajusta al test.

### Fase 1. Curación de cohortes e identidad

1. Añadir `cohort_id` (`picai` o `prostate158`).
2. Crear `case_id = cohort_id/patient_id/study_id`; en Prostate158 usar un identificador de estudio explícito, no `NaN`.
3. Crear un registro por componente de lesión: `lesion_id` estable y volumen en mm³.
4. En máscaras humanas PI-CAI legacy, conservar etiquetas 2–5 y componentes conexos; no binarizar antes de separar lesiones.
5. En máscaras humanas Pooch25 binarias, separar componentes conexos y marcar `annotation_variant=pooch25`; no asignar a cada foco el ISUP del caso como si fuera verdad lesion-level.
6. Incorporar centro, fabricante, modelo de escáner, campo, spacing, grosor, b-value y PI-RADS cuando estén disponibles.
7. Mantener Prostate158 como dominio independiente. Sus 158 registros carecen de ISUP en el CSV actual, por lo que sirven para reproducibilidad espacial/externa, no para la validación primaria de grado sin recuperar metadatos adicionales.
8. En Prostate158 usar `adc_tumor_reader1` como lesión y la unión de `t2_anatomy_reader1` como próstata completa.

**Recomendación de cohortes actualizada:** descubrir y ajustar el pipeline con los 425 positivos de PI-CAI, todos con delineación humana; estratificar y hacer sensibilidad por variante legacy (220) frente a Pooch25 (205); reservar Prostate158 para evaluar transferencia del patrón de hábitats y robustez de segmentación.

**Estado:** completada y validada. Los conteos, hashes, particiones y artefactos
están documentados en
[`FASE_1_MANIFIESTO_COHORTE.md`](FASE_1_MANIFIESTO_COHORTE.md).

### Fase 2. Control de calidad de imagen y máscara

Por estudio:

- validar que tamaño, spacing, origin, direction y orientación sean plausibles;
- comprobar rango de intensidades, `NaN`, saturación y voxeles no positivos de ADC;
- medir volumen glandular y de lesión; excluir ROIs demasiado pequeñas para la ventana local definida;
- medir y reportar la relación lesión–próstata sin exigir contención; comprobar
  obligatoriamente que la lesión esté dentro del campo de visión de todas las
  modalidades;
- puntuar calidad con PI-QUAL v2 cuando sea posible o, al menos, registrar artefactos y calidad por secuencia;
- producir un mosaico T2W/ADC/HBV con contorno antes y después del registro para revisión ciega de una muestra y de todos los outliers.

La tabla de exclusiones debe indicar cuántos casos fallan y por qué, sin descartes silenciosos.

**Estado:** completada y validada con QC v1.1. La revisión visual ciega terminó
sin pendientes: 339/340 PI-CAI de desarrollo, 85/85 de test bloqueado y 101/101
Prostate158 son elegibles; se excluyó un caso por cobertura insuficiente de la
lesión en ADC/HBV. La contención lesión–próstata se mantiene como métrica
informativa, no como criterio de inclusión. Resultados, reglas y decisiones en
[`FASE_2_QC_IMAGEN_MASCARA.md`](FASE_2_QC_IMAGEN_MASCARA.md).

### Fase 3. Registro multimodal y rejilla común

1. Usar T2W axial como referencia anatómica.
2. En la versión de producción v1.2, remuestrear ADC y HBV hacia T2W mediante
   transformación física identidad (`resample-to-match`). Las coordenadas físicas
   nativas se conservan y no se fuerza movimiento adicional.
3. Mantener desactivado el registro rígido optimizado por información mutua: el
   experimento v1.1 demostró que una mejora numérica puede empeorar la alineación
   anatómica. Solo reactivarlo tras validarlo con landmarks, segmentaciones
   móviles fiables u otra referencia anatómica independiente.
4. Guardar las transformaciones identidad y sus métricas para que la ausencia de
   movimiento sea explícita y auditable.
5. Remuestrear las tres modalidades a **una única rejilla**, predefinida a partir de la distribución de spacing del conjunto de desarrollo. Una opción inicial razonable es 1×1×3 mm; debe contrastarse con una rejilla más fina y otra más gruesa.
6. Interpolar imágenes continuas con B-spline o linear y etiquetas con nearest-neighbor.
7. Transformar la máscara una sola vez al espacio común y comprobar que cada voxel incluido existe en las tres modalidades.

**Criterios mínimos:** mismo `size`, `spacing`, `origin` y `direction` para
T2W/ADC/HBV/máscara; cobertura completa de la lesión; QC visual satisfactorio o
bandera de fallo. La geometría común solo demuestra correspondencia de rejilla,
no alineación anatómica.

**Estado:** ejecución v1.2 completada sobre 339 casos PI-CAI de desarrollo y 101
casos Prostate158 externos, sin abrir el test bloqueado. El registro rígido v1.1
se conserva únicamente para auditoría. Resultados y validación en
[`FASE_3_REGISTRO_MULTIMODAL.md`](FASE_3_REGISTRO_MULTIMODAL.md).

### Fase 4. Preprocesamiento específico por modalidad

| Modalidad | Propuesta inicial | Evitar por defecto |
|---|---|---|
| T2W | corrección N4 dentro de próstata, clipping robusto y z-score robusto dentro de glándula | N4 sin máscara y normalización con fondo |
| ADC | validación de unidades/rango, clipping por percentiles y estandarización robusta por centro o próstata | N4; asumir que el valor absoluto es universal |
| HBV | clipping robusto y z-score dentro de próstata; registrar b-value | mezclar b-values o escalas sin documentarlos |

Toda normalización que use estadísticas poblacionales, PCA o armonización debe ajustarse únicamente con los pacientes de desarrollo. ComBat puede evaluarse como análisis secundario y siempre dentro de cada fold; no debe eliminar señal biológica confundida con centro sin estudiarlo.

**Estado:** completada y validada en 440 casos. La normalización usa estadísticas de la glándula dentro del FOV multimodal, N4 solo en T2W y un único contenedor HDF5. El b-value HBV no está disponible y se conserva como limitación explícita. Resultados en [`FASE_4_PREPROCESAMIENTO_MODALIDAD.md`](FASE_4_PREPROCESAMIENTO_MODALIDAD.md).

### Fase 5. Construcción de vectores voxel-wise

Se recomienda comparar dos paneles:

#### Panel A — baseline interpretable

- intensidad T2W normalizada;
- ADC normalizado;
- HBV normalizado;
- opcionalmente gradiente local o media/desviación local en una ventana física predefinida.

#### Panel B — radiómica local

- intensidades del Panel A;
- un conjunto pequeño de mapas first-order y de textura IBSI;
- ventanas expresadas en milímetros y convertidas a voxeles en la rejilla común;
- `kernelRadius`, `maskedKernel`, `initValue: nan` y `voxelBatch` explícitos;
- solo variables estables ante erosión/dilatación de máscara, resolución y repetición de preprocesamiento.

Antes del clustering:

1. eliminar variables constantes o con demasiados valores inválidos;
2. evaluar estabilidad, con umbral preespecificado como ICC ≥ 0,75;
3. eliminar redundancia fuerte, por ejemplo `|rho| > 0,90`;
4. ajustar imputación, robust scaler y, si procede, PCA únicamente en desarrollo;
5. conservar `case_id`, `lesion_id`, `i,j,k`, `x,y,z` y pesos de muestreo junto a cada vector.

No deben incluirse variables clínicas ni ISUP en el clustering: servirán después para validar, no para definir, los hábitats.

### Fase 6. Descubrimiento de hábitats

#### Modelo principal recomendado

Utilizar MiniBatch K-means global sobre una muestra equilibrada de voxeles del conjunto de desarrollo:

- mismo máximo de voxeles por lesión;
- pesos inversos al número de voxeles para que lesiones grandes no dominen;
- varias inicializaciones y semillas;
- `k` explorado entre 2 y 6;
- scaler/PCA y centroides congelados después del desarrollo.

Un modelo **global** permite que “hábitat 1” signifique lo mismo entre pacientes. Si se hace clustering por lesión, los labels deben alinearse posteriormente contra centroides poblacionales; de lo contrario, el cluster 1 de un paciente no es comparable con el cluster 1 de otro.

#### Selección de `k`

Elegir `k` sin utilizar ISUP ni el rendimiento del clasificador final, combinando:

- silhouette;
- Calinski–Harabasz;
- Davies–Bouldin;
- estabilidad bootstrap de centroides y asignaciones;
- adjusted Rand index entre semillas/perturbaciones;
- frecuencia de clusters diminutos;
- coherencia espacial y plausibilidad de centroides.

El estudio de Li et al. obtuvo tres hábitats mediante K-means y Calinski–Harabasz, pero `k=3` debe ser una hipótesis a comprobar, no un valor copiado automáticamente.

#### Comparadores

- Gaussian Mixture Model para pertenencia probabilística.
- Clustering con regularización espacial o postprocesamiento por componentes conexos.
- Intensity-only frente a radiomics-local.

Conservar tanto el mapa bruto como el regularizado para cuantificar cuánto cambia el resultado por el suavizado espacial.

### Fase 7. Reconstrucción y descripción 3D

Guardar por lesión:

- mapa NIfTI/NRRD de labels de hábitat;
- mapa de probabilidad por hábitat cuando el modelo lo permita;
- overlay PNG para QC;
- tabla Parquet con centroides y descriptores;
- JSON de procedencia y transformaciones.

Descriptores recomendados:

- proporción y volumen absoluto de cada hábitat;
- entropía de Shannon de proporciones;
- número y volumen de componentes conexos;
- superficie/volumen y compacidad;
- distancia al borde, al centro de la lesión y a la cápsula prostática;
- porcentaje periférico frente a núcleo tumoral;
- matriz de adyacencia y longitud de fronteras entre hábitats;
- intensidad/radiómica mediana por hábitat;
- incertidumbre media de asignación.

Los nombres biológicos deben derivarse de los centroides de imagen —por ejemplo, “ADC bajo/HBV alto”— y no de afirmaciones como hipoxia o alta celularidad salvo que exista validación patológica o funcional.

### Fase 8. Validación

#### 8.1 Validación técnica no supervisada

- estabilidad de `k`, centroides y mapas entre semillas;
- bootstrap por paciente, no por voxel;
- perturbaciones de máscara de ±1–2 mm y, si está disponible, segunda lectura de Prostate158;
- sensibilidad a spacing, N4, denoising, binWidth y tamaño de kernel;
- estabilidad por centro, fabricante, modelo de escáner y b-value;
- comparación de mapas antes/después de registro;
- evaluación de outliers y clusters ausentes en pacientes individuales.

#### 8.2 Validación clínica

Comparar, con los mismos folds por paciente:

1. clínica: edad, PSA, PSAD y volumen;
2. radiómica de lesión completa;
3. estadísticas de intensidad sin hábitats;
4. descriptores de hábitat;
5. modelo combinado clínica + hábitat.

La evaluación debe usar validación cruzada anidada y, si se recupera el centro, leave-one-center-out o test externo. Todas las transformaciones, selección de variables y ajuste de hiperparámetros ocurren dentro del fold de entrenamiento. Los 24 estudios repetidos de PI-CAI deben permanecer en el mismo fold por `patient_id`.

Reportar AUC ROC y PR, sensibilidad, especificidad, balanced accuracy, calibración, intervalos de confianza bootstrap por paciente y análisis de decisión cuando exista una pregunta clínica real. Para múltiples lesiones por paciente, usar modelos mixtos o agregar descriptores con una regla preespecificada.

#### 8.3 Validación biológica futura

La validación ideal es co-registrar los mapas de hábitat con piezas de prostatectomía whole-mount y comparar cada subregión con ISUP, densidad celular, necrosis, vascularidad, hipoxia y marcadores moleculares. Sin esa fase, la interpretación debe permanecer radiológica.

## 6. Diseño experimental mínimo viable

| Experimento | Entradas | Método | Pregunta |
|---|---|---|---|
| E0 | T2W, ADC, HBV co-registrados | 3 intensidades + K-means | ¿Existe estructura multimodal estable? |
| E1 | E0 + mapas locales estables | scaler/PCA + K-means | ¿La textura añade estabilidad o asociación clínica? |
| E2 | mismas entradas que E1 | GMM | ¿La pertenencia probabilística mejora lesiones heterogéneas? |
| E3 | E1 | postproceso espacial | ¿La coherencia espacial mejora sin borrar heterogeneidad? |
| E4 | descriptores de E0–E3 | modelos clínicos anidados | ¿Los hábitats mejoran el baseline de lesión completa? |
| E5 | pipeline congelado | Prostate158/centro no visto | ¿Los centroides y proporciones se transfieren? |

**Criterio de avance:** no pasar a un modelo clínico hasta que E0 produzca mapas reconstruibles, estables y libres de errores de correspondencia anatómica.

## 7. Cambios concretos recomendados en el repositorio

### Estructura objetivo

```text
configs/habitats/
    preprocessing_v1.yaml
    features_v1.yaml
    clustering_v1.yaml
src/tumor_habitats/
    cohort.py
    qc.py
    registration.py
    preprocessing.py
    voxel_features.py
    clustering.py
    maps.py
    descriptors.py
    validation.py
scripts/habitats/
    01_prepare_manifest.py
    02_register_modalities.py
    03_extract_voxel_features.py
    04_fit_habitats.py
    05_apply_habitats.py
    06_validate_habitats.py
tests/
    test_geometry.py
    test_mask_labels.py
    test_voxel_roundtrip.py
    test_patient_splits.py
```

### Formato de artefactos

```text
artifacts/habitats/<run_id>/
    manifest.parquet
    config_resolved.yaml
    splits.json
    registration/<case_id>/transform.tfm
    feature_maps/<case_id>/<lesion_id>/*.nii.gz
    voxel_tables/<case_id>/<lesion_id>.parquet
    models/scaler.joblib
    models/pca.joblib
    models/clusterer.joblib
    habitat_maps/<case_id>/<lesion_id>.nii.gz
    descriptors/lesion_habitats.parquet
    qc/report.html
    metrics/*.json
```

### Pruebas esenciales

- Un voxel sintético conocido conserva coordenadas tras registro, extracción, flatten y reconstrucción.
- Las tres modalidades y máscara tienen geometría exactamente igual antes de fusionarse.
- Ningún `case_id` se sobrescribe y los estudios repetidos se conservan.
- Dos lesiones del mismo estudio generan artefactos separados.
- La etiqueta ISUP nunca entra al scaler, PCA o clusterer.
- Un paciente no aparece en más de una partición.
- Un mapa puede cargarse, reconstruirse y superponerse en T2W sin desplazamiento.
- El pipeline falla explícitamente ante modalidad ausente o geometría incompatible.

## 8. Hoja de ruta priorizada

### P0 — antes de cualquier clustering

- Introducir `cohort_id`, `case_id`, `study_id` y `lesion_id`.
- Separar lesiones antes de binarizar y preservar la fuente de anotación.
- Registrar T2W/ADC/HBV y crear una rejilla común.
- Sustituir CSV aplanado sin coordenadas por mapas y tablas con geometría.
- Implementar QC geométrico y pruebas de round-trip.

### P1 — primer resultado científicamente interpretable

- Crear baseline de intensidades E0.
- Implementar split agrupado por paciente y muestreo balanceado por lesión.
- Seleccionar `k` con estabilidad y métricas no supervisadas.
- Reconstruir mapas 3D y calcular descriptores.
- Comparar contra lesión completa mediante validación anidada.

### P2 — robustez y publicación

- Selección de características por estabilidad/ICC.
- Sensibilidad a segmentación, registro, spacing, binWidth y kernel.
- Validación por centro/escáner y en Prostate158.
- Recuperar segunda lectura y metadatos ausentes.
- Generar reporte conforme a IBSI y CLEAR, con código, configuración, splits y modelos congelados.

### P3 — traslación biológica

- Añadir histopatología whole-mount o biopsias espacialmente localizadas.
- Validar el significado biológico de cada hábitat.
- Explorar anillos peritumorales solo después de estabilizar el análisis intratumoral.
- Evaluar modelos espaciales más complejos únicamente si superan de forma reproducible el baseline interpretable.

## 9. Criterios de aceptación del pipeline

El pipeline puede considerarse listo para análisis científico cuando:

- el 100% de los casos incluidos tiene identidad única y trazable;
- cada fila voxel representa una coordenada física común a T2W/ADC/HBV;
- los mapas de hábitat se reconstruyen exactamente en RM;
- los fallos de registro y extracción quedan explícitos en el manifiesto;
- no hay fuga entre pacientes, estudios repetidos o centros;
- `k` y los centroides son estables en bootstrap y perturbaciones;
- los clusters no están dominados por una modalidad, un centro o el tamaño de lesión;
- el beneficio clínico se compara con baselines y se acompaña de incertidumbre;
- los resultados se reproducen desde una configuración congelada y una semilla registrada;
- las conclusiones distinguen asociación de imagen, predicción clínica y validación biológica.

## 10. Literatura y guías utilizadas

1. Li M, et al. **Tumour habitat-based radiomics analysis enhances the ability to predict prostate cancer aggressiveness with biparametric MRI-derived features.** Frontiers in Oncology, 2025. Empleó 42 variables voxel-wise de T2W/ADC, K-means y el índice Calinski–Harabasz; obtuvo tres subregiones y mostró el potencial del enfoque, aunque con una cohorte pequeña y validación limitada. [Artículo](https://www.frontiersin.org/articles/10.3389/fonc.2025.1504132/full) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/40165905/)
2. Yuan L, et al. **MRI-based Habitat Imaging for Noninvasive Prediction of High-Grade Prostate Cancer.** Radiology: Imaging Cancer, 2025. Estudio multicéntrico de 359 pacientes con ADC, fracción de perfusión y kurtosis, tres hábitats y validación con prostatectomía. [DOI y resumen](https://pubs.rsna.org/doi/10.1148/rycan.240395)
3. Liu Z, et al. **MRI-based habitat imaging in cancer treatment: current technology, applications, and challenges.** Cancer Imaging, 2024. Revisión del flujo, biomarcadores, algoritmos, validación y dificultades técnicas. [Artículo](https://cancerimagingjournal.biomedcentral.com/articles/10.1186/s40644-024-00758-9)
4. **PI-CAI — Imaging and labels.** Documentación oficial sobre secuencias, intensidad ADC, procedencia de etiquetas y falta de co-registro en el conjunto público. [Documentación](https://pi-cai.grand-challenge.org/DATA/)
5. Saha A, et al. **Artificial intelligence and radiologists in prostate cancer detection on MRI (PI-CAI).** The Lancet Oncology, 2024. Define el marco clínico y de validación del conjunto PI-CAI. [Artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC11587881/)
6. Adams LC, et al. **Dataset of prostate MRI annotated for anatomical zones and cancer.** Data in Brief, 2022. Describe Prostate158, sus 158 RM 3T, anotaciones de dos radiólogos y preprocesamiento espacial. [Artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC9679750/) · [Datos](https://zenodo.org/records/6481141)
7. Zwanenburg A, et al. **The Image Biomarker Standardization Initiative: Standardized Quantitative Radiomics for High-Throughput Image-based Phenotyping.** Radiology, 2020. [DOI](https://doi.org/10.1148/radiol.2020191145) · [Manual IBSI](https://ibsi.readthedocs.io/en/latest/)
8. Kocak B, et al. **CheckList for EvaluAtion of Radiomics research (CLEAR).** Insights into Imaging, 2023. Estándar de 58 elementos para documentar y evaluar estudios radiómicos. [Artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10160267/) · [EQUATOR](https://www.equator-network.org/reporting-guidelines/checklist-for-evaluation-of-radiomics-research-clear-a-step-by-step-reporting-guideline-for-authors-and-reviewers-endorsed-by-esr-and-eusomii/)
9. van Griethuysen JJM, et al. **Computational Radiomics System to Decode the Radiographic Phenotype.** Cancer Research, 2017. Referencia de PyRadiomics. [Documentación PyRadiomics](https://pyradiomics.readthedocs.io/en/stable/) · [DOI](https://doi.org/10.1158/0008-5472.CAN-17-0339)
10. de Rooij M, et al. **PI-QUAL version 2: an update of a standardised scoring system for the assessment of image quality of prostate MRI.** European Radiology, 2024. [Artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC11519155/)

## 11. Limitaciones de esta auditoría

La revisión pudo inspeccionar el código, configuraciones y CSV de cohorte, pero el repositorio solo contiene ese CSV dentro de `artifacts`; las imágenes y máscaras residen en `PICAI_DATA_ROOT`. Por ello no fue posible medir directamente el error de registro, distribución real de spacing, número de componentes por máscara, estabilidad de características o resultados de clustering. Estas comprobaciones deben constituir la primera ejecución del pipeline corregido.
