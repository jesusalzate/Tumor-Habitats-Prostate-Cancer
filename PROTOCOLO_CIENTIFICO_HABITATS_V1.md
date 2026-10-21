# Protocolo científico congelado: hábitats tumorales de próstata v1

**Identificador:** `prostate_mri_habitats_v1`  
**Versión:** 1.0.0  
**Estado:** congelado  
**Fecha:** 22 de julio de 2026  
**Configuración ejecutable:** [`configs/habitats/protocol_v1.yaml`](configs/habitats/protocol_v1.yaml)

## 1. Propósito del protocolo

Este documento completa el paso 0 del flujo de trabajo: fija antes del análisis las decisiones que podrían modificar los resultados. La finalidad es impedir que la cohorte de test, el endpoint clínico o las métricas finales influyan en la elección del preprocesamiento, las variables, el número de clusters o el modelo.

La versión 1 se centra en **descubrir hábitats de imagen dentro de lesiones conocidas**, no en detectar cáncer en toda la próstata. Tampoco atribuye significado histológico a los clusters sin validación espacial con anatomía patológica.

## 2. Pregunta e hipótesis

### Pregunta principal

¿Se pueden identificar en T2W, ADC y HBV hábitats voxel-wise estables, espacialmente coherentes y comparables entre pacientes, y aportan información sobre agresividad más allá de la radiómica de lesión completa y las variables clínicas?

### Hipótesis técnicas y clínicas

- **H1, primaria técnica:** un modelo global no supervisado aplicado a bpMRI co-registrada produce mapas reconstruibles y estables ante semillas, bootstrap por paciente y perturbaciones leves de máscara.
- **H2, primaria clínica:** los descriptores de hábitat mejoran la discriminación de ISUP ≥ 3 frente a ISUP 2 respecto a radiómica de lesión completa.
- **H3, secundaria:** la radiómica local mejora el baseline de clustering basado solo en T2W, ADC y HBV.
- **H4, secundaria:** el vocabulario de hábitats mantiene estabilidad entre los subgrupos humanos legacy y Pooch25 de PI-CAI y al aplicarse, sin reajustar centroides, a Prostate158.

## 3. Poblaciones congeladas

| Cohorte | Selección | Papel |
|---|---|---|
| PI-CAI primaria | 425 casos positivos con máscara humana | Descubrimiento, validación interna y test bloqueado |
| PI-CAI legacy | 220 máscaras humanas `human_expert/resampled`, labels 2–5 | Subgrupo de procedencia |
| PI-CAI Pooch25 | 205 máscaras humanas `human_expert/Pooch25`, binarias | Subgrupo de procedencia y sensibilidad |
| Prostate158 externa | 101 registros positivos según el CSV actual | Transferencia técnica; no validación de ISUP porque falta en el manifiesto |

Los campos `human_delineation` y `AI_delineation` están desactualizados para Pooch25. La procedencia se deriva exclusivamente de `csPCa_lesion_delineation_path`; una ruta bajo `human_expert/Pooch25` se considera humana aunque `human_delineation=0` y `AI_delineation=1`.

### Inclusión primaria

- `case_csPCa = 1`.
- Máscara humana PI-CAI legacy o Pooch25, determinada por la ruta.
- T2W, ADC y HBV disponibles.
- Lesión dentro del campo de visión común tras el registro.
- Registro que supere el control de calidad.
- Al menos 20 voxeles válidos en la rejilla primaria.

### Exclusión

- Modalidad requerida ausente.
- Máscara vacía.
- Lesión fuera del campo de visión común.
- Registro fallido.
- Menos de 20 voxeles válidos.

Toda exclusión permanecerá en el manifiesto con un motivo; no habrá descartes silenciosos.

## 4. Unidad de análisis

La unidad primaria es la **lesión** y la unidad de partición/estadística es el **paciente**.

- Máscaras humanas PI-CAI legacy: cada componente conexo dentro de cada valor ISUP 2–5 será una lesión.
- Máscaras humanas Pooch25: cada componente conexo binario será una lesión y conservará `annotation_variant=pooch25`; su grado disponible es case-level.
- Prostate158: cada componente conexo de la máscara del lector será una lesión.
- Los focos multifocales no se fusionarán.
- Todos los estudios repetidos de un paciente permanecerán en la misma partición.

Identidad obligatoria:

```text
cohort_id / patient_id / study_id / lesion_id
```

## 5. Endpoint

### Primario

Clasificación a nivel de paciente:

- negativo: ISUP 2;
- positivo: ISUP ≥ 3.

Si un paciente tiene varias lesiones, el resultado del paciente será el máximo ISUP. La etiqueta clínica nunca entrará en el clustering, en la selección de `k` ni en el nombre de los hábitats.

### Secundarios

- ISUP 2–3 frente a ISUP ≥ 4.
- ISUP ordinal 2, 3, 4 y 5.
- Asociaciones exploratorias con PSA, PSAD, volumen y zona prostática.

## 6. Particiones

Las particiones se crearán una sola vez con semilla 42:

- 80% desarrollo;
- 20% test bloqueado;
- validación cruzada estratificada y agrupada de cinco folds dentro de desarrollo;
- estratificación por endpoint primario;
- agrupamiento obligatorio por `patient_id`.

El test solo puede abrirse después de congelar umbrales de QC, panel de variables, `k`, centroides e hiperparámetros. Esta versión permite una única evaluación formal del test.

## 7. Entrada espacial y preprocesamiento

### Registro

- T2W será la imagen fija.
- ADC y HBV serán imágenes móviles.
- Transformación primaria: rígida de seis grados de libertad dentro de la próstata.
- Rejilla primaria: 1×1×3 mm.
- Interpolación de imagen: lineal.
- Interpolación de etiquetas: nearest-neighbor.
- `size`, `spacing`, `origin` y `direction` deberán coincidir exactamente antes de fusionar modalidades.

Los umbrales cuantitativos de registro se fijarán utilizando únicamente QC de desarrollo y sin consultar ISUP.

### Preprocesamiento por modalidad

- T2W: N4 dentro de próstata, clipping 0,5–99,5 y z-score robusto dentro de la glándula.
- ADC: sin N4; validación de rango/unidades, clipping y z-score robusto.
- HBV: sin N4; clipping, z-score robusto y registro del b-value.
- Sin denoising en el análisis primario.
- Sin ComBat en el análisis primario.

Denoising y armonización quedan restringidos a análisis de sensibilidad.

## 8. Paneles de variables

### Panel A — baseline primario

Vector por voxel:

```text
[T2W normalizada, ADC normalizado, HBV normalizada]
```

No utiliza PCA.

### Panel B — radiómica local candidata

Incluye el Panel A y, para cada modalidad, mapas Original con una ventana 2D de radio 2 voxeles —5×5 mm en la rejilla primaria—:

- first-order: Mean, Entropy;
- GLCM: Contrast, JointEntropy;
- GLRLM: GrayLevelNonUniformityNormalized, RunEntropy;
- NGTDM: Coarseness, Complexity.

Decisiones fijas:

- `maskedKernel=true`;
- `initValue=NaN`;
- bin width 0,25 después de la normalización robusta;
- sin mapas de forma;
- sin Wavelet, LoG, Square, SquareRoot, Logarithm o Exponential en el análisis primario;
- ICC mínimo 0,75;
- eliminar pares con `|rho Spearman| > 0,90`;
- PCA al 90% de varianza, máximo 10 componentes, ajustada únicamente en entrenamiento.

Una lesión necesita al menos 64 voxeles válidos y 16 voxeles interiores con ventana completa para participar en el Panel B. Si no los tiene, seguirá en el Panel A.

## 9. Descubrimiento de hábitats

### Algoritmo primario

- MiniBatch K-means global.
- Distancia euclídea.
- Máximo 2.000 voxeles por lesión.
- Igual peso por lesión y paciente.
- `k ∈ {2,3,4,5,6}`.
- Cinco semillas y 50 inicializaciones.
- Entrenamiento únicamente con desarrollo.

El modelo será poblacional: los centroides se congelan y se aplican a validación, test y Prostate158. No se reajusta K-means por lesión. El rendimiento y la estabilidad se reportarán estratificados por máscara legacy frente a Pooch25.

### Regla de selección de `k`

Se calculará un ranking medio con el mismo peso para:

- silhouette;
- Calinski–Harabasz;
- Davies–Bouldin;
- estabilidad bootstrap por paciente.

Puertas de aceptación:

- adjusted Rand index bootstrap mediano ≥ 0,80;
- prevalencia global de cada cluster ≥ 2%;
- cada cluster presente en al menos 20% de las lesiones.

Los empates se resuelven seleccionando el `k` menor. ISUP y AUC no participan en esta decisión.

## 10. Mapas y descriptores

Se conservará el mapa bruto como análisis primario. Eliminar componentes menores de 0,05 ml será un análisis secundario.

Por lesión se calcularán:

- volumen y proporción por hábitat;
- entropía de Shannon;
- número de componentes;
- fracción del componente mayor;
- superficie/volumen;
- distancia al borde;
- fracción central;
- adyacencias entre hábitats;
- incertidumbre de asignación.

Los hábitats se nombrarán por su perfil congelado de imagen —por ejemplo, ADC bajo/HBV alto—, no por supuestos histológicos.

## 11. Comparadores clínicos

Se evaluarán con los mismos folds:

1. clínica solamente;
2. radiómica de lesión completa;
3. hábitats del Panel A;
4. hábitats del Panel B;
5. clínica + hábitats.

El modelo primario será regresión logística elastic net. Random forest será secundario. Toda imputación, selección y ajuste ocurrirá dentro del fold de entrenamiento.

La comparación primaria será:

```text
hábitats del Panel B vs radiómica de lesión completa
```

## 12. Métricas y criterios de éxito

### Técnicas

- Correspondencia geométrica y round-trip voxel: 100% de casos incluidos.
- ARI bootstrap mediano: al menos 0,80.
- Todos los clusters deben superar las puertas de prevalencia.
- Orden de centroides reproducible entre semillas.

### Clínicas

- Métrica primaria: ROC AUC.
- Secundarias: average precision, balanced accuracy, sensibilidad, especificidad, Brier y calibración.
- Intervalos de confianza: bootstrap por paciente, 2.000 repeticiones, 95%.
- Umbral: Youden determinado exclusivamente en validación de desarrollo.

Puerta para pasar de desarrollo al test: mejora media de AUC ≥ 0,03 sobre radiómica de lesión completa.

- Éxito confirmatorio en test: límite inferior del IC95% de la diferencia pareada de AUC > 0.
- Resultado exploratorio favorable: diferencia puntual de AUC > 0 aunque el intervalo incluya cero.

## 13. Análisis de sensibilidad preespecificados

- Máscara humana legacy frente a Pooch25.
- Erosión y dilatación de 1 mm.
- Rejillas 0,5×0,5×3 y 1,5×1,5×3 mm.
- Denoising activado frente a desactivado.
- Ventanas locales de 3, 5 y 7 mm.
- Mapa bruto frente a postprocesado espacial.
- Armonización por escáner si se recuperan metadatos suficientes.

## 14. Política de desviaciones

Después de generar `splits.json`, este protocolo no se editará en sitio. Cualquier cambio requiere:

1. documentar el motivo antes de volver a ejecutar;
2. clasificarlo como corrección de error, decisión técnica o cambio de hipótesis;
3. crear `protocol_v1_1.yaml` o una versión mayor, según el impacto;
4. indicar si el test ya había sido consultado;
5. no presentar la nueva versión como confirmatoria si fue motivada por el resultado del test.

## 15. Próxima acción autorizada por este protocolo

Implementar la fase 1: generar un manifiesto normalizado con `cohort_id`, `case_id`, `study_id`, `lesion_id`, procedencia de máscara y asignación de partición por paciente. El manifiesto debe validarse antes de leer o transformar imágenes.
