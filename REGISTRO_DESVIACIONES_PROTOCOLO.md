# Registro de desviaciones y correcciones metodológicas

## DEV-2026-07-22-01 — Contención lesión–próstata

- **Fase:** 2, QC de imagen y máscara.
- **Tipo:** corrección metodológica antes de evaluar desenlaces o rendimiento.
- **Versión anterior:** `prostate_mri_habitats_phase2_qc_v1`.
- **Versión corregida:** `prostate_mri_habitats_phase2_qc_v1_1`.
- **Test clínico consultado:** no.
- **Resultados de modelos consultados:** no.

### Motivo

El análisis de radiómica y hábitats usa como ROI la máscara de lesión. La versión
1.0 trataba una contención menor del 75% dentro de la glándula ampliada 3 mm como
motivo de segunda lectura. Ese criterio no es necesario para extraer radiómica de
lesión y puede confundir errores de la segmentación glandular, lesiones capsulares
o extensión extraprostática con fallos de la máscara tumoral.

### Cambio

`lesion_inside_gland_or_3mm_fraction` se conserva como métrica descriptiva y de
auditoría, pero deja de producir revisión obligatoria, exclusión o bloqueo. La
máscara prostática continúa siendo auxiliar para registro, normalización y
descriptores anatómicos.

Siguen siendo obligatorios la cobertura completa de la lesión en T2W/ADC/HBV, una
transformación válida y suficientes vóxeles dentro de la lesión. Por ello
`picai__10605__1000619` permanece excluido: solo el 58,4% de su lesión está dentro
del FOV ADC/HBV.

### Impacto confirmado tras el recálculo

- 18 casos anteriormente escalados pasan a ser elegibles.
- Cohorte PI-CAI elegible: 424/425.
- Desarrollo elegible: 339/340.
- Test elegible pero bloqueado: 85/85.
- No se modifican `splits.json`, los desenlaces ni el protocolo científico v1.

Los resultados intermedios QC v1.0 se eliminaron tras consolidar las métricas y decisiones finales, para reducir el número de archivos.

## DEV-2026-07-22-02 — Inicialización del registro rígido

- **Fase:** 3, registro multimodal.
- **Tipo:** corrección técnica antes de evaluar desenlaces o rendimiento.
- **Versión inválida:** `prostate_mri_habitats_phase3_registration_v1`.
- **Versión corregida:** `prostate_mri_habitats_phase3_registration_v1_1`.
- **Test clínico consultado:** no.
- **Resultados de modelos consultados:** no.

### Detección

La inspección externa del caso `picai__10012__1000012` encontró que la máscara
tumoral aparecía desplazada sobre ADC/HBV en las salidas comunes. La máscara y
T2W estaban correctamente remuestreadas; el desplazamiento procedía de una
transformación rígida incorrecta. La inicialización por centros geométricos movió
ADC/HBV unos 30,8 mm y empeoró la métrica Mattes de `-0,157` a `-0,017`.

Los trabajos Slurm `2495281` y `2495282` se cancelaron y sus salidas se retiraron
del directorio activo. No deben utilizarse.

### Corrección

La versión 1.1 conserva el registro rígido porque PI-CAI advierte que las
secuencias no están garantizadas como corregistradas, pero:

1. comienza desde la transformación física identidad centrada en la próstata;
2. compara el candidato con el `resample-to-match` por identidad;
3. acepta el candidato solo si mejora la métrica a resolución completa, sus
   parámetros son finitos y conserva al menos el 99% de la lesión en el FOV;
4. si alguna condición falla, usa automáticamente la identidad.

En la repetición de `picai__10012__1000012`, la transformación seleccionada fue
de aproximadamente 1,3 mm, mejoró la métrica a `-0,194` y mantuvo cobertura 1,0.
Los cinco casos con desplazamientos más extremos en la ejecución inválida
volvieron correctamente a identidad al no mejorar la métrica.

## DEV-2026-07-22-03 — Desactivación del registro rígido por MI

- **Fase:** 3, registro multimodal.
- **Tipo:** corrección técnica antes de evaluar desenlaces o rendimiento.
- **Versión diagnóstica:** `prostate_mri_habitats_phase3_registration_v1_1`.
- **Versión de producción:** `prostate_mri_habitats_phase3_registration_v1_2`.
- **Test clínico consultado:** no.
- **Resultados de modelos consultados:** no.

### Detección

La ejecución completa v1.1 produjo 440/440 resultados técnicamente válidos, pero
el QC robusto señaló 20 transformaciones atípicas. La comparación ciega antes y
después confirmó que el problema era sistémico: en varios casos una mejora de
información mutua coexistía con un empeoramiento anatómico visible. Por ejemplo,
`picai__10539__1000549` mejoró la MI solo `0,0073` mientras desplazaba ADC/HBV
`25,6 mm`. También se auditaron 15 candidatos adicionales con traslación o
rotación mayor de `10 mm` o `10 grados`.

La igualdad de cabeceras, la cobertura de la lesión y la mejora de MI no prueban
por sí solas el corregistro anatómico. Aplicar automáticamente esas
transformaciones pondría en riesgo la correspondencia voxel a voxel usada para
descubrir hábitats.

### Corrección

La v1.2 usa la transformación física identidad y remuestrea ADC/HBV a la rejilla
T2W (`resample-to-match`) para PI-CAI y Prostate158. El registro rígido optimizado
queda desactivado en producción hasta disponer de una validación anatómica
independiente, por ejemplo landmarks, una segmentación móvil fiable o una métrica
multimodal previamente validada.

Los 35 casos de riesgo detectados sin desenlaces se congelan como muestra
suplementaria obligatoria, además de 15 controles deterministas. La copia de
imágenes v1.1 se eliminó para reducir el número de archivos; la trazabilidad se
conserva en este registro, las métricas resumidas y el código reproducible.


## DEV-2026-07-23-04 — Procedencia de las máscaras Prostate158

- **Fases:** 1–4.
- **Tipo:** corrección de procedencia antes de evaluar desenlaces o modelos.
- **Test clínico consultado:** no.
- **Resultados de modelos consultados:** no.

### Detección

El CSV del proyecto apuntaba principalmente a `t2_tumor_reader1.nii.gz` y no incluía una ruta de glándula para Prostate158. La configuración oficial del dataset usa `adc_tumor_reader1` como etiqueta del modelo de cáncer y proporciona la anatomía zonal en `t2_anatomy_reader1`.

Las delineaciones tumorales T2 y ADC no son equivalentes: en los 101 casos externos seleccionados su Dice mediano fue 0,421 y hubo casos sin solapamiento.

### Corrección

Prostate158 usa ahora de forma obligatoria:

1. `adc_tumor_reader1.nii.gz` como máscara de lesión;
2. la unión de las etiquetas positivas de `t2_anatomy_reader1.nii.gz` como próstata completa.

Las fases 1–4 se regeneraron sobrescribiendo los artefactos activos. El resultado es 101 casos, 125 componentes tumorales ADC, cobertura multimodal 1,0 y validación final `PASS`. La partición PI-CAI y el test bloqueado no cambiaron.

## DEV-2026-10-19-05 — Implementación de la fase 8 y comparadores añadidos

- **Fase:** 8, validación clínica en desarrollo.
- **Tipo:** concreción de decisiones no fijadas en v1 y adición exploratoria.
- **Test clínico consultado:** no; la fase 8 v1 solo lee casos de desarrollo.
- **Resultados de modelos consultados antes de fijar estas reglas:** no.

### Decisiones concretadas en `phase8_clinical_validation_v1.yaml`

1. **Lesión índice:** el protocolo v1 define el desenlace por paciente, pero no
   cómo agregar descriptores de varias lesiones. Se usa la lesión de mayor
   volumen en la rejilla común, regla ciega al desenlace.
2. **Conjunto primario:** casos cuya lesión índice es elegible para Panel B
   (235/339), para que la comparación primaria Panel B frente a radiómica de
   lesión completa use los mismos casos. Panel A y los comparadores sin Panel B
   se reportan también en los 339 casos.
3. **Radiómica de lesión completa:** PyRadiomics Original sobre las imágenes
   normalizadas de fase 4 (binWidth 0,25, force2D axial), clases firstorder,
   GLCM, GLRLM, GLSZM, GLDM y NGTDM por modalidad, y forma desde T2W.
4. **Umbral de Youden** calculado sobre las predicciones fuera de fold agrupadas.

### Adiciones exploratorias posteriores al protocolo

- `picai_labels` oficial publicó PI-RADS el 2026-07-13 (commit `ce4a472`). Se
  añaden `clinical_plus_pirads` y `pirads_plus_panel_b_habitats` como
  comparadores **exploratorios**, no confirmatorios.
- El centro (`center`) del marksheet se usa solo para reportar estratos.
- La copia local de `picai_labels` se verificó el 2026-10-19: contenido idéntico
  al upstream (`ce4a472`) salvo `README.md`; `case_ISUP`, PSA, PSAD, volumen y
  edad del manifiesto coinciden con el marksheet actual en los 425 casos primarios.

### Limitación conocida

La revisión visual de corregistro de agosto (`corregistro/registro_revision.db`,
419/440 casos) rechazó la identidad en ADC o HBV en 73 casos. Esta fase 8 v1 se
ejecuta todavía sobre la rejilla con identidad de la fase 3 v1.2 y debe
repetirse cuando se integre esa revisión.

## DEV-2026-10-20-06 — Exclusión por revisión visual de corregistro y fase 8b

- **Fases:** 6–8.
- **Tipo:** corrección técnica (corregistro) y análisis exploratorio adicional.
- **Test clínico consultado:** no.
- **Resultados de modelos consultados antes de fijar estas reglas:** sí, los
  de la fase 8 v1; por eso la fase 8b es exploratoria.

### Exclusión por corregistro (variante `prostate_mri_habitats_v1_3`)

La revisión visual de agosto (`corregistro/registro_revision.db`, 419/440
casos) rechazó la identidad física para ADC o HBV en 73 casos (52 PI-CAI de
desarrollo, 21 Prostate158). Esos casos se listan en
`artifacts/habitats/prostate_mri_habitats_v1/registration_review_exclusions.csv`
y se excluyen del ajuste de la fase 6 (`inputs.fit_exclusion_csv`) y del
análisis de la fase 8b. La fase 7 sigue mapeando todos los casos con los
centroides limpios. Por decisión del investigador, los 20 casos aún no
revisados se mantienen. El registro rígido alternativo no se reconstruyó.

Resultado técnico: Panel A mantiene k=3 con centroides casi idénticos
(prevalencias 40/38/22% frente a 41/38/20%; ARI bootstrap 0,922). Panel B
pasa de k=3 a k=2 (87/13%).

### Fase 8b

Modelos pequeños preespecificados en `phase8b_focused_models_v1.yaml` antes
de ejecutarlos: clínica + PI-RADS, ADC relativo (lesión/glándula restante,
sobre ADC sin normalizar) y composición de hábitats del Panel A (fracción H1,
fracción H3, entropía), con regresión logística L2 sin ajuste de
hiperparámetros y CV repetida 20 × 5.

## DEV-2026-10-21-07 — Fase 8c: contorno, zona y núcleo H1

- **Tipo:** análisis exploratorio adicional, motivado por la fase 8b y la literatura.
- **Test clínico consultado:** no.
- **Resultados consultados antes de fijar las reglas:** sí (fases 8 y 8b); por eso es exploratorio.

Se añadió: (1) robustez del fenotipo de hábitats frente al lector y la secuencia
del contorno en Prostate158, sin desenlaces; (2) asignación de zona de la lesión
índice con la máscara zonal automática de PI-CAI y modelos de hábitats por zona
ajustados sin desenlaces; (3) modelos preespecificados en
`phase8c_core_zone_v1.yaml` y `phase8c_core_zone_legacy_v1.yaml`, con ISUP ≥4
como endpoint primario, volumen y fracción del núcleo H1, zona y tamaño de la
lesión. Decisión preespecificada en ambas cohortes: sin valor incremental.
Detalle en `FASE_8C_NUCLEO_ZONA_CONTORNO.md`.
