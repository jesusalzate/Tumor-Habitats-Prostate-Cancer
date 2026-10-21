# Fase 5 — Paneles de intensidad y radiómica local

**Protocolo:** `prostate_mri_habitats_phase5_feature_panels_v1`  
**Entrada autoritativa:** salida HDF5 validada de la fase 4  
**Unidad de análisis:** vóxel dentro de cada lesión individual  
**Registro:** identidad física/resample-to-match congelado en fase 3  
**Uso de desenlaces:** ninguno

## Respuesta corta: ¿dónde entra la radiómica?

La fase 5 construye dos paneles deliberadamente separados:

| Panel | Columnas por vóxel | Contiene radiómica |
|---|---:|---|
| A | 3 | No |
| B | 27 | Sí: las 3 intensidades y 24 características radiómicas locales |

El Panel A es la línea basal formada por `T2W`, `ADC` y `HBV` ya
preprocesadas y normalizadas en la fase 4. El Panel B añade ocho mapas
radiómicos locales por modalidad, es decir, `8 × 3 = 24` columnas adicionales.
Mantener ambos permite comprobar posteriormente si la radiómica aporta valor
real frente a las intensidades solas.

## Flujo congelado

1. Leer las tres modalidades normalizadas y la unión de lesiones desde el
   único HDF5 de fase 4.
2. Recuperar las etiquetas individuales desde la máscara común congelada de
   fase 3, que comparte exactamente la geometría y la unión binaria de fase 4.
3. Emparejar cada componente con su `lesion_id` estable. Si dos lesiones nativas
   quedan conectadas tras el resampling, particionar determinísticamente los
   vóxeles por el centroide físico nativo más cercano, sin solaparlos.
4. Exigir que la unión reconstruida sea exactamente igual a la máscara binaria
   guardada en fase 4.
5. Extraer las intensidades por vóxel para el Panel A.
6. Para las lesiones elegibles, calcular la radiómica local 2D con
   PyRadiomics sobre un kernel axial de `5 × 5` vóxeles para el Panel B.
7. Guardar índices, coordenadas físicas y matrices por lesión dentro de un
   único HDF5.
8. Validar de forma independiente estructura, finitud, elegibilidad, identidad
   de lesiones, ausencia de test bloqueado y ausencia de campos clínicos.

## Características radiómicas del Panel B

Para cada una de `T2W`, `ADC` y `HBV` se calculan:

- First-order: `Mean`, `Entropy`.
- GLCM: `Contrast`, `JointEntropy`.
- GLRLM: `GrayLevelNonUniformityNormalized`, `RunEntropy`.
- NGTDM: `Coarseness`, `Complexity`.

Parámetros principales:

- imagen `Original`; sin Wavelet, LoG ni transformaciones de intensidad;
- `force2D=true`, `force2Ddimension=0`;
- radio 2 vóxeles, equivalente a kernel axial `5 × 5`;
- `maskedKernel=true`;
- `binWidth=0.25`, sobre las intensidades robustamente normalizadas de fase 4;
- sin normalización, corrección de sesgo ni resampling adicionales.

La selección por estabilidad (`ICC ≥ 0.75`), eliminación de redundancia
(`|rho de Spearman| > 0.90`) y PCA se aplicarán más adelante y se ajustarán
solo dentro del conjunto de entrenamiento de cada fold. No se ajusta ninguna
de estas operaciones durante la extracción.

## Elegibilidad

- Panel A: al menos 20 vóxeles en la rejilla común.
- Panel B: al menos 64 vóxeles y al menos 16 vóxeles con kernel `5 × 5`
  completamente interior.
- Una lesión no elegible para Panel B se conserva en Panel A si cumple su
  umbral; no se rellena con radiómica artificial.

## Prevención de fuga clínica

La fase no recibe variables clínicas en sus matrices y no escribe `ISUP`,
agresividad ni `csPCa`. En las máscaras históricas la etiqueta original se usa
solo de forma transitoria para preservar la identidad de componentes y se
elimina antes de crear las salidas. La validación inspecciona nombres de
columnas, atributos y datasets para impedir que esos campos lleguen al
contenedor.

## Salida compacta

Directorio activo:

`artifacts/habitats/prostate_mri_habitats_v1/phase5_feature_panels/`

Solo se conservan cuatro productos científicos:

- `feature_panels.h5`: contenedor único por caso y lesión;
- `lesion_panel_metrics.csv`: una fila de QC por lesión;
- `validation_summary.json`: resumen autoritativo;
- `feature_panel_qc.pdf`: 12 páginas de revisión visual.

El job utiliza además `slurm.out` y `slurm.err` con modo truncate. Las
reejecuciones requieren `--overwrite` y reemplazan estos archivos; no crean
versiones ni un archivo por paciente.

## Ejecución

```bash
sbatch scripts/slurm/07_build_phase5_feature_panels.sh
```

Prueba de un caso ya realizada:

- caso `picai__10012__1000012`;
- 354 vóxeles;
- Panel A: `354 × 3`;
- Panel B: `354 × 27`;
- fracción finita de las 24 columnas radiómicas: `1.0`;
- reconstrucción de componentes y unión con fase 4: correcta.


## Resultado de producción

Job Slurm `2496034`, completado y validado:

- 440 casos: 339 de desarrollo y 101 de validación técnica externa;
- 491 lesiones con `lesion_id` preservado;
- 483 lesiones elegibles para Panel A, con 534.124 filas voxel;
- 332 lesiones elegibles para Panel B, con 514.277 filas voxel;
- 3 y 27 características por fila para Panel A y Panel B, respectivamente;
- fracción finita radiómica mínima: 0,999025, superior al umbral 0,99;
- 489 lesiones emparejadas por componente y centroide;
- 2 lesiones del caso `picai__10889__1000905` separadas mediante la regla
  congelada de centroide más cercano;
- test bloqueado no procesado y campos de desenlace ausentes;
- estado final: `PASS` con validación autoritativa independiente.

La carpeta completa ocupa aproximadamente 71 MB y contiene seis archivos:
cuatro productos científicos y los dos logs Slurm. El HDF5 único ocupa
aproximadamente 66,7 MB.

Checksum SHA-256 de la configuración congelada:

`e853c4413cee9fc27bfb4cd1f7c444dc402658bfe4023aef64d540c5fdaf4da4`
