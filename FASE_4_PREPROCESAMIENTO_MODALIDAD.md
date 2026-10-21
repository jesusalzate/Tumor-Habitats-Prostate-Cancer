# Fase 4 — Preprocesamiento específico por modalidad

**Estado:** `PASS`  
**Fecha:** 23 de julio de 2026  
**Protocolo:** `prostate_mri_habitats_phase4_preprocessing_v1`  
**Ejecución canónica:** Slurm `2495874`, `COMPLETED` con código `0:0`

## Alcance

Se preprocesaron las salidas de fase 3 de 339 casos PI-CAI de desarrollo y
101 casos Prostate158 de transferencia técnica. Los 85 casos PI-CAI del test
bloqueado no se procesaron y no contribuyeron a ninguna estadística.

La correspondencia multimodal permanece definida por identidad física y
`resample-to-match`; esta fase no estima ni aplica transformaciones espaciales
adicionales.

## Procedencia de las máscaras

- PI-CAI conserva las delineaciones humanas `legacy_resampled` y `Pooch25`.
- Prostate158 usa `adc_tumor_reader1.nii.gz` como delineación tumoral en
  101/101 casos.
- Prostate158 usa la unión de las etiquetas positivas de
  `t2_anatomy_reader1.nii.gz` como glándula completa en 101/101 casos.

La [configuración oficial de Prostate158](https://github.com/kbressem/prostate158/blob/main/tumor.yaml) también emplea `adc_tumor_reader1` como etiqueta del modelo de cáncer. Las máscaras tumorales
T2 y ADC no son intercambiables: en los 101 casos seleccionados su Dice mediano
es 0,421. La corrección de procedencia se realizó antes de analizar desenlaces o
modelos y obligó a regenerar las fases dependientes.

## Operaciones congeladas

La ROI usada para estimar la normalización es:

```text
whole_gland_mask AND multimodal_valid_mask
```

La validez espacial la determina una máscara explícita, no que el valor
normalizado sea distinto de cero.

- **T2W:** N4 enmascarado por próstata, reducción 4, iteraciones
  `50/50/30/20`, clipping 0,5–99,5 y z-score robusto.
- **ADC:** sin N4, control numérico no excluyente, clipping 0,5–99,5 y z-score
  robusto; no se infieren ni convierten unidades.
- **HBV:** sin N4, clipping 0,5–99,5 y z-score robusto.
- **Escala robusta:** `1,4826 × MAD`, con `IQR/1,349` como fallback.
- **Fuera del FOV multimodal válido:** valor cero.
- Sin denoising, ComBat ni estadísticas poblacionales ajustadas.

## Resultado de validación

- 440/440 casos y 2.640 datasets internos presentes.
- 1.384.579.332 vóxeles normalizados comprobados.
- Geometría preservada en 440/440 casos.
- Cobertura válida de lesión igual a 1,0 en 440/440 casos.
- Mediana normalizada igual a cero y escala robusta igual a uno para T2W, ADC
  y HBV en todos los casos.
- Todos los arrays son finitos y todos los valores fuera de la máscara válida
  son cero.
- N4 aplicado a T2W en 440/440 casos.
- Cero advertencias de plausibilidad numérica ADC.
- El fallback IQR no fue necesario: las tres modalidades utilizaron MAD en
  440/440 casos.
- Informe QC de diez páginas: siete casos PI-CAI y tres Prostate158.

El b-value HBV no está disponible en el manifiesto actual para ninguno de los
440 casos. Se registra como ausente y no se infiere. Esta limitación deberá
resolverse antes de realizar análisis que dependan del b-value absoluto.

## Almacenamiento e inodos

Las seis salidas físicas del directorio son cuatro artefactos científicos y dos
logs Slurm fijos:

| Artefacto | Tamaño aproximado |
|---|---:|
| `normalized_modalities.h5` | 2,34 GiB |
| `preprocessing_metrics.csv` | 531 KiB |
| `preprocessing_qc.pdf` | 2,9 MiB |
| `validation_summary.json` | 1,8 KiB |
| `slurm.out` y `slurm.err` | 166 KiB |

El HDF5 único contiene 440 grupos y, por caso, seis datasets: T2W, ADC, HBV,
lesión, próstata y máscara multimodal válida. La ejecución completa de fase 4
tardó 708,8 s; el batch de fases 1–4 tardó 28 min 44 s y alcanzó
aproximadamente 6,1 GiB de RAM.

## Trazabilidad

```text
phase4 config SHA256  8b1ee2de72df1938ce7e6522c601b34092bdc051dfe10ee061c44c0ecc5720c1
phase3 metrics SHA256 da6d3828be415adf8784c6c9d2baa466492e94c705c6c799f87a0a5cb6d09f77
HDF5 SHA256           4c7ec766954df83d19675bea29c5a1670d7c3b60c9999b0cd20f3df63c110a10
metrics CSV SHA256    a8911b1fd1d62ea247eb06483e451ce98a122eb041167fd484e1517cd6baef49
QC PDF SHA256         d91ff698cf088b5af012e252b37d6008dfeced1cebe8fa71aa156637f3a490b7
```

La validación autoritativa y las 26 pruebas automatizadas pasan.

## Reproducción

Desde la raíz del repositorio:

```bash
sbatch scripts/slurm/06_preprocess_phase4.sh
```

El batch sobrescribe los artefactos activos de las fases dependientes y mantiene
nombres fijos; no crea directorios por versión ni un archivo normalizado por
paciente.

## Puerta hacia la fase 5

Las intensidades normalizadas están listas para construir el panel voxel-wise
`[T2W, ADC, HBV]`. Antes de ajustar clustering deben permanecer congelados el
test, el orden de los centroides, el muestreo por lesión/paciente y los criterios
de selección de `k`.
