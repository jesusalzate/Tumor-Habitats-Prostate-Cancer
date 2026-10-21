# Fase 1 — Manifiesto de cohorte y lesiones

**Estado:** completada y validada  
**Fecha:** 23 de julio de 2026  
**Protocolo:** `prostate_mri_habitats_v1`  
**Última ejecución canónica:** Slurm `2495874`, estado `COMPLETED`, validación `PASS`

## 1. Objetivo

Crear una fuente de verdad reproducible para la identidad de pacientes, estudios y
lesiones antes de transformar imágenes. Esta fase no entrena modelos ni consulta
el rendimiento del conjunto de test.

## 2. Corrección de procedencia de las delineaciones

La procedencia se deriva de `csPCa_lesion_delineation_path`, no de los campos
históricos `human_delineation` y `AI_delineation`:

- `human_expert/resampled`: 220 casos PI-CAI con delineación humana legacy y
  etiquetas ISUP 2–5;
- `human_expert/Pooch25`: 205 casos PI-CAI con delineación humana binaria;
- `prostate158`: cohorte técnica externa; lesión `adc_tumor_reader1` y anatomía prostática `t2_anatomy_reader1`.

Por tanto, los 205 casos Pooch25 son humanos incluso cuando el CSV conserva
`human_delineation=0` y `AI_delineation=1`. En Pooch25 se separan componentes
conexos 3D, pero no se inventa un ISUP por lesión a partir del ISUP del caso.

También se normalizaron las carpetas numéricas de Prostate158 a tres dígitos
(`1` → `001`), de acuerdo con la estructura real del almacenamiento.

## 3. Cohortes congeladas

| Rol | Casos | Uso |
|---|---:|---|
| PI-CAI primario | 425 | descubrimiento, validación interna y test bloqueado |
| Prostate158 técnico externo | 101 | transferencia técnica y robustez espacial |
| Fuera de alcance de este protocolo | 1.132 | conservados en el manifiesto, no procesados |
| Total de filas de metadatos | 1.658 | trazabilidad completa |

Los 425 casos primarios son csPCa positivos con delineación humana y bpMRI
T2W/ADC/HBV disponible. Prostate158 no se empleará para validar grado mientras no
se recuperen resultados clínicos adecuados.

## 4. Partición por paciente

La partición se realizó únicamente sobre la cohorte primaria, agrupando por
paciente, estratificando por `ISUP 2` frente a `ISUP >= 3` y usando semilla 42.

| Partición | ISUP 2 | ISUP ≥ 3 | Total |
|---|---:|---:|---:|
| Desarrollo | 187 | 153 | 340 |
| Test bloqueado | 47 | 38 | 85 |
| Total | 234 | 191 | 425 |

Desarrollo se distribuyó en cinco folds de 68 pacientes. La validación automática
confirma que no existe solapamiento de pacientes entre desarrollo y test y que
las asignaciones del CSV coinciden exactamente con `splits.json`.

El test queda bloqueado: no debe usarse para seleccionar registro, panel de
características, número de hábitats, hiperparámetros ni umbrales de QC.

## 5. Enumeración de lesiones

Las lesiones se definieron mediante componentes conexos 3D con conectividad 26.
En las máscaras legacy se separó primero cada etiqueta ISUP 2–5; Pooch25 y
Prostate158 se trataron como máscaras binarias.

| Cohorte/variante | Casos | Lesiones | Elegibles voxel-wise* | Elegibles para textura* |
|---|---:|---:|---:|---:|
| PI-CAI legacy | 220 | 232 | 232 | 232 |
| PI-CAI Pooch25 | 205 | 227 | 227 | 224 |
| **PI-CAI primario** | **425** | **459** | **459** | **456** |
| Prostate158 técnico | 101 | 125 | 122 | 120 |
| **Total** | **526** | **584** | **581** | **576** |

\* Son indicadores preliminares calculados en la rejilla nativa. La elegibilidad
definitiva debe recalcularse después del registro y remuestreo a la rejilla común.

## 6. Controles superados

- 526/526 rutas T2W, ADC, HBV y máscara existen: 2.104 archivos requeridos.
- 526/526 máscaras se leen correctamente y son no vacías.
- 0 exclusiones por archivo ausente, máscara ilegible o máscara vacía.
- `case_id` y `lesion_key` son únicos.
- Todas las lesiones pertenecen a un caso seleccionado y todos los casos tienen
  al menos un componente.
- Las máscaras legacy no contienen etiquetas positivas fuera de 2–5.
- Pooch25 tiene `annotation_source=human` y `lesion_ISUP` vacío.
- Los conteos caso-lesión del QC coinciden con el manifiesto de lesiones.
- Los hashes del protocolo, casos, splits y lesiones coinciden con sus resúmenes.

El resultado completo de estas comprobaciones está en
`artifacts/habitats/prostate_mri_habitats_v1/phase1_validation.json`.

## 7. Artefactos de salida

| Archivo | Contenido |
|---|---|
| `case_manifest.csv` | identidad, cohorte, procedencia, rutas y partición por caso |
| `splits.json` | asignación congelada por paciente y fold |
| `lesion_manifest.csv` | un registro por componente-lesión, volumen, centroide y bounding box |
| `case_mask_qc.csv` | geometría, etiquetas observadas y hash de cada máscara |
| `metadata_exclusions.csv` | exclusiones en la selección por metadatos |
| `mask_exclusions.csv` | exclusiones durante lectura/enumeración de máscaras |
| `manifest_summary.json` | conteos y hashes del manifiesto de casos |
| `lesion_summary.json` | conteos y elegibilidad por cohorte |
| `phase1_validation.json` | resultado de todas las invariantes de fase 1 |

Hashes congelados:

```text
protocol_v1.yaml   5e0537731262d87b9806258ded42d9041571561dd3516e76bd92c6f368c110e7
case_manifest.csv  cea4be0077dbf7208202805064a7eef8eee576ca07cbcd09c365052944a1120b
splits.json         3ad89a62fbeb53b69124a85a017d551d76262542d048ff71ba3581dc58bce3bb
lesion_manifest.csv 5cfc8e2db0c94cf8723107d1f1e500d8ac3dfe96933312dbce388c2f68b45593
```

## 8. Reproducción

Desde la raíz del repositorio:

```bash
sbatch scripts/slurm/prepare_habitat_manifest.sh
```

El batch utiliza Python 3.11 y el entorno de radiómica del proyecto, enumera las
lesiones y ejecuta `validate_phase1_manifest.py`. El manifiesto de casos no se
sobrescribe automáticamente si ya existe, para proteger la partición congelada.

## 9. Resultado aguas abajo

Las fases 2–4 se completaron con los 339 casos PI-CAI de desarrollo y los 101 casos Prostate158, sin abrir el test. Los tres Pooch25 no elegibles para textura siguen disponibles para el baseline de intensidad; su elegibilidad definitiva se conserva por panel tras el remuestreo común.
