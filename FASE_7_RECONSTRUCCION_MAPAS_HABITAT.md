# Fase 7: reconstrucción y caracterización de mapas de hábitat

## Objetivo

La fase 7 aplica los modelos congelados de la fase 6 a cada vóxel elegible de cada lesión. No vuelve a ajustar el escalado, PCA ni K-means y no utiliza variables clínicas o de desenlace.

El protocolo ejecutado está congelado en `configs/habitats/phase7_habitat_maps_v1.yaml`.

## Mapas generados

Para cada lesión y panel se conservan dos representaciones:

1. **Mapa primario (`raw`)**: asignación por centroide más cercano, con etiquetas 1–3. Conserva todos los vóxeles elegibles y es la representación que debe emplearse en el análisis principal.
2. **Mapa secundario (`clean`)**: análisis de sensibilidad que elimina componentes 26-conectados menores de 0.05 ml. Los vóxeles eliminados reciben etiqueta 0 y no se reasignan.

La incertidumbre por vóxel se define como `2*d1/(d1+d2)`, donde `d1` y `d2` son las distancias al primer y segundo centroide más cercanos. Su rango es [0, 1]: valores altos indican distancias similares a los dos centroides más cercanos y, por tanto, mayor ambigüedad. No es una probabilidad calibrada.

Además de las fracciones y volúmenes por hábitat, se calculan descriptores espaciales compactos: componentes conexos, superficie, compacidad, centroides, distancias entre centroides y áreas de contacto entre hábitats.

## Resultado de la ejecución v1

- Estado de validación: **PASS**.
- 440 casos y 491 lesiones.
- 815 mapas: 483 del panel A y 332 del panel B.
- 1,048,401 asignaciones de vóxel verificadas.
- Conservación completa de coordenadas, etiquetas, fracciones y volúmenes en el mapa primario.
- Media de incertidumbre: 0.688 en A y 0.568 en B.
- Eliminación media en el mapa secundario: 9.26% en A y 2.71% en B.
- Informe visual: 12 páginas.

El filtrado secundario es especialmente agresivo en una parte del panel A: elimina toda la lesión en 7 mapas y más del 50% en 9. Por tanto, no debe sustituir al mapa primario. En el panel B no eliminó por completo ninguna lesión.

También existe heterogeneidad entre cohortes, por lo que las prevalencias de hábitat deben describirse estratificadas y no interpretarse todavía como fenotipos biológicos validados:

| Panel/cohorte | H1 | H2 | H3 |
|---|---:|---:|---:|
| A, total | 35.4% | 41.5% | 23.1% |
| A, PICAI | 41.2% | 38.6% | 20.2% |
| A, Prostate158 | 17.5% | 50.2% | 32.3% |
| B, total | 4.1% | 84.0% | 11.9% |
| B, PICAI | 5.1% | 85.5% | 9.4% |
| B, Prostate158 | 1.3% | 80.1% | 18.6% |

## Archivos

La salida se mantiene deliberadamente compacta:

- `habitat_maps.h5`: mapas, coordenadas, incertidumbre y metadatos.
- `lesion_habitat_descriptors.csv`: una fila por lesión y panel.
- `habitat_map_qc.pdf`: control visual.
- `validation_summary.json`: resultado auditable de las pruebas.
- `slurm.out` y `slurm.err`: un único par de registros sobrescribible.

No se crean NIfTI individuales durante la ejecución masiva para evitar miles de archivos. Se exportan sólo los casos que se quieran inspeccionar.

## Ejecución de la fase 7 congelada

Desde la raíz del repositorio:

```bash
sbatch scripts/slurm/09_reconstruct_phase7_habitat_maps.sh
```

El script utiliza `--overwrite` y Slurm con `--open-mode=truncate`; una nueva ejecución sustituye la salida anterior en vez de generar versiones adicionales.

Validación manual:

```bash
module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate
python scripts/habitats/validate_phase7_habitat_maps.py \
  --config configs/habitats/phase7_habitat_maps_v1.yaml \
  --output-dir artifacts/habitats/prostate_mri_habitats_v1/phase7_habitat_maps
```

## Exportar un mapa para inspección

Ejemplo para el caso que se revisó durante el registro:

```bash
module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate
python scripts/habitats/export_phase7_map.py \
  --case-id picai__10012__1000012 \
  --lesion-id L001 \
  --panel panel_b \
  --map-kind raw \
  --output /tmp/picai_10012_L001_panel_b_raw.nii.gz \
  --overwrite
```

El NIfTI exportado queda en la rejilla común de T2W. Los valores son 0 fuera de la lesión y 1–3 para los hábitats. Para inspección principal se recomienda `--map-kind raw`; `clean` es sólo una sensibilidad.

## Decisión para la fase siguiente

Los mapas ya permiten analizar asociación con variables clínicas, estabilidad por cohorte y reproducibilidad espacial. Antes de atribuir significado biológico a H1/H2/H3 se debe:

1. describir los hábitats mediante las características originales;
2. comprobar estabilidad separada en PICAI y Prostate158;
3. evitar seleccionar umbrales o nombres usando el desenlace;
4. validar externamente cualquier asociación clínica.
