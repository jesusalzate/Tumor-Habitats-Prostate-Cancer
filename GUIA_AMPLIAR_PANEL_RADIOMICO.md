# Guía para ampliar el panel radiómico y repetir las fases 5–7

## Principio de trabajo

La ejecución validada `prostate_mri_habitats_v1` debe conservarse como referencia. Para añadir variables, cree una variante explícita, por ejemplo `prostate_mri_habitats_expanded_v2`. Así se evita mezclar modelos, PCA, centroides y mapas procedentes de configuraciones distintas.

La fase 5 extrae radiómica voxel-wise con PyRadiomics. La fase 6 vuelve a calcular estabilidad ICC, redundancia, escalado, PCA, número de clusters y K-means. La fase 7 aplica exclusivamente ese modelo congelado. Añadir una variable a la fase 5 no garantiza que pase la selección de la fase 6.

El código admite características de las clases originales de PyRadiomics (`firstorder`, `glcm`, `gldm`, `glrlm`, `glszm` y `ngtdm`). Esta guía no activa Wavelet ni LoG: hacerlo cambia además el tipo de imagen y requiere un protocolo experimental separado.

## 1. Activar el entorno y consultar nombres válidos

```bash
module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate
cd /clinicfs/userhomes/jaalzate/Projects/Tumor-Habitats-Prostate-Cancer
```

Liste exactamente los nombres que reconoce la versión instalada:

```bash
python - <<'PY'
from radiomics import getFeatureClasses

for class_name, klass in sorted(getFeatureClasses().items()):
    print(f"\n[{class_name}]")
    print("\n".join(sorted(klass.getFeatureNames())))
PY
```

Los nombres de la configuración distinguen mayúsculas y minúsculas. No copie nombres desde una versión distinta de PyRadiomics sin comprobarlos.

## 2. Crear tres configuraciones de variante

```bash
cp configs/habitats/phase5_feature_panels_v1.yaml \
  configs/habitats/phase5_feature_panels_expanded_v2.yaml
cp configs/habitats/phase6_habitat_discovery_v1.yaml \
  configs/habitats/phase6_habitat_discovery_expanded_v2.yaml
cp configs/habitats/phase7_habitat_maps_v1.yaml \
  configs/habitats/phase7_habitat_maps_expanded_v2.yaml
```

Edite las copias, no los YAML v1 congelados.

En `phase5_feature_panels_expanded_v2.yaml`:

- cambie `protocol.id`;
- cambie `storage.output_directory` a `artifacts/habitats/prostate_mri_habitats_expanded_v2/phase5_feature_panels`;
- añada nombres bajo `panels.panel_b.feature_classes`.

Ejemplo de ampliación conservadora:

```yaml
radiomics:
  feature_classes:
    firstorder:
      - Mean
      - Entropy
    glcm:
      - Contrast
      - Correlation
    gldm:
      - DependenceEntropy
      - DependenceNonUniformityNormalized
    glszm:
      - ZoneEntropy
      - GrayLevelNonUniformityNormalized
```

Mantenga los parámetros de discretización, kernel, normalización y preprocesamiento si el objetivo es comparar únicamente el conjunto de características.

En `phase6_habitat_discovery_expanded_v2.yaml`:

- cambie `protocol.id`;
- apunte `inputs.phase5_config` y todos los archivos de entrada a la variante de fase 5;
- cambie `storage.output_directory` a `artifacts/habitats/prostate_mri_habitats_expanded_v2/phase6_habitat_discovery`.

En `phase7_habitat_maps_expanded_v2.yaml`:

- cambie `protocol.id`;
- apunte `inputs.phase5_container`, `inputs.phase5_summary`, `inputs.phase6_models` e `inputs.phase6_summary` a las salidas de la variante;
- cambie `storage.output_directory` a `artifacts/habitats/prostate_mri_habitats_expanded_v2/phase7_habitat_maps`.

No cambie `required_panel_map_counts` sólo para hacer que una validación pase. Si cambian las reglas de elegibilidad, documente la causa y derive de nuevo los recuentos esperados.

Actualice los checksum después de terminar la edición:

```bash
sha256sum configs/habitats/phase5_feature_panels_expanded_v2.yaml \
  > configs/habitats/phase5_feature_panels_expanded_v2.sha256
sha256sum configs/habitats/phase6_habitat_discovery_expanded_v2.yaml \
  > configs/habitats/phase6_habitat_discovery_expanded_v2.sha256
sha256sum configs/habitats/phase7_habitat_maps_expanded_v2.yaml \
  > configs/habitats/phase7_habitat_maps_expanded_v2.sha256
```

Compruebe sintaxis y rutas antes de enviar el trabajo:

```bash
python - <<'PY'
from pathlib import Path
import yaml

for path in sorted(Path("configs/habitats").glob("*_expanded_v2.yaml")):
    yaml.safe_load(path.read_text(encoding="utf-8"))
    print("OK", path)
PY
```

## 3. Prueba pequeña de fase 5

Primero ejecute pocos casos fuera del directorio definitivo:

```bash
python scripts/habitats/build_phase5_feature_panels.py \
  --config configs/habitats/phase5_feature_panels_expanded_v2.yaml \
  --output-dir /tmp/habitats_phase5_expanded_smoke \
  --max-cases 3 \
  --workers 1 \
  --overwrite
```

Revise el resumen y confirme que aparecen las características esperadas. Cuando termine, puede borrar sólo ese directorio temporal:

```bash
rm -rf /tmp/habitats_phase5_expanded_smoke
```

## 4. Ejecución completa y encadenada en Slurm

Este comando escribe únicamente un `slurm.out` y un `slurm.err`, truncados en cada nueva ejecución. Los resultados de cada fase también se sobrescriben.

```bash
VARIANT=prostate_mri_habitats_expanded_v2
BASE=artifacts/habitats/${VARIANT}
mkdir -p "${BASE}"

sbatch \
  --output="${BASE}/slurm.out" \
  --error="${BASE}/slurm.err" \
  --open-mode=truncate \
  --export=ALL,START_PHASE=5,PHASE5_CONFIG=configs/habitats/phase5_feature_panels_expanded_v2.yaml,PHASE5_OUTPUT=${BASE}/phase5_feature_panels,PHASE6_CONFIG=configs/habitats/phase6_habitat_discovery_expanded_v2.yaml,PHASE6_OUTPUT=${BASE}/phase6_habitat_discovery,PHASE7_CONFIG=configs/habitats/phase7_habitat_maps_expanded_v2.yaml,PHASE7_OUTPUT=${BASE}/phase7_habitat_maps \
  scripts/slurm/10_run_habitat_variant.sh
```

Guarde el identificador que devuelve `sbatch` y supervise el trabajo:

```bash
squeue -j JOB_ID
tail -30 artifacts/habitats/prostate_mri_habitats_expanded_v2/slurm.out
tail -30 artifacts/habitats/prostate_mri_habitats_expanded_v2/slurm.err
```

Si la fase 5 ya terminó y sólo quiere repetir desde la 6, use el mismo comando con `START_PHASE=6`. Para reconstruir únicamente mapas con fases 5 y 6 ya validadas, use `START_PHASE=7`.

## 5. Validaciones manuales

```bash
python scripts/habitats/validate_phase5_feature_panels.py \
  --config configs/habitats/phase5_feature_panels_expanded_v2.yaml \
  --output-dir artifacts/habitats/prostate_mri_habitats_expanded_v2/phase5_feature_panels

python scripts/habitats/validate_phase6_habitats.py \
  --config configs/habitats/phase6_habitat_discovery_expanded_v2.yaml \
  --output-dir artifacts/habitats/prostate_mri_habitats_expanded_v2/phase6_habitat_discovery

python scripts/habitats/validate_phase7_habitat_maps.py \
  --config configs/habitats/phase7_habitat_maps_expanded_v2.yaml \
  --output-dir artifacts/habitats/prostate_mri_habitats_expanded_v2/phase7_habitat_maps
```

No continúe a una fase posterior si el resumen de validación anterior no indica `PASS`.

## 6. Qué comparar contra v1

Antes de adoptar el panel ampliado, compare:

- porcentaje de características que superan ICC;
- variables eliminadas por redundancia;
- varianza explicada y número de componentes PCA;
- estabilidad por `k`, semilla y bootstrap;
- estabilidad separada por cohorte;
- prevalencia y ausencia de cada hábitat;
- incertidumbre y fragmentación espacial de los mapas;
- número de lesiones elegibles en A y B.

El criterio no debe ser que el panel más grande produzca clusters más vistosos. Debe mejorar estabilidad, interpretabilidad o validez externa sin utilizar el desenlace para construir los hábitats.

## 7. Control del número de archivos

La salida masiva permanece en HDF5/CSV/JSON/PDF. No exporte todos los mapas a NIfTI. Exporte sólo casos concretos con `scripts/habitats/export_phase7_map.py` y use `/tmp` para revisiones transitorias. Mantenga una sola variante experimental activa además de v1.
