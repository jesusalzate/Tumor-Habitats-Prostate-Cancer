# Fase 2 — QC de imagen y máscara

**Estado automatizado:** `PASS`  
**Estado global:** `PASS`; revisión técnica ciega completada  
**Fecha:** 23 de julio de 2026  
**Protocolo QC:** `prostate_mri_habitats_phase2_qc_v1_1`

## Alcance

Se calcularon métricas de geometría, orientación, campo de visión, intensidad y
relación lesión–próstata para los 526 casos seleccionados y sus tres modalidades.
No se utilizaron ISUP, agresividad ni otros desenlaces. En Prostate158, el recálculo final usa `adc_tumor_reader1` como lesión y `t2_anatomy_reader1` como anatomía prostática. Las cercas de intensidad
se ajustaron exclusivamente con los 340 pacientes de desarrollo y se aplicaron
sin reajuste al test bloqueado.

La ROI de análisis es la lesión. Por tanto, la fracción de lesión dentro de la
máscara prostática —también con tolerancia de 3 mm— se conserva como métrica
descriptiva, pero **no determina elegibilidad, revisión ni exclusión**. Puede
reflejar una segmentación glandular imperfecta, una lesión capsular o extensión
extraprostática. Sí son obligatorios una máscara de lesión válida, suficientes
vóxeles y cobertura de la lesión en T2W, ADC y HBV, además del QC del registro
local.

## Resultados automatizados v1.1

| Cohorte/partición | Pasa automáticamente | Revisión técnica | Fallo previo a registro | Total |
|---|---:|---:|---:|---:|
| PI-CAI desarrollo | 327 | 12 | 1 | 340 |
| PI-CAI test bloqueado | 80 | 5 | 0 | 85 |
| Prostate158 técnico | 101 | 0 | 0 | 101 |
| **Total** | **508** | **17** | **1** | **526** |

Los 17 casos marcados para revisión técnica se aceptaron con medidas explícitas
de remuestreo, QC posterior al registro o normalización. El único fallo duro es
`picai__10605__1000619`: solo el 58,4% de la lesión está dentro del FOV de
ADC/HBV. Debe permanecer fuera del pipeline multimodal salvo que se recupere una
adquisición con cobertura suficiente.

Elegibilidad resultante:

- PI-CAI desarrollo: **339/340**;
- PI-CAI test: **85/85 elegibles**, pero todavía bloqueados para análisis;
- Prostate158 técnico externo: **101/101**;
- exclusión técnica: **1 caso**.

## Señales de revisión y enrutamiento

Los motivos pueden coexistir en un caso:

- 12 diferencias de geometría nativa lesión–T2W, aceptadas con remuestreo físico
  explícito y QC posterior;
- 4 coberturas parciales de glándula en difusión, aceptadas porque la lesión sí
  queda cubierta y se exige QC posterior al registro;
- 1 outlier ADC, aceptado con normalización congelada y QC posterior;
- 1 pérdida de cobertura ADC/HBV, confirmada y excluida.

Además:

- 17 casos requieren registrar ADC y HBV por separado porque no comparten la
  geometría nativa;
- 97 máscaras zonales deben remuestrearse sobre T2W antes de inferir localización;
- Prostate158 ya presenta T2W/ADC/HBV/máscara en geometría común nativa; se debe
  verificar, pero no reoptimizar el pipeline para esta cohorte.

La próstata continúa siendo útil como soporte del registro, normalización y
descriptores anatómicos. Una máscara glandular incompleta puede afectar esas
operaciones y se registra como advertencia, pero no invalida por sí sola la ROI
tumoral si la lesión está cubierta por las tres modalidades.

## Integridad de imágenes

- 526/526 casos y 1.578/1.578 imágenes se leyeron correctamente.
- No se detectaron `NaN`, infinitos, ROI vacías ni rangos robustos nulos.
- Todas las imágenes tienen orientación LPS y matrices de dirección
  ortonormales dentro de la tolerancia congelada.
- Se generaron 526/526 overlays pre-registro sin errores.

La equivalencia de cabeceras MHA/NIfTI permite `1e-4 mm` solo para absorber
redondeo de serialización. Tras el registro y remuestreo, la rejilla común deberá
coincidir exactamente en size, spacing, origin y direction.

## Reglas congeladas

Las reglas corregidas están en `configs/habitats/phase2_qc_v1_1.yaml`, con
checksum:

```text
b351f42f2069f894e1b89d98919ec39198115466f2f44c9688b2d5ad4ccb69db
```

Umbrales y decisiones principales:

- cobertura mínima de la lesión por modalidad: 0,99;
- contención lesión–glándula: métrica informativa, sin umbral de exclusión;
- revisión si la cobertura de glándula por difusión es menor de 0,99;
- integridad finita requerida: 100%;
- rango robusto de intensidad estrictamente positivo;
- outliers de intensidad: mediana ± 6 escalas MAD sobre `log1p`, ajustadas por
  modalidad únicamente en desarrollo.

Las cercas PI-CAI no se aplican a Prostate158 porque representa otro dominio de
intensidad; allí solo se evalúan integridad y geometría.

## Revisión visual ciega

La cola v1.1 contiene los 18 casos señalados —17 revisiones y un fallo— y una
muestra de control determinista de 25 casos que pasaron, cinco por cada estrato
cohorte/variante/partición:

- 25 controles aceptados;
- 12 discrepancias de geometría aceptadas con remuestreo explícito;
- 4 casos con FOV glandular parcial aceptados con QC posterior al registro;
- 1 outlier ADC aceptado con normalización congelada;
- 1 caso excluido por pérdida confirmada de cobertura ADC/HBV.

Las 43 revisiones están completas y no quedan casos pendientes de segundo lector
por contención glandular.

## Trazabilidad de la corrección

La regla v1.0 escalaba lesiones con menos del 75% de contención dentro de la
glándula ampliada 3 mm. Se corrigió antes de consultar resultados clínicos o de
modelos. Los artefactos intermedios v1.0 se eliminaron para reducir el número de archivos; el cambio se documentó en
[`REGISTRO_DESVIACIONES_PROTOCOLO.md`](REGISTRO_DESVIACIONES_PROTOCOLO.md).
Esa corrección no modificó el manifiesto, los desenlaces ni `splits.json`; la corrección posterior de procedencia Prostate158 se documenta como DEV-2026-07-23-04.

## Artefactos principales

- `phase2_qc/case_qc_metrics.csv`: métricas geométricas y de máscara por caso.
- `phase2_qc/image_qc_metrics.csv`: métricas por modalidad.
- `phase2_qc/phase2_qc_thresholds.json`: reglas resueltas y cercas ajustadas.
- `phase2_qc/case_qc_flags.csv`: estado y enrutamiento v1.1 por caso.
- `phase2_qc/image_qc_flags.csv`: flags de intensidad por imagen.
- `phase2_qc/visual_review_queue.csv`: índice de los 526 overlays.
- `phase2_qc/blinded_visual_review_queue.csv`: 43 decisiones técnicas ciegas.
- `phase2_qc/blinded_visual_review.md`: informe de overlays revisados.
- `phase2_qc/phase2_validation.json`: validación final `PASS`.

La fase 3 se completó con los **339 PI-CAI de desarrollo** y los **101 Prostate158 técnicos**. Los 85 PI-CAI del test siguen bloqueados.
