# Guía de métodos de registro T2W ↔ difusión (ADC/HBV) en próstata

**Fecha:** 27 de octubre de 2026  
**Para:** las dos personas que harán las pruebas de registro (A y B)  
**Material:** `registration_testset.zip`, con 46 casos, 23 por persona

## 1. El problema

Los hábitats asignan cada vóxel de la lesión según su señal en T2W, ADC y HBV. Si
la difusión no está alineada con la T2W, sobre la que se dibujó el contorno, el
vóxel mezcla tejido de sitios distintos. Entonces el hábitat refleja el
desalineamiento y no la biología.

Ahora mismo el pipeline usa la **identidad física**: confía en las coordenadas del
escáner y remuestrea ADC y HBV a la rejilla de la T2W (1 × 1 × 3 mm). Se probó un
registro rígido por información mutua, pero empeoraba más casos de los que
arreglaba y se dejó como alternativa. En la revisión visual se rechazaron 73 casos
(52 de PI-CAI y 21 de Prostate158) porque la lesión no coincidía en las tres
modalidades.

Hay varias causas. Cada una pide un tipo de corrección distinto:

| Causa | Cómo se ve | Corrección natural |
|---|---|---|
| Movimiento del paciente entre secuencias | Toda la glándula desplazada unos milímetros | Rígida (6 parámetros) |
| Cambios de llenado de vejiga o recto | Desplazamiento y ligera rotación o compresión | Rígida o afín, con máscara de glándula |
| Distorsión de susceptibilidad del EPI (gas rectal) | Estiramiento local, sobre todo en la dirección de codificación de fase (normalmente anteroposterior) y cerca del recto | Deformable restringida a un eje |
| Movimiento durante la difusión (entre cortes) | Cortes desplazados unos respecto a otros | Corrección corte a corte (2D) |
| Distinto grosor de corte o angulación | Volumen parcial; no se arregla con registro | Solo se documenta |

PI-CAI no incluye b0 ni adquisiciones con la fase invertida. Por eso no se puede
corregir la distorsión con métodos tipo *topup*; solo cabe estimarla por registro.

## 2. Material del zip

```text
registration_testset/
  README.md                 instrucciones rápidas
  GUIA_METODOS_REGISTRO.*   este documento
  cases_manifest.csv        casos, persona, cohorte, decisión de la revisión visual y desplazamiento estimado
  evaluate_alignment.py     puntuación común de alineamiento (antes y después)
  tester_A/<case_id>/       23 casos (20 mal registrados y 3 controles bien alineados)
  tester_B/<case_id>/       23 casos, misma composición
```

Cada caso contiene:

- `native/`: imágenes y máscaras tal como se distribuyen: `t2w`, `adc`, `hbv`,
  máscara de lesión, glándula completa y zonas (solo PI-CAI). En PI-CAI cada
  imagen tiene su propia rejilla. Prostate158 ya viene remuestreada a la rejilla de
  la T2W por los autores del conjunto de datos. Su máscara principal está dibujada
  sobre ADC (`lesion_mask_adc_reader1`) y además incluye un contorno sobre T2W
  (`lesion_mask_t2_reader1`).
- `current_common_grid/`: el estado actual (identidad física en la rejilla común),
  que es la línea base a mejorar. `lesion_mask_t2w_reference.nii.gz` es el
  contorno dibujado sobre T2W y sirve para puntuar.

**Reparto.** Los casos se ordenaron por gravedad (baja correspondencia lesión–difusión
y desplazamiento estimado) y se repartieron en orden A-B-B-A dentro de cada conjunto
de anotaciones: legacy (6 por persona), Pooch25 (8) y Prostate158 (6). Los dos
lotes tienen una dificultad comparable. Los 3 controles por persona están bien
alineados y sirven para comprobar que un método no estropea lo que ya está bien.
El zip no incluye grados ISUP ni ninguna otra variable de desenlace.

## 3. Reglas comunes

1. **Fija = T2W; móvil = difusión.** Se estima **una sola transformación** para ADC
   y HBV, porque salen de la misma adquisición. Se puede estimar con ADC, con HBV o
   con ambas como multicanal, pero se aplica la misma a las dos.
2. **La máscara de lesión no entra en el registro.** Ni como máscara de la métrica
   ni como punto de referencia, porque es lo que usamos para evaluar. La máscara de
   glándula sí se puede usar.
3. **Salida en la rejilla común.** Cada método guarda en
   `<case_id>/results/<nombre_metodo>/`:
   - `adc_registered.nii.gz` y `hbv_registered.nii.gz`, remuestreadas con
     interpolación lineal (o B-spline) sobre la rejilla de
     `current_common_grid/t2w_common.nii.gz`;
   - la transformación (`.tfm`, `.txt` de elastix o `.h5`/`.mat` de ANTs);
   - `params.txt` con la configuración exacta y el tiempo de cálculo.
4. **Parámetros fijos por método.** No se ajustan caso a caso. Si hace falta un
   parámetro distinto, es un método distinto con otro nombre.
5. **Un registro por persona:** una hoja con método, fecha, casos procesados,
   fallos y observaciones visuales.

## 4. Cómo se evalúa

**Puntuación automática** (`evaluate_alignment.py`). Dentro del contorno T2W, la
ADC debe ser más baja que en un anillo de 3 vóxeles alrededor y la HBV más alta.
El contraste es la diferencia de medianas anillo–lesión en unidades de dispersión
robusta de la glándula. La suma ADC + HBV es la puntuación conjunta: cuanto más
alta, mejor coincide la lesión de difusión con el contorno.

```bash
python evaluate_alignment.py --root tester_A --method elastix_rigid_mi
```

El script escribe un CSV con la línea base, el método y el cambio (`delta_joint`).

**Criterios para considerar que un método funciona:**

| Criterio | Objetivo |
|---|---|
| Mediana de `delta_joint` en los casos mal registrados | > 0, y mejora (> +0,25) en más casos de los que empeora (< −0,25) |
| Controles bien alineados | Ninguno empeora más de 0,25 |
| Revisión visual | Contorno T2W sobre ADC/HBV registradas: la lesión coincide. Comprobar también los bordes de la glándula y del recto |
| Plausibilidad | Rígida/afín: traslación < 10 mm, rotación < 5°. Deformable: determinante del jacobiano > 0 en todo el campo (sin plegamientos) |
| Coste | Tiempo por caso razonable para 1.500 casos en el clúster |

La puntuación automática es un apoyo, no la verdad. Una lesión puede verse mal en
difusión aunque esté bien alineada, y una deformación muy libre puede «inflar» la
lesión hacia el contorno. Por eso es obligatoria la revisión visual y se vigilan
los métodos deformables.

## 5. Catálogo de métodos

Están ordenados de menos a más libertad. Conviene probar en este orden: si un
método sencillo resuelve la mayoría de casos, es preferible a uno complejo.

### Nivel 1 — Rígido y afín (basados en intensidad)

- **Rígido de 6 parámetros con información mutua** (Mattes) entre T2W y ADC (o
  HBV), con máscara de glándula **dilatada 10–15 mm** en la imagen fija. Es lo que
  se probó, pero sin máscara o con la glándula ajustada. Variantes que hay que
  probar:
  - restringir la métrica a la glándula dilatada, para que no la dominen la grasa,
    los músculos o el borde del campo de visión;
  - estrategia multirresolución (3 niveles: suavizado 2–1–0 mm);
  - inicialización por centros de masa de la glándula.
- **Solo traslación** (3 parámetros): más robusto cuando el contraste es pobre.
  Muchos casos pueden ser simples desplazamientos.
- **Afín** (12 parámetros): solo si el rígido deja errores de escala o cizalla.
  Riesgo de deformaciones poco realistas.
- **Herramientas:** SimpleITK (`ImageRegistrationMethod`), elastix/SimpleElastix
  (`parameter maps` rígido y afín), ANTs (`antsRegistration` con métrica MI).

### Nivel 2 — Basados en estructura (cuando la intensidad no es comparable)

T2W y ADC tienen contrastes muy distintos y la información mutua a veces se
engancha a estructuras equivocadas. Alternativas:

- **Registro de máscaras de glándula.** Se segmenta la glándula en la T2W (ya
  disponible) y en la ADC o HBV, con un modelo de segmentación de próstata sobre
  difusión, por ejemplo nnU-Net. Después se registran las dos máscaras (o sus mapas
  de distancia) con métrica de cuadrados medios. Es robusto al contraste, pero solo
  alinea el contorno de la glándula, no su interior.
- **Descriptores MIND** (*modality independent neighbourhood descriptor*):
  transforman cada imagen en un descriptor de su estructura local, comparable entre
  modalidades. Hay implementación de los autores (deeds, MIND-SSC) y versiones en
  PyTorch fáciles de usar como métrica.
- **Correlación cruzada local (CC de ANTs) sobre mapas de gradiente**, o de la T2W
  frente a la HBV invertida.
- **Métricas combinadas:** MI sobre la intensidad + término de máscaras de glándula.

### Nivel 3 — Deformable, con restricciones

Solo para corregir la distorsión del EPI, después de un buen rígido:

- **B-spline (FFD) con espaciado de control grueso** (15–25 mm) y penalización de
  energía de flexión, con MI y máscara de glándula dilatada (elastix: `BSplineTransform`
  + `TransformBendingEnergyPenalty`).
- **Deformación restringida a la dirección de fase** (normalmente anteroposterior):
  así se modela la distorsión de susceptibilidad sin dar libertad innecesaria (ANTs:
  `--restrict-deformation`). Hay que leer la dirección de fase en los metadatos
  cuando estén disponibles.
- **SyN de ANTs** con regularización alta: es la opción más flexible; se reserva
  para comparar.
- **Obligatorio:** comprobar el jacobiano y la revisión visual del recto y de la
  zona periférica.

### Nivel 4 — Corrección corte a corte

Si el movimiento ocurrió durante la difusión, los cortes de ADC/HBV están
desplazados entre sí:

- registro rígido 2D (traslación en el plano) de cada corte de difusión con el
  corte correspondiente de la T2W, después del registro 3D;
- regularización entre cortes vecinos (por ejemplo, mediana móvil de las
  traslaciones) para evitar saltos.

### Nivel 5 — Métodos con aprendizaje profundo (exploratorio)

- **Modelos de registro preentrenados de uso general**, como uniGradICON o
  multiGradICON, que se aplican sin reentrenar y admiten pares multimodales.
- **VoxelMorph o TransMorph** entrenados de forma no supervisada sobre los ~1.400
  casos de PI-CAI con métrica multimodal (MI local o MIND) y regularización. Es
  costoso y difícil de justificar si el nivel 1–2 funciona.
- Riesgo: deformaciones plausibles a la vista pero no físicas. Mismos controles
  que en el nivel 3.

## 6. Reparto propuesto del trabajo

Para que las dos personas no hagan lo mismo y para tener una validación cruzada
interna:

| Fase | Persona A | Persona B |
|---|---|---|
| 1. Línea base | Puntuar `current_common_grid` en su lote | Ídem |
| 2. Métodos | Nivel 1 (rígido/traslación con máscaras dilatadas, multirresolución) y nivel 4 (corte a corte) | Nivel 2 (máscaras de glándula, MIND) y nivel 3 (B-spline o restringido a la fase) |
| 3. Selección | Elige su mejor método con su lote | Ídem |
| 4. Confirmación cruzada | Aplica sin cambios el mejor método de B al lote A | Aplica sin cambios el mejor método de A al lote B |
| 5. Puesta en común | Tabla conjunta, revisión visual cruzada de 5 casos de la otra persona y decisión | Ídem |

El paso 4 evita elegir un método ajustado a los casos de una sola persona. El
método que gane se aplicará después a toda la cohorte. Con él se repetirá la
revisión visual de los casos dudosos y se reajustarán los hábitats.

## 7. Qué entregar

1. La carpeta `results/<método>/` en cada caso procesado.
2. Los CSV de `evaluate_alignment.py` por método.
3. El registro de trabajo, con observaciones visuales por caso: «mejor», «igual»
   o «peor», y por qué.
4. Una recomendación breve: qué método, con qué parámetros y en qué casos falla.

## Referencias

- Mattes D, et al. PET-CT image registration in the chest using free-form
  deformations. *IEEE Trans Med Imaging*. 2003;22(1):120–128.
- Rueckert D, et al. Nonrigid registration using free-form deformations:
  application to breast MR images. *IEEE Trans Med Imaging*. 1999;18(8):712–721.
- Klein S, et al. elastix: a toolbox for intensity-based medical image
  registration. *IEEE Trans Med Imaging*. 2010;29(1):196–205.
- Avants BB, et al. Symmetric diffeomorphic image registration with
  cross-correlation. *Med Image Anal*. 2008;12(1):26–41.
- Heinrich MP, et al. MIND: modality independent neighbourhood descriptor for
  multi-modal deformable registration. *Med Image Anal*. 2012;16(7):1423–1435.
- Balakrishnan G, et al. VoxelMorph: a learning framework for deformable medical
  image registration. *IEEE Trans Med Imaging*. 2019;38(8):1788–1800.
- Isensee F, et al. nnU-Net: a self-configuring method for deep learning-based
  biomedical image segmentation. *Nat Methods*. 2021;18(2):203–211.
