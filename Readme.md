# 🫀 Clinical Risk & Similarity Engine: Álgebra Lineal Aplicada a Datos Cardiovasculares

> *"En medicina y en ingeniería, una respuesta que no se puede explicar es tan peligrosa como una respuesta equivocada."*

## 📖 La Historia Detrás del Proyecto (El "Por Qué")

Hoy en día, gran parte de la industria de datos depende de modelos de **"caja negra"**: algoritmos complejos a los que les entregamos datos y nos devuelven un número, sin dejarnos ver qué ocurrió adentro.

Este proyecto nace con la filosofía opuesta: **demostrar que los fundamentos matemáticos (Álgebra Lineal) y una arquitectura de software limpia permiten construir motores analíticos transparentes, auditables y rápidos sin necesidad de cajas negras.**

### El Escenario Clínico y el Desafío Real

Trabajé sobre una cohorte real de **299 pacientes** con **12 variables clínicas** ([Ver estudio que tomé de muestra](https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data?resource=download&select=heart_failure_clinical_records_dataset.csv)) vinculadas a insuficiencia cardíaca (edad, presión arterial, fracción de eyección, creatinina sérica, sodio, plaquetas, entre otras).

* **El desafío de datos:** Este extracto de datos **no contiene una etiqueta de desenlace final** (como `DEATH_EVENT`). En lugar de forzar una predicción artificial o inventar diagnósticos médicos, reenfocamos el problema hacia tres preguntas de alto valor para un equipo clínico o de análisis:

  1. **¿Cómo comprimimos la información** de 12 variables distintas sin perder la esencia del paciente?

  2. **¿Cómo detectamos qué pacientes requieren atención prioritaria** explicando *exactamente* qué análisis de laboratorio disparó la alerta?

  3. **¿Cómo encontramos "pacientes gemelos"** (perfiles históricos similares) para comparar antecedentes de forma objetiva?

## 🧠 Cómo Funciona

Para responder a esas tres preguntas, el sistema transforma una tabla de estudios médicos en un **espacio geométrico** donde cada paciente es un punto en el mapa. El proceso sigue 4 etapas claras:

### 1. Poner Todos los Estudios en la Misma Balanza (Estandarización Z-Score)

* **El problema:** En un análisis de sangre, las plaquetas se miden en cientos de miles (ej. `265,000`), mientras que la creatinina sérica ronda valores pequeños (ej. `1.4`). Si comparamos pacientes directamente, las plaquetas aplastarían matemáticamente al resto de los estudios.

* **Qué hace el código:** Transforma cada variable para que su promedio sea `0` y su desviación estándar sea `1`. Ahora, un valor de `+2.5` significa lo mismo en cualquier estudio: *"este paciente está muy por encima del promedio habitual"*.

### 2. Resumir el Historial Clínico sin Perder la Esencia (SVD y Mínimos Cuadrados)

* **El problema:** Analizar 12 dimensiones al mismo tiempo es complejo y propenso al ruido.

* **La analogía:** Imagina intentar describir la forma de un objeto 3D proyectando su sombra en una pared. Si eliges el ángulo correcto, la sombra captura casi toda la información del objeto original usando menos dimensiones. Eso hace la **Descomposición en Valores Singulares (SVD)**.

* **El rigor matemático:** Además de comprimir los datos, implementamos **Mínimos Cuadrados Ordinarios y Ponderados (OLS/WLS)** y verificamos que el error restante (el residuo) sea geométricamente perpendicular al espacio proyectado (norma de ortogonalidad de `1.516e-13`, prácticamente cero absoluto).

![Resumen SVD y energía acumulada](docs/charts/svd_energia_acumulada.png)

> **¿Qué muestra este gráfico?** Al resumir las 12 variables en apenas **4 componentes principales (`k=4`)**, logramos conservar el **46.88%** de toda la información estructural de la tabla, con un número de condición de `1.80` (lo que garantiza que nuestros cálculos son numéricamente estables y no amplifican errores).

### 3. Un Semáforo de Riesgo 100% Explicable (Índice de Riesgo Estructural)

* **El problema:** Un puntaje de riesgo aislado no sirve si el médico o analista no sabe por qué se encendió la alarma.

* **La solución:** Basándonos en literatura cardiovascular sobre esta cohorte, construí un índice transparente donde cada marcador clínico aporta un peso explícito y auditado:

  * **Suman riesgo al subir:** Creatinina sérica (`+0.35`), Edad (`+0.15`) e Hipertensión (`+0.05`).

  * **Suman riesgo al bajar:** Fracción de eyección (`-0.35`) y Sodio sérico (`-0.10`).

* Además, el motor escanea automáticamente si algún estudio supera los 3 desvíos estándar (`|z| > 3.0`) para levantar una bandera de **valor extremo (outlier)**.

![Top 5 pacientes con mayor índice de riesgo](docs/charts/top5_indice_riesgo.png)

> **¿Qué muestra este gráfico?** El sistema identifica al **Paciente 9** (`3.1916`) y al **Paciente 48** (`1.9436`) como los perfiles de mayor prioridad. Al revisar el desglose interno, vemos exactamente por qué: el Paciente 9 combina 80 años de edad con una creatinina crítica de `9.4 mg/dL`, mientras que el Paciente 48 presenta una fracción de eyección muy reducida (`20%`), sabidos por la medicina actual como factores influyentes en los riesgos cardiovasculares.

### 4. El Buscador de "Pacientes Gemelos" (Similitud del Coseno)

Así como una plataforma de streaming te recomienda una película porque tiene el mismo "perfil de características" que otra que te gustó, aquí representamos a cada paciente como una flecha (vector) en el espacio clínico.

* **Qué hace el código:** Mide el ángulo entre pacientes mediante **Similitud del Coseno** (donde `1.0` es un perfil idéntico) complementado con **Distancia Euclídea**.

![Pacientes similares al Paciente 0](docs/charts/similitud_paciente_0.png)

> **¿Qué muestra este gráfico?** Al consultar por el **Paciente 0** (75 años, fracción de eyección `20%`, creatinina `1.9`), el motor recupera instantáneamente al **Paciente 40** (`0.7684` de similitud) y al **Paciente 46** (`0.7517`), quienes comparten exactamente el mismo patrón de disfunción ventricular e hipertensión.

## 🏗️ Arquitectura e Ingeniería de Software

Este proyecto fue diseñado bajo principios de **modularidad, desacoplamiento y testeo automatizado**, separando la lógica matemática de la ingestión de datos y la visualización:

```
proyecto_analisis_clinico_CVD_2026/
├── data/
│   └── heart_failure_clinical_records_dataset-selected-columns(1).csv
├── docs/
│   └── charts/                  # Visualizaciones generadas automáticamente
│       ├── svd_energia_acumulada.png
│       ├── top5_indice_riesgo.png
│       └── similitud_paciente_0.png
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # Validación de esquema, nulos y estandarización Z-score
│   ├── linalg_core.py           # Solvers OLS/WLS, ortogonalidad y descomposición SVD
│   ├── risk_index.py            # Cálculo de riesgo explicable y detección de outliers
│   ├── similarity_engine.py     # Motor de búsqueda vectorial (Coseno y Euclídea)
│   ├── pipeline.py              # Orquestador principal de punta a punta
│   └── plots.py                 # Generador reproducible de gráficos
└── test/
    ├── conftest.py              # Fixtures compartidas para optimizar velocidad de prueba
    ├── test_preprocessing.py    # Validación de integridad de datos y escalas
    ├── test_linalg_core.py      # Verificación de precisión numérica y ortogonalidad
    ├── test_risk_index.py       # Comprobación de pesos clínicos y aportes
    └── test_similarity_engine.py# Pruebas de fronteras y búsqueda top-k

```

### Calidad Verificada (13/13 Unit Tests)

Todo el núcleo matemático y de datos está respaldado por una suite de pruebas en `pytest` que se ejecuta en menos de `0.1 segundos`, garantizando que:

* El pipeline rechaza archivos corruptos, columnas faltantes o pesos negativos.

* La ortogonalidad del residuo se mantiene por debajo de `1e-11`.

* La energía acumulada del SVD crece de forma estrictamente monótona al sumar componentes.

## 🚀 Cómo Ejecutarlo en tu Máquina

1. **Clonar el repositorio y activar el entorno virtual:**

   ```
   git clone https://github.com/tu-usuario/proyecto_analisis_clinico_CVD_2026.git
   cd proyecto_analisis_clinico_CVD_2026
   python -m venv .venv
   # En Windows:
   .venv\Scripts\activate
   # En Linux/Mac:
   source .venv/bin/activate
   
   ```

2. **Instalar dependencias:**

   ```
   python -m pip install numpy pandas matplotlib pytest
   
   ```

3. **Ejecutar el análisis completo, generar gráficos y correr los tests:**

   ```
   # 1. Ejecutar el pipeline analítico en consola
   python -m src.pipeline
   
   # 2. Generar/actualizar los 3 gráficos en docs/charts/
   python -m src.plots
   
   # 3. Correr la suite de 13 pruebas unitarias
   python -m pytest test -v
   
   ```

## ⚠️ Aviso Importante (Disclaimer)

Este proyecto tiene fines estrictamente educativos y de demostración de ingeniería de software y fundamentos matemáticos aplicados. Los puntajes de riesgo generados son índices exploratorios basados en variables clínicas estandarizadas y **no constituyen diagnóstico médico ni reemplazan el criterio de un profesional de la salud**.

## :page_facing_up: Temas abordados de matematica aplicada a ciencia de datos e ingenieria de IA

Aca tenés una lista de los temas de álgebra lineal que he trabajado a lo largo del proyecto (con base en el enfoque de Strang y en las implementaciones del repositorio)

### Vectores, normas y productos internos

* Producto escalar / producto punto (@) y normas vectoriales (np.linalg.norm)
* Similitud del coseno y distancia euclídea entre perfiles de pacientes
* Ortogonalidad y verificación de ortogonalidad del residuo respecto al espacio columna
### Matrices, escalas y estandarización
* Representación matricial de pacientes por variables clínicas
* Estandarización por columna (z-score) para evitar sesgos por distintas unidades o escalas
* Condicionamiento numérico y número de condición de matrices
### Proyecciones y mínimos cuadrados
* Mínimos cuadrados ordinarios (OLS) y mínimos cuadrados ponderados (WLS)
* Ajuste de relaciones lineales/ponderadas y análisis de residuos
* Descomposición en valores singulares (SVD) y reducción de rango
* Aproximación de bajo rango con $k$ componentes
* Energía retenida (varianza/información acumulada) y error relativo de Frobenius

### Fuentes

Citation

Davide Chicco, Giuseppe Jurman: Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone. BMC Medical Informatics and Decision Making 20, 16 (2020). ([link](https://link.springer.com/article/10.1186/s12911-020-1023-5))
License

CC BY 4.0
