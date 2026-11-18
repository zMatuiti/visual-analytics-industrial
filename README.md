# Visual Analytics para Diagnóstico de Sistemas Industriales 🏭

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.0%2B-D00000.svg?logo=keras&logoColor=white)](https://keras.io/)
[![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-8A2BE2.svg)](#3-explicabilidad-del-modelo-xai)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Plataforma avanzada de detección de anomalías y auditoría de decisiones en calderas industriales mediante Deep Learning multimodal y Técnicas de Inteligencia Artificial Explicable (XAI).**

---

## 📌 Descripción General

En plantas industriales, la supervisión de calderas de vapor y sistemas térmicos requiere evaluar múltiples sensores dinámicos bajo condiciones críticas. Los enfoques predictivos tradicionales tipo "caja negra" suelen generar desconfianza en los operadores humanos debido a la falta de justificación causal ante una alarma.

Este proyecto implementa una solución integral de **Visual Analytics** que:
1. Convierte lecturas multivariadas de sensores temporales en **imágenes 2D de correlación temporal** mediante *Gramian Angular Summation Fields* (GASF).
2. Entrena un **Autoencoder Convolucional** para aprender la firma topológica del funcionamiento nominal y detectar anomalías mediante el error cuadrático medio (MSE) de reconstrucción.
3. Proyecta las representaciones latentes en 2D (PCA) para revelar la separación geométrica entre estados normales y de falla.
4. Aplica **LIME** y **SHAP** para desmantelar la caja negra, señalando con precisión de superpíxel y gradiente los sensores e instantes responsables de cada alerta.
5. Despliega un panel interactivo estilo *Control Room* desarrollado en **Streamlit** para monitoreo operativo y auditoría forense.

---

## 🏛️ Arquitectura del Sistema

```mermaid
flowchart TD
    subgraph DataIngestion ["1. Telemetría Multimodal"]
        S1["Sensor Mezcla (Combustible)"]
        S2["Sensor Flujo de Aire"]
        S3["Sensor Presión de Vapor"]
        S1 & S2 & S3 --> W["Ventana Deslizante (Window=32)"]
    end

    subgraph Encoding ["2. Codificación Espaciotemporal"]
        W --> GASF["Transformación GASF (3 Canales RGB)"]
        GASF --> Tensor["Tensor Visual 2D (32x32x3)"]
    end

    subgraph DeepLearning ["3. Aprendizaje de Representaciones"]
        Tensor --> AE["Autoencoder Convolucional (Keras)"]
        AE --> Recon["Reconstrucción del Tensor"]
        Tensor & Recon --> MSE["Cálculo de Error MSE"]
        AE -. Espacio Latente .-> PCA["Proyección Latente (PCA 2D)"]
    end

    subgraph XAISection ["4. Explicabilidad (XAI)"]
        MSE --> Decision{"¿MSE > Umbral?"}
        Decision -- Sí (Anomalía) --> LIME["LIME (Superpíxeles Críticos)"]
        Decision -- Sí (Anomalía) --> SHAP["SHAP (Gradientes de Atribución)"]
    end

    subgraph Dashboard ["5. Sala de Control (Streamlit)"]
        MSE --> T1["Nivel 1: Monitoreo Operativo & Series"]
        PCA --> T2["Nivel 2: Separación Geométrica Latente"]
        LIME & SHAP --> T3["Nivel 3: Diagnóstico Forense XAI"]
    end
```

---

## 🔬 Fundamentación Científica y Matemática

### 1. Codificación Angular Gramian (GASF)
Cada serie temporal escalada $x_i \in [-1, 1]$ se mapea a coordenadas polares mediante:
$$\phi_i = \arccos(x_i), \quad r_i = \frac{t_i}{N}$$

La matriz angular de suma Gramiana se computa como:
$$GASF_{i,j} = \cos(\phi_i + \phi_j) = x_i x_j - \sqrt{1 - x_i^2}\sqrt{1 - x_j^2}$$

Al combinar los tres sensores como canales $R, G, B$, las interdependencias cruzadas se interpretan como texturas bidimensionales aptas para redes neuronales convolucionales.

### 2. Detección por Error de Reconstrucción
El Autoencoder minimiza la divergencia entre el tensor original $X$ y el reconstruido $\hat{X}$:
$$MSE(X, \hat{X}) = \frac{1}{H \cdot W \cdot C} \sum_{h=1}^H \sum_{w=1}^W \sum_{c=1}^C (X_{hwc} - \hat{X}_{hwc})^2$$

### 3. Clasificación Estadística de Severidad
Se establecen umbrales operacionales a partir de la distribución basal en operación saludable:
* **Normal (🟢):** $MSE < \mu + 2\sigma$
* **Riesgo Operacional (🟡):** $\mu + 2\sigma \le MSE < \mu + 3\sigma$
* **Falla Crítica (🔴):** $MSE \ge \mu + 3\sigma$

---

## 🖥️ Niveles del Dashboard (Streamlit)

| Nivel | Enfoque | Características |
|---|---|---|
| **Nivel 1: Monitoreo Operativo** | Supervisión en tiempo real | Series de tiempo simultáneas, marcadores de eventos anómalos y curva continua de MSE con bandas de control $2\sigma$ y $3\sigma$. |
| **Nivel 2: Espacio Latente (PCA)** | Visión topológica del sistema | Dispersión interactiva de las componentes principales del encoder. Permite verificar cómo las fallas divergen de la nube de normalidad. |
| **Nivel 3: Diagnóstico Forense (XAI)** | Auditoría profunda de alarmas | Selector de eventos críticos, zoom contextual $\pm 25$ muestras, matrices GASF, mapas de discrepancia y atribución mediante LIME y SHAP. |

---

## 📁 Estructura del Repositorio

```text
visual-analytics-industrial/
├── .github/
│   └── workflows/
│       └── ci.yml             # Integración continua (linting y validación de sintaxis)
├── .streamlit/
│   └── config.toml           # Configuración visual del dashboard industrial
├── assets/                   # Mapas de calor precomputados (GASF, Error, LIME, SHAP)
├── app.py                    # Aplicación principal del Dashboard Streamlit
├── autoencoder_model.keras   # Modelo Autoencoder Convolucional entrenado
├── encoder_model.keras       # Modelo Encoder para proyección al espacio latente
├── data_test.csv             # Dataset de evaluación con telemetría, MSE y PCA
├── generate_assets.py        # Script utilitario para regenerar imágenes XAI
├── main.ipynb                # Pipeline de investigación, entrenamiento y validación
├── requirements.txt          # Dependencias del proyecto
├── CITATION.cff              # Metadatos para citación académica
├── LICENSE                   # Licencia de uso libre MIT
└── README.md                 # Documentación técnica
```

---

## ⚡ Instalación y Ejecución Local

### Prerrequisitos
* Python 3.10 o superior instalado.
* Git.

### 1. Clonar el Repositorio
```bash
git clone https://github.com/zMatuiti/visual-analytics-industrial.git
cd visual-analytics-industrial
```

### 2. Crear y Activar Entorno Virtual
* **En Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

* **En Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar Dependencias
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Ejecutar el Dashboard
```bash
streamlit run app.py
```
El navegador se abrirá automáticamente en `http://localhost:8501`.

---

## 🛠️ Generación de Activos de Explicabilidad (XAI)

Si deseas regenerar o precalcular las imágenes de diagnóstico para las anomalías más severas:
```bash
python generate_assets.py --top 10
```
Las imágenes se guardarán de forma organizada en la carpeta `assets/` para su visualización inmediata en el Nivel 3 del dashboard.

---

## 📊 Pipeline de Entrenamiento (`main.ipynb`)

El notebook contiene el desarrollo experimental reproducible:
1. **Limpieza e imputación** de telemetría industrial de calderas.
2. **Inyección controlada de anomalías sintéticas** para validación de frontera.
3. **Generación de tensores GASF** multicanal con ventana deslizante.
4. **Entrenamiento y comparativa** de Autoencoder Convolucional vs. Modelos VAE.
5. **Cálculo de métricas cuantitativas** (MSE, SSIM, AUC-ROC).
6. **Mapeo de explicabilidad** con explicadores LIME y GradientExplainer de SHAP.

---

## 📜 Citación y Créditos

Este trabajo forma parte de un proyecto de investigación en **Ingeniería Civil en Informática**.

**Autor:** Matías Tirado López  
**Contacto:** `matiasntl17@gmail.com`  
**Repositorio:** [github.com/zMatuiti/visual-analytics-industrial](https://github.com/zMatuiti/visual-analytics-industrial)

Si utilizas este trabajo como referencia académica o técnica, por favor cita:
```bibtex
@software{tirado2026visualanalytics,
  author = {Matías Tirado López},
  title = {Visual Analytics para Diagnóstico de Sistemas Industriales},
  year = {2026},
  url = {https://github.com/zMatuiti/visual-analytics-industrial}
}
```

---

## 📄 Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consulta el archivo [LICENSE](LICENSE) para más detalles.
