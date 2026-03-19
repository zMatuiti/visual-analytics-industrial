# Visual Analytics para Diagnóstico de Sistemas Industriales 🏭

**Sistema avanzado de detección de anomalías multimodales integrando Deep Learning y Explicabilidad (XAI).**

Este repositorio contiene la implementación completa de un pipeline de Machine Learning y una aplicación de **Visual Analytics** diseñada para detectar fallas en sistemas industriales (calderas) a partir de datos de múltiples sensores temporales. 

La **novedad científica** principal de este proyecto radica en la integración de representaciones geométricas latentes (Autoencoders) con técnicas de explicabilidad visual interactiva validadas por **SHAP** y **LIME**. Esta sinergia transforma modelos de predicción de "caja negra" en herramientas transparentes, robustas y de alto valor estratégico para la toma de decisiones en entornos industriales.

---

## 🔬 Novedad Científica y Enfoque Metodológico

La industria actual se enfrenta al desafío de confiar en algoritmos complejos. Este proyecto aborda el problema de la **explicabilidad** combinando técnicas avanzadas de visión computacional y series de tiempo:

1. **Codificación Espacial (GASF):** Las series de tiempo de los sensores (Flujo de Mezcla, Flujo de Aire, Presión de Vapor) se transforman en tensores de imágenes 2D utilizando *Gramian Angular Summation Fields*. Esto permite que el modelo analice correlaciones temporales como características espaciales.
2. **Aprendizaje de Representaciones (Autoencoders):** Se entrenan modelos convolucionales (CNN) y variacionales (VAE) para aprender la "firma visual" del comportamiento normal de la caldera. Las fallas se detectan mediante el Error Cuadrático Medio (MSE) de reconstrucción.
3. **Apertura de la Caja Negra (LIME & SHAP):** Cuando el Autoencoder detecta una anomalía (falla en la reconstrucción), los explicadores mapean exactamente qué "superpíxeles" (instantes de tiempo y sensores específicos) son responsables de la alarma, entregando confianza directa al operador humano.

---

## 🚀 Características del Dashboard (Streamlit)

La interfaz gráfica actúa como una sala de control en tres niveles de profundidad analítica:

* Monitoreo Operativo: Visualización de las series de tiempo originales y control de umbrales estadísticos de alerta (μ + 2σ / μ + 3σ).
* Espacio Latente (PCA): Proyección bidimensional de los vectores latentes para entender visualmente la separación geométrica entre estados saludables y críticos.
* Diagnóstico Profundo (XAI): Inspección de eventos críticos donde se despliegan las matrices GASF, mapas de error de reconstrucción, y los gradientes de responsabilidad de SHAP y LIME.

---

## Instalación y Uso Local
Para desplegar este proyecto en tu entorno local, sigue estos pasos:

1. Clonar el repositorio:
```bash
git clone [https://github.com/zMatuiti/visual-analytics-industrial.git](https://github.com/zMatuiti/visual-analytics-industrial.git)
cd visual-analytics-industrial
```
2. Crear un entorno virtual e instalar dependencias:
```bash
python -m venv venv

# En Windows:
venv\Scripts\activate
# En Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```
3. Ejecutar la aplicación:
```bash
streamlit run app.py
```
