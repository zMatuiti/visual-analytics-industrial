import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# -------------------------------------------------
# CONFIGURACIÓN GENERAL
# -------------------------------------------------
st.set_page_config(
    layout="wide",
    page_title="Visual Analytics - Diagnóstico Industrial",
    page_icon="🏭",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados para darle un toque más industrial
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    h1 {color: #1f2937;}
    .stMetric {background-color: white; padding: 15px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);}
    </style>
""", unsafe_allow_html=True)

st.title("🏭 Visual Analytics: Diagnóstico de Fallas en Calderas")
st.markdown("""
**Sistema avanzado de detección de anomalías multimodales.**
---
""")

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data_test.csv")
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        # Asegurarnos de que el MSE sea numérico
        df["MSE"] = pd.to_numeric(df["MSE"], errors='coerce')
        return df
    except FileNotFoundError:
        st.error("❌ No se encontró el archivo 'data_test.csv'. Asegúrate de haber ejecutado el Jupyter Notebook primero.")
        st.stop()

df = load_data()

# -------------------------------------------------
# LÓGICA DE NEGOCIO Y UMBRALES
# -------------------------------------------------
mse_mean = df["MSE"].mean()
mse_std = df["MSE"].std()
UMBRAL_CRITICO = mse_mean + 3*mse_std
UMBRAL_RIESGO = mse_mean + 2*mse_std

def classify_severity(mse):
    if mse >= UMBRAL_CRITICO:
        return "🔴 Crítico"
    elif mse >= UMBRAL_RIESGO:
        return "🟡 Riesgo"
    else:
        return "🟢 Normal"

df["Severity"] = df["MSE"].apply(classify_severity)

# -------------------------------------------------
# BARRA LATERAL (FILTROS)
# -------------------------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2115/2115958.png", width=80)
    st.header("⚙️ Panel de Control")
    
    min_date = df["Timestamp"].min().date()
    max_date = df["Timestamp"].max().date()
    
    st.markdown("**Filtro Temporal**")
    date_range = st.date_input(
        "Seleccionar rango de evaluación:",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    st.markdown("---")
    st.markdown("**Información del Sistema**")
    st.info("Caldera 5 - Sensores Activos:\n- Combustible (Flujo)\n- Aire (Mezcla)\n- Presión de Vapor")

# Aplicar filtro temporal
if len(date_range) == 2:
    start_date, end_date = date_range
    mask = (df["Timestamp"].dt.date >= start_date) & (df["Timestamp"].dt.date <= end_date)
    df_filtered = df.loc[mask]
else:
    df_filtered = df.copy()

# -------------------------------------------------
# KPIs (Métricas Principales)
# -------------------------------------------------
total = len(df_filtered)
total_anom = df_filtered["is_anomaly"].sum()
percent_anom = (total_anom / total) * 100 if total > 0 else 0
max_mse = df_filtered["MSE"].max()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Registros Analizados", f"{total:,}")
col2.metric("Anomalías Críticas", int(total_anom), delta_color="inverse")
col3.metric("Tasa de Falla", f"{percent_anom:.2f}%", delta_color="inverse")
col4.metric("Error Máximo (MSE)", f"{max_mse:.4f}")

st.markdown("<br>", unsafe_allow_html=True)

# -------------------------------------------------
# PESTAÑAS DE NAVEGACIÓN (Diseño de Control Room)
# -------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Nivel 1: Monitoreo Operativo", "🧠 Nivel 2: Espacio Latente (PCA)", "🔬 Nivel 3: Diagnóstico Profundo (XAI)"])

with tab1:
    st.subheader("Series de Tiempo y Error de Reconstrucción")
    
    # Gráfico Dual (Sensores y Error)
    col_t1, col_t2 = st.columns([2, 1])
    
    with col_t1:
        # Gráfico de Sensores Originales
        fig_ts = px.line(df_filtered, x="Timestamp", y=["COMBU.CALD5.FMEZCLA", "COMBU.CALD5.FAIRE", "COMBU.CALD5.PVAPOR"],
                         labels={"value": "Valor Normalizado", "variable": "Sensor"},
                         color_discrete_sequence=["#ef4444", "#22c55e", "#3b82f6"])
        
        # Marcar zonas de anomalía
        anomalies = df_filtered[df_filtered["is_anomaly"]]
        if not anomalies.empty:
            fig_ts.add_trace(go.Scatter(x=anomalies["Timestamp"], y=anomalies["COMBU.CALD5.PVAPOR"],
                                        mode="markers", marker=dict(color="black", size=5, symbol="x"),
                                        name="Falla Detectada"))
            
        fig_ts.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_ts, use_container_width=True)

    with col_t2:
        # Gráfico de MSE
        fig_mse = px.line(df_filtered, x="Timestamp", y="MSE", color_discrete_sequence=["#4b5563"])
        fig_mse.add_hline(y=UMBRAL_CRITICO, line_dash="dash", line_color="#ef4444", annotation_text="Crítico (μ + 3σ)")
        fig_mse.add_hline(y=UMBRAL_RIESGO, line_dash="dot", line_color="#eab308", annotation_text="Alerta (μ + 2σ)")
        fig_mse.update_layout(yaxis_title="Error MSE", margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig_mse, use_container_width=True)

with tab2:
    st.subheader("Separación Geométrica de Fallas")
    col_p1, col_p2 = st.columns([3, 1])
    
    with col_p1:
        # Mapa de colores personalizado para PCA
        color_map = {"🟢 Normal": "#9ca3af", "🟡 Riesgo": "#eab308", "🔴 Crítico": "#ef4444"}
        
        fig_latent = px.scatter(df_filtered, x="PCA1", y="PCA2", color="Severity", 
                                color_discrete_map=color_map, hover_data=["Timestamp", "MSE"],
                                opacity=0.7)
        fig_latent.update_traces(marker=dict(size=8, line=dict(width=1, color='DarkSlateGrey')))
        st.plotly_chart(fig_latent, use_container_width=True)
        
    with col_p2:
        st.info("""
        **¿Qué es esto?**
        Es una vista en 2D del "cerebro" del Autoencoder (Espacio Latente). 
        
        Los puntos grises son la operación normal de la caldera. Si un punto rojo se aleja de la nube principal, significa que los sensores captaron una dinámica que el modelo jamás había visto en estado saludable.
        """)

with tab3:
    st.subheader("Explicabilidad del Modelo (Apertura de Caja Negra)")
    
    if not anomalies.empty:
        # Top 10 fallas más severas
        top_anomalies = anomalies.sort_values("MSE", ascending=False).head(10)
        
        st.markdown("**Seleccione un evento crítico para auditar la decisión de la Inteligencia Artificial:**")
        selected_time = st.selectbox("", top_anomalies["Timestamp"].dt.strftime('%Y-%m-%d %H:%M:%S').tolist())
        
        if selected_time:
            # Formatear el string exactamente como se guardó en los archivos
            ts_clean = selected_time.replace(" ", "_").replace(":", "-").replace(".", "-")
            
            ruta_gasf = f"assets/gasf_{ts_clean}.png"
            ruta_error = f"assets/error_{ts_clean}.png"
            ruta_lime = f"assets/lime_{ts_clean}.png"
            ruta_shap = f"assets/shap_{ts_clean}.png"
            
            if os.path.exists(ruta_gasf):
                st.markdown("---")
                c1, c2, c3, c4 = st.columns(4)
                
                with c1:
                    st.markdown("<h4 style='text-align: center;'>1. Matriz GASF</h4>", unsafe_allow_html=True)
                    st.image(ruta_gasf, use_container_width=True)
                    st.caption("Firma visual de los 3 sensores combinados.")
                
                with c2:
                    st.markdown("<h4 style='text-align: center;'>2. Reconstrucción</h4>", unsafe_allow_html=True)
                    st.image(ruta_error, use_container_width=True)
                    st.caption("Mapa de calor del error del Autoencoder.")
                    
                with c3:
                    st.markdown("<h4 style='text-align: center;'>3. XAI: LIME</h4>", unsafe_allow_html=True)
                    st.image(ruta_lime, use_container_width=True)
                    st.caption("Superpíxeles que causaron la alarma (Bordes rojos).")
                    
                with c4:
                    st.markdown("<h4 style='text-align: center;'>4. XAI: SHAP</h4>", unsafe_allow_html=True)
                    st.image(ruta_shap, use_container_width=True)
                    st.caption("Gradientes de error. Rojo = Alta responsabilidad.")
            else:
                st.warning("⚠️ Las imágenes de diagnóstico para este evento aún no han sido pre-calculadas por el notebook.")
    else:
        st.success("✅ Sistema estable. No se detectaron anomalías en el rango seleccionado.")

# -------------------------------------------------
# FOOTER INSTITUCIONAL
# -------------------------------------------------
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280; font-size: 0.9em;'>
    <b>Proyecto de Ingeniería Civil en Informática</b><br>
    Desarrollado por: <b>Matías Tirado López</b>
</div>
""", unsafe_allow_html=True)