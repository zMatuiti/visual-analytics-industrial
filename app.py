import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# -------------------------------------------------
# CONFIGURACIÓN GENERAL Y RUTAS ROBUSTAS
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data_test.csv")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

st.set_page_config(
    layout="wide",
    page_title="Visual Analytics - Diagnóstico Industrial",
    page_icon="🏭",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados para estética industrial moderna
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    h1 { color: #111827; font-weight: 700; }
    .stMetric {
        background-color: #ffffff;
        padding: 16px;
        border-radius: 10px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
    }
    .custom-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🏭 Visual Analytics: Diagnóstico de Fallas en Calderas")
st.markdown("**Sistema avanzado de detección de anomalías multimodales con Deep Learning y Explicabilidad (XAI).**")
st.markdown("---")

@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        st.error(f"❌ No se encontró el archivo '{DATA_PATH}'. Asegúrate de ejecutar el Jupyter Notebook para exportar los datos.")
        st.stop()
    
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["MSE"] = pd.to_numeric(df["MSE"], errors="coerce")
    return df

df = load_data()

# -------------------------------------------------
# LÓGICA DE NEGOCIO Y UMBRALES ESTADÍSTICOS
# -------------------------------------------------
mse_mean = float(df["MSE"].mean())
mse_std = float(df["MSE"].std())
UMBRAL_CRITICO = mse_mean + 3 * mse_std
UMBRAL_RIESGO = mse_mean + 2 * mse_std

def classify_severity(mse):
    if mse >= UMBRAL_CRITICO:
        return "🔴 Crítico"
    elif mse >= UMBRAL_RIESGO:
        return "🟡 Riesgo"
    else:
        return "🟢 Normal"

df["Severity"] = df["MSE"].apply(classify_severity)

# Estadísticas base de sensores para comparación
sensor_cols = ["COMBU.CALD5.FMEZCLA", "COMBU.CALD5.FAIRE", "COMBU.CALD5.PVAPOR"]
sensor_names = {
    "COMBU.CALD5.FMEZCLA": "Flujo de Mezcla (Combustible)",
    "COMBU.CALD5.FAIRE": "Flujo de Aire",
    "COMBU.CALD5.PVAPOR": "Presión de Vapor"
}
sensor_means = df[sensor_cols].mean()
sensor_stds = df[sensor_cols].std()

# -------------------------------------------------
# BARRA LATERAL (FILTROS)
# -------------------------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2115/2115958.png", width=72)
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
    st.markdown("**Parámetros Estadísticos**")
    st.write(f"• **Media MSE:** `{mse_mean:.5f}`")
    st.write(f"• **Umbral Riesgo (2σ):** `{UMBRAL_RIESGO:.5f}`")
    st.write(f"• **Umbral Crítico (3σ):** `{UMBRAL_CRITICO:.5f}`")
    
    st.markdown("---")
    st.markdown("**Sensores en Caldera 5**")
    for col, name in sensor_names.items():
        st.caption(f"• **{name}** (`{col}`)")

# Aplicar filtro temporal
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
    mask = (df["Timestamp"].dt.date >= start_date) & (df["Timestamp"].dt.date <= end_date)
    df_filtered = df.loc[mask]
else:
    df_filtered = df.copy()

# -------------------------------------------------
# KPIS PRINCIPALES
# -------------------------------------------------
total = len(df_filtered)
total_anom = int(df_filtered["is_anomaly"].sum())
percent_anom = (total_anom / total) * 100 if total > 0 else 0.0
max_mse = float(df_filtered["MSE"].max()) if total > 0 else 0.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Registros Analizados", f"{total:,}")
col2.metric("Anomalías Críticas", f"{total_anom:,}")
col3.metric("Tasa de Falla", f"{percent_anom:.2f}%")
col4.metric("Error Máximo (MSE)", f"{max_mse:.4f}")

st.markdown("<br>", unsafe_allow_html=True)

# -------------------------------------------------
# PESTAÑAS DE NAVEGACIÓN
# -------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Nivel 1: Monitoreo Operativo",
    "🧠 Nivel 2: Espacio Latente (PCA)",
    "🔬 Nivel 3: Diagnóstico Profundo (XAI)"
])

# -------------------------------------------------
# NIVEL 1: MONITOREO OPERATIVO
# -------------------------------------------------
with tab1:
    st.subheader("Series de Tiempo y Error de Reconstrucción del Autoencoder")
    
    col_t1, col_t2 = st.columns([2, 1])
    
    with col_t1:
        fig_ts = px.line(
            df_filtered,
            x="Timestamp",
            y=sensor_cols,
            labels={"value": "Magnitud Normalizada", "variable": "Sensor", "Timestamp": "Fecha y Hora"},
            title="Telemetría de Sensores en Caldera",
            color_discrete_sequence=["#ef4444", "#22c55e", "#3b82f6"]
        )
        
        anomalies_filtered = df_filtered[df_filtered["is_anomaly"]]
        if not anomalies_filtered.empty:
            fig_ts.add_trace(go.Scatter(
                x=anomalies_filtered["Timestamp"],
                y=anomalies_filtered["COMBU.CALD5.PVAPOR"],
                mode="markers",
                marker=dict(color="#111827", size=6, symbol="x"),
                name="Anomalía Detectada"
            ))
            
        fig_ts.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    with col_t2:
        fig_mse = px.line(
            df_filtered,
            x="Timestamp",
            y="MSE",
            title="Evolución del Error Cuadrático Medio (MSE)",
            color_discrete_sequence=["#4b5563"]
        )
        fig_mse.add_hline(
            y=UMBRAL_CRITICO,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text="Crítico (μ + 3σ)",
            annotation_position="top left"
        )
        fig_mse.add_hline(
            y=UMBRAL_RIESGO,
            line_dash="dot",
            line_color="#eab308",
            annotation_text="Alerta (μ + 2σ)",
            annotation_position="bottom left"
        )
        fig_mse.update_layout(
            yaxis_title="MSE de Reconstrucción",
            margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(fig_mse, use_container_width=True)

# -------------------------------------------------
# NIVEL 2: ESPACIO LATENTE (PCA)
# -------------------------------------------------
with tab2:
    st.subheader("Proyección Geométrica en Espacio Latente")
    col_p1, col_p2 = st.columns([3, 1])
    
    with col_p1:
        color_map = {"🟢 Normal": "#9ca3af", "🟡 Riesgo": "#eab308", "🔴 Crítico": "#ef4444"}
        
        fig_latent = px.scatter(
            df_filtered,
            x="PCA1",
            y="PCA2",
            color="Severity",
            color_discrete_map=color_map,
            hover_data=["Timestamp", "MSE"],
            opacity=0.75,
            title="Separación Latente 2D (Salud vs. Falla)"
        )
        fig_latent.update_traces(marker=dict(size=7, line=dict(width=0.5, color="#1f2937")))
        fig_latent.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_latent, use_container_width=True)
        
    with col_p2:
        st.markdown("""
        <div class="custom-card">
            <h4>🧠 Interpretación del Espacio Latente</h4>
            <p style='color: #4b5563; font-size: 0.95em;'>
            Esta vista proyecta las dimensiones latentes aprendidas por el <b>Autoencoder</b> mediante PCA.
            </p>
            <ul>
                <li><b>Puntos Grises (🟢 Normal):</b> Dinámica regular y segura de la caldera.</li>
                <li><b>Puntos Amarillos (🟡 Riesgo):</b> Desviación incipiente hacia regímenes atípicos.</li>
                <li><b>Puntos Rojos (🔴 Crítico):</b> Estados fuera de distribución con alta distorsión geométrica.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# -------------------------------------------------
# NIVEL 3: DIAGNÓSTICO PROFUNDO (XAI)
# -------------------------------------------------
with tab3:
    st.subheader("Explicabilidad del Modelo y Auditoría de Decisiones (XAI)")
    
    anomalies_all = df[df["is_anomaly"]]
    
    if not anomalies_all.empty:
        top_anomalies = anomalies_all.sort_values("MSE", ascending=False).head(10)
        
        st.markdown("**Seleccione un evento crítico de la lista para auditar:**")
        selected_time_str = st.selectbox(
            "Timestamp de Evento Crítico",
            options=top_anomalies["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist(),
            label_visibility="collapsed"
        )
        
        if selected_time_str:
            selected_ts = pd.to_datetime(selected_time_str)
            row_selected = df[df["Timestamp"] == selected_ts].iloc[0]
            ts_clean = selected_time_str.replace(" ", "_").replace(":", "-").replace(".", "-")
            
            # Métricas instantáneas del punto crítico
            st.markdown(f"#### 🔎 Telemetría en Instante de Falla: `{selected_time_str}`")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Error MSE", f"{row_selected['MSE']:.4f}", delta=f"{((row_selected['MSE']-mse_mean)/mse_std):.1f}σ de la media")
            m2.metric("Mezcla", f"{row_selected['COMBU.CALD5.FMEZCLA']:.2f}", delta=f"{(row_selected['COMBU.CALD5.FMEZCLA'] - sensor_means['COMBU.CALD5.FMEZCLA']):.2f}")
            m3.metric("Aire", f"{row_selected['COMBU.CALD5.FAIRE']:.2f}", delta=f"{(row_selected['COMBU.CALD5.FAIRE'] - sensor_means['COMBU.CALD5.FAIRE']):.2f}")
            m4.metric("Presión Vapor", f"{row_selected['COMBU.CALD5.PVAPOR']:.2f}", delta=f"{(row_selected['COMBU.CALD5.PVAPOR'] - sensor_means['COMBU.CALD5.PVAPOR']):.2f}")
            
            # Zoom contextual interactivo (ventana temporal de ±25 registros)
            idx_pos = df.index[df["Timestamp"] == selected_ts].tolist()
            if idx_pos:
                curr_idx = idx_pos[0]
                start_win = max(0, curr_idx - 25)
                end_win = min(len(df), curr_idx + 26)
                win_df = df.iloc[start_win:end_win]
                
                fig_win = px.line(
                    win_df,
                    x="Timestamp",
                    y=sensor_cols,
                    title="Ventana Contextual de Telemetría (±25 Registros alrededor del Evento)",
                    labels={"value": "Valor Normalizado", "Timestamp": "Hora"},
                    color_discrete_sequence=["#ef4444", "#22c55e", "#3b82f6"]
                )
                fig_win.add_vline(x=selected_ts, line_dash="dash", line_color="#111827", annotation_text="Instante de Alarma")
                fig_win.update_layout(margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_win, use_container_width=True)
            
            # Comprobación de imágenes precalculadas
            ruta_gasf = os.path.join(ASSETS_DIR, f"gasf_{ts_clean}.png")
            ruta_error = os.path.join(ASSETS_DIR, f"error_{ts_clean}.png")
            ruta_lime = os.path.join(ASSETS_DIR, f"lime_{ts_clean}.png")
            ruta_shap = os.path.join(ASSETS_DIR, f"shap_{ts_clean}.png")
            
            if os.path.exists(ruta_gasf) and os.path.exists(ruta_error):
                st.markdown("---")
                st.markdown("#### 🖼️ Explicabilidad Visual Multimodal (GASF + Autoencoder + LIME + SHAP)")
                c1, c2, c3, c4 = st.columns(4)
                
                with c1:
                    st.markdown("<h5 style='text-align: center;'>1. Matriz GASF</h5>", unsafe_allow_html=True)
                    st.image(ruta_gasf, use_container_width=True)
                    st.caption("Firma espacial 2D de la correlación entre sensores.")
                
                with c2:
                    st.markdown("<h5 style='text-align: center;'>2. Reconstrucción MSE</h5>", unsafe_allow_html=True)
                    st.image(ruta_error, use_container_width=True)
                    st.caption("Discrepancia entre señal real y reconstruida.")
                    
                with c3:
                    st.markdown("<h5 style='text-align: center;'>3. XAI: LIME</h5>", unsafe_allow_html=True)
                    st.image(ruta_lime, use_container_width=True)
                    st.caption("Superpíxeles que dispararon la probabilidad de falla.")
                    
                with c4:
                    st.markdown("<h5 style='text-align: center;'>4. XAI: SHAP</h5>", unsafe_allow_html=True)
                    st.image(ruta_shap, use_container_width=True)
                    st.caption("Gradientes de atribución. Zonas cálidas = Alta responsabilidad.")
            else:
                st.info("""
                💡 **Generación de Gráficos de Explicabilidad (XAI):**  
                Las representaciones visuales GASF, LIME y SHAP se generan a partir de la celda de exportación en `main.ipynb` (o mediante el script `generate_assets.py`).  
                Los gráficos interactivos superiores despliegan la auditoría de telemetría en tiempo real sobre los datos analizados.
                """)
    else:
        st.success("✅ Operación estable. No se registran eventos críticos en la muestra.")

# -------------------------------------------------
# PIE DE PÁGINA
# -------------------------------------------------
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280; font-size: 0.9em;'>
    <b>Proyecto de Ingeniería Civil en Informática</b> — Detección de Anomalías Industriales con XAI<br>
    Desarrollado por: <b>Matías Tirado López</b>
</div>
""", unsafe_allow_html=True)
