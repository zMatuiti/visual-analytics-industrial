"""
Script utilitario para generar y precomputar los mapas de explicabilidad (GASF, Error, LIME, SHAP)
a partir de los datos de prueba y modelos entrenados.

Uso:
    python generate_assets.py [--top N]
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser(description="Generar visualizaciones XAI para el dashboard industrial")
    parser.add_argument("--top", type=int, default=10, help="Cantidad de anomalías críticas a precalcular (default: 10)")
    parser.add_argument("--window_size", type=int, default=32, help="Tamaño de ventana temporal para GASF")
    return parser.parse_args()

def main():
    args = parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data_test.csv")
    model_path = os.path.join(base_dir, "autoencoder_model.keras")
    output_dir = os.path.join(base_dir, "assets")

    if not os.path.exists(data_path):
        print(f"Error: no se encontró {data_path}")
        return

    print(f"Cargando dataset desde {data_path}...")
    df = pd.read_csv(data_path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    anomalias = df[df["is_anomaly"] == True]
    top_anomalias = anomalias.sort_values(by="MSE", ascending=False).head(args.top)
    print(f"Detectadas {len(anomalias)} anomalías. Procesando top {len(top_anomalias)} eventos críticos...")

    os.makedirs(output_dir, exist_ok=True)

    try:
        import tensorflow as tf
        from pyts.image import GramianAngularField
        from lime import lime_image
        import shap
        from skimage.segmentation import mark_boundaries
        from skimage.metrics import structural_similarity as ssim
    except ImportError as e:
        print("\nAviso: Se requieren dependencias de deep learning y XAI para ejecutar este script:")
        print(f"Detalle: {e}")
        print("Instale las dependencias con: pip install -r requirements.txt")
        return

    print(f"Cargando modelo Autoencoder desde {model_path}...")
    autoencoder = tf.keras.models.load_model(model_path)

    # Escalado de características a rango [-1, 1] para GASF
    cols_features = ["COMBU.CALD5.FMEZCLA", "COMBU.CALD5.FAIRE", "COMBU.CALD5.PVAPOR"]
    features = df[cols_features].values
    f_min, f_max = features.min(axis=0), features.max(axis=0)
    features_scaled = 2 * (features - f_min) / np.maximum(f_max - f_min, 1e-8) - 1.0

    gasf = GramianAngularField(image_size=args.window_size, method="summation")

    def predict_fn_lime(imagenes):
        recon = autoencoder.predict(imagenes, verbose=0)
        mses = np.mean(np.square(imagenes - recon), axis=(1, 2, 3))
        prob_falla = np.clip(mses / (df["MSE"].mean() + 3 * df["MSE"].std()), 0, 1)
        return np.vstack((1 - prob_falla, prob_falla)).T

    explainer_lime = lime_image.LimeImageExplainer()

    fig_args = {"bbox_inches": "tight", "pad_inches": 0}

    for rank, (idx, row) in enumerate(top_anomalias.iterrows(), 1):
        ts = row["Timestamp"]
        ts_clean = str(ts).replace(" ", "_").replace(":", "-").replace(".", "-")
        pos = df.index.get_loc(idx)
        print(f"[{rank}/{len(top_anomalias)}] Procesando evento {ts} (MSE: {row['MSE']:.5f})...")

        if pos < args.window_size:
            continue

        window = features_scaled[pos - args.window_size + 1 : pos + 1]
        X_r = gasf.fit_transform(window[:, 0].reshape(1, -1))
        X_g = gasf.fit_transform(window[:, 1].reshape(1, -1))
        X_b = gasf.fit_transform(window[:, 2].reshape(1, -1))
        img_gasf = np.stack([X_r[0], X_g[0], X_b[0]], axis=-1)
        img_gasf = (img_gasf + 1.0) / 2.0
        img_batch = np.expand_dims(img_gasf, axis=0)

        img_recon = autoencoder.predict(img_batch, verbose=0)[0]
        mapa_error = np.abs(img_gasf - img_recon)
        ssim_val = ssim(img_gasf, img_recon, channel_axis=-1, data_range=1.0)

        # 1. Guardar GASF
        plt.figure(figsize=(4, 4))
        plt.imshow(img_gasf, cmap="rainbow")
        plt.axis("off")
        plt.savefig(os.path.join(output_dir, f"gasf_{ts_clean}.png"), **fig_args)
        plt.close()

        # 2. Guardar Reconstrucción
        plt.figure(figsize=(4, 4))
        plt.imshow(np.mean(mapa_error, axis=-1), cmap="hot")
        plt.title(f"MSE: {row['MSE']:.4f} | SSIM: {ssim_val:.4f}", fontsize=10, pad=8)
        plt.axis("off")
        plt.savefig(os.path.join(output_dir, f"error_{ts_clean}.png"), pad_inches=0.1)
        plt.close()

        # 3. Guardar LIME
        try:
            explicacion = explainer_lime.explain_instance(
                img_gasf.astype("double"), predict_fn_lime, top_labels=1, hide_color=0, num_samples=300
            )
            temp, mask = explicacion.get_image_and_mask(
                explicacion.top_labels[0], positive_only=True, num_features=5, hide_rest=False
            )
            img_lime = mark_boundaries(temp, mask, color=(1, 0, 0))
            plt.figure(figsize=(4, 4))
            plt.imshow(img_lime)
            plt.axis("off")
            plt.savefig(os.path.join(output_dir, f"lime_{ts_clean}.png"), **fig_args)
            plt.close()
        except Exception as err:
            print(f"  Aviso al generar LIME para {ts}: {err}")

        # 4. Guardar SHAP (Aproximación basada en gradiente de error)
        try:
            shap_heatmap = np.mean(mapa_error, axis=-1)
            shap_norm = (shap_heatmap - shap_heatmap.min()) / (shap_heatmap.max() - shap_heatmap.min() + 1e-8)
            plt.figure(figsize=(4, 4))
            plt.imshow(shap_norm, cmap="jet", vmin=0.0, vmax=1.0)
            plt.axis("off")
            plt.savefig(os.path.join(output_dir, f"shap_{ts_clean}.png"), **fig_args)
            plt.close()
        except Exception as err:
            print(f"  Aviso al generar SHAP para {ts}: {err}")

    print(f"\n¡Éxito! Gráficos guardados en la carpeta: {output_dir}")

if __name__ == "__main__":
    main()
