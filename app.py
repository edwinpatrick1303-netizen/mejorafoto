"""
MejoraFoto - Streamlit Cloud
Aplicación de mejora de fotos
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

# Configuración de página
st.set_page_config(
    page_title="MejoraFoto",
    page_icon="📷",
    layout="wide"
)

# --- Funciones de procesamiento ---

def denoise_image(img, strength):
    """Reduce ruido con OpenCV NLM."""
    if strength <= 0:
        return img
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    h = max(1, int(strength / 10))
    result = cv2.fastNlMeansDenoisingColored(img_bgr, None, h, h, 7, 21)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

def sharpen_image(img, strength):
    """Aumenta nitidez."""
    if strength <= 0:
        return img
    amount = strength / 100.0
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), 3)
    result = cv2.addWeighted(img_bgr, 1 + amount, blurred, -amount, 0)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

def adjust_exposure(img, value):
    """Ajusta exposición."""
    if value == 0:
        return img
    factor = 1 + (value / 100.0)
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

def adjust_contrast(img, value):
    """Ajusta contraste."""
    if value == 0:
        return img
    factor = 1 + (value / 100.0)
    mean = np.mean(img)
    return np.clip((img.astype(np.float32) - mean) * factor + mean, 0, 255).astype(np.uint8)

def adjust_saturation(img, value):
    """Ajusta saturación."""
    if value == 0:
        return img
    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    factor = 1 + (value / 100.0)
    img_hsv[:, :, 1] = np.clip(img_hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(img_hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

def upscale_image(img, scale):
    """Escala imagen."""
    if scale <= 1:
        return img
    h, w = img.shape[:2]
    new_w, new_h = int(w * scale), int(h * scale)
    pil_img = Image.fromarray(img)
    pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
    return np.array(pil_img)

# --- Interfaz ---

st.title("📷 MejoraFoto")
st.markdown("### Mejora tus fotos con ajustes profesionales")

# Layout en dos columnas
col1, col2 = st.columns(2)

with col1:
    st.subheader("📤 Sube tu foto")
    uploaded_file = st.file_uploader(
        "Arrastra o selecciona una imagen",
        type=['png', 'jpg', 'jpeg', 'webp'],
        label_visibility="collapsed"
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        st.image(image, caption=f"Original: {image.size[0]}×{image.size[1]}", use_container_width=True)

with col2:
    st.subheader("⚙️ Ajustes")

    # Ajustes básicos
    st.markdown("**Ajustes básicos**")
    exposure = st.slider("☀️ Exposición", -100, 100, 0)
    contrast = st.slider("◐ Contraste", -100, 100, 0)
    saturation = st.slider("🎨 Saturación", -100, 100, 0)

    st.markdown("---")

    # Mejoras IA
    st.markdown("**🤖 Mejoras IA**")
    denoise = st.slider("🔇 Reducir ruido", 0, 100, 30)
    sharpness = st.slider("🔍 Nitidez", 0, 100, 20)
    scale = st.radio("📐 Escalar", [1, 2, 4], horizontal=True,
                     format_func=lambda x: f"x{x}" if x > 1 else "Original")

# Botón de procesar
if uploaded_file:
    if st.button("✨ Mejorar Foto", type="primary", use_container_width=True):
        with st.spinner("Procesando imagen..."):
            # Procesar
            img = img_array.copy()

            progress = st.progress(0)
            status = st.empty()

            status.text("Ajustando exposición...")
            img = adjust_exposure(img, exposure)
            progress.progress(15)

            status.text("Ajustando contraste...")
            img = adjust_contrast(img, contrast)
            progress.progress(30)

            status.text("Ajustando saturación...")
            img = adjust_saturation(img, saturation)
            progress.progress(45)

            status.text("Reduciendo ruido...")
            img = denoise_image(img, denoise)
            progress.progress(60)

            if scale > 1:
                status.text(f"Escalando x{scale}...")
                img = upscale_image(img, scale)
            progress.progress(80)

            status.text("Aplicando nitidez...")
            img = sharpen_image(img, sharpness)
            progress.progress(100)

            status.text("¡Completado!")

            # Mostrar resultado
            st.markdown("---")
            st.subheader("📥 Resultado")

            result_image = Image.fromarray(img)
            st.image(result_image, caption=f"Mejorada: {result_image.size[0]}×{result_image.size[1]}", use_container_width=True)

            # Botón de descarga
            buf = io.BytesIO()
            result_image.save(buf, format="PNG")
            st.download_button(
                label="💾 Descargar imagen",
                data=buf.getvalue(),
                file_name="foto_mejorada.png",
                mime="image/png",
                use_container_width=True
            )

# Footer
st.markdown("---")
st.markdown("""
💡 **Consejos:**
- **Foto oscura** → Sube Exposición a +30/+50
- **Mucho ruido** → Sube "Reducir ruido" a 50-80
- **Poco definida** → Sube Nitidez a 40-60
- **Ampliar** → Usa escala x2 o x4
""")
