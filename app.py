import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

st.set_page_config(page_title="MejoraFoto", page_icon="camera", layout="wide")

def denoise_image(img, strength):
    if strength <= 0:
        return img
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    h = max(1, int(strength / 10))
    result = cv2.fastNlMeansDenoisingColored(img_bgr, None, h, h, 7, 21)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

def sharpen_image(img, strength):
    if strength <= 0:
        return img
    amount = strength / 100.0
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), 3)
    result = cv2.addWeighted(img_bgr, 1 + amount, blurred, -amount, 0)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

def adjust_exposure(img, value):
    if value == 0:
        return img
    factor = 1 + (value / 100.0)
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

def adjust_contrast(img, value):
    if value == 0:
        return img
    factor = 1 + (value / 100.0)
    mean = np.mean(img)
    return np.clip((img.astype(np.float32) - mean) * factor + mean, 0, 255).astype(np.uint8)

def upscale_image(img, scale):
    if scale <= 1:
        return img
    h, w = img.shape[:2]
    new_w, new_h = int(w * scale), int(h * scale)
    pil_img = Image.fromarray(img)
    pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
    return np.array(pil_img)

st.title("MejoraFoto")
st.write("Mejora tus fotos con ajustes profesionales")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Sube tu foto")
    uploaded_file = st.file_uploader("Selecciona una imagen", type=['png', 'jpg', 'jpeg', 'webp'])

    if uploaded_file:
        image = Image.open(uploaded_file)
        # Convertir a RGB si es necesario
        if image.mode != 'RGB':
            image = image.convert('RGB')
        img_array = np.array(image)
        w, h = image.size
        # Crear preview pequeno para mostrar
        max_preview = 800
        if w > max_preview or h > max_preview:
            ratio = min(max_preview/w, max_preview/h)
            preview = image.resize((int(w*ratio), int(h*ratio)), Image.LANCZOS)
        else:
            preview = image
        st.image(preview, caption="Original: " + str(w) + "x" + str(h))

with col2:
    st.subheader("Ajustes")
    exposure = st.slider("Exposicion", -100, 100, 0)
    contrast = st.slider("Contraste", -100, 100, 0)
    denoise = st.slider("Reducir ruido", 0, 100, 30)
    sharpness = st.slider("Nitidez", 0, 100, 20)
    scale = st.radio("Escalar", [1, 2, 4], horizontal=True)

if uploaded_file:
    if st.button("Mejorar Foto"):
        with st.spinner("Procesando..."):
            img = img_array.copy()
            img = adjust_exposure(img, exposure)
            img = adjust_contrast(img, contrast)
            img = denoise_image(img, denoise)
            if scale > 1:
                img = upscale_image(img, scale)
            img = sharpen_image(img, sharpness)

            st.subheader("Resultado")
            result_image = Image.fromarray(img)
            rw, rh = result_image.size
            # Crear preview del resultado
            if rw > 800 or rh > 800:
                ratio = min(800/rw, 800/rh)
                result_preview = result_image.resize((int(rw*ratio), int(rh*ratio)), Image.LANCZOS)
            else:
                result_preview = result_image
            st.image(result_preview, caption="Mejorada: " + str(rw) + "x" + str(rh))

            buf = io.BytesIO()
            result_image.save(buf, format="PNG")
            st.download_button(
                label="Descargar imagen",
                data=buf.getvalue(),
                file_name="foto_mejorada.png",
                mime="image/png"
            )
