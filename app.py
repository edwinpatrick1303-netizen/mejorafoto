import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import base64

st.set_page_config(page_title="MejoraFoto", page_icon="camera", layout="wide")

# CSS para el slider de comparacion
st.markdown("""
<style>
.comparison-container {
    position: relative;
    width: 100%;
    max-width: 800px;
    margin: 0 auto;
    overflow: hidden;
    border-radius: 10px;
}
.comparison-container img {
    width: 100%;
    display: block;
}
.img-wrapper {
    position: absolute;
    top: 0;
    left: 0;
    height: 100%;
    overflow: hidden;
    width: 50%;
}
.comparison-slider {
    position: absolute;
    top: 0;
    left: 50%;
    width: 4px;
    height: 100%;
    background: white;
    cursor: ew-resize;
    z-index: 10;
}
.slider-button {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 40px;
    height: 40px;
    background: white;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: bold;
    box-shadow: 0 2px 10px rgba(0,0,0,0.3);
}
.label-original, .label-mejorada {
    position: absolute;
    top: 10px;
    padding: 5px 15px;
    background: rgba(0,0,0,0.7);
    color: white;
    border-radius: 5px;
    font-weight: bold;
}
.label-original { left: 10px; }
.label-mejorada { right: 10px; }
</style>
""", unsafe_allow_html=True)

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

def image_to_base64(img):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=85)
    return base64.b64encode(buf.getvalue()).decode()

def create_comparison_slider(img_original, img_mejorada, slider_pos=50):
    b64_original = image_to_base64(img_original)
    b64_mejorada = image_to_base64(img_mejorada)

    html = f"""
    <div class="comparison-container" id="comparison">
        <img src="data:image/jpeg;base64,{b64_mejorada}" alt="Mejorada" style="width:100%">
        <div class="img-wrapper" id="img-wrapper" style="width:{slider_pos}%">
            <img src="data:image/jpeg;base64,{b64_original}" alt="Original" style="width:100%">
        </div>
        <div class="comparison-slider" id="slider" style="left:{slider_pos}%">
            <div class="slider-button">â†”</div>
        </div>
        <div class="label-original">ORIGINAL</div>
        <div class="label-mejorada">MEJORADA</div>
    </div>
    <script>
        const container = document.getElementById('comparison');
        const slider = document.getElementById('slider');
        const wrapper = document.getElementById('img-wrapper');
        let isDragging = false;

        function updateSlider(x) {{
            const rect = container.getBoundingClientRect();
            let pos = (x - rect.left) / rect.width * 100;
            pos = Math.max(0, Math.min(100, pos));
            slider.style.left = pos + '%';
            wrapper.style.width = pos + '%';
        }}

        slider.addEventListener('mousedown', () => isDragging = true);
        document.addEventListener('mouseup', () => isDragging = false);
        document.addEventListener('mousemove', (e) => {{
            if (isDragging) updateSlider(e.clientX);
        }});

        container.addEventListener('touchstart', (e) => {{
            isDragging = true;
            updateSlider(e.touches[0].clientX);
        }});
        container.addEventListener('touchmove', (e) => {{
            if (isDragging) updateSlider(e.touches[0].clientX);
        }});
        document.addEventListener('touchend', () => isDragging = false);

        container.addEventListener('click', (e) => updateSlider(e.clientX));
    </script>
    """
    return html

st.title("MejoraFoto")
st.write("Mejora tus fotos con ajustes profesionales")

# Inicializar estado
if 'processed' not in st.session_state:
    st.session_state.processed = False
if 'result_image' not in st.session_state:
    st.session_state.result_image = None
if 'original_image' not in st.session_state:
    st.session_state.original_image = None

col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("Ajustes")
    exposure = st.slider("Exposicion", -100, 100, 0)
    contrast = st.slider("Contraste", -100, 100, 0)
    denoise = st.slider("Reducir ruido", 0, 100, 30)
    sharpness = st.slider("Nitidez", 0, 100, 20)
    scale = st.radio("Escalar", [1, 2, 4], horizontal=True)

    process_btn = st.button("Mejorar Foto", type="primary", use_container_width=True)

with col1:
    st.subheader("Imagen")
    uploaded_file = st.file_uploader("Selecciona una imagen", type=['png', 'jpg', 'jpeg', 'webp'])

    if uploaded_file:
        image = Image.open(uploaded_file)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        img_array = np.array(image)
        w, h = image.size

        # Crear preview
        max_size = 800
        if w > max_size or h > max_size:
            ratio = min(max_size/w, max_size/h)
            preview_size = (int(w*ratio), int(h*ratio))
            preview = image.resize(preview_size, Image.LANCZOS)
            preview_array = np.array(preview)
        else:
            preview = image
            preview_array = img_array

        st.session_state.original_image = preview_array

        # Procesar si se presiono el boton
        if process_btn:
            with st.spinner("Procesando imagen..."):
                img = preview_array.copy()
                img = adjust_exposure(img, exposure)
                img = adjust_contrast(img, contrast)
                img = denoise_image(img, denoise)
                if scale > 1:
                    img = upscale_image(img, scale)
                img = sharpen_image(img, sharpness)
                st.session_state.result_image = img
                st.session_state.processed = True

        # Mostrar comparacion o imagen original
        if st.session_state.processed and st.session_state.result_image is not None:
            st.write("Desliza para comparar:")
            slider_pos = st.slider("Posicion", 0, 100, 50, label_visibility="collapsed")
            html = create_comparison_slider(
                st.session_state.original_image,
                st.session_state.result_image,
                slider_pos
            )
            st.components.v1.html(html, height=600)

            # Info y descarga
            rh, rw = st.session_state.result_image.shape[:2]
            st.success(f"Original: {w}x{h} -> Mejorada: {rw}x{rh}")

            result_pil = Image.fromarray(st.session_state.result_image)
            buf = io.BytesIO()
            result_pil.save(buf, format="PNG")
            st.download_button(
                label="Descargar imagen mejorada",
                data=buf.getvalue(),
                file_name="foto_mejorada.png",
                mime="image/png",
                use_container_width=True
            )
        else:
            st.image(preview, caption=f"Original: {w}x{h}")
