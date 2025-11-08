import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
from datetime import datetime

header = """
<STYLE>
a {
    text-decoration: none;
    color: black;
}
</STYLE>
<p align="center">
    Desenvolvido por: Gian Carlo Fiamoncini
</p>
"""
st.markdown(header, unsafe_allow_html=True)


st.set_page_config(
    page_title="Detector de Olhos e Faces",
    page_icon="👁️",
    layout="wide"
)

if 'history' not in st.session_state:
    st.session_state.history = []

@st.cache_resource
def load_cascades():
    """Carrega os classificadores Haarcascade pré-treinados"""
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    return eye_cascade, face_cascade

def detect_faces_and_eyes(image, eye_cascade, face_cascade, scale_factor, min_neighbors, detect_faces):
    """
    Detecta faces e olhos em uma imagem usando Haarcascade
    
    Args:
        image: Imagem em formato numpy array (BGR)
        eye_cascade: Classificador Haarcascade para olhos
        face_cascade: Classificador Haarcascade para faces
        scale_factor: Fator de escala para detecção
        min_neighbors: Número mínimo de vizinhos
        detect_faces: Se True, detecta faces e olhos dentro delas
    
    Returns:
        Tupla com (imagem com detecções, número de olhos, número de faces)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    result_image = image.copy()
    
    num_faces = 0
    num_eyes = 0
    
    if detect_faces:
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(30, 30)
        )
        num_faces = len(faces)
        
        for (x, y, w, h) in faces:
            cv2.rectangle(result_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(
                result_image, 
                'Face', 
                (x, y-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                (255, 0, 0), 
                2
            )
            
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = result_image[y:y+h, x:x+w]
            
            eyes = eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=(20, 20)
            )
            
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
                cv2.putText(
                    roi_color, 
                    'Olho', 
                    (ex, ey-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.4, 
                    (0, 255, 0), 
                    1
                )
                num_eyes += 1
    else:
        eyes = eye_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(20, 20)
        )
        num_eyes = len(eyes)
        
        for (x, y, w, h) in eyes:
            cv2.rectangle(result_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(
                result_image, 
                'Olho', 
                (x, y-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                (0, 255, 0), 
                2
            )
    
    return result_image, num_eyes, num_faces

def image_to_bytes(image):
    """Converte imagem BGR para bytes PNG"""
    is_success, buffer = cv2.imencode(".png", image)
    if is_success:
        return buffer.tobytes()
    return None

st.title("👁️ Detector de Olhos e Faces com Haarcascade")
st.markdown("**Faça upload de fotografias para detectar olhos e faces automaticamente**")

eye_cascade, face_cascade = load_cascades()

with st.sidebar:
    st.header("⚙️ Parâmetros de Detecção")
    
    detect_faces = st.checkbox(
        "Detectar faces também",
        value=True,
        help="Quando ativado, detecta faces primeiro e procura olhos dentro delas para melhor precisão"
    )
    
    st.divider()
    
    scale_factor = st.slider(
        "Scale Factor",
        min_value=1.01,
        max_value=2.0,
        value=1.1,
        step=0.01,
        help="Fator de redução da imagem em cada escala. Valores menores são mais precisos mas mais lentos."
    )
    
    min_neighbors = st.slider(
        "Min Neighbors",
        min_value=1,
        max_value=10,
        value=5,
        help="Quantos vizinhos cada retângulo deve ter. Valores maiores reduzem falsos positivos."
    )
    
    st.divider()
    
    if st.button("🗑️ Limpar Histórico"):
        st.session_state.history = []
        st.rerun()
    
    st.caption(f"📊 Imagens no histórico: {len(st.session_state.history)}")

uploaded_files = st.file_uploader(
    "Escolha uma ou mais imagens...", 
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help="Faça upload de uma ou múltiplas fotografias para processamento em lote"
)

if uploaded_files:
    st.subheader(f"📦 Processando {len(uploaded_files)} imagem(ns)...")
    
    progress_bar = st.progress(0)
    
    for idx, uploaded_file in enumerate(uploaded_files):
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        with st.spinner(f'Processando {uploaded_file.name}...'):
            result_image, num_eyes, num_faces = detect_faces_and_eyes(
                image, 
                eye_cascade, 
                face_cascade, 
                scale_factor, 
                min_neighbors,
                detect_faces
            )
        
        st.session_state.history.append({
            'filename': uploaded_file.name,
            'timestamp': datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            'original': image,
            'processed': result_image,
            'num_eyes': num_eyes,
            'num_faces': num_faces,
            'detect_faces': detect_faces
        })
        
        progress_bar.progress((idx + 1) / len(uploaded_files))
    
    st.success(f"✅ {len(uploaded_files)} imagem(ns) processada(s) com sucesso!")
    progress_bar.empty()

if st.session_state.history:
    st.divider()
    st.subheader("🖼️ Galeria de Imagens Processadas")
    
    for idx, item in enumerate(reversed(st.session_state.history)):
        with st.expander(f"📷 {item['filename']} - {item['timestamp']}", expanded=(idx == 0)):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Imagem Original**")
                st.image(cv2.cvtColor(item['original'], cv2.COLOR_BGR2RGB), use_container_width=True)
            
            with col2:
                st.markdown("**Detecções**")
                st.image(cv2.cvtColor(item['processed'], cv2.COLOR_BGR2RGB), use_container_width=True)
            
            col3, col4, col5 = st.columns(3)
            
            with col3:
                if item['detect_faces']:
                    st.metric("👤 Faces", item['num_faces'])
            
            with col4:
                st.metric("👁️ Olhos", item['num_eyes'])
            
            with col5:
                img_bytes = image_to_bytes(item['processed'])
                if img_bytes:
                    st.download_button(
                        label="💾 Exportar",
                        data=img_bytes,
                        file_name=f"detectado_{item['filename']}",
                        mime="image/png",
                        key=f"download_{idx}"
                    )
else:
    st.info("👆 Faça upload de uma ou mais imagens para começar a detecção")
    
    st.markdown("---")
    st.markdown("""
    ### 🎯 Como usar:
    1. **Ajuste os parâmetros** na barra lateral (opcional)
        - Ative/desative a detecção de faces
        - Ajuste o Scale Factor e Min Neighbors para melhor precisão
    2. **Faça upload** de uma ou múltiplas imagens
    3. **Visualize** as detecções na galeria
    4. **Exporte** as imagens processadas usando o botão de download
    
    ### 📊 Funcionalidades:
    - ✅ Detecção de olhos com Haarcascade
    - ✅ Detecção de faces para melhor contexto
    - ✅ Ajuste de parâmetros em tempo real
    - ✅ Processamento em lote de múltiplas imagens
    - ✅ Galeria com histórico da sessão
    - ✅ Exportação de imagens processadas
    """)

with st.sidebar:
    st.divider()
    with st.expander("ℹ️ Sobre o Haarcascade"):
        st.markdown("""
        **Como funciona?**
        
        O algoritmo Haarcascade usa características Haar para detectar objetos em imagens. 
        Os modelos foram pré-treinados com milhares de imagens para reconhecer padrões característicos.
        
        **Modelos utilizados:**
        - `haarcascade_eye.xml` - Detecção de olhos
        - `haarcascade_frontalface_default.xml` - Detecção de faces frontais
        """)

footer = """
<STYLE>
a {
    text-decoration: none;
    color: black;
}
</STYLE>
<p align="center">
    Desenvolvido por: Gian Carlo Fiamoncini
</p>
"""
st.markdown(footer, unsafe_allow_html=True)
