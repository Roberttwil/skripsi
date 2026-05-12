import streamlit as st
import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s
from torchvision import transforms
from PIL import Image

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Sistem Deteksi Tumor Otak",
    page_icon="🧠",
    layout="centered"
)

# --- 1. FUNGSI LOAD MODEL ---
@st.cache_resource
def load_gatekeeper_model(model_path='non_mri_model.pth'):
    """Model 1: Pengecek apakah gambar adalah MRI Otak atau Bukan"""
    try:
        model = efficientnet_v2_s(weights=None)
        # Sesuai dengan arsitektur binary classifier Anda (2 node output)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(model.classifier[1].in_features, 2) 
        )
        state_dict = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error memuat Model Gatekeeper: {e}")
        return None

@st.cache_resource
def load_tumor_model(model_path='best_model.pth'):
    """Model 2: Pengklasifikasi Jenis Tumor (4 Kelas)"""
    try:
        model = efficientnet_v2_s(weights=None)
        # Sesuai dengan arsitektur tumor classifier (4 node output)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(model.classifier[1].in_features, 4)
        )
        state_dict = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error memuat Model Tumor: {e}")
        return None

# --- 2. PREPROCESSING ---
def preprocess_image(image, is_gatekeeper=False):
    if is_gatekeeper:
        transform = transforms.Compose([
              transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        # Preprocessing standar untuk model tumor
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transform(image).unsqueeze(0)

# --- 3. LOGIKA PREDIKSI ---
def check_is_mri(model, image_tensor):
    """Mengembalikan True jika MRI (Label 1), False jika Bukan MRI (Label 0)"""
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)
        
    is_mri = predicted_class.item() == 1 # Asumsi: 1 = MRI, 0 = Bukan MRI
    return is_mri, confidence.item()

def predict_tumor(model, image_tensor):
    """Klasifikasi Jenis Tumor"""
    class_names = {0: 'Glioma', 1: 'Meningioma', 2: 'No Tumor', 3: 'Pituitary'}
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)
    return class_names[predicted_class.item()], confidence.item()

# --- ANTARMUKA PENGGUNA (UI) ---

st.title("🧠 Brain Tumor Classification")
st.markdown("Aplikasi deteksi tumor otak dengan sistem *Gatekeeper* ganda.")
st.markdown("---")

# Load kedua model
gatekeeper_model = load_gatekeeper_model()
tumor_model = load_tumor_model()

images_to_process = [] 

uploaded_files = st.file_uploader(
    "Unggah Citra MRI (Bisa banyak sekaligus)", 
    type=['png', 'jpg', 'jpeg'], 
    accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        try:
            image = Image.open(uploaded_file).convert('RGB')
            images_to_process.append((uploaded_file.name, image))
        except:
            pass

# --- PROSES UTAMA ---
if images_to_process:
    st.success(f"Berhasil memuat **{len(images_to_process)}** gambar.")
    
    # Pratinjau Gambar
    with st.expander("Lihat Pratinjau Gambar"):
        num_cols = 4
        cols = st.columns(num_cols)
        for i, (name, img) in enumerate(images_to_process):
            col_idx = i % num_cols 
            with cols[col_idx]:
                st.image(img, caption=name, use_container_width=True)
    
    st.markdown("---")

    # Tombol Eksekusi
    if gatekeeper_model is not None and tumor_model is not None:
        if st.button("Jalankan Analisis", type="primary", use_container_width=True):
            st.write("### Hasil Analisis")
            
            progress_bar = st.progress(0)
            
            for i, (filename, img) in enumerate(images_to_process):
                with st.container():
                    c1, c2 = st.columns([1, 4])
                    with c1:
                        st.image(img, width=100)
                    with c2:
                        st.markdown(f"**File: {filename}**")
                        
                        # TAHAP 1: Cek apakah ini MRI atau bukan
                        tensor_gate = preprocess_image(img, is_gatekeeper=True)
                        is_mri, conf_mri = check_is_mri(gatekeeper_model, tensor_gate)
                        
                        if not is_mri:
                            # Jika bukan MRI, tolak dan jangan jalankan model tumor
                            st.error(f"❌ **Ditolak:** Citra terdeteksi BUKAN MRI Otak. (Akurasi sistem: {conf_mri*100:.1f}%)")
                        else:
                            # TAHAP 2: Jika lolos, jalankan klasifikasi Tumor
                            tensor_tumor = preprocess_image(img, is_gatekeeper=False)
                            tumor_label, conf_tumor = predict_tumor(tumor_model, tensor_tumor)
                            
                            st.success(f"✅ **Diterima:** Tervalidasi sebagai MRI Otak.")
                            
                            color = "green" if tumor_label == "No Tumor" else "red"
                            st.markdown(f"🔬 **Diagnosa:** :{color}[**{tumor_label}**]")
                            st.caption(f"Tingkat Kepercayaan Model: {conf_tumor*100:.1f}%")
                            st.progress(conf_tumor)
                            
                st.divider()
                progress_bar.progress((i + 1) / len(images_to_process))
            
            st.toast("Analisis Selesai!", icon="✅")

else:
    st.info("Silakan unggah gambar MRI (JPG/PNG) untuk memulai.")