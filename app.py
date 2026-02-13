import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px

# Configuration de la page
st.set_page_config(page_title="Compteur Edge AI Dashboard", layout="wide")

# --- CHARGEMENT DU MODÈLE ---
@st.cache_resource
def load_model():
    # Chargement de l'interpréteur TFLite
    interpreter = tf.lite.Interpreter(model_path='edge_meter_model_quant.tflite')
    interpreter.allocate_tensors()
    return interpreter

def predict(image, interpreter):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Prétraitement de l'image (redimensionnement à 20x32 comme à l'entraînement)
    img = image.convert("RGB").resize((20, 32))
    img_array = np.array(img, dtype=np.float32)
    
    # Gestion de la quantification si le modèle est en int8
    if input_details[0]['dtype'] == np.int8:
        scale, zero_point = input_details[0]["quantization"]
        img_input = (img_array / scale + zero_point).astype(np.int8)
    else:
        img_input = img_array
    
    img_input = np.expand_dims(img_input, axis=0)
    
    # Exécution de l'inférence
    interpreter.set_tensor(input_details[0]['index'], img_input)
    interpreter.invoke()

    # Récupération et post-traitement des résultats
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]
    if output_details[0]['dtype'] == np.int8:
        o_scale, o_zero_point = output_details[0]["quantization"]
        output_data = (output_data.astype(np.float32) - o_zero_point) * o_scale
    
    return output_data

# --- INTERFACE STREAMLIT ---
st.title("Lecture de Compteur (Edge AI)")
st.markdown("---")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Input")
    uploaded_file = st.file_uploader("Choisir une image de chiffre...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        # CORRECTION : Utilisation de width="content" au lieu de None ou use_container_width
        st.image(image, caption="Image source", width="content") 
        
        if st.button("Lancer la prédiction"):
            interpreter = load_model()
            results = predict(image, interpreter)
            
            # Stockage en session pour le dashboard
            st.session_state['last_result'] = results
            st.session_state['predicted_class'] = np.argmax(results)

with col2:
    st.header("Dashboard de Prédiction")
    
    if 'last_result' in st.session_state:
        res = st.session_state['last_result']
        pred_class = st.session_state['predicted_class']
        
        # Gestion dynamique du label (NaN ou Chiffre)
        label = "NaN" if pred_class == 10 else str(pred_class)
        
        # Affichage de la métrique principale
        st.metric(label="Chiffre Détecté", value=label, delta=f"{res[pred_class]*100:.2f}% de confiance")
        
        # --- CORRECTION DE L'ERREUR DE LONGUEUR ---
        # On définit les étiquettes possibles
        all_labels = [str(i) for i in range(10)] + ["NaN"]
        # On ajuste la liste à la taille réelle des résultats du modèle
        labels = all_labels[:len(res)]
        
        # Création du DataFrame pour le graphique
        df_res = pd.DataFrame({'Chiffre': labels, 'Confiance': res})
        
        # Graphique interactif
        fig = px.bar(df_res, x='Chiffre', y='Confiance', 
                     title="Distribution de confiance par classe",
                     color='Confiance', color_continuous_scale='Blues')
        # CORRECTION : Utilisation de theme="streamlit" pour l'affichage
        st.plotly_chart(fig, theme="streamlit")
        
        # Analyse de fiabilité rapide
        if res[pred_class] < 0.7:
            st.warning("Attention : Le niveau de confiance est faible. Vérifiez l'éclairage de l'image.")
        else:
            st.success("Lecture fiable détectée.")
    else:
        st.info("Veuillez charger une image et cliquer sur 'Lancer la prédiction'.")

# --- SECTION TECHNIQUE ---
st.markdown("---")
st.subheader("Détails techniques de l'inférence")
if uploaded_file:
    st.write(f"Format image: {image.size} | Mode: {image.mode}")