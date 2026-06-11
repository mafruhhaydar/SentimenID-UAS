import streamlit as st
import joblib
import pandas as pd
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# ====================== LOAD MODEL ======================
@st.cache_resource
def load_model():
    model = joblib.load('sentiment_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    return model, vectorizer

model, vectorizer = load_model()
factory = StemmerFactory()
stemmer = factory.create_stemmer()

def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = stemmer.stem(text)
    return text

# ====================== CONFIG ======================
st.set_page_config(page_title="SentimenID", layout="wide")
st.title("🛍️ SentimenID - Analisis Sentimen Ulasan E-commerce")
st.markdown("**Tugas UAS Data Mining** | Logistic Regression + TF-IDF")

menu = st.sidebar.selectbox("Pilih Menu", 
    ["🏠 Home", "🔍 Prediksi Sentimen", "📊 Dashboard", "☁️ WordCloud", "📁 Upload CSV"])

# ====================== MENU ======================
if menu == "🏠 Home":
    st.success("✅ Model sudah berhasil dimuat!")
    st.write("### Selamat datang di SentimenID")
    st.info("Gunakan menu di sebelah kiri untuk mencoba fitur lainnya.")

elif menu == "🔍 Prediksi Sentimen":
    st.subheader("Masukkan Ulasan Produk")
    text = st.text_area("Ketik ulasan di sini:", height=150)
    
    if st.button("🔍 Analisis Sentimen", type="primary"):
        if text.strip():
            with st.spinner("Menganalisis..."):
                cleaned = clean_text(text)
                vector = vectorizer.transform([cleaned])
                pred = model.predict(vector)[0]
                proba = model.predict_proba(vector).max()
                
                if pred == "Positive":
                    st.success(f"**Sentimen: POSITIF** ({proba:.2%})")
                else:
                    st.error(f"**Sentimen: NEGATIF** ({proba:.2%})")
        else:
            st.warning("Masukkan ulasan!")

elif menu == "📊 Dashboard":
    try:
        df = pd.read_csv('PRDECT-ID Dataset.csv')
        st.write(f"**Total Data:** {len(df)} ulasan")
        st.bar_chart(df['Sentiment'].value_counts())
    except:
        st.error("Dataset utama tidak ditemukan.")

elif menu == "☁️ WordCloud":
    try:
        df = pd.read_csv('PRDECT-ID Dataset.csv')
        text_all = ' '.join(df['Customer Review'].dropna())
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text_all)
        fig, ax = plt.subplots(figsize=(10,5))
        ax.imshow(wordcloud)
        ax.axis('off')
        st.pyplot(fig)
    except:
        st.error("Dataset tidak ditemukan.")

elif menu == "📁 Upload CSV":
    st.subheader("Analisis Massal Ulasan")
    uploaded_file = st.file_uploader("Upload file CSV ulasan Anda", type=["csv"])
    
    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        st.write("**Preview Data:**")
        st.dataframe(df_upload.head())
        
        # Deteksi kolom review secara otomatis
        review_col = None
        possible_cols = ['Customer Review', 'review', 'Review', 'reviewTitle', 'text', 'ulasan', 'comment']
        for col in df_upload.columns:
            if col.lower() in [c.lower() for c in possible_cols]:
                review_col = col
                break
        
        if review_col:
            st.success(f"Kolom review terdeteksi: **{review_col}**")
            
            if st.button("Analisis Semua Ulasan"):
                with st.spinner("Menganalisis semua ulasan..."):
                    df_upload['clean_text'] = df_upload[review_col].apply(clean_text)
                    df_upload['Sentiment_Pred'] = model.predict(vectorizer.transform(df_upload['clean_text']))
                    
                    st.success(f"Berhasil menganalisis {len(df_upload)} ulasan!")
                    st.write(df_upload[[review_col, 'Sentiment_Pred']].head(10))
                    
                    # Download hasil
                    csv = df_upload.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download Hasil Analisis", csv, "hasil_sentimen.csv", "text/csv")
        else:
            st.error("Tidak menemukan kolom review. Kolom yang tersedia: " + str(list(df_upload.columns)))

st.caption("UAS Data Mining | Ahmad Ilyasa' Al Firdaus & Muhamad Mafruh Haydar")