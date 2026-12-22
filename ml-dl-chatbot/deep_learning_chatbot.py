import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

class DeepLearningFilmChatbot:
    def __init__(self, csv_dosyasi, model_dosyasi='deep_film_model.h5'):
        self.csv_dosyasi = csv_dosyasi
        self.model_dosyasi = model_dosyasi
        self.vectorizer_dosyasi = 'vectorizer.pkl'
        self.df = None
        self.vectorizer = None
        self.model = None
        self.film_embeddings = None
        
        print("📚 Veri yükleniyor...")
        self._veri_yukle()
        
        if os.path.exists(model_dosyasi) and os.path.exists(self.vectorizer_dosyasi):
            print("📦 Eğitilmiş model yükleniyor...")
            self.model_yukle()
        else:
            print("🔧 Yeni deep learning modeli eğitiliyor...")
            self.model_egit()
    
    def _veri_yukle(self):
        self.df = pd.read_csv(self.csv_dosyasi, encoding='utf-8', on_bad_lines='skip', engine='python')
        self.df = self.df.dropna(subset=['title', 'overview'])
        self.df = self.df.reset_index(drop=True)
        print(f"✅ {len(self.df)} film yüklendi.\n")
    
    def _neural_network_olustur(self, input_dim):
        model = keras.Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dense(128, activation='relu'),
            layers.Dense(256, activation='relu'),
            layers.Dense(input_dim, activation='linear')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def model_egit(self):
        print("🔤 Metin vektörleştirme yapılıyor...")
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        film_vektorleri = self.vectorizer.fit_transform(self.df['overview'].fillna(''))
        film_vektorleri = normalize(film_vektorleri.toarray())
        
        print(f"✅ {film_vektorleri.shape[0]} film, {film_vektorleri.shape[1]} özellik ile vektörleştirildi.")
        
        print("\n🧠 Neural Network oluşturuluyor...")
        self.model = self._neural_network_olustur(film_vektorleri.shape[1])
        
        print("\n📊 Model Mimarisi:")
        self.model.summary()
        
        print("\n🎯 Model eğitiliyor (Autoencoder yaklaşımı)...")
        X_train, X_val = train_test_split(film_vektorleri, test_size=0.2, random_state=42)
        
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
        
        history = self.model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val),
            epochs=50,
            batch_size=32,
            callbacks=[early_stopping],
            verbose=1
        )
        
        print("\n✅ Model eğitimi tamamlandı!")
        
        print("\n🔮 Film embedding'leri oluşturuluyor...")
        encoder = keras.Model(
            inputs=self.model.input,
            outputs=self.model.layers[4].output
        )
        self.film_embeddings = encoder.predict(film_vektorleri, verbose=0)
        
        print("\n💾 Model kaydediliyor...")
        self.model_kaydet()
        print("✅ Model başarıyla eğitildi ve kaydedildi!\n")
    
    def model_kaydet(self):
        self.model.save(self.model_dosyasi)
        
        with open(self.vectorizer_dosyasi, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'film_embeddings': self.film_embeddings
            }, f)
    
    def model_yukle(self):
        self.model = keras.models.load_model(self.model_dosyasi)
        
        with open(self.vectorizer_dosyasi, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.film_embeddings = data['film_embeddings']
        
        print(f"✅ Model yüklendi: {len(self.df)} film hazır.\n")
    
    def film_oner(self, kullanici_tercihi, top_n=10):
        kullanici_vektoru = self.vectorizer.transform([kullanici_tercihi])
        kullanici_vektoru = normalize(kullanici_vektoru.toarray())
        
        encoder = keras.Model(
            inputs=self.model.input,
            outputs=self.model.layers[4].output
        )
        kullanici_embedding = encoder.predict(kullanici_vektoru, verbose=0)
        
        benzerlikler = np.dot(self.film_embeddings, kullanici_embedding.T).flatten()
        
        en_iyi_indeksler = benzerlikler.argsort()[-top_n:][::-1]
        
        oneriler = []
        for idx in en_iyi_indeksler:
            if benzerlikler[idx] > 0:
                oneriler.append({
                    'baslik': self.df.iloc[idx]['title'],
                    'ozet': self.df.iloc[idx]['overview'],
                    'skor': float(benzerlikler[idx])
                })
        
        return oneriler
    
    def chatbot_baslat(self):
        print("=" * 80)
        print("🧠 DEEP LEARNING FİLM ÖNERİ CHATBOT'U 🎬")
        print("=" * 80)
        print("\n💡 Neural Network ile eğitilmiş akıllı film önerileri!")
        print(f"   📊 Eğitim Verisi: {len(self.df)} film")
        print(f"   🧠 Model: {self.model.count_params():,} parametre")
        print(f"   🎯 Algoritma: Autoencoder + Deep Neural Network\n")
        
        while True:
            print("\n" + "-" * 80)
            print("Ne tarz bir film izlemek istersiniz?")
            print("-" * 80)
            print("\n🎭 Örnekler:")
            print("  • 'Uzayda geçen aksiyon filmleri'")
            print("  • 'Korkunç ve gerilimli filmler'")
            print("  • 'Romantik komedi'")
            print("  • 'Ailecek izlenebilecek animasyon'")
            print()
            print("(Çıkmak için 'q' veya 'çıkış' yazın)")
            print()
            
            kullanici_girisi = input("➤ Tercihiniz: ").strip()
            
            if kullanici_girisi.lower() in ['q', 'çıkış', 'exit', 'quit']:
                print("\n👋 Görüşmek üzere! İyi seyirler!")
                break
            
            if not kullanici_girisi:
                print("\n⚠️  Lütfen bir tercih girin.")
                continue
            
            print("\n🧠 Deep Learning modeli analiz yapıyor...")
            print()
            
            oneriler = self.film_oner(kullanici_girisi)
            
            if oneriler:
                print("\n" + "=" * 80)
                print(f"✨ NEURAL NETWORK ÖNERİLERİ ({len(oneriler)} FİLM) ✨")
                print("=" * 80)
                
                for i, film in enumerate(oneriler, 1):
                    print(f"\n{i}. 🎥 {film['baslik']}")
                    print(f"   {'─' * 75}")
                    
                    ozet = film['ozet']
                    if len(ozet) > 250:
                        ozet = ozet[:247] + "..."
                    
                    print(f"   📝 {ozet}")
                    
                    skor_normalize = (film['skor'] / max([f['skor'] for f in oneriler])) * 100
                    
                    if skor_normalize >= 80:
                        emoji = "🔥"
                    elif skor_normalize >= 60:
                        emoji = "⭐"
                    else:
                        emoji = "✓"
                    
                    print(f"   {emoji} Neural Network Skoru: {skor_normalize:.1f}%")
            else:
                print("\n❌ Üzgünüm, tercihinize uygun film bulunamadı.")
                print("   Lütfen farklı bir tercih deneyin.")
            
            print("\n" + "=" * 80)
            devam = input("\nBaşka bir film önerisi ister misiniz? (e/h): ").strip().lower()
            if devam in ['h', 'hayır', 'n', 'no']:
                print("\n👋 Görüşmek üzere! İyi seyirler!")
                break

def main():
    try:
        chatbot = DeepLearningFilmChatbot('movie_posters_cleaned.csv')
        chatbot.chatbot_baslat()
    except FileNotFoundError:
        print("❌ Hata: 'movie_posters_cleaned.csv' dosyası bulunamadı!")
        print("   Lütfen dosyanın aynı klasörde olduğundan emin olun.")
    except Exception as e:
        print(f"❌ Bir hata oluştu: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
