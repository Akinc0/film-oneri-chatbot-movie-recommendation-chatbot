import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

class RAGFilmChatbot:
    def __init__(self, csv_dosyasi='movie_posters_cleaned.csv', model_name='all-MiniLM-L6-v2'):
        self.csv_dosyasi = csv_dosyasi
        self.model_name = model_name
        self.df = None
        self.model = None
        self.index = None
        self.embeddings = None
        
        print("=" * 80)
        print("🎬 RAG FİLM ÖNERİ CHATBOT'U")
        print("=" * 80)
        print("\n💡 Retrieval Augmented Generation ile çalışıyor")
        print("   ✓ Eğitim gerektirmez")
        print("   ✓ Gerçek film bilgilerini kullanır")
        print("   ✓ Anında hazır\n")
        
        self._veri_yukle()
        self._model_yukle()
        self._index_olustur()
        
    def _veri_yukle(self):
        print("📚 Film veritabanı yükleniyor...")
        self.df = pd.read_csv(self.csv_dosyasi, encoding='utf-8', on_bad_lines='skip', engine='python')
        self.df = self.df.dropna(subset=['title', 'overview'])
        self.df = self.df.reset_index(drop=True)
        print(f"✅ {len(self.df)} film yüklendi\n")
        
    def _model_yukle(self):
        print("🤖 Embedding modeli yükleniyor...")
        print(f"   Model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        print("✅ Model hazır\n")
        
    def _index_olustur(self):
        index_file = 'faiss_index.pkl'
        embeddings_file = 'film_embeddings.pkl'
        
        if os.path.exists(index_file) and os.path.exists(embeddings_file):
            print("📦 Mevcut index yükleniyor...")
            with open(index_file, 'rb') as f:
                self.index = pickle.load(f)
            with open(embeddings_file, 'rb') as f:
                self.embeddings = pickle.load(f)
            print("✅ Index yüklendi\n")
        else:
            print("🔧 Film embedding'leri oluşturuluyor...")
            film_texts = []
            for idx, row in self.df.iterrows():
                text = f"{row['title']}: {row['overview']}"
                film_texts.append(text)
                if (idx + 1) % 1000 == 0:
                    print(f"   İşlenen: {idx + 1}/{len(self.df)} film")
            
            self.embeddings = self.model.encode(film_texts, show_progress_bar=True)
            
            print("\n🗂️  FAISS index oluşturuluyor...")
            dimension = self.embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
            
            normalized_embeddings = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            self.index.add(normalized_embeddings.astype('float32'))
            
            print("💾 Index kaydediliyor...")
            with open(index_file, 'wb') as f:
                pickle.dump(self.index, f)
            with open(embeddings_file, 'wb') as f:
                pickle.dump(self.embeddings, f)
            
            print("✅ Index oluşturuldu ve kaydedildi\n")
    
    def film_ara(self, sorgu, top_k=5):
        sorgu_embedding = self.model.encode([sorgu])
        normalized_query = sorgu_embedding / np.linalg.norm(sorgu_embedding, axis=1, keepdims=True)
        
        distances, indices = self.index.search(normalized_query.astype('float32'), top_k)
        
        sonuclar = []
        for i, idx in enumerate(indices[0]):
            film = self.df.iloc[idx]
            sonuclar.append({
                'baslik': film['title'],
                'ozet': film['overview'],
                'skor': float(distances[0][i])
            })
        
        return sonuclar
    
    def yanit_olustur(self, sorgu, filmler):
        if not filmler:
            return "Üzgünüm, tercihinize uygun film bulunamadı."
        
        yanit = f"'{sorgu}' için önerilerim:\n\n"
        
        for i, film in enumerate(filmler, 1):
            yanit += f"{i}. 🎬 **{film['baslik']}**\n"
            
            ozet = film['ozet']
            if len(ozet) > 200:
                ozet = ozet[:197] + "..."
            
            yanit += f"   📝 {ozet}\n"
            yanit += f"   ⭐ Uygunluk: {film['skor']*100:.1f}%\n\n"
        
        return yanit
    
    def sohbet_et(self, kullanici_sorgusu, top_k=5):
        filmler = self.film_ara(kullanici_sorgusu, top_k)
        yanit = self.yanit_olustur(kullanici_sorgusu, filmler)
        return yanit
    
    def chatbot_baslat(self):
        print("=" * 80)
        print("💬 SOHBET MODU BAŞLATILDI")
        print("=" * 80)
        print("\n💡 RAG sistemi film önerileri için hazır!")
        print("   Örnek sorular:")
        print("   • 'Korku filmi öner'")
        print("   • 'Aksiyon filmleri istiyorum'")
        print("   • 'Bilim kurgu filmleri'")
        print("   • 'Mission Impossible gibi filmler'")
        print("\n(Çıkmak için 'q' veya 'çıkış' yazın)\n")
        
        while True:
            print("-" * 80)
            kullanici_girisi = input("➤ Siz: ").strip()
            
            if kullanici_girisi.lower() in ['q', 'çıkış', 'exit', 'quit']:
                print("\n👋 Görüşmek üzere! İyi seyirler!")
                break
            
            if not kullanici_girisi:
                print("⚠️  Lütfen bir soru sorun.")
                continue
            
            print("\n🔍 Film veritabanında aranıyor...\n")
            
            try:
                yanit = self.sohbet_et(kullanici_girisi, top_k=5)
                print(yanit)
            except Exception as e:
                print(f"❌ Hata: {e}\n")

def main():
    try:
        chatbot = RAGFilmChatbot('movie_posters_cleaned.csv')
        chatbot.chatbot_baslat()
    except FileNotFoundError:
        print("❌ Hata: 'movie_posters_cleaned.csv' dosyası bulunamadı!")
    except Exception as e:
        print(f"❌ Bir hata oluştu: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
