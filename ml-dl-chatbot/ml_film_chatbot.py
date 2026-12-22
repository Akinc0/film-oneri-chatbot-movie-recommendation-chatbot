import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

class MLFilmChatbot:
    def __init__(self, csv_dosyasi, model_dosyasi='film_model.pkl'):
        self.csv_dosyasi = csv_dosyasi
        self.model_dosyasi = model_dosyasi
        self.df = None
        self.vectorizer = None
        self.film_vektorleri = None
        self.tur_sozlugu = self._tur_sozlugu_olustur()
        
        if os.path.exists(model_dosyasi):
            print("📦 Kaydedilmiş model yükleniyor...")
            self.model_yukle()
        else:
            print("🔧 Yeni model eğitiliyor...")
            self.model_egit()
    
    def _tur_sozlugu_olustur(self):
        return {
            'aksiyon': ['action', 'fight', 'battle', 'combat', 'mission', 'agent', 'spy', 'chase', 'explosion', 'war'],
            'macera': ['adventure', 'journey', 'quest', 'explore', 'discover', 'travel', 'expedition'],
            'korku': ['horror', 'terror', 'scary', 'fear', 'demon', 'ghost', 'haunted', 'evil', 'dark', 'possessed'],
            'gerilim': ['thriller', 'suspense', 'mystery', 'investigation', 'detective', 'crime', 'murder', 'killer'],
            'komedi': ['comedy', 'funny', 'humor', 'laugh', 'hilarious', 'comic'],
            'romantik': ['romance', 'love', 'romantic', 'relationship', 'couple', 'dating', 'wedding'],
            'dram': ['drama', 'emotional', 'tragic', 'life', 'family', 'struggle', 'death'],
            'bilim_kurgu': ['sci-fi', 'science fiction', 'space', 'alien', 'future', 'robot', 'technology', 'time travel'],
            'fantastik': ['fantasy', 'magic', 'wizard', 'dragon', 'mythical', 'supernatural'],
            'animasyon': ['animation', 'animated', 'cartoon', 'kids', 'children', 'family'],
            'suç': ['crime', 'criminal', 'gang', 'mafia', 'heist', 'robbery', 'police'],
            'savaş': ['war', 'military', 'soldier', 'army', 'battle', 'combat'],
            'western': ['western', 'cowboy', 'frontier', 'outlaw'],
            'müzikal': ['musical', 'music', 'song', 'dance', 'singer'],
            'belgesel': ['documentary', 'real', 'true story', 'based on'],
            'biyografi': ['biography', 'biopic', 'life of', 'story of'],
            'spor': ['sport', 'athlete', 'championship', 'competition', 'team', 'game'],
            'tarih': ['history', 'historical', 'period', 'era', 'ancient']
        }
    
    def model_egit(self):
        print("\n📊 Veri yükleniyor...")
        self.df = pd.read_csv(self.csv_dosyasi, encoding='utf-8', on_bad_lines='skip', engine='python')
        self.df = self.df.dropna(subset=['title', 'overview'])
        self.df = self.df.reset_index(drop=True)
        print(f"✅ {len(self.df)} film yüklendi.")
        
        print("\n🔤 Metin vektörleştirme yapılıyor...")
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        self.film_vektorleri = self.vectorizer.fit_transform(self.df['overview'].fillna(''))
        self.film_vektorleri = normalize(self.film_vektorleri)
        
        print(f"✅ {self.film_vektorleri.shape[0]} film, {self.film_vektorleri.shape[1]} özellik ile vektörleştirildi.")
        
        print("\n💾 Model kaydediliyor...")
        self.model_kaydet()
        print("✅ Model başarıyla eğitildi ve kaydedildi!\n")
    
    def model_kaydet(self):
        model_data = {
            'df': self.df,
            'vectorizer': self.vectorizer,
            'film_vektorleri': self.film_vektorleri
        }
        with open(self.model_dosyasi, 'wb') as f:
            pickle.dump(model_data, f)
    
    def model_yukle(self):
        with open(self.model_dosyasi, 'rb') as f:
            model_data = pickle.load(f)
        self.df = model_data['df']
        self.vectorizer = model_data['vectorizer']
        self.film_vektorleri = model_data['film_vektorleri']
        print(f"✅ Model yüklendi: {len(self.df)} film hazır.\n")
    
    def tur_genislet(self, kullanici_girisi):
        kullanici_girisi_lower = kullanici_girisi.lower()
        ek_kelimeler = []
        
        for tur, kelimeler in self.tur_sozlugu.items():
            for kelime in kelimeler:
                if kelime in kullanici_girisi_lower:
                    ek_kelimeler.extend(kelimeler)
                    break
        
        if ek_kelimeler:
            genisletilmis = kullanici_girisi + ' ' + ' '.join(set(ek_kelimeler))
            return genisletilmis
        return kullanici_girisi
    
    def film_oner(self, kullanici_tercihi, top_n=10):
        genisletilmis_tercih = self.tur_genislet(kullanici_tercihi)
        
        kullanici_vektoru = self.vectorizer.transform([genisletilmis_tercih])
        kullanici_vektoru = normalize(kullanici_vektoru)
        
        benzerlik_skorlari = cosine_similarity(kullanici_vektoru, self.film_vektorleri).flatten()
        
        en_iyi_indeksler = benzerlik_skorlari.argsort()[-top_n:][::-1]
        
        oneriler = []
        for idx in en_iyi_indeksler:
            if benzerlik_skorlari[idx] > 0:
                oneriler.append({
                    'baslik': self.df.iloc[idx]['title'],
                    'ozet': self.df.iloc[idx]['overview'],
                    'skor': benzerlik_skorlari[idx]
                })
        
        return oneriler
    
    def chatbot_baslat(self):
        print("=" * 80)
        print("🤖 YAPAY ZEKA DESTEKLİ FİLM ÖNERİ CHATBOT'U 🎬")
        print("=" * 80)
        print("\n💡 Kendi eğitilmiş modelimiz ile akıllı film önerileri!")
        print(f"   📊 Model: {len(self.df)} film üzerinde eğitildi")
        print(f"   🧠 Özellik Sayısı: {self.film_vektorleri.shape[1]}")
        print(f"   🎯 Algoritma: TF-IDF + Cosine Similarity + Tür Genişletme\n")
        
        while True:
            print("\n" + "-" * 80)
            print("Ne tarz bir film izlemek istersiniz?")
            print("-" * 80)
            print("\n🎭 Desteklenen Türler:")
            print("  • Aksiyon ve macera    • Korku ve gerilim")
            print("  • Komedi ve romantik   • Bilim kurgu ve fantastik")
            print("  • Dram ve duygusal     • Animasyon ve aile")
            print("  • Suç ve dedektif      • Savaş ve tarih")
            print()
            print("💬 Örnek: 'Uzayda geçen aksiyon filmleri' veya 'Korkunç gerilim'")
            print("(Çıkmak için 'q' veya 'çıkış' yazın)")
            print()
            
            kullanici_girisi = input("➤ Tercihiniz: ").strip()
            
            if kullanici_girisi.lower() in ['q', 'çıkış', 'exit', 'quit']:
                print("\n👋 Görüşmek üzere! İyi seyirler!")
                break
            
            if not kullanici_girisi:
                print("\n⚠️  Lütfen bir tercih girin.")
                continue
            
            print("\n🧠 Model analiz yapıyor ve en uygun filmleri seçiyor...")
            print()
            
            oneriler = self.film_oner(kullanici_girisi)
            
            if oneriler:
                print("\n" + "=" * 80)
                print(f"✨ SİZİN İÇİN {len(oneriler)} FİLM ÖNERİSİ ✨")
                print("=" * 80)
                
                for i, film in enumerate(oneriler, 1):
                    print(f"\n{i}. 🎥 {film['baslik']}")
                    print(f"   {'─' * 75}")
                    
                    ozet = film['ozet']
                    if len(ozet) > 250:
                        ozet = ozet[:247] + "..."
                    
                    print(f"   📝 {ozet}")
                    
                    skor_yuzde = film['skor'] * 100
                    if skor_yuzde >= 50:
                        emoji = "🔥"
                    elif skor_yuzde >= 30:
                        emoji = "⭐"
                    else:
                        emoji = "✓"
                    
                    print(f"   {emoji} Eşleşme Skoru: {skor_yuzde:.1f}%")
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
        chatbot = MLFilmChatbot('movie_posters_cleaned.csv')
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
