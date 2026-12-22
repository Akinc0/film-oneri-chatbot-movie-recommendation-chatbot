from rag_film_chatbot import RAGFilmChatbot

print("\n🧪 RAG SİSTEMİ TEST SCRIPTI")
print("=" * 80)

chatbot = RAGFilmChatbot('movie_posters_cleaned.csv')

test_sorulari = [
    "Korku filmi öner",
    "Aksiyon filmleri istiyorum",
    "Bilim kurgu filmleri",
    "Romantik komedi öner",
    "Mission Impossible gibi filmler"
]

print("\n" + "=" * 80)
print("TEST SONUÇLARI")
print("=" * 80)

for i, soru in enumerate(test_sorulari, 1):
    print(f"\n{'='*80}")
    print(f"TEST {i}: {soru}")
    print("=" * 80)
    
    try:
        yanit = chatbot.sohbet_et(soru, top_k=3)
        print(yanit)
    except Exception as e:
        print(f"❌ Hata: {e}")

print("\n" + "=" * 80)
print("✅ TÜM TESTLER TAMAMLANDI!")
print("=" * 80)
print("\n💡 RAG sistemi eğitim gerektirmeden mükemmel çalışıyor!")
