# Film Öneri Chatbot'u: ML, Derin Öğrenme ve RAG / Movie Recommendation Chatbot: ML, Deep Learning and RAG

[Türkçe](#türkçe) | [English](#english)

---

## Türkçe

Bu projede, kullanıcının yazdığı isteğe göre ("uzayda geçen aksiyon filmleri", "korku filmi öner" gibi) film öneren bir chatbot'u üç farklı yöntemle geliştirdim. Üç yöntemde de aynı film veri setini kullandım. Böylece klasik makine öğrenmesi, derin öğrenme ve RAG yaklaşımlarının aynı problemde nasıl davrandığını karşılaştırabildim. Projeyi yüksek lisans derslerim için hazırladım.

### Üç yaklaşım

**1. Makine öğrenmesi** (`ml-dl-chatbot/ml_film_chatbot.py`)
Film özetlerini TF-IDF ile vektörlere çeviriyorum, kullanıcının isteğine kosinüs benzerliğiyle en yakın filmleri buluyorum. Türkçe tür sözcüklerini ("korku", "aksiyon" gibi) İngilizce anahtar kelimelerle genişleten küçük bir tür sözlüğü de ekledim. Böylece kısa isteklerde bile daha anlamlı sonuçlar çıkıyor.

**2. Derin öğrenme** (`ml-dl-chatbot/deep_learning_chatbot.py`)
TensorFlow/Keras ile bir otomatik kodlayıcı (autoencoder) eğitiyorum. Model, film özetlerinin TF-IDF vektörlerini sıkıştırıp yeniden oluşturmayı öğreniyor. Ortadaki sıkıştırılmış katmanı her film için daha yoğun bir temsil (embedding) olarak kullanıp benzerliği bu temsiller üzerinden hesaplıyorum.

**3. RAG yaklaşımı** (`rag-chatbot/rag_film_chatbot.py`)
Hazır bir cümle gömme modeliyle (`all-MiniLM-L6-v2`, Sentence-Transformers) film başlığı ve özetlerini anlamsal vektörlere çeviriyor, bunları FAISS indeksinde saklıyorum. Kullanıcının isteği de aynı modelle vektöre çevriliyor ve anlam olarak en yakın filmler getiriliyor. Bu yöntem RAG'in erişim (retrieval) adımını uyguluyor. Ayrı bir eğitim gerektirmiyor ve kelimeler birebir aynı olmasa da anlamca benzer filmleri bulabiliyor. Bulunan filmlerden cevap şu an bir şablonla oluşturuluyor. Bu filmler bir dil modeline verilip cevabı onun üretmesi sağlanarak sistem tam bir RAG yapısına genişletilebilir.

### Örnek

ML chatbot'una "space adventure" yazıldığında verdiği ilk öneriler arasında *Return to Space*, *A Million Miles Away* ve *Gattaca* var.

### Veri seti

Film verisini Hugging Face'teki bir film veri setinden aldım. Önce veriyi temizledim, ardından üç chatbot'ta da bu temizlenmiş hâlini kullandım. Temizlenmiş veride yaklaşık 9.900 film ve iki sütun var: `title` (film adı) ve `overview` (İngilizce film özeti).

Kodlar, her klasörde `movie_posters_cleaned.csv` adlı bu dosyayı bekliyor. Veri dosyasını repoya eklemedim. Aynı iki sütuna sahip herhangi bir film listesiyle kodlar çalışır.

### Nasıl çalıştırılır

Python kurulu olmalı. Her yöntem kendi klasöründe çalışıyor.

```bash
# Makine öğrenmesi ve derin öğrenme
cd ml-dl-chatbot
pip install -r requirements.txt
python ml_film_chatbot.py
python deep_learning_chatbot.py

# RAG
cd rag-chatbot
pip install -r requirements_rag.txt
python rag_film_chatbot.py
python test_rag.py        # örnek sorularla hızlı test
```

Modeller ve indeksler ilk çalıştırmada oluşturulup kaydediliyor, sonraki çalıştırmalarda hazırdan yükleniyor.

---

## English

In this project I built a chatbot that recommends movies based on what the user asks for (such as "space action movies" or "recommend a horror movie"), using three different methods. All three use the same movie dataset, which let me compare how classical machine learning, deep learning and a RAG approach behave on the same problem. I built it for courses in my master's program.

### Three approaches

**1. Machine learning** (`ml-dl-chatbot/ml_film_chatbot.py`)
I turn the movie overviews into TF-IDF vectors and find the movies closest to the user's request with cosine similarity. I also added a small genre dictionary that expands Turkish genre words (like "korku" for horror) with English keywords, so even short requests give more meaningful results.

**2. Deep learning** (`ml-dl-chatbot/deep_learning_chatbot.py`)
I train an autoencoder with TensorFlow/Keras. The model learns to compress and reconstruct the TF-IDF vectors of the movie overviews. I use the compressed middle layer as a denser representation (embedding) of each movie and compute similarity on these representations.

**3. RAG approach** (`rag-chatbot/rag_film_chatbot.py`)
I use a pretrained sentence embedding model (`all-MiniLM-L6-v2`, Sentence-Transformers) to turn movie titles and overviews into semantic vectors and store them in a FAISS index. The user's request is embedded with the same model and the closest movies by meaning are retrieved. This implements the retrieval step of RAG. It needs no training and can find movies that are similar in meaning even when the words do not match exactly. For now the answer is built from the retrieved movies with a template. The system can be extended into a full RAG pipeline by passing the retrieved movies to a language model that generates the answer.

### Dataset

I took the movie data from a movie dataset on Hugging Face. I cleaned it first and then used the cleaned version in all three chatbots. The cleaned data has about 9,900 movies and two columns: `title` (movie title) and `overview` (English plot summary).

The scripts expect this file, named `movie_posters_cleaned.csv`, in each folder. I did not include the data file in the repository. The code works with any movie list that has these two columns.

### How to run

You need Python installed. Each method runs in its own folder:

```bash
# Machine learning and deep learning
cd ml-dl-chatbot
pip install -r requirements.txt
python ml_film_chatbot.py
python deep_learning_chatbot.py

# RAG
cd rag-chatbot
pip install -r requirements_rag.txt
python rag_film_chatbot.py
python test_rag.py        # quick test with sample questions
```

Models and indexes are built and saved on the first run and loaded from disk afterwards. The chatbot interface and code comments are in Turkish.
