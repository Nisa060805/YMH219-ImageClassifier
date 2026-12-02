# YMH219 - ML.NET ile Görüntü Sınıflandırma Uygulaması

## Öğrenci Bilgileri
- **Ad Soyad:** Nisanur Kırtepe
- **Öğrenci Numarası:** 250541079

## Proje Amacı ve Kısa Açıklama
Nesne Tabanlı Programlama (YMH 219) dersi kapsamında geliştirilen; ML.NET kütüphanesi kullanarak 3 kategorili (`Kedi`, `Kopek`, `Kus`) etiketli görüntü veri seti üzerinde model eğiten, eğitilen modeli kaydedip yükleyen ve tekil veya toplu görüntüler için kategori tahmini ile güven skoru üreten C# uygulamasıdır.

## Kullanılan Teknoloji / NuGet Paketleri
- **Dil & Platform:** C# / .NET
- **Makine Öğrenmesi:** `Microsoft.ML` (`SdcaMaximumEntropy` çok sınıflı sınıflandırıcı)
- **Görüntü İşleme:** `Microsoft.ML.ImageAnalytics` (`LoadImages`, `ResizeImages`, `ExtractPixels`)

## Veri Seti ve Eğitim Ortamı
- **Kategoriler (3 Sınıf):** `Kedi`, `Kopek`, `Kus`
- **Veri Seti Boyutu:** 75 etiketli eğitim görüntüsü (her sınıftan 25 adet 32x32 BMP) ve 3 bağımsız test görüntüsü
- **Eğitim Ortamı:** CPU (macOS / .NET CLI, %80 eğitim - %20 test ayrımı)

## Kurulum ve Çalıştırma Adımları
1. Projeyi klonlayın: `git clone https://github.com/Nisa060805/YMH219-ImageClassifier.git`
2. Proje dizinine geçin: `cd YMH219-ImageClassifier`
3. Uygulamayı başlatın: `dotnet run`

## Uygulamanın Temel Özellikleri
- **ML.NET Model Eğitimi:** Etiketli görüntü klasörlerinden otomatik veri yükleme, 32x32 boyutlandırma, piksel özniteliği çıkarma ve model eğitimi.
- **Tekil ve Toplu Tahmin (Bonus):** Tek bir görüntü dosyasını veya bir klasördeki tüm görüntüleri sınıflandırma.
- **Tüm Sınıf Güven Skorları (Bonus):** Tahmin edilen en yüksek kategoriyle birlikte tüm sınıfların olasılık dağılımını listeleme.
- **Sonuçları Dosyaya Kaydetme (Bonus):** Tahmin geçmişini zaman damgasıyla `tahmin_sonuclari.txt` dosyasına aktarma.
- **Hata Yönetimi:** Eğitilmemiş model, bulunamayan dosya/klasör veya desteklenmeyen dosya uzantısı durumlarında güvenli uyarı mekanizması.

## Bilinen Sınırlamalar / Geliştirme Notları
- Uygulama çapraz platform (macOS/Linux/Windows) uyumluluğu için konsol arayüzü ile geliştirilmiştir; büyük ölçekli gerçek fotoğraf veri setlerinde transfer learning (ResNet/Inception) mimarisine geçiş yapılabilir.

## Ekran Görüntüleri
![ML.NET Model Eğitimi](screenshot1.png)
![Toplu Görüntü Tahmini ve Güven Skorları](screenshot2.png)
