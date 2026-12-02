using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace YMH219_ImageClassifier;

class Program
{
    static void Main()
    {
        var classifier = new ImageClassifierService();
        var historyLogs = new List<string>();
        classifier.TryLoadExistingModel();

        while (true)
        {
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("\n=======================================================");
            Console.WriteLine("   ML.NET GÖRÜNTÜ SINIFLANDIRMA UYGULAMASI (OOP)");
            Console.WriteLine("=======================================================");
            Console.ResetColor();
            Console.WriteLine($"Model Durumu: {(classifier.IsModelReady ? "HAZIR (Eğitilmiş Model Yüklü)" : "Eğitilmedi")}");
            Console.WriteLine("1 - Veri Seti ile ML.NET Modelini Eğit (Dataset/)");
            Console.WriteLine("2 - Tek Bir Görüntü Sınıflandır (Tüm Sınıf Skorları)");
            Console.WriteLine("3 - Klasördeki Tüm Görüntüleri Toplu Tahmin Et (TestImages/)");
            Console.WriteLine("4 - Tahmin Sonuçlarını Dosyaya Kaydet (tahmin_sonuclari.txt)");
            Console.WriteLine("0 - Çıkış");
            Console.Write("Seçiminiz: ");

            string? choice = Console.ReadLine();
            Console.WriteLine();

            try
            {
                switch (choice)
                {
                    case "1":
                        Console.WriteLine("ML.NET görüntü sınıflandırma modeli eğitiliyor (CPU)...");
                        var (samples, categories, acc) = classifier.TrainModel("Dataset");
                        Console.ForegroundColor = ConsoleColor.Green;
                        Console.WriteLine($"[BAŞARILI] Eğitim tamamlandı!");
                        Console.WriteLine($"Toplam Görüntü: {samples} | Kategori Sayısı: {categories} | Test Doğruluğu: %{acc * 100:F1}");
                        Console.ResetColor();
                        break;

                    case "2":
                        Console.Write("Görüntü yolunu girin (ör. TestImages/test_kedi.png): ");
                        string path = (Console.ReadLine() ?? "").Trim();
                        var report = classifier.PredictSingle(path);
                        PrintReport(report);
                        historyLogs.Add(FormatReportLine(report));
                        break;

                    case "3":
                        Console.Write("Klasör yolunu girin (varsayılan: TestImages): ");
                        string folder = (Console.ReadLine() ?? "").Trim();
                        if (string.IsNullOrEmpty(folder)) folder = "TestImages";
                        var reports = classifier.PredictFolder(folder);
                        foreach (var r in reports)
                        {
                            PrintReport(r);
                            historyLogs.Add(FormatReportLine(r));
                        }
                        break;

                    case "4":
                        if (historyLogs.Count == 0)
                        {
                            Console.WriteLine("[UYARI] Henüz kaydedilecek tahmin sonucu yok.");
                        }
                        else
                        {
                            File.WriteAllLines("tahmin_sonuclari.txt", historyLogs);
                            Console.ForegroundColor = ConsoleColor.Green;
                            Console.WriteLine($"[BAŞARILI] {historyLogs.Count} tahmin sonucu 'tahmin_sonuclari.txt' dosyasına kaydedildi.");
                            Console.ResetColor();
                        }
                        break;

                    case "0":
                        return;

                    default:
                        Console.WriteLine("[UYARI] Geçersiz seçim.");
                        break;
                }
            }
            catch (Exception ex)
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine($"[HATA YÖNETİMİ] {ex.Message}");
                Console.ResetColor();
            }
        }
    }

    static void PrintReport(PredictionReport r)
    {
        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine($"\nDosya: {r.FileName}  -->  Tahmin: {r.PredictedCategory} (Güven Skoru: %{r.Confidence * 100:F1})");
        Console.ResetColor();
        Console.WriteLine("  Tüm Sınıf Olasılıkları:");
        foreach (var kv in r.AllScores.OrderByDescending(x => x.Value))
        {
            Console.WriteLine($"    - {kv.Key,-8}: %{kv.Value * 100:F1}");
        }
    }

    static string FormatReportLine(PredictionReport r)
        => $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss}] {r.FileName} -> {r.PredictedCategory} (%{r.Confidence * 100:F1})";
}
