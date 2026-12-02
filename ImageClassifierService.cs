using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace YMH219_ImageClassifier;

public class PredictionReport
{
    public string FileName { get; set; } = string.Empty;
    public string PredictedCategory { get; set; } = string.Empty;
    public float Confidence { get; set; }
    public Dictionary<string, float> AllScores { get; set; } = new();
}

public class ImageClassifierService
{
    private readonly MLContext _mlContext;
    private ITransformer? _model;
    private PredictionEngine<ImageInput, ImagePrediction>? _predictionEngine;
    private string[] _labels = Array.Empty<string>();
    private readonly string _modelPath = "image_classifier_model.zip";

    public bool IsModelReady => _predictionEngine != null;

    public ImageClassifierService()
    {
        _mlContext = new MLContext(seed: 42);
    }

    public (int sampleCount, int categoryCount, double accuracy) TrainModel(string datasetFolder)
    {
        if (!Directory.Exists(datasetFolder))
            throw new DirectoryNotFoundException($"Veri seti klasörü bulunamadı: {datasetFolder}");

        var samples = new List<ImageInput>();
        var categories = Directory.GetDirectories(datasetFolder);
        if (categories.Length < 2)
            throw new InvalidOperationException("Eğitim için en az 2 kategori klasörü gereklidir.");

        foreach (var dir in categories)
        {
            string label = Path.GetFileName(dir);
            var files = Directory.GetFiles(dir, "*.*")
                .Where(f => f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) ||
                            f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) ||
                            f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".bmp", StringComparison.OrdinalIgnoreCase));

            foreach (var file in files)
            {
                samples.Add(new ImageInput { ImagePath = Path.GetFullPath(file), Label = label });
            }
        }

        if (samples.Count < 6)
            throw new InvalidOperationException("Eğitim için yeterli sayıda görüntü bulunamadı.");

        IDataView fullData = _mlContext.Data.LoadFromEnumerable(samples);
        var split = _mlContext.Data.TrainTestSplit(fullData, testFraction: 0.2);

        // Görüntü yükleme, 32x32 boyutlandırma, piksel çıkarma ve çok sınıflı sınıflandırma pipeline'ı
        var pipeline = _mlContext.Transforms.Conversion.MapValueToKey("LabelKey", nameof(ImageInput.Label))
            .Append(_mlContext.Transforms.LoadImages("ImageObject", null, nameof(ImageInput.ImagePath)))
            .Append(_mlContext.Transforms.ResizeImages("ResizedImage", imageWidth: 32, imageHeight: 32, inputColumnName: "ImageObject"))
            .Append(_mlContext.Transforms.ExtractPixels("Features", "ResizedImage"))
            .Append(_mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(labelColumnName: "LabelKey", featureColumnName: "Features"))
            .Append(_mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

        _model = pipeline.Fit(split.TrainSet);

        var predictions = _model.Transform(split.TestSet);
        var metrics = _mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "LabelKey");

        _mlContext.Model.Save(_model, fullData.Schema, _modelPath);
        InitializeEngine();

        return (samples.Count, categories.Length, metrics.MacroAccuracy);
    }

    public bool TryLoadExistingModel()
    {
        if (!File.Exists(_modelPath)) return false;
        _model = _mlContext.Model.Load(_modelPath, out _);
        InitializeEngine();
        return true;
    }

    private void InitializeEngine()
    {
        if (_model == null) return;
        _predictionEngine = _mlContext.Model.CreatePredictionEngine<ImageInput, ImagePrediction>(_model);

        VBuffer<ReadOnlyMemory<char>> slotNames = default;
        var scoreColumn = _predictionEngine.OutputSchema.GetColumnOrNull("Score");
        if (scoreColumn.HasValue && scoreColumn.Value.HasSlotNames())
        {
            scoreColumn.Value.GetSlotNames(ref slotNames);
            _labels = slotNames.DenseValues().Select(v => v.ToString()).ToArray();
        }
    }

    public PredictionReport PredictSingle(string imagePath)
    {
        if (_predictionEngine == null)
            throw new InvalidOperationException("Model henüz eğitilmedi veya yüklenmedi. Önce modeli eğitin.");

        if (!File.Exists(imagePath))
            throw new FileNotFoundException($"Görüntü dosyası bulunamadı: {imagePath}");

        string ext = Path.GetExtension(imagePath).ToLowerInvariant();
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".bmp")
            throw new ArgumentException("Geçersiz dosya uzantısı! Sadece .png, .jpg, .jpeg veya .bmp desteklenir.");

        var input = new ImageInput { ImagePath = Path.GetFullPath(imagePath) };
        var pred = _predictionEngine.Predict(input);

        var scoresDict = new Dictionary<string, float>();
        for (int i = 0; i < pred.Score.Length; i++)
        {
            string lbl = i < _labels.Length ? _labels[i] : $"Sınıf_{i}";
            scoresDict[lbl] = pred.Score[i];
        }

        float maxScore = pred.Score.Length > 0 ? pred.Score.Max() : 0f;

        return new PredictionReport
        {
            FileName = Path.GetFileName(imagePath),
            PredictedCategory = pred.PredictedLabel,
            Confidence = maxScore,
            AllScores = scoresDict
        };
    }

    public List<PredictionReport> PredictFolder(string folderPath)
    {
        if (!Directory.Exists(folderPath))
            throw new DirectoryNotFoundException($"Klasör bulunamadı: {folderPath}");

        var files = Directory.GetFiles(folderPath)
            .Where(f => f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) ||
                        f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) ||
                        f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".bmp", StringComparison.OrdinalIgnoreCase))
            .OrderBy(f => f)
            .ToList();

        if (files.Count == 0)
            throw new InvalidOperationException("Klasörde sınıflandırılacak görüntü bulunamadı.");

        return files.Select(PredictSingle).ToList();
    }
}
