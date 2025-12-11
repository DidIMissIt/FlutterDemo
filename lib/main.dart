import 'dart:io';
import 'package:flutter/material.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image_picker/image_picker.dart';
import 'package:image/image.dart' as img;
import 'dart:math';

void main() => runApp(const MyApp());

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return const MaterialApp(
      home: ImageClassifier(),
    );
  }
}

class ImageClassifier extends StatefulWidget {
  const ImageClassifier({super.key});

  @override
  State<ImageClassifier> createState() => _ImageClassifierState();
}

class _ImageClassifierState extends State<ImageClassifier> {
  Interpreter? _interpreter;
  List<String> _labels = [];
  File? _image;
  String _result = "请选择图片进行分类...";
  final ImagePicker _picker = ImagePicker();

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  // Softmax 函数：将原始 Logits 转换为概率
  List<double> softmax(List<double> input) {
    // 1. 计算每个值的指数 e^x
    final expValues = input.map((e) => exp(e)).toList();
    // 2. 计算指数值的总和（分母）
    final sumExp = expValues.reduce((a, b) => a + b);
    // 3. 将每个指数值除以总和，得到概率
    return expValues.map((e) => e / sumExp).toList();
  }

  // MARK: 1. 模型加载
  Future<void> _loadModel() async {
    try {
      // 从 assets 加载模型文件
      _interpreter = await Interpreter.fromAsset('assets/mobilenet_v3.tflite');
      
      // 加载标签文件
      String labelsData = await DefaultAssetBundle.of(context).loadString("assets/ImageNetLabels_Chinese_Only.txt");
      _labels = labelsData.split('\n');
      
      print("模型加载成功，输入形状: ${_interpreter!.getInputTensor(0).shape}");
      setState(() {
        _result = "模型已就绪，请选择图片。";
      });
    } catch (e) {
      print("模型加载失败: $e");
      setState(() {
        _result = "模型加载失败！";
      });
    }
  }

  // MARK: 2. 图片选择
  Future<void> _pickImage() async {
    // 确保使用 ImageSource.gallery，从相册选择
    final XFile? image = await _picker.pickImage(source: ImageSource.gallery);

    // 【关键修复点】如果用户取消选择或系统返回null，立即退出
    if (image == null) {
      setState(() {
        _result = "图片选择已取消或返回空结果。";
      });
      return; // <--- 关键：如果为空，立即退出函数
    }

    // 只有非空时才继续后续操作
    setState(() {
      _image = File(image.path);
      _result = "正在处理...";
    });

    // 运行推理
    _runInference(_image!);
  }

  // MARK: 3. 模型推理（核心逻辑）
  void _runInference(File imageFile) async {
    if (_interpreter == null) return;
    setState(() {
      _result = "正在分析...";
    });
    // --- A. 获取图片基本信息 ---
    int fileSizeBytes = await imageFile.length();
    String fileSizeStr = (fileSizeBytes / 1024).toStringAsFixed(1) + " KB";
    // --- 【新增计时器 1】预处理计时开始 ---
    Stopwatch preprocessWatch = Stopwatch()..start();

    // B. 预处理: 将图片转换为模型期望的输入格式
    final imageBytes = imageFile.readAsBytesSync();
    // 使用 'image' 库来解码、调整尺寸（MobileNetV2 通常需要 224x224）
    img.Image? originalImage = img.decodeImage(imageBytes);
    img.Image resizedImage = img.copyResize(originalImage!, width: 224, height: 224);
    if (originalImage == null) return;

    // 获取原图分辨率
    String resolutionStr = "${originalImage.width} x ${originalImage.height}";
    // 将图片转换为 Float32 Tensor（并进行归一化：[0, 255] -> [-1, 1]）
    var input = List.generate(1, (i) => List.generate(224, (j) => List.generate(224, (k) => List<double>.filled(3, 0))));

    for (var y = 0; y < 224; y++) {
      for (var x = 0; x < 224; x++) {
        final pixel = resizedImage.getPixel(x, y);
        // RGB 像素归一化到 [-1, 1] 范围 (MobileNetV2 常见归一化方法)
        input[0][y][x][0] = pixel.r / 255.0;
        input[0][y][x][1] = pixel.g / 255.0;
        input[0][y][x][2] = pixel.b / 255.0;
      }
    }
    // 预处理结束
    preprocessWatch.stop();
    int preprocessTimeMs = preprocessWatch.elapsedMilliseconds;
    // B. 运行模型
    // 输出形状通常是 [1, 1000] (代表 1000 个分类的概率)
    var output = List.filled(1 * 1001, 0.0).reshape([1, 1001]);

    Stopwatch inferenceWatch = Stopwatch()..start();

    _interpreter!.run(input, output);
    // 3. 【关键修改 A】从输出数组中提取原始分数
    // 停止计时
    inferenceWatch.stop();
    int inferenceTimeUs = inferenceWatch.elapsedMicroseconds; // 获取毫秒数

// --- D. 结果匹配计时 (Matching Time) ---
    Stopwatch matchWatch = Stopwatch()..start();
    var rawScores = output[0].cast<double>();
    // 4. 【关键修改 B】对原始分数应用 Softmax，得到真实的概率
    var probabilities = softmax(rawScores);
    // C. 后处理: 解析结果
    // 找到概率最高的分类
    double maxScore = 0;
    int maxIndex = -1;

    for (int i = 0; i < probabilities.length; i++) {
      if (probabilities[i] > maxScore) {
        maxScore = probabilities[i];
        maxIndex = i;
      }
    }
    matchWatch.stop();
    int matchTimeUs = matchWatch.elapsedMicroseconds; // 匹配通常很快，用微秒显示
    if (maxIndex != -1 && maxIndex < _labels.length) {
      setState(() {
        String label = _labels[maxIndex];
        String inferenceTimeStr = (inferenceTimeUs / 1000).toStringAsFixed(3);
        String matchTimeStr = (matchTimeUs / 1000).toStringAsFixed(3);
        // 移除标签行尾的回车符
        _result = "【识别结果】\n"
            "分类: $label\n"
            "置信度: ${(maxScore * 100).toStringAsFixed(2)}%\n\n"
            "【性能统计】\n"
            "预处理: $preprocessTimeMs ms (解码+缩放+循环)\n" // 重点看这里！
            "推理耗时: $inferenceTimeStr ms\n"
            "结果匹配: $matchTimeStr ms\n" // 新增显示
            "原图尺寸: $resolutionStr\n"
            "文件大小: $fileSizeStr";
      });
    } else {
      setState(() {
        _result = "未找到有效分类。";
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Flutter TFLite 分类 Demo'),
        backgroundColor: Colors.blueGrey,
      ),
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: <Widget>[
            // 显示选中的图片
            if (_image != null)
              Image.file(_image!, height: 250),
            if (_image == null)
              const Text("点击右下角按钮选择图片", style: TextStyle(fontSize: 16)),

            const SizedBox(height: 30),
            
            // 显示结果
            Padding(
              padding: const EdgeInsets.all(16.0),
              child: Text(
                _result,
                textAlign: TextAlign.center,
                style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
              ),
            ),
          ],
        ),
      ),
      floatingActionButton: FloatingActionButton(
        onPressed: _pickImage,
        tooltip: '选择图片',
        child: const Icon(Icons.photo_album),
      ),
    );
  }
}