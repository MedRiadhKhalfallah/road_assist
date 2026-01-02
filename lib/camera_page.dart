import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:image/image.dart' as img;

// Classe pour stocker les détections
class Detection {
  final String label;
  final double score;
  final Rect box;
  Detection(this.label, this.score, this.box);
}

class CameraPage extends StatefulWidget {
  const CameraPage({super.key});

  @override
  State<CameraPage> createState() => _CameraPageState();
}

class _CameraPageState extends State<CameraPage> {
  CameraController? _cameraController;
  Future<void>? _initializeControllerFuture;

  Interpreter? _interpreter;
  List<String> _labels = [];
  bool _modelLoaded = false;

  // Liste des détections à afficher
  List<Detection> _detections = [];

  @override
  void initState() {
    super.initState();
    debugPrint("Init Camera et Model");
    _initCamera();
    _loadModel();
    _loadLabels();
  }

  Future<void> _initCamera() async {
    debugPrint("Init Camera");
    final cameras = await availableCameras();
    final rearCamera = cameras.firstWhere(
          (cam) => cam.lensDirection == CameraLensDirection.back,
    );

    _cameraController = CameraController(
      rearCamera,
      ResolutionPreset.medium,
      enableAudio: false,
    );

    _initializeControllerFuture = _cameraController!.initialize();
    await _initializeControllerFuture;
    debugPrint("Camera Initialized");

    setState(() {});
  }

  Future<void> _loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset('assets/detect.tflite');
      _modelLoaded = true;
      debugPrint("✅ Modèle chargé !");
      setState(() {}); // pour activer le bouton
    } catch (e) {
      debugPrint("❌ Erreur chargement modèle : $e");
    }
  }

  Future<void> _loadLabels() async {
    try {
      final raw = await rootBundle.loadString('assets/labelmap.txt');
      _labels = raw
          .split('\n')
          .map((s) => s.trim())
          .where((s) => s.isNotEmpty)
          .toList();
      debugPrint("✅ Labels chargés (${_labels.length})");
    } catch (e) {
      debugPrint("❌ Erreur chargement labels: $e");
    }
  }

  Future<void> _runInference() async {
    debugPrint("🚀 Bouton appuyé !");
    if (_interpreter == null) {
      debugPrint("❌ Interpréteur non chargé !");
      return;
    }

    if (_cameraController == null || !_cameraController!.value.isInitialized) {
      debugPrint("❌ Camera non initialisée !");
      return;
    }

    try {
      debugPrint("Prise de photo...");
      final picture = await _cameraController!.takePicture();
      debugPrint("Photo prise: ${picture.path}");
      final bytes = await picture.readAsBytes();

      final image = img.decodeImage(bytes);
      if (image == null) {
        debugPrint("❌ Impossible de décoder l'image !");
        return;
      }
      debugPrint("Image décodée (${image.width}x${image.height})");

      final resized = img.copyResize(image, width: 300, height: 300);
      debugPrint("Image redimensionnée à 300x300");

      final input = List.generate(1, (i) {
        return List.generate(300, (y) {
          return List.generate(300, (x) {
            final pixel = resized.getPixel(x, y);
            final r = pixel.r;
            final g = pixel.g;
            final b = pixel.b;
            return [r, g, b];
          });
        });
      });
      debugPrint("Tensor d'entrée créé");

      // Buffers de sortie pour SSD Mobilenet quantifié
      var outputLocations = List.filled(1 * 10 * 4, 0.0).reshape([1, 10, 4]);
      var outputClasses = List.filled(1 * 10, 0.0).reshape([1, 10]);
      var outputScores = List.filled(1 * 10, 0.0).reshape([1, 10]);
      var numDetections = List.filled(1, 0.0);

      final outputs = {
        0: outputLocations,
        1: outputClasses,
        2: outputScores,
        3: numDetections,
      };

      debugPrint("Exécution de l'inférence...");
      _interpreter!.runForMultipleInputs([input], outputs);
      debugPrint("Inférence terminée");

      final n = numDetections[0].toInt();
      debugPrint("Nombre d'objets détectés: $n");

      List<Detection> dets = [];
      for (int i = 0; i < n; i++) {
        final score = outputScores[0][i];
        if (score < 0.5) continue;
        final classIdx = outputClasses[0][i].toInt();
        final box = outputLocations[0][i];
        final label = (classIdx >= 0 && classIdx < _labels.length)
            ? _labels[classIdx]
            : 'id_$classIdx';

        dets.add(Detection(
          label,
          score,
          Rect.fromLTRB(
            box[1] * _cameraController!.value.previewSize!.width, // xmin
            box[0] * _cameraController!.value.previewSize!.height, // ymin
            box[3] * _cameraController!.value.previewSize!.width, // xmax
            box[2] * _cameraController!.value.previewSize!.height, // ymax
          ),
        ));

        debugPrint(
            'Detec #$i: $label (${(score * 100).toStringAsFixed(1)}%) box:$box');
      }

      setState(() {
        _detections = dets;
      });
    } catch (e) {
      debugPrint("❌ Erreur inference: $e");
    }
  }

  @override
  void dispose() {
    debugPrint("Dispose Camera et Interpreter");
    _cameraController?.dispose();
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_cameraController == null) {
      return const Scaffold(
        body: Center(child: CircularProgressIndicator()),
      );
    }

    return Scaffold(
      body: Stack(
        children: [
          CameraPreview(_cameraController!),
          CustomPaint(
            painter: BoundingBoxPainter(_detections),
            child: Container(),
          ),
          Positioned(
            bottom: 30,
            left: 30,
            child: FloatingActionButton(
              onPressed: _modelLoaded ? _runInference : null,
              child: const Icon(Icons.camera),
            ),
          ),
        ],
      ),
    );
  }
}

// Painter pour afficher les bounding boxes et labels
class BoundingBoxPainter extends CustomPainter {
  final List<Detection> detections;
  BoundingBoxPainter(this.detections);

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = Colors.red
      ..strokeWidth = 2
      ..style = PaintingStyle.stroke;

    final textPainter = TextPainter(textDirection: TextDirection.ltr);

    for (final det in detections) {
      canvas.drawRect(det.box, paint);
      textPainter.text = TextSpan(
        text: '${det.label} ${(det.score * 100).toStringAsFixed(0)}%',
        style: const TextStyle(
          color: Colors.red,
          fontSize: 14,
          backgroundColor: Colors.white,
        ),
      );
      textPainter.layout();
      textPainter.paint(canvas, Offset(det.box.left, det.box.top - 16));
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
