# ESP32-CNN-Line-Follower
Multi-task CNN for autonomous line-following car using ESP32-S3 and TensorFlow Lite Micro.
# ESP32 CNN Line Follower

## Giới thiệu

Xây dựng mô hình Machine Learning cho xe dò line sử dụng mạng CNN đa nhiệm và triển khai trên ESP32-S3.

## Thông số mô hình

- Input: 64 × 64 × 1
- Output: Offset, Heading, Turn
- Training samples: 13.926
- Trainable parameters: 73.701
- Test Accuracy (Turn, synthetic dataset): 87,33%
- Quantization: INT8
- Model size: 84,19 KiB

## Công nghệ sử dụng

- Python, Google Colab
- TensorFlow, Keras
- TensorFlow Lite Micro
- Arduino IDE
- ESP32-S3, ESP32

## Nguồn dữ liệu

ESP32-CAM Autonomous Line-Following Car Dataset – Hugging Face.
