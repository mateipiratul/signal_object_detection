# Signal Object Detection

Deep learning project for **5-class radio signal image classification**, developed using PyTorch and convolutional neural networks.

The project explores progressively more sophisticated CNN architectures, from lightweight sequential networks to custom residual networks, targeting the geometric and spatial characteristics of signal representations.

### Technical Overview
- **Input:** 55 × 128 radio signal images (RGB / Grayscale).
- **Task:** Multi-class image classification (5 classes).
- **Preprocessing:** Tensor conversion, normalization and 80/20 train-validation split.
- **Augmentation:** Gaussian noise, random erasing and MixUp.
- **Architectures:** Sequential CNNs, expanded CNNs and custom residual networks.
- **Advanced components:** Squeeze-and-Excitation, CBAM, asymmetric convolutions, Strip Pooling, BlurPool and Stochastic Depth.
- **Optimization:** Adam, Cross-Entropy / Focal Loss, learning-rate scheduling and dropout regularization.

### Experiments

Multiple architectures and training configurations were evaluated, progressively exploring model capacity, regularization and feature extraction strategies.

| Model | Architecture | Test Accuracy |
|---|---|---:|
| NanoTehnicus Alpha | 4-block CNN | 64.68% |
| MiniTehnicus | 5-block CNN | 68.92% |
| PoliTehnicus | 5-block Leaky ReLU CNN | 74.47% |
| FiloTehnicus | Residual CNN + SE | 73.12% |
| **TeoTehnicus** | **Asymmetric Residual CNN + CBAM** | **75.42%** |

### Best Result
**75.418% test accuracy**, achieved by TeoTehnicus, combining asymmetric convolutions, residual learning, attention mechanisms and shift-invariant downsampling.

Implemented in Python using PyTorch, NumPy and OpenCV.
