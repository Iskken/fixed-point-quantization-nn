# Fixed-Point Quantization for Neural Networks

This project studies the robustness of neural networks to fixed-point quantization for deployment on embedded hardware.

## Research Goal

Understand how quantization affects model performance and develop training methods that improve robustness.

## Theses based on this repository

- *Post-training quantization in resource efficient neural networks* (BSc thesis, 2026): [THESIS_PTQ.md](THESIS_PTQ.md) maps every figure and table of the thesis to the script and result file behind it.

## Initial Experiments

- Synthetic regression datasets
- Linear regression with MSE loss
- Quantization of trained weights to different precision levels

## Project Structure

src/ – core implementation  
experiments/ – experiment scripts  
notebooks/ – exploratory experiments  
results/ – plots and experiment outputs  
piecewise_nonlinearity/ – ResNet-20 on CIFAR-10 (see its own README)

## Authors

Project laboratory research.