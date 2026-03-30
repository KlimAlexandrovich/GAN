# GAN Research Project: Human Face Emotions Generation

This repository is a research-oriented project exploring various Generative Adversarial Network (GAN) architectures,
focusing on generating grayscale facial images with specific emotions.

## Project Overview

The primary goal of this research is to compare different GAN implementations and stabilization techniques. The project
progresses from basic convolutional architectures to advanced ResNet-based models with modern stabilization methods.

### Key Research Areas:

- **DCGAN**: Implementation of the standard Deep Convolutional GAN.
- **ResNet GAN**: Implementation of a residual architecture for both Generator and Discriminator.
- **Stabilization Techniques**:
    - **Spectral Normalization**: Used in the Discriminator to enforce Lipschitz continuity.
    - **Differentiable Augmentation (DiffAugment)**: Applied to both real and fake images to prevent Discriminator
      overfitting and stabilize training.
    - **Hinge Loss**: Used as a more stable alternative to standard BCE loss in ResNet architectures.

## Dataset

The project uses the **Human Face Emotions** dataset from Kaggle (`samithsachidanandan/human-face-emotions`).

- **Input Size**: Images are preprocessed to $48 \times 48$ grayscale.
- **Classes**: Currently focused on "Angry" and "Happy" emotions.
- **Preprocessing**: Includes decoding, resizing, and normalization to the $[0, 1]$ range.

## Implemented Architectures

### 1. Deep Convolutional GAN (DCGAN)

A baseline implementation using standard convolutional blocks with BatchNorm and LeakyReLU.

- **Generator**: Latent vector $Z \to$ Linear $\to$ Reshape $\to$ ConvBlocks $\to$ Sigmoid.
- **Discriminator**: ConvBlocks $\to$ Flatten $\to$ Linear.

### 2. ResNet GAN (Advanced)

A more powerful architecture utilizing residual connections and modern training tricks.

- **Generator**: Features `UpResNetBlock` with bilinear upsampling and skip-connections.
- **Discriminator**: Features `DownResNetBlock` with Average Pooling and **Spectral Normalization**.
- **Loss**: Utilizes **Hinge Loss** for better convergence stability.
- **Augmentation**: Integrated **DiffAugment** pipeline (Color, Translation, Cutout).

### 3. Conditional GAN (CGAN)

*Implemented in `CGAN.py` (Separate module).*
A modification that allows controlled generation based on class labels using **Categorical Conditional Batch
Normalization (CCBN)**.

- While implemented as a standalone architecture, integration into the main training pipeline is planned for future
  research.

## Research Results

During experiments with the **DCGAN** architecture, the following results were obtained:

- **Discriminator Dominance**: The discriminator loss quickly drops to critically low values ($<0.01$), while the generator loss rises to $14-20$. This indicates that the discriminator distinguishes fakes too easily, and the generator does not receive an informative gradient for learning.
- **Convergence Issues**: The standard DCGAN architecture without additional stabilization techniques (Spectral Normalization, TTUR) shows instability on the Human Face Emotions dataset.
- **Architectural Constraints**: The current generator implementation requires refinement to correctly scale tensors to the target $48 \times 48$ resolution.

### Data Visualization

Below are examples from the dataset, model outputs, and training metrics.

#### Original Data (Angry & Happy)
<!-- [IMAGE_START_DATA] -->
![Original Samples](assets/original_samples.png)
<!-- [IMAGE_END_DATA] -->

#### Generation Results (DCGAN)
<!-- [IMAGE_START_DCGAN_GEN] -->
![DCGAN Generation Results](assets/dcgan_generated.png)
<!-- [IMAGE_END_DATA] -->

#### Training Metrics (Loss & Grad Norm)
<!-- [IMAGE_START_METRICS] -->
![Training Metrics](assets/training_metrics.png)
<!-- [IMAGE_END_DATA] -->

## Improvement Recommendations (DCGAN)

To stabilize training and improve generation quality, I plan to:
1. Implement **Spectral Normalization** in the discriminator layers to constrain the Lipschitz constant.
2. Apply the **Two Time-scale Update Rule (TTUR)**: set different learning rates for the generator and discriminator.
3. Add **Label Smoothing** for real images to slow down discriminator overfitting.
4. Redesign the upsampling block structure in the generator to precisely match the $48 \times 48$ size.

## References

- [Spectral Normalization for GANs (Miyato et al.)](https://arxiv.org/abs/1802.05957)
- [Differentiable Augmentation for Data-Efficient GAN Training (Zhao et al.)](https://arxiv.org/abs/2006.10738)
- [Geometric GAN (Lim & Ye)](https://arxiv.org/abs/1705.02894)
- [Large Scale GAN Training (BigGAN) (Brock et al.)](https://arxiv.org/abs/1809.11096)
