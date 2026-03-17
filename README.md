# 🚀 WGAN CIFAR-10 Explorer

A professional implementation of a **Wasserstein Generative Adversarial Network (WGAN)** trained on the **CIFAR-10** dataset, featuring a high-performance training script and a premium **Streamlit** dashboard for exploration.

🔗 **Live App**: [manan-wgan.streamlit.app](https://manan-wgan.streamlit.app)

## 🌟 Features

- **Robust WGAN Core**: Implementation using the Wasserstein distance with Weight Clipping for stable training.
- **Premium Dashboard**: A sleek, dark-themed Streamlit UI with custom CSS and glassmorphism accents.
- **Latent Manifold Exploration**: Smooth interpolation between points in the latent space to visualize neural morphing.
- **GPU Optimized**: Auto-detects and utilizes CUDA, MPS (Apple Silicon), or CPU.
- **Kaggle-Ready**: Designed for seamless training on Kaggle/Colab GPUs with automatic model checkpointing.

## 📂 Project Structure

```text
wgan_project/
├── app.py              # Premium Streamlit Frontend
├── wgan_cifar10.py      # Core WGAN Training Script
├── requirements.txt    # Environment Dependencies
├── models/             # Saved PyTorch Model Checkpoints
│   └── generator.pth   # Trained Generator Weights
└── generated_images/   # Samples generated during training
```

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/manan-tech/WGAN
   cd wgan_project
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### 1. Training (On Kaggle/Local GPU)
Run the training script to generate the model weights. The script downloads CIFAR-10 automatically.
```bash
python wgan_cifar10.py
```
*Note: The model checkpoints are saved to `models/generator.pth` at the end of every epoch.*

### 2. Launching the Explorer
Once you have your `generator.pth` in the `models/` folder, launch the interactive dashboard:
```bash
streamlit run app.py
```

## 🌀 Latent Space Interpolation
The explorer includes a "Manifold Walk" tool. It selects two random latent vectors and generates 10 intermediate frames, showing how the AI smoothly transforms one visual concept (like a car) into another (like a bird).

## 📚 Theory & Applications
This project demonstrates the Earth Mover's (Wasserstein) distance, which provides much smoother gradients than traditional GANs.

**Applications include:**
- **Data Augmentation**: Generating synthetic training data.
- **Anomalous Detection**: Identifying out-of-distribution samples.
- **Feature Extraction**: Using the Critic's hidden layers for downstream tasks.

---
Built with PyTorch & Streamlit
