import streamlit as st
import torch
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import io
import time

# We need to import the Generator class from our script
try:
    from wgan_cifar10 import Generator, Z_DIM
except ImportError:
    # Fallback for manual deployment if needed
    import torch.nn as nn
    Z_DIM = 100
    class Generator(nn.Module):
        def __init__(self, z_dim, img_channels):
            super(Generator, self).__init__()
            self.model = nn.Sequential(
                nn.ConvTranspose2d(z_dim, 256, 4, 1, 0, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(True),
                nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(True),
                nn.ConvTranspose2d(64, img_channels, 4, 2, 1, bias=False),
                nn.Tanh()
            )
        def forward(self, x):
            return self.model(x)

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

# Premium Page Config
st.set_page_config(
    page_title="WGAN-CIFAR Explorer",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        color: #e94560;
    }
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3em;
        background-color: #e94560;
        color: white;
        border: none;
        transition: 0.3s;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #0f3460;
        border: 1px solid #e94560;
        transform: scale(1.02);
    }
    .img-card {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        margin-bottom: 20px;
        transition: 0.3s;
    }
    .img-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(233, 69, 96, 0.4);
    }
    .sidebar .sidebar-content {
        background-color: #0f3460;
    }
    h1, h2, h3 {
        color: #e94560 !important;
        font-family: 'Inter', sans-serif;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #ffffff;
    }
    .stTabs [aria-selected="true"] {
        background-color: #e9456044;
        border-bottom: 2px solid #e94560;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model():
    gen = Generator(Z_DIM, 3).to(device)
    try:
        # Check standard location
        pth_path = "models/generator.pth"
        gen.load_state_dict(torch.load(pth_path, map_location=device))
        st.sidebar.success("✅ Loaded trained weights!")
    except FileNotFoundError:
        st.sidebar.warning("⚠️ Weights not found. Using random init.")
    gen.eval()
    return gen

# --- Sidebar Controls ---
st.sidebar.title("🎨 Control Panel")
st.sidebar.markdown("---")
num_images = st.sidebar.slider("Number of samples", min_value=4, max_value=64, value=16, step=4)
grid_cols = st.sidebar.selectbox("Grid columns", [2, 4, 8], index=1)
noise_seed = st.sidebar.number_input("Random Seed", value=42)

st.sidebar.markdown("### 🧬 Interpolation")
interp_steps = st.sidebar.slider("Steps", 5, 20, 10)
run_interp = st.sidebar.button("Run Interpolation")

st.sidebar.markdown("---")
st.sidebar.info("Application of WGAN: This model generates synthetic 32x32 images mimicking the CIFAR-10 distribution.")

# --- Main App ---
st.title("🚀 WGAN CIFAR-10 Explorer")
st.markdown("##### Generating Visual Diversity with Wasserstein Generative Adversarial Networks")

tab1, tab2, tab3 = st.tabs(["🖼️ Image Generator", "🌀 Latent Space", "📚 About WGAN"])

gen = load_model()

with tab1:
    st.header("Generate Synthetic Samples")
    if st.button("✨ Generate New Samples"):
        torch.manual_seed(noise_seed)
        with st.spinner("Dreaming up images..."):
            time.sleep(0.5) # For effect
            with torch.no_grad():
                noise = torch.randn(num_images, Z_DIM, 1, 1).to(device)
                fake_images = gen(noise)
                fake_images = fake_images * 0.5 + 0.5
                
            cols = st.columns(grid_cols)
            for i in range(num_images):
                img_tensor = fake_images[i].cpu()
                img_np = img_tensor.permute(1, 2, 0).numpy()
                img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
                img_pil = Image.fromarray(img_np)
                img_pil = img_pil.resize((256, 256), Image.Resampling.NEAREST)
                
                with cols[i % grid_cols]:
                    st.image(img_pil, width='stretch')

with tab2:
    st.header("Latent Space Interpolation")
    st.write("WGANs learn a continuous manifold. Moving between two points in 'Z' space smoothly transforms one image into another.")
    
    if run_interp:
        with st.spinner("Interpolating manifold..."):
            with torch.no_grad():
                z1 = torch.randn(1, Z_DIM, 1, 1).to(device)
                z2 = torch.randn(1, Z_DIM, 1, 1).to(device)
                
                # Slerp or Simple Lerp
                results = []
                for alpha in np.linspace(0, 1, interp_steps):
                    z_interp = z1 * (1 - alpha) + z2 * alpha
                    img = gen(z_interp)
                    img = img * 0.5 + 0.5
                    results.append(img.squeeze(0))
            
            # Display as a row
            row_cols = st.columns(interp_steps)
            for idx, img_tensor in enumerate(results):
                img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
                img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
                img_pil = Image.fromarray(img_np).resize((256, 256))
                row_cols[idx].image(img_pil, width='stretch')
            st.success("Manifold walk complete!")
    else:
        st.info("Click 'Run Interpolation' in the sidebar to see the transition between two random points in the latent space.")

with tab3:
    col_left, col_right = st.columns(2)
    with col_left:
        st.header("The WGAN Philosophy")
        st.write("""
        The **Wasserstein GAN** uses the Earth Mover distance to measure similarity between distributions. 
        Unlike standard GANs, it provides meaningful gradients even when the distributions are far apart.
        
        **Key Architectural Choices:**
        - **Critic vs Discriminator**: It doesn't classify; it scores quality.
        - **Weight Clipping**: Enforces Lipschitz continuity.
        - **No BatchNorm in Critic**: Uses LayerNorm or nothing to prevent batch-level dependencies.
        """)
        
        st.latex(r"W(P_r, P_g) = \sup_{\| f \|_L \leq 1} E_{x \sim P_r}[f(x)] - E_{x \sim P_g}[f(x)]")
    
    with col_right:
        st.header("Real-World Applications")
        st.info("**1. Data Augmentation**\nGenerate rare samples for imbalanced CIFAR-like datasets.")
        st.info("**2. Feature Learning**\nThe Critic's hidden layers act as a robust feature extractor.")
        st.info("**3. Denoising**\nMapping corrupted inputs back to the learned manifold.")
        st.info("**4. Anomaly Detection**\nHigh reconstruction error identifies out-of-distribution inputs.")

st.markdown("---")
st.markdown("<p style='text-align: center; color: #6e6e6e;'>Built with PyTorch & Streamlit | CIFAR-10 WGAN Implementation</p>", unsafe_allow_html=True)
