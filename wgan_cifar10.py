import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import os

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

# Hyperparameters
Z_DIM = 100
BATCH_SIZE = 64
LR = 5e-5
EPOCHS = 50
CRITIC_ITERATIONS = 5
WEIGHT_CLIP = 0.01

class Generator(nn.Module):
    def __init__(self, z_dim, img_channels):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            # Input: z_dim x 1 x 1
            nn.ConvTranspose2d(z_dim, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            # State: 256 x 4 x 4
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # State: 128 x 8 x 8
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # State: 64 x 16 x 16
            nn.ConvTranspose2d(64, img_channels, 4, 2, 1, bias=False),
            nn.Tanh()
            # Output: img_channels x 32 x 32
        )

    def forward(self, x):
        return self.model(x)

class Critic(nn.Module):
    def __init__(self, img_channels):
        super(Critic, self).__init__()
        self.model = nn.Sequential(
            # Input: img_channels x 32 x 32
            nn.Conv2d(img_channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            # State: 64 x 16 x 16
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.LayerNorm([128, 8, 8]), # WGAN: No BatchNorm in Critic, use LayerNorm or standard
            nn.LeakyReLU(0.2, inplace=True),
            # State: 128 x 8 x 8
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.LayerNorm([256, 4, 4]),
            nn.LeakyReLU(0.2, inplace=True),
            # State: 256 x 4 x 4
            nn.Conv2d(256, 1, 4, 1, 0),
            # Output: 1 x 1 x 1 (No sigmoid for WGAN)
        )

    def forward(self, x):
        return self.model(x).view(-1)

def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            if hasattr(m, 'weight') and m.weight is not None:
                nn.init.normal_(m.weight.data, 1.0, 0.02)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0)


def train():
    print(f"Using device: {device}")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5 for _ in range(3)], [0.5 for _ in range(3)]),
    ])

    dataset = torchvision.datasets.CIFAR10(root="dataset/", train=True, transform=transform, download=True)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    gen = Generator(Z_DIM, 3).to(device)
    critic = Critic(3).to(device)
    
    initialize_weights(gen)
    initialize_weights(critic)

    # Use RMSprop for standard WGAN
    opt_gen = optim.RMSprop(gen.parameters(), lr=LR)
    opt_critic = optim.RMSprop(critic.parameters(), lr=LR)

    os.makedirs('generated_images', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    # Fixed noise for consistent evaluation
    fixed_noise = torch.randn(32, Z_DIM, 1, 1).to(device)

    print("Starting Training...")
    # Train for just a few batches to verify locally, normally would do EPOCHS
    # We will do a full training look, but user can stop it any time
    
    for epoch in range(EPOCHS):
        for batch_idx, (real, _) in enumerate(dataloader):
            real = real.to(device)
            cur_batch_size = real.shape[0]

            # Train Critic
            for _ in range(CRITIC_ITERATIONS):
                noise = torch.randn(cur_batch_size, Z_DIM, 1, 1).to(device)
                fake = gen(noise)
                
                critic_real = critic(real).reshape(-1)
                critic_fake = critic(fake).reshape(-1)
                
                loss_critic = -(torch.mean(critic_real) - torch.mean(critic_fake))
                
                critic.zero_grad()
                loss_critic.backward(retain_graph=True)
                opt_critic.step()

                # Clip critic weights
                for p in critic.parameters():
                    p.data.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)

            # Train Generator
            output = critic(fake).reshape(-1)
            loss_gen = -torch.mean(output)
            
            gen.zero_grad()
            loss_gen.backward()
            opt_gen.step()
            
            if batch_idx % 100 == 0:
                print(f"Epoch [{epoch}/{EPOCHS}] Batch {batch_idx}/{len(dataloader)} "
                      f"Loss Critic: {loss_critic.item():.4f}, Loss Gen: {loss_gen.item():.4f}")
                
        # Save model and generated images
        with torch.no_grad():
            fake = gen(fixed_noise)
            img_grid = torchvision.utils.make_grid(fake[:32], normalize=True)
            torchvision.utils.save_image(img_grid, f"generated_images/epoch_{epoch}.png")
            
        torch.save(gen.state_dict(), "models/generator.pth")
        torch.save(critic.state_dict(), "models/critic.pth")

if __name__ == "__main__":
    train()
