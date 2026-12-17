"""
# PDA-UNET Model Architecture
This file defines the PDA-UNET (Pyramid Dilated Attention U-Net) architecture
for blood vessel segmentation, implemented in PyTorch.

## Architecture Components
The model is composed of three main custom modules:

1.  **`ConvBlock`**:
    * A standard U-Net double-convolution block:
    * `(Conv2D -> BatchNorm2D -> ReLU) * 2`

2.  **`PyramidDilatedBlock` (ASPP - Atrous Spatial Pyramid Pooling)**:
    * This is the "PD" (Pyramid Dilated) component.
    * It serves as the bottleneck of the U-Net.
    * It uses multiple parallel dilated convolutions with different rates
      (e.g., 1, 6, 12, 18) to capture multi-scale context.
    * It also includes a global average pooling branch.
    * All branch outputs are concatenated and fused with a 1x1 convolution.

3.  **`AttentionGate`**:
    * This is the "A" (Attention) component.
    * It is used on the skip connections (as in Attention U-Net).
    * It learns a "mask" to suppress irrelevant features from the encoder
      and highlight salient features (like vessels) before they are
      concatenated with the decoder's feature map.

4.  **`PDA_UNET`**:
    * The main class that assembles the architecture.
    * **Encoder**: Standard U-Net contracting path (ConvBlocks + MaxPool).
    * **Bottleneck**: Replaced by the `PyramidDilatedBlock`.
    * **Decoder**: Standard U-Net expansive path (ConvTranspose2D).
    * **Skip Connections**: Gated by the `AttentionGate` module before
      concatenation.

## Usage
```python
import torch
from model import PDA_UNET

# Create a model for 1-channel grayscale input and 1-channel mask output
model = PDA_UNET(in_channels=1, out_channels=1)

# Create a dummy input batch (Batch_size, Channels, Height, Width)
dummy_input = torch.randn(1, 1, 256, 256)

# Forward pass
output_logits = model(dummy_input)

# Output will be logits, apply sigmoid for probabilities
# output_probs = torch.sigmoid(output_logits)

print(f"Input shape: {dummy_input.shape}")
print(f"Output shape: {output_logits.shape}")
```
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

# --- [ 1. Building Block: ConvBlock ] ---

class ConvBlock(nn.Module):
    """
    Standard (Convolution -> Batch Normalization -> ReLU) * 2 block.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

# --- [ 2. Building Block: Attention Gate ("A") ] ---

class AttentionGate(nn.Module):
    """
    Attention Gate (AG) module to focus on salient features in skip connections.
    """
    def __init__(self, g_channels: int, x_channels: int, inter_channels: int):
        """
        Args:
            g_channels (int): Channels from the gating signal (decoder).
            x_channels (int): Channels from the skip connection (encoder).
            inter_channels (int): Intermediate channels.
        """
        super(AttentionGate, self).__init__()
        
        # Gating signal convolution (from decoder)
        self.W_g = nn.Sequential(
            nn.Conv2d(g_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        
        # Skip connection convolution (from encoder)
        self.W_x = nn.Sequential(
            nn.Conv2d(x_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        
        # Generates the 1-channel attention mask
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g (torch.Tensor): Gating signal from the decoder path.
            x (torch.Tensor): Skip connection from the encoder path.
        
        Returns:
            torch.Tensor: The "attended" skip connection (x * attention_mask).
        """
        # Process gating signal and skip connection
        g_out = self.W_g(g)
        x_out = self.W_x(x)
        
        # Add processed signals. Note: We assume g and x have same H, W
        # (after up-sampling in the main U-Net decoder).
        psi_in = self.relu(g_out + x_out)
        
        # Compute attention mask (values 0 to 1)
        attention_mask = self.psi(psi_in)
        
        # Apply mask to the original skip connection
        return x * attention_mask

# --- [ 3. Building Block: Pyramid Dilated Block ("PD") ] ---

class PyramidDilatedBlock(nn.Module):
    """
    Atrous Spatial Pyramid Pooling (ASPP) block for multi-scale context.
    This is the "Pyramid Dilated" (PD) component of the bottleneck.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super(PyramidDilatedBlock, self).__init__()
        
        # Dilation rates for the "pyramid"
        dilations = [1, 6, 12, 18]
        
        # Each parallel branch will have 1/5th of the output channels
        branch_channels = out_channels // 5

        # 1x1 Convolution branch
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )
        
        # Dilated 3x3 Convolution branches
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=dilations[1], dilation=dilations[1], bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=dilations[2], dilation=dilations[2], bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=dilations[3], dilation=dilations[3], bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )
        
        # Global Average Pooling branch
        self.global_pool_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # Pool to 1x1
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )
        
        # Fusion layer: 1x1 Conv to fuse all concatenated branches
        total_branch_channels = branch_channels * 5
        self.fuse = nn.Sequential(
            nn.Conv2d(total_branch_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        # Get input spatial size
        input_size = x.shape[2:] # (H, W)
        
        # Run parallel branches
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        
        # Global pooling branch
        b_global = self.global_pool_branch(x)
        # Upsample global pool output to match other branches
        b_global = F.interpolate(b_global, size=input_size, mode='bilinear', align_corners=False)
        
        # Concatenate all branch outputs along the channel dimension
        x_cat = torch.cat([b1, b2, b3, b4, b_global], dim=1)
        
        # Fuse features
        x_fused = self.fuse(x_cat)
        
        return x_fused

# --- [ 4. Main Model: PDA-UNET ] ---

class PDA_UNET(nn.Module):
    """
    PDA-UNET: U-Net with a Pyramid Dilated (ASPP) bottleneck and
    Attention Gates on skip connections.
    """
    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super(PDA_UNET, self).__init__()
        
        # Feature channels at each level
        f = [64, 128, 256, 512, 1024]
        
        # --- Encoder (Contracting Path) ---
        self.enc1 = ConvBlock(in_channels, f[0]) # 64 channels
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc2 = ConvBlock(f[0], f[1]) # 128 channels
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc3 = ConvBlock(f[1], f[2]) # 256 channels
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc4 = ConvBlock(f[2], f[3]) # 512 channels
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Bottleneck (Pyramid Dilated "PD") ---
        self.bottleneck = PyramidDilatedBlock(f[3], f[4]) # 512 -> 1024

        # --- Decoder (Expansive Path) ---
        self.up4 = nn.ConvTranspose2d(f[4], f[3], kernel_size=2, stride=2)
        self.att4 = AttentionGate(g_channels=f[3], x_channels=f[3], inter_channels=f[2])
        self.dec4 = ConvBlock(f[4], f[3]) # 1024 (512+512) -> 512
        
        self.up3 = nn.ConvTranspose2d(f[3], f[2], kernel_size=2, stride=2)
        self.att3 = AttentionGate(g_channels=f[2], x_channels=f[2], inter_channels=f[1])
        self.dec3 = ConvBlock(f[3], f[2]) # 512 (256+256) -> 256
        
        self.up2 = nn.ConvTranspose2d(f[2], f[1], kernel_size=2, stride=2)
        self.att2 = AttentionGate(g_channels=f[1], x_channels=f[1], inter_channels=f[0])
        self.dec2 = ConvBlock(f[2], f[1]) # 256 (128+128) -> 128
        
        self.up1 = nn.ConvTranspose2d(f[1], f[0], kernel_size=2, stride=2)
        self.att1 = AttentionGate(g_channels=f[0], x_channels=f[0], inter_channels=f[0] // 2)
        self.dec1 = ConvBlock(f[1], f[0]) # 128 (64+64) -> 64
        
        # --- Final Output Layer ---
        # 1x1 convolution to map to output channels (e.g., 1 for binary mask)
        self.out_conv = nn.Conv2d(f[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        # --- Encoder Path ---
        s1 = self.enc1(x)    # Skip connection 1
        s2 = self.enc2(self.pool1(s1)) # Skip connection 2
        s3 = self.enc3(self.pool2(s2)) # Skip connection 3
        s4 = self.enc4(self.pool3(s3)) # Skip connection 4
        
        # --- Bottleneck ---
        b = self.bottleneck(self.pool4(s4))
        
        # --- Decoder Path ---
        # Level 4
        d4 = self.up4(b)
        # --- [ FIX ] ---
        # Resize d4 to match s4's size in case of odd dimensions
        d4 = F.interpolate(d4, size=s4.shape[2:], mode='bilinear', align_corners=False)
        # --- [ END FIX ] ---
        a4 = self.att4(g=d4, x=s4) # Attention-gated skip connection
        d4 = torch.cat((a4, d4), dim=1) # Concatenate
        d4 = self.dec4(d4)
        
        # Level 3
        d3 = self.up3(d4)
        # --- [ FIX ] ---
        # Resize d3 to match s3's size
        d3 = F.interpolate(d3, size=s3.shape[2:], mode='bilinear', align_corners=False)
        # --- [ END FIX ] ---
        a3 = self.att3(g=d3, x=s3)
        d3 = torch.cat((a3, d3), dim=1)
        d3 = self.dec3(d3)
        
        # Level 2
        d2 = self.up2(d3)
        # --- [ FIX ] ---
        # Resize d2 to match s2's size
        d2 = F.interpolate(d2, size=s2.shape[2:], mode='bilinear', align_corners=False)
        # --- [ END FIX ] ---
        a2 = self.att2(g=d2, x=s2)
        d2 = torch.cat((a2, d2), dim=1)
        d2 = self.dec2(d2)
        
        # Level 1
        d1 = self.up1(d2)
        # --- [ FIX ] ---
        # Resize d1 to match s1's size
        d1 = F.interpolate(d1, size=s1.shape[2:], mode='bilinear', align_corners=False)
        # --- [ END FIX ] ---
        a1 = self.att1(g=d1, x=s1)
        d1 = torch.cat((a1, d1), dim=1)
        d1 = self.dec1(d1)
        
        # --- Output ---
        # Final 1x1 Conv to get logits
        logits = self.out_conv(d1)
        
        return logits

# --- [ 5. Model Test ] ---

if __name__ == '__main__':
    print("--- Testing PDA-UNET Architecture ---")
    
    # Test with 1 input channel (grayscale) and 1 output channel (mask)
    model = PDA_UNET(in_channels=1, out_channels=1)
    
    # Create a dummy input tensor
    # Batch size=1, Channels=1, Height=256, Width=256
    # Note: U-Net can handle variable input sizes (if divisible by 2^4)
    dummy_input = torch.randn(1, 1, 256, 256)
    
    # Forward pass
    output = model(dummy_input)
    
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Check if output shape matches input shape
    assert dummy_input.shape == output.shape
    
    # Calculate total parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params / 1_000_000:.2f} M")
    
    print("\nTest PASSED: Output shape is correct.")