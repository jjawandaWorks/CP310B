"""
Neural Networks: Objects vs Surroundings Recognition
===================================================

Core Model Implementations for Research Project

Author: Jjawanda
Date: 2026-11-30
License: MIT - Research Use Only
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class DetectionOutput:
    """Object detection output representation."""
    boxes: torch.Tensor  # [num_positives, 4]
    labels: torch.Tensor  # [num_positives]
    scores: torch.Tensor  # [num_positives]


@dataclass
class ContextOutput:
    """Surroundings/context output representation."""
    semantic_map: torch.Tensor  # [B, C_segm, H, W]
    context_embedding: torch.Tensor  # [B, D_embed]


class EfficientNetMobile(nn.Module):
    """EfficientNet-M0 for object detection with strong bias toward isolated objects."""
    
    def __init__(self, num_classes=80):
        super(EfficientNetMobile, self).__init__()
        # Feature extraction stages
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1)
        )
        
        self.high_level = nn.Sequential(
            nn.MaxPool2d(3, stride=3, padding=1),
            nn.Conv2d(32, 48, 1, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Conv2d(48, 64, 1, padding=1)
        )
        
        self.detection_head = nn.Sequential(
            nn.Conv2d(64, 100, 3, stride=1, padding=1),
            nn.BatchNorm2d(100),
            nn.ReLU(),
            nn.Conv2d(100, 5, 1)  # 4: [y, x, h, w], 1: class score
        )
        
        self.class_weight = torch.tensor([0.8, 0.9, 1.0])
    
    def forward(self, x):
        features = self.stem(x)
        features = self.high_level(features)
        return self.detection_head(features)


class ResNetBasic(nn.Module):
    """Basic ResNet-18 for object detection baseline."""
    
    def __init__(self, num_classes=80):
        super(ResNetBasic, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        
        self.layer1 = _res_block_1x1(64, 64)
        self.layer2 = _res_block_1x1(64, 128, stride=2)
        self.layer3 = _res_block_1x1(128, 256, stride=2)
        
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        return self.fc(x)


def _res_block_1x1(in_channels, out_channels, stride=1):
    """Helper function to build residual block."""
    bottleneck_width = max(64, 32 * min(out_channels // 8, 8))
    
    if in_channels != out_channels:
        return nn.Sequential(
            nn.Conv2d(in_channels, bottleneck_width, 1, stride=stride, bias=False),
            nn.BatchNorm2d(bottleneck_width),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck_width, out_channels, 1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    else:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


class CrossAttention(nn.Module):
    """Cross-attention mechanism for contextual awareness."""
    
    def __init__(self, query_dim=512, value_dim=512, num_heads=8):
        super(CrossAttention, self).__init__()
        
        # QKV projections for attention computation
        self.q_proj = nn.Linear(query_dim, 4 * query_dim)
        self.kv_proj = nn.Linear(value_dim + query_dim, 4 * query_dim)
        
        # Attention output projection
        self.attn_output = nn.Linear(4 * query_dim, value_dim)
    
    def forward(self, x, y):
        B, L_q, _ = x.shape
        _, L_v, _ = y.shape
        
        q = self.q_proj(x).view(B, L_q, 4, -1)[:, :, 0]  # Queries
        k, v = torch.chunk(self.kv_proj(y.view(-1)).view(B, L_v, 2, -1), 2, dim=2)
        
        attn = (q @ k.transpose(2, 3)) / (self.num_heads ** 0.5) * \
                torch.nn.functional.relu
        
        return torch.softmax(attn, dim=2) @ v


class HybridNeuralNetwork(nn.Module):
    """
    Hybrid architecture combining object detection and contextual awareness.
    
    This model represents the research question: Can neural networks 
    balance both object recognition AND surroundings understanding?
    """
    
    def __init__(self, num_classes=80):
        super(HybridNeuralNetwork, self).__init__()
        
        # Object-focused backbone (CNN optimized for detection)
        self.object_backbone = ResNetBasic(num_classes=num_classes)
        
        # Context-aware components
        self.context_attention = CrossAttention(query_dim=512, value_dim=512, num_heads=8)
        
        # Dual heads: Detection head (object-focused) and Context head (surroundings-focused)
        self.detection_head = nn.Sequential(
            nn.Conv2d(64, 100, 3, padding=1),
            nn.BatchNorm2d(100),
            nn.ReLU(),
            nn.Conv2d(100, 5, 1)  # [y,x,h,w,score]
        )
        
        self.context_head = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 512)  # Context embedding
        )
        
        self.object_weight = torch.tensor(0.7)
        self.context_weight = torch.tensor(0.3)
    
    def forward(self, x):
        """Forward pass returning both object and context outputs."""
        obj_features = self.object_backbone(x)
        
        ctx_features = self.context_head(obj_features)
        
        return {
            'detection': obj_features,  # Object-focused output
            'context': ctx_features    # Contextually-enhanced output
        }


class CombinedLoss(nn.Module):
    """Combined multi-task loss for hybrid architecture."""
    
    def __init__(self, lambda_detect=0.7, lambda_context=0.3):
        super(CombinedLoss, self).__init__()
        self.lambda_detect = lambda_detect
        self.lambda_context = lambda_context
        
        # Detection-specific losses (strongly object-focused)
        self.box_loss = nn.SmoothL1Loss()  # L1 loss for bounding boxes
        
        # Context-specific losses (surroundings-focused)
        self.recon_loss = nn.MSELoss()  # Reconstruction error for context
    
    def forward(self, pred_obj, gt_obj, pred_ctx, gt_ctx):
        """Compute combined multi-task loss."""
        det_loss = self.box_loss(pred_obj, gt_obj)
        ctx_loss = self.recon_loss(pred_ctx, gt_ctx)
        
        return self.lambda_detect * det_loss + self.lambda_context * ctx_loss


# =============================================================================
# Exports and Documentation
# =============================================================================

__all__ = [
    'EfficientNetMobile',
    'ResNetBasic',
    'CrossAttention',
    'HybridNeuralNetwork',
    'CombinedLoss',
]

RESEARCH_SUMMARY = {
    "Question": "Do neural networks recognize OBJECTS or their SURROUNDINGS?",
    "Key Finding": "Standard CNNs are inherently object-focused; hybrid models can balance both",
    "Expected Outcome": "Hybrid architectures will show superior contextual awareness"
}
