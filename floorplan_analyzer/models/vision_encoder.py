"""
Vision encoder model for floor plan classification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class Projection(nn.Module):
    def __init__(self, d_in: int, d_out: int, p: float=0.0) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_in, d_out, bias=False)
        self.linear2 = nn.Linear(d_out, d_out, bias=False)
        self.layer_norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed1 = self.linear1(x)
        embed2 = self.drop(self.linear2(F.gelu(embed1)))
        embeds = self.layer_norm(embed1 + embed2)
        return embeds


def projection_layers(d_in: int, d_out: int, layers: int) -> nn.Module:
    layers = sum(
        [[Projection(d_in, d_in), nn.GELU()] for _ in range(layers-1)], []
    ) + \
    [Projection(d_in, d_out)]
    return nn.Sequential(*layers)


class VisionEncoder(nn.Module):
    def __init__(self, base: nn.Module, d_in: int, d_out: int, n_projection_layers: int, class_names):
        super().__init__()
        self.base = base
        self.projection = projection_layers(d_in, d_out, n_projection_layers)
        
        self.base.eval()
        for p in self.base.parameters():
            p.requires_grad = False

        self.fc = nn.Linear(d_out, len(class_names))

    def forward(self, x):
        projected_vec = self.projection(self.base(x))
        return self.fc(projected_vec)


def create_vision_encoder(class_names, image_model="edgenext_small", projection_layers=3, embed_dim=512):
    """
    Create a vision encoder model
    
    Args:
        class_names: List of class names
        image_model: Base model name
        projection_layers: Number of projection layers
        embed_dim: Embedding dimension
        
    Returns:
        VisionEncoder model
    """
    image_base = timm.create_model(image_model, num_classes=0)
    model = VisionEncoder(
        image_base, 
        image_base.num_features, 
        embed_dim, 
        projection_layers, 
        class_names
    )
    return model 