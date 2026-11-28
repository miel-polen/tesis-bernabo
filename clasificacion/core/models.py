import torch
import torch.nn as nn
from torchvision import models


class FixedStandardize1d(nn.Module):
    """Estandariza el metadato con una media y un desvío fijos.

    A diferencia de nn.BatchNorm1d, no depende del lote y funciona con un solo
    grano, tanto al entrenar como al evaluar. Los valores se cargan con
    set_stats a partir del conjunto de entrenamiento.
    """

    def __init__(self, num_features=1, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(num_features))
        self.register_buffer("std", torch.ones(num_features))

    def set_stats(self, mean, std):
        with torch.no_grad():
            self.mean.copy_(torch.as_tensor(mean, dtype=self.mean.dtype).view(-1))
            self.std.copy_(torch.as_tensor(std, dtype=self.std.dtype).view(-1))

    def forward(self, x):
        return (x - self.mean) / (self.std + self.eps)


class MetadataFusionModel(nn.Module):
    def __init__(self, base_model_name, num_classes, use_metadata=True, pretrained=True,
                 meta_norm="batchnorm", meta_dim=1):
        super(MetadataFusionModel, self).__init__()
        self.use_metadata = use_metadata
        # meta_norm: "batchnorm" (la de la tesis) o "fixed" (FixedStandardize1d)
        self.meta_norm = meta_norm
        # meta_dim: 1 para el área escalar; más si se usa el vector calibrado
        self.meta_dim = int(meta_dim)
        
        # Extractor de características preentrenado en ImageNet, sin su clasificador
        self.base_model_name = base_model_name
        
        if base_model_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
            num_ftrs = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base
            self.feature_dim = num_ftrs
            
        elif base_model_name == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            base = models.densenet121(weights=weights)
            num_ftrs = base.classifier.in_features
            base.classifier = nn.Identity()
            self.backbone = base
            self.feature_dim = num_ftrs
            
        elif base_model_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            num_ftrs = base.classifier[1].in_features
            base.classifier[1] = nn.Identity() 
            self.backbone = base
            self.feature_dim = num_ftrs
            
        elif base_model_name == "mobilenet_v3_large":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_large(weights=weights)
            num_ftrs = base.classifier[3].in_features
            base.classifier[3] = nn.Identity()
            self.backbone = base
            self.feature_dim = num_ftrs
            
        else:
            raise ValueError(f"Modelo no implementado: {base_model_name}")
            
        # Rama del metadato de tamaño
        if self.use_metadata:
            if meta_norm == "fixed":
                norm_layer = FixedStandardize1d(self.meta_dim)
            else:
                # con lotes de un solo grano falla en modo entrenamiento
                norm_layer = nn.BatchNorm1d(self.meta_dim)
            self.meta_mlp = nn.Sequential(
                norm_layer,
                nn.Linear(self.meta_dim, 16),
                nn.ReLU(),
            )
            combined_dim = self.feature_dim + 16
        else:
            self.meta_mlp = None
            combined_dim = self.feature_dim
        
        # Cabeza de clasificación
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def set_meta_stats(self, mean, std):
        """Carga la media y el desvío del tamaño (sólo con meta_norm='fixed')."""
        if self.use_metadata and isinstance(self.meta_mlp[0], FixedStandardize1d):
            self.meta_mlp[0].set_stats(mean, std)

    def forward(self, x, meta):
        # x: lote de imágenes; meta: tamaños, (N,) o (N, meta_dim)
        features = self.backbone(x)  # (N, feature_dim)
        features = torch.flatten(features, 1)
        
        if self.use_metadata:
            meta = meta.view(-1, self.meta_dim)
            meta_emb = self.meta_mlp(meta)  # (N, 16)
            combined = torch.cat((features, meta_emb), dim=1)
        else:
            combined = features

        out = self.classifier(combined)
        return out

def get_model(model_name, num_classes, use_metadata=True, pretrained=True, meta_norm=None,
              meta_dim=None):
    # Si no se indican, meta_norm y meta_dim salen de Config
    if meta_norm is None or meta_dim is None:
        try:
            from clasificacion.config import Config
            if meta_norm is None:
                meta_norm = getattr(Config, "META_NORM", "batchnorm")
            if meta_dim is None:
                meta_dim = getattr(Config, "SIZE_FEATURE_DIM", 1)
        except Exception:
            meta_norm = meta_norm or "batchnorm"
            meta_dim = meta_dim or 1
    return MetadataFusionModel(model_name, num_classes, use_metadata, pretrained,
                               meta_norm=meta_norm, meta_dim=meta_dim)
