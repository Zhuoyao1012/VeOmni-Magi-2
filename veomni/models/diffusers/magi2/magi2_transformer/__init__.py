"""Register the eager MAGI-2 transformer config and model."""

from veomni.models.registry import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY


@MODEL_CONFIG_REGISTRY.register("Magi2Transformer")
def register_magi2_transformer_config():
    from .configuration_magi2_transformer import Magi2TransformerConfig

    return Magi2TransformerConfig


@MODELING_REGISTRY.register("Magi2Transformer")
def register_magi2_transformer_modeling(_architecture: str | None = None):
    from .modeling_magi2_transformer import Magi2TransformerModel

    return Magi2TransformerModel
