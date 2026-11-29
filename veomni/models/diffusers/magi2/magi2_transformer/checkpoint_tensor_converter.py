"""Load the released MAGI-2 preview checkpoint into the eager model.

Parameter names already match (``block.layers.{i}.*``, ``pre_adapter.*``, ``post_adapter.*``)
and expert tensors are stored full ``(head, expert)``-major, so a single-rank model needs no
reshaping. This converter adds the two behaviours of
``MAGI-2-preview/inference/infra/checkpoint/magi2_checkpointing.py`` that matter here:

- Layer prefix: keys of layers ``>= num_layers`` are skipped by name, never read.
- Router bias: ``expert_bias`` takes the ``expert_bias_ema`` tensor when
  ``router_bias_source == "ema"`` (the inference default), else the raw value.
"""

import re

from veomni.models.checkpoint.convert import ConvertedCheckpointTensor


_LAYER = re.compile(r"^block\.layers\.(\d+)\.")
_BIAS = "moe_mlp.router.expert_bias"
_EMA = _BIAS + "_ema"


class Magi2CheckpointTensorConverter:
    def __init__(self, num_layers: int, router_bias_source: str = "ema"):
        if router_bias_source not in ("ema", "main"):
            raise ValueError(f"router_bias_source must be 'ema' or 'main', got {router_bias_source!r}.")
        self.num_layers = num_layers
        self.router_bias_source = router_bias_source
        self.skipped_layer_keys: set[str] = set()
        self._raw: dict[str, object] = {}
        self._ema: dict[str, object] = {}

    def _beyond_prefix(self, name: str) -> bool:
        match = _LAYER.match(name)
        return match is not None and int(match.group(1)) >= self.num_layers

    def can_handle(self, name: str) -> bool:
        return self._beyond_prefix(name) or name.endswith((_BIAS, _EMA))

    def should_skip_without_loading(self, name: str) -> bool:
        return self._beyond_prefix(name)

    def record_skip_without_loading(self, name: str) -> None:
        self.skipped_layer_keys.add(name)

    def convert(self, name: str, tensor):
        if self._beyond_prefix(name):
            self.skipped_layer_keys.add(name)
            return None
        if name.endswith(_EMA):
            self._ema[name[: -len(_EMA)]] = tensor
            return ConvertedCheckpointTensor(name=name, tensor=tensor)
        self._raw[name[: -len(_BIAS)]] = tensor
        return None

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        results = []
        for prefix in sorted(self._raw.keys() | self._ema.keys()):
            use_ema = self.router_bias_source == "ema" and prefix in self._ema
            tensor = self._ema[prefix] if use_ema else self._raw.get(prefix)
            if tensor is not None:
                results.append(ConvertedCheckpointTensor(name=prefix + _BIAS, tensor=tensor))
        self._raw.clear()
        self._ema.clear()
        return results


def create_magi2_checkpoint_tensor_converter(model) -> Magi2CheckpointTensorConverter:
    config = model.config
    return Magi2CheckpointTensorConverter(config.num_layers, config.router_bias_source)
