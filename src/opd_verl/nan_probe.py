"""Opt-in finite-value checks for the native student inference path."""

import torch
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.utils.padding import no_padding_2_padding


def _check(name, tensor):
    if tensor.is_nested:
        tensor = tensor.values()
    tensor = tensor.detach()
    if not torch.isfinite(tensor).all().item():
        raise RuntimeError(f"[NAN_PROBE] First failing check: {name}")
    if tensor.numel():
        print(
            f"[NAN_PROBE] {name}: shape={tuple(tensor.shape)}, "
            f"min={tensor.min().item()}, max={tensor.max().item()}",
            flush=True,
        )


_prepare_inputs = FSDPEngineWithLMHead.prepare_model_inputs
_prepare_outputs = FSDPEngineWithLMHead.prepare_model_outputs


def _checked_inputs(self, micro_batch):
    inputs, args = _prepare_inputs(self, micro_batch)
    for key in ("input_ids", "attention_mask", "position_ids"):
        value = inputs.get(key)
        if isinstance(value, torch.Tensor):
            _check(key, value)
    for key in ("temperature", "temperature_rmpad"):
        if key in args:
            _check(key, args[key])
    mask = micro_batch["response_mask"]
    _check("response_mask", mask)
    if mask.sum().item() <= 0:
        raise RuntimeError("[NAN_PROBE] Empty response mask")
    return inputs, args


def _checked_outputs(self, output, output_args, micro_batch, logits_processor_func):
    _check("raw_logits_before_temperature", output.logits)
    result = _prepare_outputs(self, output, output_args, micro_batch, logits_processor_func)
    for key in ("log_probs", "entropy"):
        if key in result:
            _check(key, result[key])
            _check(f"response_{key}", no_padding_2_padding(result[key], micro_batch))
    return result


# Loaded explicitly via HFModelConfig.external_lib in each native worker.
FSDPEngineWithLMHead.prepare_model_inputs = _checked_inputs
FSDPEngineWithLMHead.prepare_model_outputs = _checked_outputs
print("[NAN_PROBE] Native student checks installed", flush=True)
