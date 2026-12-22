"""Register Prefix-LM in every Flame entry point that imports custom_models."""
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .config_prefix_lm import PrefixLMConfig
from .modeling_prefix_lm import PrefixLMForCausalLM, PrefixLMModel

AutoConfig.register("prefix_lm", PrefixLMConfig)
AutoModel.register(PrefixLMConfig, PrefixLMModel)
AutoModelForCausalLM.register(PrefixLMConfig, PrefixLMForCausalLM)

__all__ = ["PrefixLMConfig", "PrefixLMForCausalLM", "PrefixLMModel"]
