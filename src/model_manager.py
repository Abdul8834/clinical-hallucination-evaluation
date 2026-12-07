import torch
import gc
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from config_v2 import MODELS, TORCH_DTYPE, DEVICE_MAP, MAX_NEW_TOKENS, TEMPERATURE, VERIFY_TEMP

_current_model_name = None
_pipe               = None
_tokenizer          = None

# Models that do not support the 'system' role in their chat template.
# For these, the system message is merged into the first user turn.
NO_SYSTEM_ROLE_MODELS = {"biomistral_7b"}


def _merge_system_into_user(messages):
    """Fold a leading system message into the first user turn.

    BioMistral (and some other base-tuned models) only allow
    strict user/assistant alternation and will raise a TemplateError
    if a 'system' role is present.
    """
    messages = list(messages)  # don't mutate the caller's list
    if messages and messages[0]["role"] == "system":
        system_content = messages[0]["content"]
        rest = messages[1:]
        if rest and rest[0]["role"] == "user":
            rest[0] = {
                "role": "user",
                "content": f"{system_content}\n\n{rest[0]['content']}"
            }
            return rest
        # Edge case: system message with no following user turn: just drop it
        return rest
    return messages


def load_model(model_name):
    global _current_model_name, _pipe, _tokenizer

    if _current_model_name == model_name:
        return _pipe

    # Unload previous model
    if _pipe is not None:
        print(f"  Unloading {_current_model_name}...")
        del _pipe, _tokenizer
        _pipe = _tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()

    path = MODELS[model_name]
    print(f"  Loading {model_name} from {path}...")
    _tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=TORCH_DTYPE, device_map=DEVICE_MAP,
    )
    _pipe = pipeline(
        "text-generation", model=model,
        tokenizer=_tokenizer,
        torch_dtype=TORCH_DTYPE,
        device_map=DEVICE_MAP,
    )
    _current_model_name = model_name
    print(f"  {model_name} ready.")
    return _pipe


def unload_current():
    global _current_model_name, _pipe, _tokenizer
    if _pipe is not None:
        print(f"  Unloading {_current_model_name}...")
        del _pipe, _tokenizer
        _pipe = _tokenizer = None
        _current_model_name = None
        gc.collect()
        torch.cuda.empty_cache()


def generate(model_name, messages, temperature=TEMPERATURE, max_new_tokens=MAX_NEW_TOKENS):
    pipe = load_model(model_name)

    # Merge system role into user turn for models that don't support it
    if model_name in NO_SYSTEM_ROLE_MODELS:
        messages = _merge_system_into_user(messages)

    out = pipe(
        messages,
        max_new_tokens=max_new_tokens,
        temperature=max(float(temperature), 1e-6),
        do_sample=temperature > 0,
        pad_token_id=_tokenizer.eos_token_id,
        return_full_text=False,
    )
    return out[0]["generated_text"].strip()