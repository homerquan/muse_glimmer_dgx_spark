from pathlib import Path


VLLM_MODELS = Path("/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models")


def replace_once(path: Path, old: str, new: str, already: str | None = None) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text or (already is not None and already in text):
        return
    if text.count(old) != 1:
        raise RuntimeError(f"Expected exactly one patch target in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


registry = VLLM_MODELS / "registry.py"
registry_anchor = (
    '    "MuseGlimmerAssistantModel": '
    '("qwen3_dflash", "DFlashQwen3ForCausalLM"),\n'
)
registry_alias = (
    '    "DFlashMuseGlimmerAssistantModel": '
    '("qwen3_dflash", "DFlashQwen3ForCausalLM"),\n'
)
registry_text = registry.read_text(encoding="utf-8")
if registry_alias not in registry_text:
    if registry_text.count(registry_anchor) != 1:
        raise RuntimeError("Muse Glimmer DFlash registry anchor not found")
    registry.write_text(
        registry_text.replace(registry_anchor, registry_anchor + registry_alias, 1),
        encoding="utf-8",
    )


interfaces = VLLM_MODELS / "interfaces.py"
replace_once(
    interfaces,
    '''        assert hasattr(parent_ref, "model"), (
            "Model instance must have 'model' attribute to set number of layers"
        )
        assert isinstance(parent_ref.model, EagleModelMixin), (
            "Model instance must inherit from EagleModelMixin to set auxiliary layers"
        )
        parent_ref.model._set_aux_hidden_state_layers(layers)
''',
    '''        eagle_model = (
            parent_ref
            if isinstance(parent_ref, EagleModelMixin)
            else getattr(parent_ref, "model", None)
        )
        assert isinstance(eagle_model, EagleModelMixin), (
            "Model instance must inherit from EagleModelMixin to set auxiliary layers"
        )
        eagle_model._set_aux_hidden_state_layers(layers)
''',
    # Newer Muse images include an equivalent upstream implementation.
    already='''        holder._set_aux_hidden_state_layers(layers)
''',
)
replace_once(
    interfaces,
    '''        assert hasattr(parent_ref, "model"), (
            "Model instance must have 'model' attribute to get number of layers"
        )
        assert hasattr(parent_ref.model, "layers"), (
            "Model instance must have 'layers' attribute to get number of layers"
        )
        num_layers = len(parent_ref.model.layers)
''',
    '''        eagle_model = (
            parent_ref
            if isinstance(parent_ref, EagleModelMixin)
            else getattr(parent_ref, "model", None)
        )
        assert hasattr(eagle_model, "layers"), (
            "Model instance must have 'layers' attribute to get number of layers"
        )
        num_layers = len(eagle_model.layers)
''',
    # Newer Muse images include an equivalent upstream implementation.
    already='''        num_layers = len(holder.layers)
''',
)


# vLLM intentionally loads muse_glimmer_assistant through Qwen3Config. The
# current Transformers Qwen3Config retains layer_types but drops the assistant
# checkpoint's top-level `sliding_window: 2048`. Restore that published value
# before EAGLEConfig creates the DFlash draft model.
speculative = Path("/usr/local/lib/python3.12/dist-packages/vllm/config/speculative.py")
replace_once(
    speculative,
    '''        initial_architecture = hf_config.architectures[0]
        if hf_config.model_type in (
''',
    '''        initial_architecture = hf_config.architectures[0]
        if initial_architecture == "MuseGlimmerAssistantModel":
            hf_config.update({"sliding_window": 2048})
        if hf_config.model_type in (
''',
)


# The Muse assistant export stores the residual projection and its input norm
# under `encoder.*`; the generic DFlash module names them `fc` and
# `hidden_norm`. Map only those two checkpoint keys before the loader adds the
# normal `model.` prefix.
dflash_model = VLLM_MODELS / "qwen3_dflash.py"
replace_once(
    dflash_model,
    '''            if "t2d" in name:
                continue
            if "d2t" in name:
''',
    '''            if "t2d" in name:
                continue
            if name == "encoder.fc.weight":
                name = "fc.weight"
            elif name == "encoder.output_norm_enc.weight":
                name = "hidden_norm.weight"
            if "d2t" in name:
''',
)


# Muse's get_language_model() already returns its inner decoder. The generic
# DFlash weight-sharing helper assumes another `.model` level when tying the
# target embeddings and LM head.
dflash_utils = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/spec_decode/dflash/utils.py"
)
replace_once(
    dflash_utils,
    '''    target_inner = target_language_model.model
    draft_inner = dflash_model.model
''',
    '''    target_inner = (
        target_language_model.model
        if hasattr(target_language_model, "model")
        else target_language_model
    )
    draft_inner = dflash_model.model
''',
    # Newer Muse images include the same unwrap behavior using getattr().
    already='''    target_inner = getattr(target_language_model, "model", target_language_model)
''',
)
