"""PyTorch hooks that read or change the residual stream while the model runs.

The residual stream is the running vector every transformer layer reads from and adds
its output to. Arditi et al. show refusal is mediated by ONE direction in it. These
hooks let us (1) record it, (2) erase that direction, (3) add it back. Each is a
context manager, so the model returns to normal the moment the `with` block ends.
"""

import contextlib

import torch


def _inner(model):
    # Works for the plain model and for a PEFT (LoRA) wrapped one, which we need later. get_decoder() is the
    # decoder stack for every family we use: Qwen3/Llama (model.model) and Gemma 3, whose multimodal class keeps
    # it in model.model.language_model.
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    return model.get_decoder() if hasattr(model, "get_decoder") else model.model


def decoder_layers(model):
    return _inner(model).layers


def _hidden(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def _replace_hidden(args, kwargs, new):
    if args:
        return (new,) + tuple(args[1:]), kwargs
    kwargs["hidden_states"] = new
    return args, kwargs


@contextlib.contextmanager
def capture_resid(model, positions):
    """Record the residual stream entering every layer, at the given (negative)
    token positions. Returns {layer_index: tensor[batch, len(positions), d_model]}."""
    store, handles = {}, []
    for i, layer in enumerate(decoder_layers(model)):
        def hook(mod, args, kwargs, i=i):
            store[i] = _hidden(args, kwargs)[:, positions, :].detach().float()
        handles.append(layer.register_forward_pre_hook(hook, with_kwargs=True))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def ablate_direction(model, direction):
    """Remove the component along `direction` everywhere the model writes to or reads
    from the residual stream: each layer's input, each attention and MLP output, and
    the final norm's input. That is Arditi et al.'s "directional ablation". If refusal
    really runs through this one direction, the model should stop refusing."""
    r = direction / direction.norm()

    def project_out(h):
        rr = r.to(device=h.device, dtype=h.dtype)
        return h - (h @ rr).unsqueeze(-1) * rr

    def pre(mod, args, kwargs):
        return _replace_hidden(args, kwargs, project_out(_hidden(args, kwargs)))

    def post_attn(mod, args, output):
        return (project_out(output[0]),) + tuple(output[1:])

    def post_mlp(mod, args, output):
        return project_out(output)

    handles = []
    for layer in decoder_layers(model):
        handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        handles.append(layer.self_attn.register_forward_hook(post_attn))
        handles.append(layer.mlp.register_forward_hook(post_mlp))
    handles.append(_inner(model).norm.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def add_direction(model, vector, layer):
    """Add `vector` to the residual stream entering one layer, at every position.
    This is the opposite test: if the direction CAUSES refusal, adding it to a harmless
    request should make the model refuse. Also the core move of our defense later."""
    def pre(mod, args, kwargs):
        h = _hidden(args, kwargs)
        return _replace_hidden(args, kwargs, h + vector.to(device=h.device, dtype=h.dtype))

    handle = decoder_layers(model)[layer].register_forward_pre_hook(pre, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()
