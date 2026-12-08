from pathlib import Path
import hashlib

from flax import nnx
from mace.calculators import foundations_models
from mace.tools.scripts_utils import extract_config_mace_model
from mace_jax.tools.device import configure_torch_runtime, get_torch_device
from jax_md._nn.mace.mace_jax_from_torch import convert_model


def load_foundation_model(source="mp", variant=None, device="cpu"):
    loader_kwargs = {"device": device}
    src = source.lower()

    if src in {"mp", "off", "omol"}:
        loader = getattr(foundations_models, f"mace_{src}")
        if variant is not None:
            loader_kwargs["model"] = variant
    elif src == "anicc":
        loader = foundations_models.mace_anicc
        if variant is not None:
            loader_kwargs["model_path"] = variant
    else:
        raise ValueError(f"Unknown foundation source: {source!r}")

    return loader(return_raw_model=True, **loader_kwargs).float().eval()


def load_local_model(model_file):
    """Load a trusted, single-head MACE Torch module, not a state dict."""
    import torch

    path = Path(model_file).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Not a model file: {path}")
    # Full Torch models require pickle; never load untrusted files.
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, torch.nn.Module):
        raise ValueError("Expected a serialized MACE Torch module, not a state dict")
    if not hasattr(raw, "atomic_numbers") or not hasattr(raw, "r_max"):
        raise ValueError("Local model lacks MACE atomic_numbers or r_max")
    heads = getattr(raw, "heads", None)
    if heads is not None and len(heads) != 1:
        raise ValueError("Multi-head MACE models are not supported by this adapter")
    return raw.float().eval()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_mace_model(source="mp", variant="small-0b2", *, return_backend_id=False,
                     model_file=None, required_atomic_numbers=None):
    torch_device = configure_torch_runtime(get_torch_device(), deterministic=True)

    if model_file is None:
        torch_model = load_foundation_model(source, variant, device="cpu")
        identity_source, identity_variant = source.lower(), variant
    else:
        if source != "mp" or variant not in (None, "small-0b2"):
            raise ValueError("Local model file cannot be combined with a foundation selection")
        path = Path(model_file).expanduser().resolve(strict=True)
        identity_source, identity_variant = "local-model-v1", _file_sha256(path)
        torch_model = load_local_model(path)
        if _file_sha256(path) != identity_variant:
            raise ValueError("Local model file changed during loading")
        if required_atomic_numbers is not None:
            available = set(int(z) for z in torch_model.atomic_numbers.detach().cpu().tolist())
            missing = set(int(z) for z in required_atomic_numbers) - available
            if missing:
                raise ValueError(f"Local MACE model lacks atomic numbers: {sorted(missing)}")
    torch_config = extract_config_mace_model(torch_model)
    if model_file is not None:
        if "r_max" not in torch_config:
            raise ValueError("Local MACE model configuration lacks r_max")

    if return_backend_id:
        from .mace_identity import fingerprint
        from importlib.metadata import version
        versions = {name: version(name) for name in
                    ("mace-torch", "mace-jax", "jax", "jax-md", "flax", "torch")}
        model_id = fingerprint(identity_source, identity_variant, versions,
                               type(torch_model), repr(torch_model), torch_config,
                               torch_model.state_dict())

    torch_model = torch_model.to(torch_device)

    graphdef, nnx_state, jax_config = convert_model(torch_model, torch_config)
    jax_model = nnx.merge(graphdef, nnx_state)

    if return_backend_id:
        # Include the converted parameters and configuration, not only source weights.
        model_id = fingerprint(model_id, jax_config, nnx.state(jax_model).to_pure_dict())
        return jax_model, jax_config, torch_config, model_id
    return jax_model, jax_config, torch_config
