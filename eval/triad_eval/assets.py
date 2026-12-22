"""Resolve already-downloaded directories or data-only Hugging Face snapshots."""

from pathlib import Path

MODELS = {
    "base": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "triad": ("GaTech-EIC/Qwen3-8B-TriAD", "58927347b28be39fe48d09162c04d75147ef6141"),
    "dflash": ("z-lab/Qwen3-8B-DFlash-b16", "9b41424b7109f9c5413454f481b09a82b85333f4"),
    "eagle3": ("AngelSlim/Qwen3-8B_eagle3", "9629dfce7a4a10564dd48d3e5485c3976095653c"),
}


def resolve_model(spec, *, revision=None, offline=False):
    path = Path(spec).expanduser()
    if path.is_dir():
        if revision:
            raise ValueError("A revision applies to a Hub ID, not a local directory")
        return path.resolve()
    if path.exists() or str(spec).startswith(("/", ".", "~")):
        raise ValueError(f"Not a local model directory: {spec}")
    from huggingface_hub import snapshot_download

    known = dict(MODELS.values())
    return Path(
        snapshot_download(
            repo_id=spec,
            revision=revision or known.get(spec),
            local_files_only=offline,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "pytorch_model*.bin",
                "*.txt",
                "*.model",
                "*.jinja",
                "*.tiktoken",
            ],
        )
    )
