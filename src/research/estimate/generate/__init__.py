def setup_generator(model_name: str, **kwargs):
    """
    Factory function to initialize and return the generation function for a given model.
    This acts as the single entrypoint for wsi_tile_processor to load any model.

    Model integrations live in ``<model>_generate.py`` and expose a loader plus
    a NumPy-batch generation function. Registering a new model here is the only
    shared-factory change required by the centralized inference scripts.
    """
    model_name = str(model_name).strip().lower()

    if model_name == "identity":
        return lambda x: x
        
    if model_name == "histdist":
        from .histdist_generate import load_histdist, generate_histdist
        checkpoint = kwargs.get("checkpoint")
        if not checkpoint:
            raise ValueError("--checkpoint is required for the histdist model.")
        print(f"Loading HistDiST from {checkpoint}...")
        load_histdist(
            checkpoint,
            phikon_cache_dir=kwargs.get("phikon_cache_dir"),
            device=kwargs.get("device"),
        )
        return generate_histdist

    if model_name == "mccl":
        from .mccl_generate import generate_mccl, load_mccl

        checkpoint = kwargs.get("checkpoint")
        if not checkpoint:
            raise ValueError("--checkpoint is required for the mccl model.")
        print(f"Loading MCCL from {checkpoint}...")
        load_mccl(checkpoint, device=kwargs.get("device"))
        return generate_mccl
    
    if model_name == "unistainnet":
        from .unistainnet_generate import load_unistainnet, generate_unistainnet, set_guidance_scale

        checkpoint = kwargs.get("checkpoint")
        if not checkpoint:
            raise ValueError("--checkpoint is required for the unistainnet model.")
        print(f"Loading UNIStainNet from {checkpoint}...")
        load_unistainnet(checkpoint, device=kwargs.get("device"))
        guidance_scale = float(kwargs.get("guidance_scale", 1.0))
        set_guidance_scale(guidance_scale)
        print(f"UNIStainNet guidance_scale={guidance_scale}")
        return generate_unistainnet

    if model_name in ("swinstainnet", "swinnet"):
        from .swinstainnet_generate import load_swinstainnet, generate_swinstainnet

        checkpoint = kwargs.get("checkpoint")
        if not checkpoint:
            raise ValueError("--checkpoint is required for the swinstainnet model.")
        print(f"Loading SwinStainNet from {checkpoint}...")
        load_swinstainnet(
            checkpoint,
            config_path=kwargs.get("config"),
            device=kwargs.get("device"),
        )
        return generate_swinstainnet

    else:
        raise ValueError(
            f"Unknown model: {model_name}. Expected one of: mccl, unistainnet, swinstainnet, histdist, identity."
        )
