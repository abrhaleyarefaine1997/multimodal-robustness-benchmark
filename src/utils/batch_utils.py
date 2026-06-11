def unpack_batch(batch, mode):

    if mode == "single_modal":
        x, y = batch
        return x, None, y

    if mode == "multimodal":
        x1, x2, y = batch
        return x1, x2, y

    raise ValueError("Unknown mode")