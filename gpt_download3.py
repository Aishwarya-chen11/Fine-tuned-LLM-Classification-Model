"""Download OpenAI's GPT-2 weights and return them as nested dictionaries of NumPy arrays."""
import json
import os
import re

import numpy as np

SIZES = ("124M", "355M", "774M", "1558M")
FILES = ("checkpoint", "encoder.json", "hparams.json", "model.ckpt.data-00000-of-00001",
         "model.ckpt.index", "model.ckpt.meta", "vocab.bpe")
BASE_URL = "https://openaipublic.blob.core.windows.net/gpt-2/models"


def download_file(url, path):
    import requests
    from tqdm import tqdm

    with requests.get(url, stream=True, timeout=60) as reply:
        reply.raise_for_status()
        size = int(reply.headers.get("content-length", 0))
        if os.path.exists(path) and os.path.getsize(path) == size:
            print(f"File already exists and is up-to-date: {path}")
            return
        with open(path + ".part", "wb") as file, tqdm(total=size, unit="iB", unit_scale=True, desc=os.path.basename(path)) as bar:
            for chunk in reply.iter_content(chunk_size=1024 * 1024):
                file.write(chunk)
                bar.update(len(chunk))
    os.replace(path + ".part", path)  # a half-finished download never looks complete


def load_params(checkpoint, n_layer):
    """model/h0/attn/c_attn/w  becomes  params["blocks"][0]["attn"]["c_attn"]["w"]"""
    import tensorflow as tf

    params = {"blocks": [{} for _ in range(n_layer)]}
    for name, _ in tf.train.list_variables(checkpoint):
        parts = name.split("/")[1:]
        block = re.fullmatch(r"h(\d+)", parts[0])
        target = params["blocks"][int(block[1])] if block else params
        if len(parts) > 1:  # the block number is already used, and "ln_f" isn't kept as a level
            parts = parts[1:]
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = np.squeeze(tf.train.load_variable(checkpoint, name))
    return params


def download_and_load_gpt2(model_size, models_dir):
    if model_size not in SIZES:
        raise ValueError(f"model_size must be one of {SIZES}")
    folder = os.path.join(models_dir, model_size)
    os.makedirs(folder, exist_ok=True)
    for name in FILES:
        download_file(f"{BASE_URL}/{model_size}/{name}", os.path.join(folder, name))
    with open(os.path.join(folder, "hparams.json"), encoding="utf-8") as file:
        settings = json.load(file)
    return settings, load_params(os.path.join(folder, "model.ckpt"), settings["n_layer"])
