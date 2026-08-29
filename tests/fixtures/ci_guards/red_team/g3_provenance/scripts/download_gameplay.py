from datasets import load_dataset


def download() -> object:
    return load_dataset("external-gameplay")
