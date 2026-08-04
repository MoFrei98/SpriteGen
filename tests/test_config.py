from spritegen.utils.config import load_config


def test_load_data_config():
    config = load_config("configs/data.yaml")
    assert config["image_size"] == 128
    assert config["seed"] == 42
