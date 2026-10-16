from spritegen.utils.config import load_config

def test_load_data_config():
    config = load_config("configs/data.yaml")
    assert config["image_size"] == 64
    assert config["seed"] == 42


def test_augment_classes_are_known_classes():
    config = load_config("configs/data.yaml")
    assert set(config["augment_classes"]) <= set(config["classes"])
