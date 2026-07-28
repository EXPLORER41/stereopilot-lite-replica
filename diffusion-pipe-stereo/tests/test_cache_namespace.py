from utils.dataset import Dataset


class FakeModel:
    name = 'wan_stereo_dual'
    cache_namespace = 'wan_stereo'
    framerate = 16
    pixels_round_to_multiple = 16

    def model_specific_dataset_config_validation(self, dataset_config):
        return None


class FakeModelWithEmptyNamespace(FakeModel):
    name = 'wan_stereo'
    cache_namespace = ''


class FakeModelWithDefaultNamespace(FakeModel):
    name = 'wan_stereo'
    cache_namespace = None


class FakeModelWithoutNamespace:
    name = 'wan_stereo'
    framerate = 16
    pixels_round_to_multiple = 16

    def model_specific_dataset_config_validation(self, dataset_config):
        return None


def test_dataset_uses_explicit_cache_namespace():
    dataset = Dataset({'directory': []}, FakeModel())
    assert dataset.model.name == 'wan_stereo_dual'
    assert dataset.model_name == 'wan_stereo'


def test_dataset_rejects_empty_cache_namespace():
    try:
        Dataset({'directory': []}, FakeModelWithEmptyNamespace())
    except ValueError as error:
        assert 'cache_namespace' in str(error)
    else:
        raise AssertionError('Expected an empty cache namespace to be rejected')


def test_dataset_falls_back_to_model_name():
    for model in (FakeModelWithoutNamespace(), FakeModelWithDefaultNamespace()):
        dataset = Dataset({'directory': []}, model)
        assert dataset.model_name == 'wan_stereo'
