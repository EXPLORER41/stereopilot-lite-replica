import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UTILS_PATH = ROOT / 'models' / 'wan_stereo_dual_utils.py'
SPEC = importlib.util.spec_from_file_location('wan_stereo_dual_utils', UTILS_PATH)
UTILS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(UTILS)


class FakeParameter:
    def __init__(self, pointer):
        self.pointer = pointer
        self.original_name = None

    def data_ptr(self):
        return self.pointer


class FakeModel:
    def __init__(self, pointers):
        self.parameters = {
            name: FakeParameter(pointer)
            for name, pointer in pointers.items()
        }

    def named_parameters(self):
        return self.parameters.items()


def test_assigns_unique_direction_names():
    l2r = FakeModel({'block.weight': 1, 'head.bias': 2})
    r2l = FakeModel({'block.weight': 3, 'head.bias': 4})
    UTILS.assign_directional_original_names(l2r, r2l)
    assert l2r.parameters['block.weight'].original_name == 'l2r_transformer.block.weight'
    assert r2l.parameters['block.weight'].original_name == 'r2l_transformer.block.weight'


def test_detects_accidental_shared_storage():
    l2r = FakeModel({'block.weight': 1, 'head.bias': 2})
    r2l = FakeModel({'block.weight': 1, 'head.bias': 4})
    assert UTILS.shared_parameter_storage_names(l2r, r2l) == ['block.weight']


def test_detects_duplicate_saver_names():
    l2r = FakeModel({'block.weight': 1, 'head.bias': 2})
    r2l = FakeModel({'block.weight': 3, 'head.bias': 4})
    UTILS.assign_directional_original_names(l2r, r2l)
    assert UTILS.duplicate_parameter_original_names(l2r, r2l) == []

    r2l.parameters['block.weight'].original_name = 'l2r_transformer.block.weight'
    assert UTILS.duplicate_parameter_original_names(l2r, r2l) == [
        'l2r_transformer.block.weight'
    ]


def test_splits_export_without_direction_prefixes():
    state_dict = {
        'l2r_transformer.block.weight': 'l2r_block',
        'l2r_transformer.head.bias': 'l2r_head',
        'r2l_transformer.block.weight': 'r2l_block',
        'r2l_transformer.head.bias': 'r2l_head',
    }
    l2r, r2l = UTILS.split_dual_state_dict(state_dict)
    assert l2r == {'block.weight': 'l2r_block', 'head.bias': 'l2r_head'}
    assert r2l == {'block.weight': 'r2l_block', 'head.bias': 'r2l_head'}


def test_rejects_unprefixed_export_keys():
    state_dict = {
        'l2r_transformer.block.weight': 'l2r',
        'r2l_transformer.block.weight': 'r2l',
        'unexpected.weight': 'bad',
    }
    try:
        UTILS.split_dual_state_dict(state_dict)
    except RuntimeError as error:
        assert 'Unexpected unprefixed' in str(error)
    else:
        raise AssertionError('Expected split_dual_state_dict to reject unprefixed keys')
