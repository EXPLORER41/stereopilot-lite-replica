from utils import reproducibility


def test_missing_seed_preserves_existing_rng_behavior(monkeypatch):
    def unexpected_call(*args, **kwargs):
        raise AssertionError('RNG seeding should be opt-in')

    monkeypatch.setattr(reproducibility.random, 'seed', unexpected_call)
    monkeypatch.setattr(reproducibility.np.random, 'seed', unexpected_call)
    monkeypatch.setattr(reproducibility.torch, 'manual_seed', unexpected_call)
    monkeypatch.setattr(reproducibility.torch.cuda, 'manual_seed_all', unexpected_call)

    assert reproducibility.seed_experiment({}, rank=3) is None


def test_explicit_seed_is_offset_by_rank(monkeypatch):
    calls = []
    monkeypatch.setattr(reproducibility.random, 'seed', lambda value: calls.append(('python', value)))
    monkeypatch.setattr(reproducibility.np.random, 'seed', lambda value: calls.append(('numpy', value)))
    monkeypatch.setattr(reproducibility.torch, 'manual_seed', lambda value: calls.append(('torch', value)))
    monkeypatch.setattr(
        reproducibility.torch.cuda,
        'manual_seed_all',
        lambda value: calls.append(('cuda', value)),
    )

    assert reproducibility.seed_experiment({'seed': 20260726}, rank=2) == (
        20260726,
        20260728,
    )
    assert calls == [
        ('python', 20260728),
        ('numpy', 20260728),
        ('torch', 20260728),
        ('cuda', 20260728),
    ]
