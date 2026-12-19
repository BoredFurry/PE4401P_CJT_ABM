import pytest
from ui.app import get_settings


def test_valid_settings():
    settings = get_settings('51', '0.6', '5', 'small_world', '4', '0.1', '42')
    assert settings['n'] == 51 and settings['q'] == 0.6


@pytest.mark.parametrize('n', ['0', '4', '2'])
def test_invalid_population(n):
    with pytest.raises(ValueError): get_settings(n, '0.6', '5', 'ring', '4', '0.1', '42')


def test_invalid_small_world_degree():
    with pytest.raises(ValueError): get_settings('11', '0.6', '5', 'small_world', '3', '0.1', '42')
