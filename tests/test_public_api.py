"""The documented import path `recallm` must expose the whole public API."""
import recallm


def test_every_public_name_is_importable() -> None:
    for name in recallm.__all__:
        assert getattr(recallm, name) is not None, name


def test_readme_imports_work() -> None:
    from recallm import CacheConfig, InMemoryStorage, RedisStorage, SemanticCache

    assert SemanticCache and CacheConfig and InMemoryStorage and RedisStorage
