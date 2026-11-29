from unittest.mock import MagicMock, patch

from app.services import cache as cache_module
from app.services.cache import DetailedIndexer


def test_cache_key_detailed_is_versioned():
    assert cache_module.CACHE_KEY_DETAILED == "configured_indexers_detailed_v2"


def test_set_detailed_configured_indexers_validates_categories():
    mock_cache = MagicMock()
    payload: list[DetailedIndexer] = [
        {
            "id": "1337x",
            "site_link": "https://1337x.to/",
            "categories": [{"id": "2000", "name": "Movies", "group": "Movies"}],
        }
    ]
    mock_cache.get.return_value = payload

    with patch.object(cache_module, "cache", mock_cache):
        assert cache_module.set_detailed_configured_indexers_in_cache(payload) is True
        mock_cache.set.assert_called_once_with(
            "configured_indexers_detailed_v2",
            payload,
            expire=cache_module.CACHE_DURATION,
        )


def test_set_detailed_configured_indexers_rejects_missing_categories():
    mock_cache = MagicMock()
    invalid_payload = [{"id": "1337x", "site_link": "https://1337x.to/"}]

    with patch.object(cache_module, "cache", mock_cache):
        assert cache_module.set_detailed_configured_indexers_in_cache(invalid_payload) is False  # type: ignore[arg-type]
        mock_cache.set.assert_not_called()
