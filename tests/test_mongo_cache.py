import pytest
from unittest.mock import patch, MagicMock, AsyncMock

# Import the db module functions
from db.cache import get_cached, set_cache

@pytest.mark.asyncio
@patch("db.cache.get_db")
async def test_get_cached_hit(mock_get_db):
    mock_db = MagicMock()
    mock_coll = AsyncMock()
    mock_db.__getitem__.return_value = mock_coll
    mock_get_db.return_value = mock_db
    
    # Mock find_one to return a valid cache dict
    mock_coll.find_one.return_value = {"payload": {"cached_test": "success"}}
    
    result = await get_cached("passport application")
    
    assert result == {"cached_test": "success"}
    mock_coll.find_one.assert_called_once()


@pytest.mark.asyncio
@patch("db.cache.get_db")
async def test_get_cached_miss(mock_get_db):
    mock_db = MagicMock()
    mock_coll = AsyncMock()
    mock_db.__getitem__.return_value = mock_coll
    mock_get_db.return_value = mock_db
    
    # Return None for cache miss
    mock_coll.find_one.return_value = None
    
    result = await get_cached("passport application")
    assert result is None

@pytest.mark.asyncio
@patch("db.cache.get_db")
async def test_set_cache(mock_get_db):
    mock_db = MagicMock()
    mock_coll = AsyncMock()
    mock_db.__getitem__.return_value = mock_coll
    mock_get_db.return_value = mock_db
    
    payload = {"data": "test"}
    await set_cache("passport application", payload)
    
    mock_coll.update_one.assert_called_once()
    args = mock_coll.update_one.call_args[0]
    # Filter
    assert "key" in args[0]
    # Payload updates
    update_doc = args[1]
    assert "$set" in update_doc
    assert update_doc["$set"]["payload"] == payload

@pytest.mark.asyncio
@patch("db.cache.get_db")
async def test_cache_exceptions(mock_get_db):
    mock_db = MagicMock()
    mock_coll = AsyncMock()
    mock_db.__getitem__.return_value = mock_coll
    mock_get_db.return_value = mock_db
    
    # Simulate DB error
    mock_coll.find_one.side_effect = Exception("DB Down")
    
    # Should safely return None on exception
    assert await get_cached("test") is None
    
    # Set cache should safely handle error without crashing
    mock_coll.update_one.side_effect = Exception("DB Down")
    await set_cache("test", {})
