import pytest
from unittest.mock import patch, MagicMock

from services.llm_service import generate_video_summary, generate_video_narrative

@patch("services.llm_service.config")
@patch("services.llm_service._get_gemini_client")
def test_generate_video_summary_success(mock_get_client, mock_config):
    mock_config.GEMINI_API_KEY = "dummy"
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "This is a mocked Gemini summary."
    mock_client.models.generate_content.return_value = mock_response
    mock_get_client.return_value = mock_client
    
    summary = generate_video_summary("A very long transcript text that is over thirty characters...", question="What is this?", language="en")
    
    assert summary == "This is a mocked Gemini summary."
    mock_client.models.generate_content.assert_called_once()
    
    # Check that prompt formatting didn't crash and included our inputs
    call_args = mock_client.models.generate_content.call_args[1]
    prompt = call_args["contents"]
    assert "A very long transcript text" in prompt
    assert "What is this?" in prompt

@patch("services.llm_service._get_gemini_client")
def test_generate_video_summary_no_key(mock_get_client):
    # If no API key, should return None gracefully
    mock_get_client.return_value = None
    assert generate_video_summary("transcript test length is definitely greater than 30 chars") is None

@patch("services.llm_service._get_gemini_client")
def test_generate_video_summary_api_error(mock_get_client):
    mock_client = MagicMock()
    # Simulate API crash
    mock_client.models.generate_content.side_effect = Exception("API Down")
    mock_get_client.return_value = mock_client
    
    assert generate_video_summary("transcript test length is definitely greater than 30 chars") is None

@patch("services.llm_service.config")
@patch("services.llm_service._get_gemini_client")
def test_generate_video_narrative_success(mock_get_client, mock_config):
    mock_config.GEMINI_API_KEY = "dummy"
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "Paragraph 1\nParagraph 2\nParagraph 3"
    mock_client.models.generate_content.return_value = mock_response
    mock_get_client.return_value = mock_client
    
    comments = [{"author": "user1", "comment": "Great video!"}]
    narrative = generate_video_narrative("Transcript...", comments)
    
    assert narrative == "Paragraph 1\nParagraph 2\nParagraph 3"
    
def test_generate_video_summary_short_text():
    # Transcript under 30 chars immediately returns None without calling LLM
    assert generate_video_summary("Too short") is None
