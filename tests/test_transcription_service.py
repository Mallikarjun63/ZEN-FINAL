import pytest
import sys
from unittest.mock import patch, MagicMock
import os
from services.transcription_service import transcribe, TranscriptResult, _load_model

# Mock whisper module
mock_whisper_module = MagicMock()
sys.modules['whisper'] = mock_whisper_module

def test_transcribe_file_not_found():
    with pytest.raises(FileNotFoundError):
        transcribe("does_not_exist.mp3")

@patch("services.transcription_service.os.path.exists")
def test_transcribe_success(mock_exists):
    mock_exists.return_value = True
    
    mock_model = MagicMock()
    mock_model.transcribe.return_value = {
        "text": "This is a dummy test transcript from whisper.",
        "language": "en",
        "segments": [{"end": 5.5}]
    }
    mock_whisper_module.load_model.return_value = mock_model
    
    # We must reset the lazily loaded model cache in the module for consistent test behavior
    import services.transcription_service as ts
    ts._whisper_model = None
    ts._whisper_model_size = None
    
    result = transcribe("dummy.mp3", model_size="tiny")
    
    assert isinstance(result, TranscriptResult)
    assert result.text == "This is a dummy test transcript from whisper."
    assert result.language == "en"
    assert result.duration_seconds == 5.5
    assert result.model_size == "tiny"
    
    mock_whisper_module.load_model.assert_called_with("tiny")
    mock_model.transcribe.assert_called_once()

@patch("services.transcription_service.os.path.exists")
def test_transcribe_exception(mock_exists):
    mock_exists.return_value = True
    
    mock_model = MagicMock()
    mock_model.transcribe.side_effect = Exception("Whisper crashed")
    mock_whisper_module.load_model.return_value = mock_model
    
    import services.transcription_service as ts
    ts._whisper_model = None
    
    with pytest.raises(RuntimeError) as exc:
        transcribe("dummy.mp3")
    
    assert "Whisper transcription failed" in str(exc.value)
    
@patch("services.transcription_service.os.path.exists")
def test_transcribe_import_error(mock_exists, monkeypatch):
    mock_exists.return_value = True
    
    import services.transcription_service as ts
    ts._whisper_model = None
    
    # Force ImportError when importing whisper
    import builtins
    real_import = builtins.__import__
    def mock_import(name, *args, **kwargs):
        if name == 'whisper':
            raise ImportError("No module named 'whisper'")
        return real_import(name, *args, **kwargs)
        
    monkeypatch.setattr(builtins, "__import__", mock_import)
    
    with pytest.raises(RuntimeError) as exc:
        ts.transcribe("dummy.mp3")
        
    assert "openai-whisper is not installed" in str(exc.value)
