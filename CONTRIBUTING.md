# EchoSync Development Guide

## Development Setup

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU acceleration)
- Git

### Installation

```bash
# Clone repository
git clone https://github.com/echosync/echosync.git
cd ecosync

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

### Project Structure

```
echosync/
├── echosync/                 # Main package
│   ├── vision/              # Vision layer components
│   ├── nlg/                 # NLG layer components
│   ├── synthesis/           # Synthesis layer components
│   ├── utils/               # Utility functions
│   └── models/              # Neural network models
├── scripts/                 # CLI scripts
├── tests/                   # Test suite
├── data/                    # Data directories
└── docs/                    # Documentation
```

## Code Style

### Formatting
- Use Black for code formatting
- Line length: 88 characters
- Use type hints where possible

```bash
# Format code
black echosync/ scripts/ tests/

# Check formatting
black --check echosync/ scripts/ tests/
```

### Linting
- Use flake8 for linting
- Use mypy for type checking

```bash
# Run linting
flake8 echosync/ scripts/ tests/

# Type checking
mypy echosync/
```

### Documentation
- Use docstrings for all public functions and classes
- Follow Google style docstrings
- Include type hints in function signatures

```python
def process_frames(self, frames: List[np.ndarray]) -> Dict[str, any]:
    """Process video frames through the pipeline.
    
    Args:
        frames: List of video frames to process.
        
    Returns:
        Dictionary containing processing results.
        
    Raises:
        ValueError: If frames are empty or invalid.
    """
    pass
```

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_vision.py

# Run with coverage
pytest --cov=echosync --cov-report=html

# Run specific test
pytest tests/test_echosync.py::TestEchoSyncPipeline::test_pipeline_initialization
```

### Writing Tests

- Use unittest framework
- Mock external dependencies
- Test both success and failure cases
- Include performance tests for critical components

```python
import unittest
from unittest.mock import Mock, patch

class TestSpatialStream(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.spatial_stream = SpatialStream(self.config)
    
    @patch('echosync.vision.spatial_stream.mp.solutions.holistic.Holistic')
    def test_hand_landmark_extraction(self, mock_holistic):
        # Test implementation
        pass
```

## Adding New Features

### 1. Create Feature Branch

```bash
git checkout -b feature/new-feature-name
```

### 2. Implement Feature

- Add new module in appropriate package
- Write comprehensive tests
- Update documentation
- Add examples if needed

### 3. Update Configuration

If your feature needs new configuration options:

```python
# In config.py
@dataclass
class Config:
    # Existing options...
    NEW_FEATURE_PARAM: str = "default_value"
```

### 4. Add Tests

```bash
# Create test file
touch tests/test_new_feature.py

# Write tests
# Run tests
pytest tests/test_new_feature.py
```

### 5. Update Documentation

- Update README.md if needed
- Add API documentation
- Create examples in docs/

## Performance Optimization

### Profiling

```bash
# Profile specific function
python -m cProfile -o profile.stats scripts/demo.py --mode performance

# Analyze profile
python -c "import pstats; p=pstats.Stats('profile.stats'); p.sort_stats('cumulative'); p.print_stats(20)"
```

### GPU Optimization

- Use TensorRT for inference acceleration
- Batch processing for better GPU utilization
- Mixed precision training

```python
# Enable mixed precision
scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast():
    outputs = model(inputs)
    loss = criterion(outputs, targets)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## Model Management

### Saving Models

```python
# Save checkpoint
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}, 'checkpoint.pth')
```

### Loading Models

```python
# Load checkpoint
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

### Version Control

- Use semantic versioning
- Tag releases in git
- Maintain model compatibility matrix

## Data Management

### Data Organization

```
data/
├── raw/                    # Raw, unprocessed data
├── processed/              # Cleaned and processed data
├── models/                 # Trained models
└── annotations/            # Labels and metadata
```

### Data Pipeline

1. **Collection**: Gather ISL video data
2. **Preprocessing**: Extract frames, landmarks, emotions
3. **Annotation**: Label gestures and emotions
4. **Validation**: Verify data quality
5. **Splitting**: Train/val/test splits

## Deployment

### Docker

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN pip install -e .

CMD ["echosync-demo", "--mode", "webcam"]
```

### Environment Variables

```bash
# Configuration
export ECHOSYNC_DEVICE=cuda
export ECHOSYNC_MODEL_PATH=/models/
export ECHOSYNC_DATA_PATH=/data/
export ECHOSYNC_LOG_LEVEL=INFO
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size
   - Use gradient checkpointing
   - Enable mixed precision

2. **MediaPipe Issues**
   - Ensure proper camera permissions
   - Check OpenCV installation
   - Verify MediaPipe version

3. **Audio Issues**
   - Check audio drivers
   - Verify TTS engine installation
   - Test audio output device

### Debug Mode

```python
import logging

# Enable debug logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Add debug prints
logger.debug(f"Processing frame {frame_id}")
logger.info(f"Detected emotion: {emotion}")
```

## Contributing Guidelines

### Before Contributing

1. Read this development guide
2. Set up development environment
3. Run existing tests
4. Check existing issues

### Submitting Changes

1. Fork repository
2. Create feature branch
3. Make changes with tests
4. Ensure all tests pass
5. Update documentation
6. Submit pull request

### Code Review Process

- Automated tests must pass
- Code coverage should not decrease
- Documentation must be updated
- At least one maintainer approval required

## Release Process

### Version Bumping

```bash
# Update version in setup.py
# Update version in echosync/__init__.py
# Update CHANGELOG.md
```

### Creating Release

```bash
# Tag release
git tag -a v1.0.0 -m "Release version 1.0.0"
git push origin v1.0.0

# Build package
python setup.py sdist bdist_wheel

# Upload to PyPI
twine upload dist/*
```

## Community

### Getting Help

- GitHub Issues: Report bugs and request features
- Discussions: General questions and ideas
- Documentation: Detailed guides and API reference

### Code of Conduct

- Be respectful and inclusive
- Welcome newcomers
- Focus on constructive feedback
- Follow professional standards
