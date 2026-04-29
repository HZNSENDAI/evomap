# Contributing to evomap

## Development Setup

```bash
git clone https://github.com/YOUR_USERNAME/evomap
cd evomap
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"
python -m spacy download en_core_web_sm
pre-commit install
```

Start infrastructure:
```bash
docker compose up -d neo4j qdrant postgres
```

## Running Tests

```bash
# Unit tests only (no infra needed)
pytest tests/unit/ -v

# Integration tests (requires running Neo4j + Qdrant)
NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=evomap_dev \
  pytest tests/integration/ -v

# All tests with coverage
pytest --cov=evomap --cov-report=html
```

## Code Style

- **Formatter**: `ruff format .`
- **Linter**: `ruff check .`
- **Type checker**: `mypy evomap/`
- All public functions must have a one-line docstring
- No inline comments unless the reason is non-obvious

## PR Guidelines

- Target `develop` branch
- Include tests for new functionality
- Update `docs/STUDY_PLAN.md` milestone status if you complete a milestone
- Add a benchmark entry to README if your change affects search latency
