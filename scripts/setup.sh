#!/usr/bin/env bash
# evomap development environment setup
# Run once after cloning: bash scripts/setup.sh

set -euo pipefail

echo "==> evomap setup"

# 1. Python deps
echo "--- Installing Python dependencies..."
pip install -e ".[dev,mcp]"
python -m spacy download en_core_web_sm

# 2. Pre-commit hooks
echo "--- Installing pre-commit hooks..."
pre-commit install 2>/dev/null || echo "    (pre-commit not installed, skipping)"

# 3. Environment file
if [ ! -f .env ]; then
    cp .env.example .env
    echo "--- Created .env from .env.example — fill in ANTHROPIC_API_KEY and passwords"
else
    echo "--- .env already exists, skipping"
fi

# 4. Start Docker services
echo "--- Starting infrastructure (Neo4j, Qdrant, PostgreSQL)..."
docker compose up -d neo4j qdrant postgres
echo "    Waiting 15s for services to be healthy..."
sleep 15

# 5. Initialize graph schema
echo "--- Initializing Neo4j graph schema..."
source .env 2>/dev/null || true
evomap init || echo "    (init failed — check NEO4J_* env vars in .env)"

# 6. Run unit tests to verify install
echo "--- Running unit tests..."
pytest tests/unit/ -q

echo ""
echo "✓ Setup complete. Next steps:"
echo "  1. Edit .env — add your ANTHROPIC_API_KEY"
echo "  2. evomap ingest --source \"arxiv:2404.16130\"   # ingest GraphRAG paper"
echo "  3. evomap search \"knowledge graph retrieval\""
echo "  4. Neo4j browser: http://localhost:7474 (neo4j / evomap_dev)"
echo "  5. Grafana:       http://localhost:3000 (admin / evomap)"
