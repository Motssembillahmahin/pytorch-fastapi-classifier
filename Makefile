.PHONY: help install run lint format docker-build docker-up docker-down test

# ── Default ────────────────────────────────────────────────────────────────────
help: ## Show all available commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ── Setup ──────────────────────────────────────────────────────────────────────
install: ## Install all dependencies via uv
	uv sync

# ── App ────────────────────────────────────────────────────────────────────────
run: ## Start FastAPI dev server at http://localhost:8000
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# ── Code quality ───────────────────────────────────────────────────────────────
lint: ## Run ruff linter with auto-fix
	ruff check --fix app/

format: ## Run ruff formatter
	ruff format app/

# ── Docker ─────────────────────────────────────────────────────────────────────
docker-build: ## Build Docker image
	docker build -t pytorch-fastapi-classifier .

docker-up: ## Run container on port 8000
	docker run -d -p 8000:8000 \
		-v $(PWD)/models:/app/models \
		-v $(PWD)/data:/app/data \
		--name classifier pytorch-fastapi-classifier

docker-down: ## Stop and remove container
	docker stop classifier && docker rm classifier

# ── Tests ──────────────────────────────────────────────────────────────────────
test: ## Run test suite
	pytest tests/ -v
