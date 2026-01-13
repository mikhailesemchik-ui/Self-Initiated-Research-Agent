.PHONY: help install dev test lint format typecheck clean docker-build docker-up docker-down docker-logs

help:
	@echo "Available commands:"
	@echo "  make install      Install dependencies"
	@echo "  make dev          Run development server"
	@echo "  make test         Run tests"
	@echo "  make lint         Check code style"
	@echo "  make format       Format code"
	@echo "  make docker-up    Start with Docker"
	@echo "  make docker-down  Stop Docker"

install:
	uv sync

dev:
	uv run uvicorn research_agent.main:app --reload --host 0.0.0.0 --port 8000

test:
	uv run pytest

test-cov:
	uv run pytest --cov=src --cov-report=html

lint:
	uv run ruff check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy src/

clean:
	rm -rf __pycache__ .pytest_cache .coverage htmlcov .mypy_cache .ruff_cache

docker-build:
	docker compose build

docker-up:
	docker compose up -d
	@echo "App running at http://localhost:8000"

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f
