.RECIPEPREFIX = >
GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
export GIT_COMMIT

.PHONY: help build up down logs ps train test

help:   ## Affiche cette aide
> @grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

build:  ## Construit les images (API, frontend et training)
> docker compose --profile train build

up:     ## Lance l'API et la page web (avec le modèle présent dans models/)
> docker compose up -d --build backend frontend

down:   ## Arrête l'application
> docker compose down

logs:   ## Suit les logs de l'API et du frontend
> docker compose logs -f

ps:     ## État des conteneurs
> docker compose ps -a

train:  ## Ré-entraîne le modèle dans Docker puis recharge l'API
> docker compose --profile train run --rm training
> docker compose restart backend

test:   ## Lance les tests du training et de l'API (environnement .venv)
> .venv/bin/pytest -q training/tests
> cd backend && ../.venv/bin/pytest -q tests
