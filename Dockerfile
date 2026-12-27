FROM node:22-slim AS dashboard
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM nginx:1.29-alpine AS web
COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=dashboard /app/dist /usr/share/nginx/html

FROM python:3.13-slim AS api
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONPATH=/app/backend OMP_NUM_THREADS=1
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --extra api --no-install-project
COPY src ./src
COPY backend ./backend
COPY configs ./configs
COPY datasets ./datasets
COPY results ./results
RUN uv sync --locked --no-dev --extra api --no-editable
RUN useradd --create-home qopti
USER qopti
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "qopti_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
