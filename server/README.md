# FastAPI server

## Setup

```sh
cd server
uv venv
uv pip install -r requirements.txt
```

## Run

```sh
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Interactive API docs: http://127.0.0.1:8000/docs

## Endpoints

- `GET /api/health` – health check
- `GET /api/items` – list items
- `POST /api/items` – create an item (`{"name": "..."}`)
- `DELETE /api/items/{id}` – delete an item

Items are stored in memory, so they reset when the server restarts.
