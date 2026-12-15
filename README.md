# Electron app + FastAPI server

Two projects in one workspace:

- `web/` – Electron desktop UI, structured as main / preload / renderer / shared.
- `server/` – Python FastAPI backend with an in-memory item store.

## Run the server

```sh
cd server
uv venv
uv pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload --port 8000
```

## Run the desktop app

```sh
cd web
npm install
npm start
```

The renderer calls the API at `http://127.0.0.1:8000` (configured in `web/preload.js`), so start the server first.
