from itertools import count

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Electron FastAPI Server", version="0.1.0")

# Electron renderers load from file:// (Origin: null), so allow any origin in dev.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ItemIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class Item(ItemIn):
    id: int


items: dict[int, Item] = {}
item_ids = count(1)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/items", response_model=list[Item])
def list_items() -> list[Item]:
    return list(items.values())


@app.post("/api/items", response_model=Item, status_code=201)
def create_item(payload: ItemIn) -> Item:
    item = Item(id=next(item_ids), name=payload.name)
    items[item.id] = item
    return item


@app.delete("/api/items/{item_id}", status_code=204)
def delete_item(item_id: int) -> None:
    if item_id not in items:
        raise HTTPException(status_code=404, detail="Item not found")
    del items[item_id]
