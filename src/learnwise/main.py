import asyncio

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="LearnWise")


class Health(BaseModel):
    status: str


@app.get("/health", response_model=Health)
async def health() -> Health:
    await asyncio.sleep(0)
    return Health(status="ok")
