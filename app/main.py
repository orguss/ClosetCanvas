"""Create the FastAPI application and attach the HTTP route layer."""

import logging

from fastapi import FastAPI

from closet_canvas.sizing import router

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

app = FastAPI(title="ClosetCanvas")
app.include_router(router)


@app.get("/")
async def root():
    return {"message": "Hello from closetcanvas!"}
