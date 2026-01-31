from fastapi import FastAPI
from app.api import router as api_router

app = FastAPI(title="DocuSense")
app.include_router(api_router)

@app.on_event("startup")
async def startup_event():
    # Warmup or model loading could happen here
    pass

@app.get("/health")
def health():
    return {"status": "ok"}
