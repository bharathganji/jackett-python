from app.api import app

if __name__ == "__main__":
    import uvicorn

    from app.services.jackett_client import get_settings

    uvicorn.run(app, host="0.0.0.0", port=get_settings().PORT)
