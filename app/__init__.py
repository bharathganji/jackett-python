from app.api import app

if __name__ == "__main__":
    import logging

    import uvicorn

    from app.config import get_settings

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="0.0.0.0", port=get_settings().PORT)
