"""Single-process development launcher. The browser still calls /api over HTTP."""
import uvicorn
from fastapi.staticfiles import StaticFiles
from api import app

app.mount("/", StaticFiles(directory="ui", html=True))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080)
