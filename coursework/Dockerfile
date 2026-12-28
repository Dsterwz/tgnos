FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY model.py api.py storage.py ./
COPY eval eval
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
