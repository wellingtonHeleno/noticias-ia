#!/bin/bash
set -e

cd /home/wellington/Documentos/noticias-ia

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

./venv/bin/pip install -q fastapi uvicorn feedparser pydantic ollama numpy

pm2 delete api-noticias 2>/dev/null || true
pm2 start ./venv/bin/uvicorn --name "api-noticias" -- main:app --host 0.0.0.0 --port 8005
pm2 save
