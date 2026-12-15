#!/bin/bash
set -e

DIR_APP="/home/wellington/Documentos/noticias-ia"
NOME_PM2="api-noticias"
APP_MODULE="main:app"
PORTA="8005"

cd "$DIR_APP"

case "$1" in
  pull)
    echo "=== Atualizando repositório do Monitor de Notícias IA ==="
    git pull origin master
    ;;

  build)
    echo "=== Preparando ambiente Python (venv) ==="
    if [ ! -d "venv" ]; then
      python3 -m venv venv
    fi

    ./venv/bin/pip install -q --upgrade pip
    ./venv/bin/pip install -q fastapi uvicorn feedparser pydantic ollama numpy

    mkdir -p static

    echo "=== Reiniciando serviço no PM2 ($NOME_PM2) ==="
    if pm2 describe "$NOME_PM2" > /dev/null 2>&1; then
      pm2 restart "$NOME_PM2"
    else
      pm2 start ./venv/bin/uvicorn --name "$NOME_PM2" --interpreter none -- "$APP_MODULE" --host 0.0.0.0 --port "$PORTA"
      pm2 save
    fi
    echo "=== Monitor de Notícias IA atualizado com sucesso! ==="
    ;;

  *)
    echo "Uso: $0 {pull|build}"
    exit 1
    ;;
esac