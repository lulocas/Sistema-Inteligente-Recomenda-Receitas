@echo off
chcp 65001 >nul
echo ============================================================
echo   Sistema Inteligente de Recomendacao de Receitas (IA + n8n)
echo ============================================================
echo.
echo [1/3] Iniciando servidor de IA (Python - porta 8000)...
start "API IA - Receitas" cmd /k "python "%~dp0api\server.py""

echo [2/3] Iniciando orquestrador n8n (porta 5678)...
start "n8n - Hiperautomacao" cmd /k "n8n start"

echo [3/3] Aguardando servidores iniciarem (15s)...
timeout /t 15 /nobreak >nul

echo Abrindo interface web no navegador...
start "" "http://127.0.0.1:8000/"

echo.
echo Sistema iniciado!
echo   - Interface Web: http://127.0.0.1:8000/
echo   - n8n Painel:    http://localhost:5678/
echo   - Webhook n8n:   http://localhost:5678/webhook/receitas
echo.
pause
