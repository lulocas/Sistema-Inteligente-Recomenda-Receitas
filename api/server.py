"""
server.py — Servidor HTTP local para o Motor de Recomendação e Interface Web
Sistema Inteligente de Recomendação de Receitas
Projeto Integrador - IA | Faculdade Nova Roma

Endpoints:
  GET  /              -> Serve interface/index.html
  GET  /health        -> Status do servidor, versão do modelo e da base
  GET  /ingredientes  -> Lista padronizada de ingredientes (PT-BR / EN)
  POST /recomendar    -> Recebe {"ingredientes": [...]} e retorna top 5 receitas
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model.recommender import (
    DATA_VERSION,
    MODEL_VERSION,
    PT_TO_EN,
    RecipeRecommender,
)

HOST = os.environ.get("RECOMMENDER_HOST", "127.0.0.1")
PORT = int(os.environ.get("RECOMMENDER_PORT", "8000"))
INTERFACE_PATH = os.path.join(os.path.dirname(__file__), '..', 'interface', 'index.html')

# Carregar modelo uma única vez na inicialização (resposta < 0.1s)
recommender = RecipeRecommender()


class RecommenderHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status_code: int, html_bytes: bytes):
        self.send_response(status_code)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            if not os.path.exists(INTERFACE_PATH):
                self._send_json(404, {"erro": "Interface não encontrada."})
                return
            with open(INTERFACE_PATH, 'rb') as f:
                self._send_html(200, f.read())
            return

        if self.path == '/health':
            self._send_json(200, {
                "status": "ok",
                "modelo_versao": MODEL_VERSION,
                "dados_versao": DATA_VERSION,
                "total_receitas_base": len(recommender.df) if recommender.loaded else 0,
            })
            return

        if self.path == '/ingredientes':
            lista_padrao = sorted(set(PT_TO_EN.keys()) | set(PT_TO_EN.values()))
            self._send_json(200, {"ingredientes": lista_padrao})
            return

        self._send_json(404, {"erro": "Rota não encontrada."})

    def do_POST(self):
        if self.path != '/recomendar':
            self._send_json(404, {"erro": "Rota não encontrada."})
            return

        try:
            content_length = int(self.headers.get('Content-Length', 0))
            raw_body = self.rfile.read(content_length).decode('utf-8') if content_length > 0 else '{}'
            data = json.loads(raw_body)
        except Exception as e:
            self._send_json(400, {"erro": f"JSON inválido: {e}", "receitas": []})
            return

        ingredientes = data.get('ingredientes') if isinstance(data, dict) else None
        if not isinstance(ingredientes, list) or not [str(i).strip() for i in ingredientes if str(i).strip()]:
            self._send_json(400, {
                "erro": "Informe pelo menos um ingrediente na lista 'ingredientes'.",
                "receitas": []
            })
            return

        top_n = data.get('top_n', 5)
        try:
            top_n = max(1, min(int(top_n), 10))
        except Exception:
            top_n = 5

        try:
            resultado = recommender.recomendar(ingredientes, top_n=top_n)
            self._send_json(200, resultado)
        except FileNotFoundError as e:
            self._send_json(503, {"erro": f"Base de receitas indisponível: {e}", "receitas": []})
        except Exception as e:
            self._send_json(500, {"erro": f"Falha no processamento da recomendação: {e}", "receitas": []})

    def log_message(self, format, *args):
        print(f"[API] {self.address_string()} - {format % args}")


def main():
    print("[API] Carregando motor de recomendação...")
    recommender.carregar()
    print(f"[API] Base carregada: {len(recommender.df)} receitas (Modelo v{MODEL_VERSION} | Dados v{DATA_VERSION})")
    server = ThreadingHTTPServer((HOST, PORT), RecommenderHandler)
    print(f"[API] Servidor rodando em http://{HOST}:{PORT}")
    print(f"[API] Interface web disponível em http://{HOST}:{PORT}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[API] Encerrando servidor...")
        server.server_close()


if __name__ == '__main__':
    main()
