"""
recommend.py — API de entrada chamada pelo n8n
Sistema Inteligente de Recomendação de Receitas
Projeto Integrador - IA | Faculdade Nova Roma

Uso:
  python api/recommend.py '["egg","flour","butter"]'

Saída:
  JSON com as receitas recomendadas (stdout)
"""

import sys
import json
import os

# Adicionar raiz do projeto ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.recommender import RecipeRecommender


def main():
    # ── Validar entrada ───────────────────────────────────────────────────────
    if len(sys.argv) < 2:
        resultado = {"erro": "Nenhum ingrediente informado. Uso: recommend.py '[\"ingredient1\",\"ingredient2\"]'"}
        print(json.dumps(resultado, ensure_ascii=False))
        sys.exit(1)

    try:
        ingredientes = json.loads(sys.argv[1])
        if not isinstance(ingredientes, list):
            raise ValueError("Esperado uma lista de ingredientes")
        ingredientes = [str(i).strip() for i in ingredientes if str(i).strip()]
    except (json.JSONDecodeError, ValueError) as e:
        resultado = {"erro": f"Formato inválido de ingredientes: {e}"}
        print(json.dumps(resultado, ensure_ascii=False))
        sys.exit(1)

    if not ingredientes:
        resultado = {"erro": "Lista de ingredientes está vazia."}
        print(json.dumps(resultado, ensure_ascii=False))
        sys.exit(1)

    # ── Executar recomendação ─────────────────────────────────────────────────
    try:
        rec = RecipeRecommender()
        resultado = rec.recomendar(ingredientes, top_n=5)
        print(json.dumps(resultado, ensure_ascii=False))
    except FileNotFoundError as e:
        resultado = {"erro": str(e)}
        print(json.dumps(resultado, ensure_ascii=False))
        sys.exit(1)
    except Exception as e:
        resultado = {"erro": f"Falha no processamento da recomendação: {e}"}
        print(json.dumps(resultado, ensure_ascii=False))
        sys.exit(1)


if __name__ == '__main__':
    main()
