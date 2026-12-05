"""
test_recommender.py — Testes completos de validação, Precisão@5 e Regras de Negócio
Sistema Inteligente de Recomendação de Receitas
Projeto Integrador - IA | Faculdade Nova Roma

Execução:
  python tests/test_recommender.py

Critérios de aceitação (Seção 12 do Documento de Requisitos):
  - Precisão@5 >= 70%
  - Tempo de resposta <= 5 segundos (RNF-01)
  - Taxa de consultas com recomendações válidas >= 90%
  - Reprodutibilidade determinística (RNF-03)
  - Regra RN-03: nunca 100% compatível se faltarem ingredientes
  - Suporte PT-BR e tratamento de exceções (Seção 10)
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model.recommender import RecipeRecommender


# ─── Casos de teste de Precisão@5 (inclui PT-BR e EN) ────────────────────────
CASOS_TESTE = [
    (["egg", "flour", "butter", "sugar", "milk"],    ["cake", "cookie", "bread", "pancake", "muffin", "tart", "pie"]),
    (["pasta", "tomato", "garlic", "olive oil"],     ["pasta", "spaghetti", "sauce", "italian", "arrabiata", "penne", "linguine"]),
    (["chicken", "garlic", "onion", "salt"],         ["chicken", "roast", "baked", "soup"]),
    (["rice", "soy sauce", "egg", "onion"],          ["rice", "fried", "asian", "stir"]),
    (["chocolate", "butter", "sugar", "egg"],        ["chocolate", "brownie", "cake", "cookie", "fudge"]),
    (["lemon", "sugar", "water"],                    ["lemonade", "lemon", "cake", "pie", "sorbet", "syrup"]),
    (["potato", "butter", "milk", "salt"],           ["potato", "mashed", "soup", "baked"]),
    (["apple", "sugar", "cinnamon", "flour"],        ["apple", "pie", "cake", "muffin", "crisp", "crunch", "pancake"]),
    (["salmon", "lemon", "garlic", "dill"],          ["salmon", "fish", "baked", "grilled"]),
    (["beef", "onion", "carrot", "potato"],          ["beef", "stew", "soup", "roast", "pot", "burger", "shepherd"]),
    # Casos em Português (PT-BR)
    (["arroz", "ovo", "cebola", "shoyu"],            ["rice", "fried"]),
    (["frango", "alho", "cebola", "sal"],            ["chicken"]),
]


def precisao_at_k(resultado: dict, palavras_chave: list[str], k: int = 5) -> float:
    receitas = resultado.get("receitas", [])[:k]
    if not receitas:
        return 0.0
    hits = sum(
        1 for r in receitas
        if any(kw.lower() in r["nome"].lower() for kw in palavras_chave)
    )
    return hits / len(receitas)


def verificar_requisitos(rec: RecipeRecommender) -> list[str]:
    falhas = []

    # 1. RNF-03: Reprodutibilidade (mesma entrada => mesma saída)
    r1 = rec.recomendar(["ovo", "farinha", "manteiga", "açúcar"], top_n=5)
    r2 = rec.recomendar(["ovo", "farinha", "manteiga", "açúcar"], top_n=5)
    if [x["nome"] for x in r1["receitas"]] != [x["nome"] for x in r2["receitas"]]:
        falhas.append("RNF-03 falhou: resultados não são reproduzíveis.")

    # 2. RN-03: Nunca marcar totalmente_compativel=True quando há ingredientes faltando
    for receita in r1["receitas"]:
        if receita["ingredientes_faltando"] and receita["totalmente_compativel"]:
            falhas.append(f"RN-03 falhou em '{receita['nome']}': totalmente_compativel=True com faltando>0.")
        if receita["ingredientes_faltando"] and receita["compatibilidade_pct"] >= 100.0:
            falhas.append(f"RN-03 falhou em '{receita['nome']}': compatibilidade 100% com faltando>0.")

    # 3. RN-04: Ordenação decrescente por compatibilidade
    pcts = [r["compatibilidade_pct"] for r in r1["receitas"]]
    if pcts != sorted(pcts, reverse=True):
        falhas.append(f"RN-04 falhou: ordenação incorreta {pcts}")

    # 4. RNF-04: Metadados de versão presentes
    if not r1.get("modelo_versao") or not r1.get("dados_versao"):
        falhas.append("RNF-04 falhou: versões do modelo/dados ausentes.")

    # 5. Seção 10: Exceção de nenhum ingrediente informado
    vazio = rec.recomendar(["   ", ""])
    if "erro" not in vazio or vazio["receitas"]:
        falhas.append("Seção 10 falhou: entrada vazia não retornou erro controlado.")

    # 6. Seção 10: Exceção de ingrediente inexistente
    inexistente = rec.recomendar(["ingrediente_que_nao_existe_xyz"])
    if inexistente["receitas"] or "aviso" not in inexistente:
        falhas.append("Seção 10 falhou: ingrediente desconhecido não retornou aviso controlado.")

    return falhas


def main():
    print("=" * 64)
    print("TESTES DE PRECISÃO@5 E REQUISITOS — Recomendador de Receitas")
    print("=" * 64)

    rec = RecipeRecommender()
    t_load = time.time()
    rec.carregar()
    print(f"Modelo carregado em {time.time() - t_load:.3f}s ({len(rec.df):,} receitas)\n")

    resultados_precisao = []
    tempos = []
    consultas_com_resultado = 0

    for i, (ingredientes, palavras_chave) in enumerate(CASOS_TESTE, 1):
        inicio = time.time()
        resultado = rec.recomendar(ingredientes, top_n=5)
        tempo = time.time() - inicio
        tempos.append(tempo)

        p5 = precisao_at_k(resultado, palavras_chave)
        resultados_precisao.append(p5)

        if resultado.get("receitas"):
            consultas_com_resultado += 1

        status = "✅" if p5 >= 0.6 else "⚠️"
        print(f"[{i:02d}] {status} Ingredientes: {', '.join(ingredientes)}")
        print(f"      Precisão@5: {p5*100:.0f}% | Tempo: {tempo:.3f}s")
        for j, r in enumerate(resultado.get("receitas", [])[:3], 1):
            print(f"      {j}. {r['nome']} ({r['compatibilidade_pct']}%)")

    falhas_req = verificar_requisitos(rec)

    precisao_media = sum(resultados_precisao) / len(resultados_precisao)
    tempo_medio = sum(tempos) / len(tempos)
    tempo_maximo = max(tempos)
    taxa_validas = consultas_com_resultado / len(CASOS_TESTE)

    print("\n" + "=" * 64)
    print("RESUMO DOS INDICADORES (Seção 12 do Documento de Requisitos)")
    print("=" * 64)

    ok_p5 = precisao_media >= 0.70
    ok_tempo = tempo_maximo <= 5.0
    ok_taxa = taxa_validas >= 0.90
    ok_reqs = len(falhas_req) == 0

    print(f"Precisão@5 média:          {precisao_media*100:.1f}%  {'✅ OK (≥70%)' if ok_p5 else '❌ ABAIXO (≥70%)'}")
    print(f"Tempo médio de resposta:   {tempo_medio:.3f}s  {'✅ OK (≤5s)' if ok_tempo else '❌ ACIMA (≤5s)'}")
    print(f"Tempo máximo de resposta:  {tempo_maximo:.3f}s")
    print(f"Taxa de consultas válidas: {taxa_validas*100:.1f}%  {'✅ OK (≥90%)' if ok_taxa else '❌ ABAIXO (≥90%)'}")
    print(f"Regras e Requisitos:       {'✅ OK (todos verificados)' if ok_reqs else '❌ FALHAS: ' + '; '.join(falhas_req)}")

    todos_ok = ok_p5 and ok_tempo and ok_taxa and ok_reqs
    print("=" * 64)
    if todos_ok:
        print("🎉 TODOS OS CRITÉRIOS DE ACEITAÇÃO ATENDIDOS!")
    else:
        print("⚠️  Alguns critérios não foram atendidos.")
    print("=" * 64)

    relatorio = {
        "precisao_at5_media": round(precisao_media, 4),
        "tempo_medio_segundos": round(tempo_medio, 4),
        "tempo_maximo_segundos": round(tempo_maximo, 4),
        "taxa_consultas_validas": round(taxa_validas, 4),
        "regras_e_requisitos_ok": ok_reqs,
        "falhas_requisitos": falhas_req,
        "criterios_atendidos": todos_ok,
        "total_casos_testados": len(CASOS_TESTE),
    }
    with open(os.path.join(os.path.dirname(__file__), 'relatorio_testes.json'), 'w', encoding='utf-8') as f:
        json.dump(relatorio, f, indent=2, ensure_ascii=False)
    print("Relatório salvo em: tests/relatorio_testes.json")
    sys.exit(0 if todos_ok else 1)


if __name__ == '__main__':
    main()
