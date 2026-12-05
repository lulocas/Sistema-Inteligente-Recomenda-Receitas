"""
preprocess.py — Pré-processamento da base de receitas
Sistema Inteligente de Recomendação de Receitas
Projeto Integrador - IA | Faculdade Nova Roma
Responsável: Luísa de Andrade Deschamps
Versão: 1.1
"""

import ast
import os
import re
import pandas as pd

# ─── Configuração ────────────────────────────────────────────────────────────
RAW_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'recipes_raw.csv')
CLEAN_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'recipes_clean.csv')
SAMPLE_SIZE = 30000   # Amostra determinística de todo o dataset (A-Z)
RANDOM_STATE = 42     # Garante reprodutibilidade (RNF-03)

# Unidades e descritores irrelevantes que poluem a comparação
UNITS_PATTERN = re.compile(
    r'\b(cup|cups|tablespoon|tablespoons|tbsp|teaspoon|teaspoons|tsp|'
    r'oz|ounce|ounces|pound|pounds|lb|lbs|gram|grams|g|ml|liter|liters|l|kg|'
    r'piece|pieces|slice|slices|can|cans|jar|jars|package|packages|pkg|'
    r'pinch|dash|clove|cloves|sprig|sprigs|bunch|bunches|head|heads|'
    r'fresh|freshly|dried|chopped|diced|minced|sliced|grated|shredded|'
    r'crushed|ground|melted|softened|beaten|large|medium|small|optional)\b'
)


def parse_list(val) -> list[str]:
    """Converte string de lista Python para lista de strings."""
    try:
        if isinstance(val, list):
            return [str(x) for x in val]
        parsed = ast.literal_eval(val)
        return [str(x) for x in parsed] if isinstance(parsed, list) else []
    except Exception:
        return []


def normalize_ingredient(ingredient: str) -> str:
    """Normaliza um ingrediente mantendo seu significado culinário."""
    text = ingredient.lower().strip()
    text = re.sub(r'\([^)]*\)', '', text)           # remove parênteses
    text = re.sub(r'\d+[\d/.\-]*\s*', '', text)     # remove quantidades
    text = UNITS_PATTERN.sub('', text)              # remove unidades/adjetivos
    text = re.sub(r'[^a-z\s]', ' ', text)           # mantém apenas letras e espaços
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def main():
    print(f"[1/4] Carregando dataset completo: {RAW_PATH}")

    if not os.path.exists(RAW_PATH):
        print("ERRO: Arquivo recipes_raw.csv não encontrado em data/")
        print("Baixe o dataset em: https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions")
        print("Coloque o arquivo RAW_recipes.csv como data/recipes_raw.csv")
        return False

    df = pd.read_csv(RAW_PATH, usecols=['name', 'ingredients', 'steps', 'minutes'])
    print(f"       {len(df):,} receitas totais encontradas.")

    print("[2/4] Limpando dados nulos e duplicados...")
    df = df.dropna(subset=['name', 'ingredients']).copy()
    df['name'] = df['name'].astype(str).str.strip()
    df = df[df['name'] != '']
    df = df.drop_duplicates(subset=['name'])

    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"       Amostra determinística selecionada: {len(df):,} receitas.")

    print("[3/4] Normalizando ingredientes e passos...")
    df['ingredients_list'] = df['ingredients'].apply(parse_list)
    df['ingredients_normalized'] = df['ingredients_list'].apply(
        lambda lst: [n for n in (normalize_ingredient(i) for i in lst) if n]
    )
    df['ingredients_str'] = df['ingredients_normalized'].apply(lambda lst: ' , '.join(lst))
    df = df[df['ingredients_str'].str.strip() != ''].copy()

    df['steps_list'] = df['steps'].apply(parse_list)

    print("[4/4] Salvando base limpa...")
    df_clean = pd.DataFrame({
        'name': df['name'],
        'ingredients_list': df['ingredients_list'].apply(repr),
        'ingredients_normalized': df['ingredients_normalized'].apply(repr),
        'ingredients_str': df['ingredients_str'],
        'steps': df['steps_list'].apply(repr),
        'minutes': df['minutes'],
    })
    df_clean.to_csv(CLEAN_PATH, index=False)

    print(f"\n✅ Pré-processamento concluído!")
    print(f"   Receitas salvas: {len(df_clean):,}")
    print(f"   Arquivo: {CLEAN_PATH}")
    return True


if __name__ == '__main__':
    main()
