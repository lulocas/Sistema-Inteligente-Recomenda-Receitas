"""
recommender.py — Motor de Recomendação com TF-IDF + Similaridade de Cosseno
Sistema Inteligente de Recomendação de Receitas
Projeto Integrador - IA | Faculdade Nova Roma
Responsável: Luísa de Andrade Deschamps
Versão: 1.1

Técnica de IA:
  - TF-IDF (Term Frequency–Inverse Document Frequency) + Similaridade de Cosseno
  - Combinação ponderada com cobertura de ingredientes (RN-01 e RN-03)
  - Suporte bilíngue (PT-BR e EN) com normalização determinística (RNF-03)
"""

import ast
import os
import pickle
import re
import time
import unicodedata
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Configuração e Versionamento (RNF-04) ───────────────────────────────────
MODEL_VERSION = "1.1"
DATA_VERSION = "1.1"
BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
CLEAN_PATH = os.path.join(BASE_DIR, 'data', 'recipes_clean.csv')
CACHE_PATH = os.path.join(BASE_DIR, 'model', 'model_cache.pkl')

# ─── Dicionário PT-BR -> EN (RSK-03: Lista padronizada de ingredientes) ──────
PT_TO_EN = {
    "ovo": "egg", "ovos": "egg",
    "farinha": "flour", "farinha de trigo": "flour",
    "manteiga": "butter", "margarina": "margarine",
    "acucar": "sugar", "acucar mascavo": "brown sugar", "acucar refinado": "sugar",
    "leite": "milk", "leite condensado": "condensed milk", "creme de leite": "heavy cream",
    "frango": "chicken", "peito de frango": "chicken breast", "coxa de frango": "chicken",
    "carne": "beef", "carne moida": "ground beef", "carne bovina": "beef", "bife": "beef",
    "porco": "pork", "carne de porco": "pork", "bacon": "bacon", "presunto": "ham",
    "linguica": "sausage", "salsicha": "sausage",
    "peixe": "fish", "salmao": "salmon", "atum": "tuna", "camarao": "shrimp", "bacalhau": "cod",
    "alho": "garlic", "cebola": "onion", "cebolas": "onion", "cebolinha": "green onion",
    "tomate": "tomato", "tomates": "tomato", "molho de tomate": "tomato sauce", "extrato de tomate": "tomato paste",
    "arroz": "rice", "feijao": "beans", "feijao preto": "black beans",
    "macarrao": "pasta", "massa": "pasta", "espaguete": "spaghetti",
    "batata": "potato", "batatas": "potato", "batata doce": "sweet potato",
    "cenoura": "carrot", "cenouras": "carrot",
    "sal": "salt", "pimenta": "pepper", "pimenta do reino": "black pepper",
    "azeite": "olive oil", "azeite de oliva": "olive oil", "oleo": "oil",
    "queijo": "cheese", "mussarela": "mozzarella", "parmesao": "parmesan", "cheddar": "cheddar",
    "requeijao": "cream cheese", "cream cheese": "cream cheese",
    "maca": "apple", "macas": "apple", "banana": "banana", "bananas": "banana",
    "limao": "lemon", "limoes": "lemon", "laranja": "orange", "morango": "strawberry", "morangos": "strawberry",
    "abacaxi": "pineapple", "manga": "mango", "uva": "grape", "abacate": "avocado",
    "chocolate": "chocolate", "cacau": "cocoa", "chocolate em po": "cocoa powder",
    "canela": "cinnamon", "baunilha": "vanilla", "mel": "honey",
    "aveia": "oats", "milho": "corn", "ervilha": "peas", "ervilhas": "peas",
    "brocolis": "broccoli", "couve flor": "cauliflower", "espinafre": "spinach",
    "alface": "lettuce", "repolho": "cabbage", "abobrinha": "zucchini", "berinjela": "eggplant",
    "pepino": "cucumber", "pimentao": "bell pepper", "abobora": "pumpkin",
    "cogumelo": "mushroom", "cogumelos": "mushroom",
    "fermento": "baking powder", "bicarbonato": "baking soda",
    "vinagre": "vinegar", "shoyu": "soy sauce", "molho de soja": "soy sauce",
    "mostarda": "mustard", "ketchup": "ketchup", "maionese": "mayonnaise",
    "endro": "dill", "manjericao": "basil", "oregano": "oregano",
    "salsa": "parsley", "salsinha": "parsley", "coentro": "cilantro",
    "alecrim": "rosemary", "tomilho": "thyme", "louro": "bay leaf",
    "noz moscada": "nutmeg", "gengibre": "ginger", "cominho": "cumin", "paprica": "paprika",
    "pao": "bread", "torrada": "toast", "agua": "water", "cafe": "coffee",
    "iogurte": "yogurt", "noz": "walnuts", "nozes": "walnuts", "castanha": "nuts",
    "amendoim": "peanut", "pasta de amendoim": "peanut butter", "amendoa": "almonds",
    "coco": "coconut", "leite de coco": "coconut milk", "vinho": "wine", "cerveja": "beer",
}

SINGULAR_MAP = {
    "eggs": "egg",
    "tomatoes": "tomato",
    "potatoes": "potato",
    "onions": "onion",
    "carrots": "carrot",
    "apples": "apple",
    "bananas": "banana",
    "lemons": "lemon",
    "oranges": "orange",
    "strawberries": "strawberry",
    "mushrooms": "mushroom",
    "peppers": "pepper",
    "cloves": "clove",
    "noodles": "noodle",
    "berries": "berry",
    "cherries": "cherry",
}


def strip_accents(text: str) -> str:
    """Remove acentos mantendo apenas caracteres ASCII simples."""
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in nfkd if not unicodedata.combining(c))


def normalize_user_ingredient(raw_ing: str) -> str:
    """Normaliza e traduz ingrediente informado pelo usuário (PT-BR ou EN)."""
    clean = strip_accents(raw_ing.lower().strip())
    clean = re.sub(r'[^a-z\s]', ' ', clean)
    clean = re.sub(r'\s+', ' ', clean).strip()
    if not clean:
        return ""
    if clean in PT_TO_EN:
        return PT_TO_EN[clean]
    if clean in SINGULAR_MAP:
        return SINGULAR_MAP[clean]
    return clean


def ingredient_matches(user_ing: str, recipe_ing_norm: str) -> bool:
    """
    Verifica se o ingrediente do usuário corresponde ao ingrediente da receita.
    Ex: 'egg' casa com 'eggs' ou 'egg yolk'; 'olive oil' casa com 'extra virgin olive oil'.
    """
    if not user_ing or not recipe_ing_norm:
        return False
    if user_ing == recipe_ing_norm:
        return True
    pattern = r'\b' + re.escape(user_ing) + r'(?:s|es)?\b'
    if re.search(pattern, recipe_ing_norm):
        return True
    return False


def _parse_list_safe(val) -> list[str]:
    try:
        if isinstance(val, list):
            return val
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, list) else [str(val)]
    except Exception:
        return [str(val)] if pd.notna(val) else []


class RecipeRecommender:
    """
    Motor de recomendação de receitas baseado em TF-IDF, Similaridade de Cosseno
    e cobertura de ingredientes (RN-01, RN-02, RN-03, RN-04).
    """

    def __init__(self):
        self.df = None
        self.vectorizer = None
        self.tfidf_matrix = None
        self.ingredients_norm_lists = None
        self.ingredients_orig_lists = None
        self.steps_lists = None
        self.loaded = False

    def carregar(self, force_rebuild: bool = False):
        """Carrega o modelo do cache ou treina o TF-IDF a partir do CSV limpo."""
        if self.loaded and not force_rebuild:
            return

        if not os.path.exists(CLEAN_PATH):
            raise FileNotFoundError(
                f"Base de receitas não encontrada: {CLEAN_PATH}\n"
                "Execute model/preprocess.py primeiro."
            )

        csv_mtime = os.path.getmtime(CLEAN_PATH)

        # Tentar carregar do cache se estiver atualizado (RNF-01 e RNF-05)
        if not force_rebuild and os.path.exists(CACHE_PATH):
            try:
                with open(CACHE_PATH, 'rb') as f:
                    cache = pickle.load(f)
                if (
                    cache.get('model_version') == MODEL_VERSION
                    and cache.get('data_version') == DATA_VERSION
                    and cache.get('csv_mtime') == csv_mtime
                ):
                    self.df = cache['df']
                    self.vectorizer = cache['vectorizer']
                    self.tfidf_matrix = cache['tfidf_matrix']
                    self.ingredients_norm_lists = cache['ingredients_norm_lists']
                    self.ingredients_orig_lists = cache['ingredients_orig_lists']
                    self.steps_lists = cache['steps_lists']
                    self.loaded = True
                    return
            except Exception:
                pass

        # Carregar CSV e treinar TF-IDF
        self.df = pd.read_csv(CLEAN_PATH)
        self.ingredients_orig_lists = [_parse_list_safe(v) for v in self.df['ingredients_list']]
        if 'ingredients_normalized' in self.df.columns:
            self.ingredients_norm_lists = [_parse_list_safe(v) for v in self.df['ingredients_normalized']]
        else:
            self.ingredients_norm_lists = [
                [i.lower().strip() for i in lst] for lst in self.ingredients_orig_lists
            ]
        self.steps_lists = [_parse_list_safe(v) for v in self.df['steps']]

        self.vectorizer = TfidfVectorizer(
            analyzer='word',
            token_pattern=r'[a-zA-Z]{2,}',
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['ingredients_str'].fillna(''))
        self.loaded = True

        # Salvar cache para inicializar rápido nas próximas execuções
        try:
            with open(CACHE_PATH, 'wb') as f:
                pickle.dump({
                    'model_version': MODEL_VERSION,
                    'data_version': DATA_VERSION,
                    'csv_mtime': csv_mtime,
                    'df': self.df[['name', 'minutes']],
                    'vectorizer': self.vectorizer,
                    'tfidf_matrix': self.tfidf_matrix,
                    'ingredients_norm_lists': self.ingredients_norm_lists,
                    'ingredients_orig_lists': self.ingredients_orig_lists,
                    'steps_lists': self.steps_lists,
                }, f)
        except Exception:
            pass

    def recomendar(self, ingredientes: list[str], top_n: int = 5) -> dict:
        """
        Recomenda até top_n receitas compatíveis com os ingredientes informados.
        """
        if not self.loaded:
            self.carregar()

        inicio = time.time()

        # Normalizar e traduzir ingredientes do usuário preservando ordem e unicidade
        user_pairs = []
        seen_norm = set()
        for raw in ingredientes:
            raw_clean = str(raw).strip()
            if not raw_clean:
                continue
            norm = normalize_user_ingredient(raw_clean)
            if norm and norm not in seen_norm:
                seen_norm.add(norm)
                user_pairs.append((raw_clean, norm))

        if not user_pairs:
            return {
                "modelo_versao": MODEL_VERSION,
                "dados_versao": DATA_VERSION,
                "erro": "Nenhum ingrediente válido informado.",
                "receitas": []
            }

        user_norms = [norm for _, norm in user_pairs]
        usuario_str = ' , '.join(user_norms)

        # 1) Similaridade de Cosseno via TF-IDF
        try:
            usuario_vec = self.vectorizer.transform([usuario_str])
            tfidf_scores = cosine_similarity(usuario_vec, self.tfidf_matrix).flatten()
        except Exception:
            return {
                "modelo_versao": MODEL_VERSION,
                "dados_versao": DATA_VERSION,
                "erro": "Não foi possível processar os ingredientes.",
                "receitas": []
            }

        # Filtrar top candidatos por TF-IDF para calcular cobertura detalhada com alta velocidade
        positive_indices = np.where(tfidf_scores > 0)[0]
        if len(positive_indices) == 0:
            tempo_total = round(time.time() - inicio, 3)
            return {
                "modelo_versao": MODEL_VERSION,
                "dados_versao": DATA_VERSION,
                "tempo_segundos": tempo_total,
                "total_receitas_base": len(self.df),
                "ingredientes_informados": [raw for raw, _ in user_pairs],
                "ingredientes_normalizados": user_norms,
                "receitas": [],
                "aviso": "Nenhuma receita compatível encontrada. Tente informar outros ingredientes."
            }

        # Selecionar os 1000 melhores candidatos por TF-IDF para re-ranqueamento híbrido (RN-01 + RN-03)
        n_cand = min(1000, len(positive_indices))
        top_cand_pos = np.argpartition(tfidf_scores[positive_indices], -n_cand)[-n_cand:]
        cand_indices = positive_indices[top_cand_pos]

        candidatos = []
        n_user = len(user_norms)

        for idx in cand_indices:
            rec_orig = self.ingredients_orig_lists[idx]
            rec_norm = self.ingredients_norm_lists[idx]
            if not rec_orig:
                continue

            # Quantos ingredientes do usuário aparecem na receita
            user_matched = [
                u for u in user_norms
                if any(ingredient_matches(u, r_n) for r_n in rec_norm)
            ]
            # Quantos ingredientes da receita o usuário já possui vs. faltam
            em_comum = []
            faltando = []
            for r_o, r_n in zip(rec_orig, rec_norm if len(rec_norm) == len(rec_orig) else [x.lower() for x in rec_orig]):
                if any(ingredient_matches(u, r_n) for u in user_norms):
                    em_comum.append(r_o)
                else:
                    faltando.append(r_o)

            if not user_matched:
                continue

            user_coverage = len(user_matched) / n_user
            recipe_coverage = len(em_comum) / len(rec_orig)
            tfidf_sim = float(tfidf_scores[idx])

            # Score combinado: prioriza qtd de ingredientes compatíveis (RN-01) e cobertura (RN-03)
            combined_score = (
                0.35 * tfidf_sim +
                0.50 * user_coverage +
                0.15 * recipe_coverage
            )

            # RN-03: nunca marcar como 100% compatível se houver ingredientes faltando
            totalmente_compativel = (len(faltando) == 0)
            pct = round(min(combined_score * 100.0, 100.0 if totalmente_compativel else 98.9), 1)

            candidatos.append((
                combined_score,
                len(user_matched),
                -len(faltando),
                idx,
                pct,
                totalmente_compativel,
                rec_orig,
                em_comum,
                faltando,
            ))

        # Ordenar por maior score combinado, depois maior qtd em comum, depois menor qtd faltando (RN-01, RN-04)
        candidatos.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        selecionados = candidatos[:top_n]

        tempo_total = round(time.time() - inicio, 3)

        if not selecionados:
            return {
                "modelo_versao": MODEL_VERSION,
                "dados_versao": DATA_VERSION,
                "tempo_segundos": tempo_total,
                "total_receitas_base": len(self.df),
                "ingredientes_informados": [raw for raw, _ in user_pairs],
                "ingredientes_normalizados": user_norms,
                "receitas": [],
                "aviso": "Nenhuma receita suficientemente compatível encontrada. Tente adicionar mais ingredientes."
            }

        receitas = []
        for _, _, _, idx, pct, totalmente_compativel, rec_orig, em_comum, faltando in selecionados:
            row = self.df.iloc[idx]
            receitas.append({
                "nome": str(row['name']),
                "compatibilidade_pct": pct,
                "totalmente_compativel": totalmente_compativel,
                "ingredientes_receita": rec_orig,
                "ingredientes_em_comum": em_comum,
                "ingredientes_faltando": faltando,
                "passos": self.steps_lists[idx],
                "tempo_minutos": int(row['minutes']) if pd.notna(row['minutes']) else None,
            })

        baixa_compat = all(r['compatibilidade_pct'] < 25.0 for r in receitas)
        resposta = {
            "modelo_versao": MODEL_VERSION,
            "dados_versao": DATA_VERSION,
            "tempo_segundos": tempo_total,
            "total_receitas_base": len(self.df),
            "ingredientes_informados": [raw for raw, _ in user_pairs],
            "ingredientes_normalizados": user_norms,
            "receitas": receitas,
        }
        if baixa_compat:
            resposta["aviso"] = "Poucas correspondências diretas; exibindo alternativas com menor grau de compatibilidade."

        return resposta


# ─── Execução direta para teste ──────────────────────────────────────────────
if __name__ == '__main__':
    rec = RecipeRecommender()
    rec.carregar()

    print("\n=== Teste em PT-BR: ovo, farinha, manteiga, açúcar ===")
    resultado = rec.recomendar(['ovo', 'farinha', 'manteiga', 'açúcar'])
    for i, r in enumerate(resultado['receitas'], 1):
        print(f"{i}. {r['nome']} — {r['compatibilidade_pct']}% (Total: {r['totalmente_compativel']})")
        print(f"   Em comum: {', '.join(r['ingredientes_em_comum'])}")
        print(f"   Faltando: {', '.join(r['ingredientes_faltando'][:5])}")
    print(f"\nTempo: {resultado['tempo_segundos']}s")
