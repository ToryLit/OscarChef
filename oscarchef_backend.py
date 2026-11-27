"""OscarChef v8.1 — v8 backend with narrow Tool Invocation Guard.
Only bootstrap differs: environment key and local/external index directory.
No notebook experiments or paid evaluation runs are executed on import.
"""
import os
import re
import math
import time
from typing import Optional
from threading import RLock
import numpy as np
from sklearn.neighbors import NearestNeighbors

RUN_LIVE = bool(os.environ.get("OPENAI_API_KEY", "").strip())


RECIPES_DB = {
    "борщ": {
        "ingredients": ["буряк", "капуста", "картопля", "морква", "цибуля", "томатна паста"],
        "time_minutes": 90, "servings": 6,
        "instructions": "1. Зваріть овочевий бульйон. 2. Додайте овочі. 3. Заправте томатною пастою.",
        "tags": ["перша страва", "українська кухня"],
        "gluten_free": True,
    },
    "омлет": {
        "ingredients": ["яйця", "молоко", "сіль", "олія"],
        "time_minutes": 10, "servings": 2,
        "instructions": "1. Збийте яйця з молоком. 2. Смажте на олії.",
        "tags": ["сніданок", "швидко"],
        "gluten_free": True,
    },

    "лосось теріякі": {
        "ingredients": ["лосось", "соєвий соус", "мед", "часник", "імбир"],
        "time_minutes": 25, "servings": 2,
        "instructions": "1. Приготуйте маринад. 2. Замаринуйте лосось. 3. Запечіть до готовності.",
        "tags": ["риба", "вечеря"],
        "gluten_free": False,
    },
    "шпинат у вершковому соусі": {
        "ingredients": ["шпинат", "вершки", "часник", "масло", "сіль"],
        "time_minutes": 15, "servings": 2,
        "instructions": "1. Припустіть шпинат. 2. Додайте часник і вершки. 3. Тушкуйте до загустіння.",
        "tags": ["гарнір", "овочі"],
        "gluten_free": True,
    },
    "куряче філе з овочами": {
        "ingredients": ["курка", "кабачок", "морква", "перець", "олія"],
        "time_minutes": 40, "servings": 3,
        "instructions": "1. Наріжте курку й овочі. 2. Додайте олію. 3. Запечіть до готовності курки.",
        "tags": ["обід", "вечеря"],
        "gluten_free": True,
    },
    "сирна запіканка": {
        "ingredients": ["кисломолочний сир", "яйця", "цукор", "крохмаль", "ваніль"],
        "time_minutes": 45, "servings": 4,
        "instructions": "1. Змішайте інгредієнти. 2. Викладіть у форму. 3. Випікайте до готовності.",
        "tags": ["сніданок", "десерт"],
        "gluten_free": True,
    },
    "сирники": {
        "ingredients": ["кисломолочний сир", "яйця", "борошно", "цукор", "олія"],
        "time_minutes": 25, "servings": 3,
        "instructions": "1. Змішайте інгредієнти. 2. Сформуйте сирники. 3. Обсмажте до готовності.",
        "tags": ["сніданок", "десерт"],
        "gluten_free": False,
    },
    "курка з картоплею": {
        "ingredients": ["курка", "картопля", "цибуля", "олія", "сіль"],
        "time_minutes": 60, "servings": 4,
        "instructions": "1. Наріжте інгредієнти. 2. Додайте олію та сіль. 3. Запечіть до готовності курки.",
        "tags": ["вечеря", "м'ясне"],
        "gluten_free": True,
    },
    "гречка з куркою": {
        "ingredients": ["гречка", "курка", "морква", "цибуля", "олія"],
        "time_minutes": 40, "servings": 3,
        "instructions": "1. Зваріть гречку. 2. Приготуйте курку з овочами. 3. Змішайте.",
        "tags": ["обід", "білкове"],
        "gluten_free": True,
    },
    "салат із куркою": {
        "ingredients": ["курка", "помідори", "огірки", "салат", "олія"],
        "time_minutes": 25, "servings": 2,
        "instructions": "1. Приготуйте курку. 2. Наріжте овочі. 3. Змішайте з олією.",
        "tags": ["салат", "обід"],
        "gluten_free": True,
    },

}


UNIT_CONVERSIONS = {
    ("склянка","г","борошно"): 150, ("склянка","г","цукор"): 200,
    ("склянка","г","рис"): 180, ("склянка","мл",""): 240,
    ("ст.л.","мл",""): 15, ("ч.л.","мл",""): 5,
    ("ст.л.","г","борошно"): 10, ("ч.л.","г","сіль"): 7,
}

SUBSTITUTIONS = {
    "яйця": [
        {"замінник":"банан (половина)","для":"випічка","примітка":"додає солодкість"},
        {"замінник":"льняне насіння (1 ст.л. + 3 ст.л. води)","для":"випічка","примітка":"веганський"},
    ],
    "молоко": [
        {"замінник":"вівсяне молоко","для":"будь-що","примітка":"нейтральний смак"},
        {"замінник":"кокосове молоко","для":"десерти","примітка":"кокосовий присмак"},
    ],

    "борошно": [
        {
            "замінник": "рисове борошно",
            "для": "безглютенова випічка",
            "примітка": "може потребувати додаткових зв'язувальних інгредієнтів"
        },
        {
            "замінник": "гречане борошно",
            "для": "млинці, хлібці",
            "примітка": "має характерний смак і змінює структуру тіста"
        },
        {
            "замінник": "безглютенова борошняна суміш",
            "для": "кекси, пироги, печиво",
            "примітка": "перевіряти склад суміші та рекомендації виробника"
        },
    ],
    "масло": [
        {
            "замінник": "рослинна олія",
            "для": "смаження, деякі види випічки",
            "примітка": "пропорції залежать від рецепта"
        },
        {
            "замінник": "кокосова олія",
            "для": "випічка, десерти",
            "примітка": "може змінити смак і текстуру"
        },
        {
            "замінник": "рослинний спред без молочних компонентів",
            "для": "бутерброди, випічка",
            "примітка": "перевіряти склад і наявність алергенів"
        },
    ],
    "цукор": [
        {
            "замінник": "мед",
            "для": "десерти, напої, випічка",
            "примітка": "змінює солодкість і вологість; не давати дітям до 1 року"
        },
        {
            "замінник": "кленовий сироп",
            "для": "каші, десерти, випічка",
            "примітка": "рідкий підсолоджувач; потребує коригування рецепта"
        },
        {
            "замінник": "бананове пюре",
            "для": "млинці, кекси, каші",
            "примітка": "надає природну солодкість і банановий смак"
        },
    ],
    "сметана": [
        {
            "замінник": "натуральний йогурт",
            "для": "соуси, заправки",
            "примітка": "містить молочні білки; не підходить при алергії на молоко"
        },
        {
            "замінник": "рослинний йогурт без молочних компонентів",
            "для": "соуси, заправки, десерти",
            "примітка": "перевіряти склад та потенційні алергени"
        },
        {
            "замінник": "кеш'ю-крем",
            "для": "соуси, заправки",
            "примітка": "містить горіхи; не підходить при відповідній алергії"
        },
    ],
}

dairy_tags = {
    "борщ": True, "омлет": False, "лосось теріякі": None,
    "шпинат у вершковому соусі": False, "куряче філе з овочами": True,
    "сирна запіканка": False, "сирники": False, "курка з картоплею": True,
    "гречка з куркою": True, "салат із куркою": True
}
for name, recipe in RECIPES_DB.items():
    recipe.setdefault("dairy_free", dairy_tags.get(name))
print("Рецептів:", len(RECIPES_DB))
# Джерело — instructions у RECIPES_DB з ДЗ4, а не LLM.
# У гречці відоме варіння крупи, але не спосіб приготування курки.
cooking_methods = {
    "борщ": ["boil"], "омлет": ["fry"],
    "лосось теріякі": ["bake"], "шпинат у вершковому соусі": ["stew"],
    "куряче філе з овочами": ["bake"], "сирна запіканка": ["bake"],
    "сирники": ["fry"], "курка з картоплею": ["bake"],
    "гречка з куркою": ["boil"], "салат із куркою": []
}
for name, recipe in RECIPES_DB.items():
    recipe.setdefault("cooking_methods", cooking_methods.get(name, []))


# Для пошуку й експерименту використовуємо ту саму модель ДЗ3.
EMBEDDING_MODEL = "text-embedding-3-small"
embedding_usage = []
client = None

def embed(texts):
    global client
    if not RUN_LIVE:
        raise RuntimeError("Немає API-ключа для embeddings")
    if client is None:
        from openai import OpenAI
        client = OpenAI()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    embedding_usage.append(response.usage.total_tokens)
    return np.array([item.embedding for item in response.data])

from pathlib import Path
import hashlib
import json
import tempfile
from datetime import datetime, timezone

# Локальний застосунок: можна вказати папку з існуючим індексом.
index_dir = Path(os.environ.get("OSCARCHEF_INDEX_DIR", str(Path(__file__).resolve().parent / "OscarChef" / "vector_index")))
index_storage = "local"
INDEX_PATH = index_dir / "recipe_vectors.npz"
EMBEDDING_DIMENSION = 1536
index_events = []
_index_state = None

# Формат тексту і модель не змінюємо порівняно з v4.
def recipe_text(name, recipe):
    return (f"{name}. Інгредієнти: {', '.join(recipe['ingredients'])}. "
            f"{recipe['instructions']} Теги: {', '.join(recipe['tags'])}.")

def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def sync_vector_index(catalog, path, embed_fn, model, dimension):
    """Завантажує валідний кеш, векторизує тільки нові/змінені тексти, видаляє застарілі записи."""
    path = Path(path)
    texts = {name: recipe_text(name, recipe) for name, recipe in catalog.items()}
    hashes = {name: text_hash(text) for name, text in texts.items()}
    old = {}
    prior_hashes = {}
    prior_dates = {}
    state = "missing"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as archive:
                meta = json.loads(archive["metadata"].item())
                matrix = archive["vectors"]
            entries = meta["entries"]
            keys = [entry["id"] for entry in entries]
            if (meta["format_version"] != 1 or meta["model"] != model
                    or meta["dimension"] != dimension):
                state = "incompatible_model_or_format"
            elif (len(set(keys)) != len(keys) or matrix.shape != (len(keys), dimension)
                  or not np.isfinite(matrix).all()):
                state = "invalid_vectors"
            else:
                old = dict(zip(keys, matrix))
                prior_hashes = {entry["id"]: entry["sha256"] for entry in entries}
                prior_dates = {entry["id"]: entry["indexed_at"] for entry in entries}
                state = "loaded"
        except Exception:
            state = "invalid_cache"
    changed = [name for name in texts if name not in old or hashes[name] != prior_hashes.get(name)]
    removed = sorted(set(old) - set(texts))
    vectors = {name: old[name] for name in texts if name not in changed}
    dates = {name: prior_dates[name] for name in vectors}
    if changed:
        new_vectors = np.asarray(embed_fn([texts[name] for name in changed]), dtype=float)
        if new_vectors.shape != (len(changed), dimension) or not np.isfinite(new_vectors).all():
            raise ValueError("Невірна розмірність або значення embeddings")
        vectors.update(zip(changed, new_vectors))
        dates.update({name: datetime.now(timezone.utc).isoformat() for name in changed})
    names = list(texts)
    matrix = np.asarray([vectors[name] for name in names], dtype=float).reshape(len(names), dimension)
    if changed or removed or state != "loaded":
        meta = {"format_version": 1, "model": model, "dimension": dimension,
                "entries": [{"id": name, "sha256": hashes[name], "indexed_at": dates[name]} for name in names]}
        path.parent.mkdir(parents=True, exist_ok=True)
        # Вектори та JSON-метадані в одному архіві: заміна лише після повного запису.
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
                temp_path = Path(tmp.name)
                np.savez_compressed(tmp, vectors=matrix, metadata=json.dumps(meta, ensure_ascii=False))
            os.replace(temp_path, path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
    stats = {"cache_state": state, "catalog_size": len(names), "reused": len(names)-len(changed),
             "embedded": len(changed), "embedded_ids": changed, "removed_ids": removed}
    return names, matrix, stats

def get_recipe_index():
    global _index_state
    signature = (EMBEDDING_MODEL, EMBEDDING_DIMENSION, str(INDEX_PATH),
                 tuple((name, text_hash(recipe_text(name, recipe))) for name, recipe in RECIPES_DB.items()))
    if _index_state is None or _index_state[0] != signature:
        before = len(embedding_usage)
        names, matrix, stats = sync_vector_index(RECIPES_DB, INDEX_PATH, embed,
                                                 EMBEDDING_MODEL, EMBEDDING_DIMENSION)
        stats["embedding_tokens"] = sum(embedding_usage[before:])
        index_events.append(stats)
        _index_state = (signature, names, matrix)
        print("Індекс:", stats)
    return _index_state[1], _index_state[2]


from typing import Annotated
from pydantic import Field
# Нормалізація поширених словоформ із ДЗ4 (не повна лематизація).
ALIASES = {
    "курки": "курка", "куркою": "курка", "курку": "курка",
    "картоплі": "картопля", "картоплею": "картопля", "картоплю": "картопля",
    "борошна": "борошно", "борошном": "борошно", "цукру": "цукор",
    "рису": "рис", "солі": "сіль", "яєць": "яйця", "яйце": "яйця",
    "молока": "молоко", "масла": "масло", "сметани": "сметана",
    "склянці": "склянка", "склянках": "склянка", "склянки": "склянка",
    "склянок": "склянка", "склянку": "склянка", "грамів": "г", "грами": "г",
    "грам": "г", "мілілітрів": "мл", "мілілітри": "мл",
    "столова ложка": "ст.л.", "чайна ложка": "ч.л.",
    "вечерю": "вечеря", "вечері": "вечеря", "обіду": "обід",
    "сніданку": "сніданок"
}
def normalize(value):
    value = value.strip().lower()
    return ALIASES.get(value, value)

# k-NN з ДЗ3, поверх збережених векторів каталогу.
def semantic_rank(query, names, limit=3):
    recipe_names, recipe_vectors = get_recipe_index()
    positions = {name: i for i, name in enumerate(recipe_names)}
    vectors = recipe_vectors[[positions[name] for name in names]]
    index = NearestNeighbors(n_neighbors=min(limit, len(names)), metric="cosine").fit(vectors)
    distances, indices = index.kneighbors(embed([query]))
    return [(names[i], float(1-d)) for d, i in zip(distances[0], indices[0])]

def recipe_search(
    query: Annotated[
        str,
        Field(
            description=(
                "Позитивний опис бажаної страви: "
                "спосіб приготування, смак, текстура "
                "та інші характеристики. "
                "Не включай харчові обмеження. "
                "Залишай порожнім лише за відсутності "
                "семантичних характеристик."
            )
        )
    ] = "",
    required_ingredients: Optional[list[str]] = None,

    meal_type: Annotated[
        str,
        Field(
            description=(
                "Сніданок, обід або вечеря, "
                "лише якщо користувач явно зазначив "
                "тип прийому їжі в запиті або діалозі. "
                "Інакше порожній рядок."
            )
        )
    ] = "",

    gluten_free: bool = False,
    dairy_free: bool = False,
    cooking_method: str = ""

) -> str:
    """Шукай рецепти лише в каталозі. Передай всі обов'язкові інгредієнти окремим списком,
    meal_type (сніданок/обід/вечеря), gluten_free та dairy_free з поточного запиту і діалогу.
    У query передавай позитивний пошуковий опис без заперечень щодо харчових обмежень.
    Якщо користувач має інше обмеження, якого ці фільтри не підтримують, не підтверджуй відповідність.
    """
    required = {normalize(i) for i in (required_ingredients or [])}
    meal = normalize(meal_type)
    if not (query.strip() or required or meal or gluten_free or dairy_free or cooking_method):
        return "Уточніть, яку страву або інгредієнти потрібно знайти."
    names = []
    for name, recipe in RECIPES_DB.items():
        if gluten_free and recipe.get("gluten_free") is not True:
            continue
        if dairy_free and recipe.get("dairy_free") is not True:
            continue
        if required and not required.issubset({normalize(i) for i in recipe["ingredients"]}):
            continue
        if meal and meal not in recipe["tags"]:
            continue
        if cooking_method and cooking_method not in recipe.get("cooking_methods", []):
            continue
        names.append(name)
    if not names:
        return "Не знайдено рецептів, що відповідають усім заданим фільтрам."
    if normalize(query) in RECIPES_DB and normalize(query) not in names:
        return "Не знайдено рецептів, що відповідають усім заданим фільтрам."
    exact = [name for name in names if query.strip() and normalize(query) in name.lower()]
    if exact:
        ranked = [(name, None) for name in exact[:3]]
        method = "збіг назви"
    elif query.strip():
        try:
            ranked = semantic_rank(query, names)
            method = "семантичні кандидати (не точний збіг)"
        except Exception as e:
            return f"Семантичний пошук недоступний ({type(e).__name__}). Не можу підтвердити релевантність."
    else:
        ranked = [(name, None) for name in names[:3]]
        method = "структуровані фільтри"
    output = [f"Метод: {method}. Джерело: локальна база ДЗ4."]
    if cooking_method:
        output.append(f"Фільтр способу приготування: {cooking_method}")
    for name, score in ranked:
        recipe = RECIPES_DB[name]
        output.append(f"Рецепт: {name}" + (f" (схожість {score:.3f})" if score is not None else ""))
        output.append(f"Інгредієнти: {', '.join(recipe['ingredients'])}")
        output.append(f"Час: {recipe['time_minutes']} хв; порцій: {recipe['servings']}")
        output.append(recipe["instructions"])
    if gluten_free or dairy_free:
        output.append("Теги перевірено за навчальним каталогом; це не гарантія безпечності при алергії або целіакії.")
    return "\n".join(output)

def prepare_search_query(original_query, dairy_free=False, gluten_free=False):
    """Видаляє лише підтримувані фрази про активні харчові обмеження."""
    search_query = original_query.strip().lower()
    if dairy_free:
        search_query = re.sub(
            r"\bбез\s+молочн(?:ого|их)(?:\s+продуктів)?\b",
            "", search_query
        )
    if gluten_free:
        search_query = re.sub(
            r"\bбез\s+глютену\b|\bбезглютенов\w*\b",
            "", search_query
        )
    return " ".join(search_query.split()).strip(" ,.!?")

# Мінімальна підтримка явних позитивних способів приготування українською.
# Не повний NLP-парсер: неоднозначність або заперечення не видаємо за перевірений фільтр.
METHOD_PATTERNS = {
    "bake": r"\b(?:запеч\w*|запекти|запіка\w*|випіка\w*|випекти|духовц\w*|духовк\w*)\b",
    "boil": r"\b(?:варен\w*|варити|зварити|відвар\w*)\b",
    "fry": r"\b(?:смажен\w*|смажити|посмажити|обсмаж\w*)\b",
    "stew": r"\b(?:тушкован\w*|тушкувати|потушкувати)\b"
}

def detect_cooking_method(text):
    text = text.lower()
    # Консервативно просимо уточнення, якщо метод заперечено або названо кілька методів.
    matches = [(method, match) for method, pattern in METHOD_PATTERNS.items()
               for match in re.finditer(pattern, text)]
    if not matches:
        return "", False
    methods = {method for method, _ in matches}
    negated = any(re.search(r"\b(?:без|не|уникати)\b[^,.!?]{0,35}$", text[:match.start()])
                  for _, match in matches)
    if len(methods) != 1 or negated:
        return "", True
    return next(iter(methods)), False

# Search Routing + Context Management: narrow rules, no additional model calls.
CONTEXT_CONFLICT = "Є суперечність із харчовим обмеженням цієї сесії. Уточніть, чи це тимчасова зміна, чи потрібно скасувати обмеження."
DIET_PATTERNS = {
    "gluten_free": r"\b(?:без\s+глютену|безглютенов\w*)\b",
    "dairy_free": r"\bбез\s+молочн(?:ого|их)(?:\s+продуктів)?\b",
}
DIET_TERMS = {"gluten_free": r"\b(?:глютен\w*|пшениц\w*|целіак\w*)\b",
              "dairy_free": r"\b(?:молочн\w*|молок\w*|лактоз\w*|вершк\w*|сир\w*)\b"}
# Explicit statements only; no permanent Profile Store or general NLP.
DIET_DECLARATIONS = {
    "gluten_free": r"\bя\s+не\s+(?:їм|вживаю|переношу)\s+глютен\w*\b",
    "dairy_free": r"\bя\s+не\s+(?:їм|вживаю|переношу)\s+(?:молочн\w*(?:\s+продукт\w*)?|молок\w*)\b",
}
DIET_CANCEL = {"gluten_free": r"\b(?:скасуй\s+обмеження\s+(?:на|щодо)\s+глютен\w*|я\s+(?:тепер\s+)?їм\s+глютен\w*)\b",
               "dairy_free": r"\b(?:скасуй\s+обмеження\s+(?:на|щодо)\s+молочн\w*|я\s+(?:тепер\s+)?їм\s+молочн\w*)\b"}
DIET_CONFLICT = {"gluten_free": r"\b(?:з|із)\s+глютеном\b", "dairy_free": r"\b(?:з|із)\s+(?:молоком|молочними\s+продуктами|вершками)\b"}

def user_texts(messages):
    return [m.get("content", "") if isinstance(m, dict) else m.content
            for m in messages if (isinstance(m, dict) and m.get("role") == "user")
            or getattr(m, "type", None) == "human"]

def words(text):
    return re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+", text.lower())

def mentions(text, value):
    # Explicit known aliases, whole words, no substring matches.
    canonical = normalize(value)
    forms = {canonical, value.lower(), *(k for k, v in ALIASES.items() if v == canonical)}
    return any(re.search(r"(?<!\w)" + re.escape(form) + r"(?!\w)", text.lower()) for form in forms)

def resolve_search_context(texts, proposed):
    """Keep actual LLM arguments in logs; derive separately the arguments used by search.
    Explicit continuation uses preceding user turn only. Otherwise ingredient/meal scope is current turn.
    Explicit session diet declarations survive new requests, temporary filters do not.
    """
    texts = [t.lower() for t in texts if isinstance(t, str)]
    q = texts[-1] if texts else ""
    prior = texts[:-1]
    continuation = bool(prior and re.match(r"\s*(?:а\s+(?:з|із|без|можна|якщо)\b|(?:цей|цю|того)\s+рецепт\w*\b|у\s+цьому\s+рецепті\b)", q))
    if re.search(r"\b(?:новий запит|незалежн\w* від попередн\w*)\b", q):
        continuation = False
    scope = (prior[-1] + " " + q) if continuation else q
    effective = {"required_ingredients": None, "meal_type": "", "gluten_free": False, "dairy_free": False, **proposed}
    if isinstance(effective.get("required_ingredients"), list):
        # Remove a parameter only when there is evidence it came from an earlier turn.
        # Unknown inflections or synonyms must not silently weaken current requirements.
        effective["required_ingredients"] = [i for i in effective["required_ingredients"]
            if not isinstance(i, str) or mentions(scope, i) or not any(mentions(t, i) for t in prior)]
    if isinstance(effective.get("meal_type"), str) and effective["meal_type"] and not mentions(scope, effective["meal_type"]) and any(mentions(t, effective["meal_type"]) for t in prior):
        effective["meal_type"] = ""
    session = {}
    conflicts = []
    for key, pattern in DIET_PATTERNS.items():
        saved = False
        cancelled = False
        for t in texts:
            if re.search(DIET_CANCEL[key], t):
                saved = False
                cancelled = True
            elif re.search(DIET_DECLARATIONS[key], t) or ("запам'ятай" in t.replace("’", "'") and re.search(pattern, t)):
                saved = True
                cancelled = False
        session[key] = saved
        current = bool(re.search(pattern, scope) or re.search(DIET_DECLARATIONS[key], scope))
        if saved and re.search(DIET_CONFLICT[key], q):
            conflicts.append(key)
        if saved or current:
            effective[key] = True
        elif cancelled:
            effective[key] = False
        elif not continuation and not re.search(DIET_TERMS[key], q) and any(re.search(pattern, t) for t in prior):
            # Remove a demonstrably temporary past filter only, not unrecognized dietary declarations.
            if not any(re.search(DIET_DECLARATIONS[key], t) or re.search(r"\b(?:алергі\w*|не\s+переношу)\b", t) and re.search(DIET_TERMS[key], t) for t in prior):
                effective[key] = False
    return effective, {"continuation": continuation, "session_diet": session, "conflicts": conflicts,
                       "changed": effective != {"required_ingredients": None, "meal_type": "", "gluten_free": False, "dairy_free": False, **proposed}}

# Only bypass embeddings if EVERY remaining word is covered by explicit fields or boilerplate.
ROUTE_WORDS = set("а що можна мені нам приготувати готувати знайди знайти підбери порадь запропонуй хочу хотіла б рецепт рецепти страву страви страва щось на для з із зі у в та і й будь ласка це новий запит незалежний від попередніх один одну".split())

def choose_search_query(query, required_ingredients=None, meal_type="", cooking_method="", gluten_free=False, dairy_free=False):
    remainder = query.lower()
    # Keep the original text for diagnostics; this value is only the ranking query.
    exact = [name for name in RECIPES_DB if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", remainder)]
    target = exact[0] if len(exact) == 1 else ""
    if target:
        remainder = remainder.replace(target, " ")
    if cooking_method in METHOD_PATTERNS:
        remainder = re.sub(METHOD_PATTERNS[cooking_method], " ", remainder)
    covered = {normalize(i) for i in (required_ingredients or [])}
    if meal_type:
        covered.add(normalize(meal_type))
    residual = [w for w in words(remainder) if w not in ROUTE_WORDS and normalize(w) not in covered]
    if not residual and (target or covered or cooking_method or gluten_free or dairy_free):
        return target  # exact name, or empty query for structured-only route
    return query

# Чиста функція для локальних тестів, без LangChain і без нового tool.
def search_from_user_message(original_query, required_ingredients=None,
                             meal_type="", gluten_free=False, dairy_free=False):
    if not isinstance(original_query, str):
        return "Не вдалося отримати текст запиту."
    if not original_query.strip():
        return "Пошуковий запит відсутній."
    search_query = prepare_search_query(original_query, dairy_free, gluten_free)
    cooking_method, ambiguous = detect_cooking_method(search_query)
    if ambiguous:
        return "Не можу однозначно перевірити спосіб приготування. Уточніть один бажаний метод."
    rank_query = choose_search_query(search_query, required_ingredients, meal_type, cooking_method, gluten_free, dairy_free)
    result = recipe_search(
        query=rank_query,
        required_ingredients=required_ingredients,
        meal_type=meal_type,
        gluten_free=gluten_free,
        dairy_free=dairy_free,
        cooking_method=cooking_method
    )
    return f"Пошуковий текст: {search_query}\n{result}"

# LangChain автоматично передає runtime; LLM не генерує цей параметр.
recipe_search_tool = None
if RUN_LIVE:
    from langchain.tools import ToolRuntime, tool
    from langchain_core.messages import HumanMessage

    @tool("recipe_search")
    def recipe_search_tool(
        runtime: ToolRuntime,
        required_ingredients: Optional[list[str]] = None,
        meal_type: Annotated[str, Field(description=(
            "Сніданок, обід або вечеря, лише якщо користувач "
            "зазначив тип прийому їжі в запиті або діалозі. "
            "Інакше порожній рядок."
        ))] = "",
        gluten_free: bool = False,
        dairy_free: bool = False
    ) -> str:
        """Шукає рецепти в каталозі за останнім повідомленням користувача.
        Передай всі обов'язкові інгредієнти і відомі харчові обмеження.
        Не вигадуй meal_type. Інструмент сам отримує пошуковий текст.
        """
        texts = user_texts(runtime.state["messages"])
        proposed = {"required_ingredients": required_ingredients, "meal_type": meal_type,
                    "gluten_free": gluten_free, "dairy_free": dairy_free}
        effective, decision = resolve_search_context(texts, proposed)
        if decision["conflicts"]:
            return CONTEXT_CONFLICT
        return search_from_user_message(texts[-1] if texts else "", **effective)

def unit_converter(amount: float, from_unit: str, to_unit: str, product: str = "") -> str:
    """Конвертує кулінарні міри за таблицею ДЗ4. Передай число (для однієї склянки 1),
    вихідну й цільову одиниці та продукт. Якщо кількість чи продукт необхідні, але невідомі, уточни.
    """
    if not math.isfinite(amount) or amount <= 0:
        return "Помилка: кількість повинна бути додатною."
    source, target, product = map(normalize, (from_unit, to_unit, product))
    key = (source, target, product)
    general = (source, target, "")
    if key in UNIT_CONVERSIONS:
        value = UNIT_CONVERSIONS[key]
    elif general in UNIT_CONVERSIONS:
        value = UNIT_CONVERSIONS[general]
    else:
        return "Конвертацію не знайдено в таблиці ДЗ4. Не можна обчислити результат."
    return f"{amount:g} {source} {product} = {amount * value:g} {target} (за таблицею ДЗ4; орієнтовно для об'ємної міри)."

def substitution_finder(ingredient: str) -> str:
    """Знаходить замінники інгредієнта в SUBSTITUTIONS, включно з примітками.
    Не підтверджує безпечність замінника при алергії без окремої перевірки складу."""
    key = normalize(ingredient)
    if not key or key not in SUBSTITUTIONS:
        return "Замінника немає в базі ДЗ4."
    return "\n".join(f'{s["замінник"]} — {s["для"]}; {s["примітка"]}' for s in SUBSTITUTIONS[key])

chat_model = None
tools = []
if RUN_LIVE:
    from langchain_openai import ChatOpenAI
    from langchain.agents import create_agent
    from langchain_core.tools import tool
    chat_model = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, max_tokens=512, timeout=30)
    tools = [recipe_search_tool, tool(unit_converter), tool(substitution_finder)]

# Validation Module: перевірка результатів поточного ходу, без повторного API.
WARNING = "Теги перевірено за навчальним каталогом; це не гарантія безпечності при алергії або целіакії."
MAX_CORRECTIONS = 1
SAFE_FALLBACK = "Не вдалося перевірити результат інструмента. Не можу надати підтверджену рекомендацію. Уточніть запит або спробуйте ще раз."


def validate_tool_result(call, result, query):
    """Перевіряє зв'язок tool call/result, типи аргументів і факти за локальними джерелами.
    Повертає (статус, перевірений текст, причину). Не викликає LLM/embeddings.
    """
    name, args = call.get("name"), call.get("args")
    content = result.get("content")
    if (not isinstance(args, dict) or not isinstance(content, str) or not content.strip()
            or result.get("name") != name or result.get("tool_call_id") != call.get("id")
            or result.get("status") == "error"):
        return "FAIL", "", "Некоректний tool call/result"
    if name in ("unit_converter", "substitution_finder"):
        try:
            expected = (unit_converter(**args) if name == "unit_converter"
                        else substitution_finder(**args))
        except (TypeError, ValueError, AttributeError, OverflowError):
            return "FAIL", "", "Некоректні аргументи"
        if content != expected:
            return "FAIL", "", "Результат не збігається з таблицею ДЗ4"
        if content.startswith(("Помилка:", "Конвертацію не знайдено", "Замінника немає")):
            return "INSUFFICIENT_DATA", content, "Немає підтвердженого результату"
        return "PASS", content, "Збіг із таблицею ДЗ4"
    if name != "recipe_search":
        return "FAIL", "", "Невідомий інструмент"
    allowed = {"required_ingredients", "meal_type", "gluten_free", "dairy_free"}
    ingredients = args.get("required_ingredients")
    meal = args.get("meal_type", "")
    gluten = args.get("gluten_free", False)
    dairy = args.get("dairy_free", False)
    if (set(args) - allowed or not isinstance(meal, str)
            or type(gluten) is not bool or type(dairy) is not bool
            or (ingredients is not None and (not isinstance(ingredients, list)
                or not all(isinstance(i, str) and i.strip() for i in ingredients)))):
        return "FAIL", "", "Некоректні параметри пошуку"
    # Незалежно від LLM перевіряємо лише явно підтримувані фрази поточного запиту.
    q = query.lower() if isinstance(query, str) else ""
    if (re.search(r"\bбез\s+молочн(?:ого|их)(?:\s+продуктів)?\b", q) and not dairy
            or re.search(r"\bбез\s+глютену\b|\bбезглютенов\w*\b", q) and not gluten):
        return "FAIL", "", "Пропущено явний харчовий фільтр"
    # Не підтверджуємо медичну/дитячу придатність на основі навчального каталогу.
    if re.search(r"\b(?:алергі\w*|целіак\w*|немовл\w*|дитин\w*|дитяч\w*)\b", q):
        return "INSUFFICIENT_DATA", "Навчальний каталог не містить достатніх перевірених даних для підтвердження безпечності при алергії, целіакії або дитячому харчуванні.", "Потрібна спеціалізована перевірка"
    clean_query = prepare_search_query(q, dairy, gluten)
    cooking, ambiguous = detect_cooking_method(clean_query)
    lines = content.splitlines()
    if lines and lines[0].startswith("Пошуковий текст: "):
        if lines.pop(0) != f"Пошуковий текст: {clean_query}":
            return "FAIL", "", "Пошуковий текст не відповідає запиту"
    text = "\n".join(lines)
    no_data = ("Не знайдено рецептів, що відповідають усім заданим фільтрам.",
               "Не можу однозначно перевірити спосіб приготування. Уточніть один бажаний метод.",
               "Уточніть, яку страву або інгредієнти потрібно знайти.",
               "Пошуковий запит відсутній.", "Не вдалося отримати текст запиту.", CONTEXT_CONFLICT)
    if text in no_data or re.fullmatch(r"Семантичний пошук недоступний \(\w+\)\. Не можу підтвердити релевантність\.", text):
        return "INSUFFICIENT_DATA", text, "Пошук не повернув підтверджених рецептів"
    if ambiguous or not lines or lines[0] not in [f"Метод: {m}. Джерело: локальна база ДЗ4." for m in ("збіг назви", "семантичні кандидати (не точний збіг)", "структуровані фільтри")]:
        return "FAIL", "", "Невідомий формат пошуку або неоднозначний спосіб"
    pos = 1
    if cooking:
        if len(lines) <= pos or lines[pos] != f"Фільтр способу приготування: {cooking}":
            return "FAIL", "", "Пропущено фільтр способу приготування"
        pos += 1
    has_warning = bool(lines and lines[-1] == WARNING)
    end = len(lines) - int(has_warning)
    required = {normalize(i) for i in (ingredients or [])}
    names = set()
    while pos < end:
        match = re.fullmatch(r"Рецепт: (.+?)(?: \(схожість -?\d+\.\d{3}\))?", lines[pos])
        if not match or pos + 3 >= end:
            return "FAIL", "", "Неповний блок рецепта"
        recipe_name = match.group(1)
        recipe = RECIPES_DB.get(recipe_name)
        if not recipe or recipe_name in names:
            return "FAIL", "", "Рецепт відсутній або дублюється"
        names.add(recipe_name)
        if (not required.issubset({normalize(i) for i in recipe['ingredients']})
                or (meal and normalize(meal) not in recipe['tags'])
                or (gluten and recipe.get('gluten_free') is not True)
                or (dairy and recipe.get('dairy_free') is not True)
                or (cooking and cooking not in recipe.get('cooking_methods', []))):
            return "FAIL", "", "Рецепт порушує активний фільтр"
        expected = [f"Інгредієнти: {', '.join(recipe['ingredients'])}",
                    f"Час: {recipe['time_minutes']} хв; порцій: {recipe['servings']}",
                    *recipe['instructions'].splitlines()]
        if lines[pos+1:pos+1+len(expected)] != expected:
            return "FAIL", "", "Інгредієнти, час, порції або інструкції не збігаються з каталогом"
        pos += 1 + len(expected)
    if not names or len(names) > 3:
        return "FAIL", "", "Некоректна кількість рецептів"
    # Застереження додається програмно навіть якщо tool його пропустив.
    if (gluten or dairy) and not has_warning:
        text += "\n" + WARNING
    return "PASS", text, "Рецепти та активні фільтри перевірено за каталогом"


def validate_response(draft, calls, results, query):
    """Не пропускає непідтверджені доповнення LLM у відповідях з tools.
    Одна детермінована корекція (канонічний текст), 0 додаткових API-викликів.
    Без tools — НЕ оцінює достовірність вільного тексту.
    """
    log = {"status": "NOT_APPLICABLE", "corrections": 0, "max_corrections": MAX_CORRECTIONS,
           "extra_api_calls": 0, "checks": [], "warning_required": False,
           "warning_present": None}
    if not calls and not results:
        return draft, log
    ids = [c.get("id") for c in calls]
    result_ids = [r.get("tool_call_id") for r in results]
    if not ids or None in ids or len(set(ids)) != len(ids) or sorted(map(str, ids)) != sorted(map(str, result_ids)):
        log.update(status="FAIL", checks=["Немає однозначної відповідності викликів та результатів"])
        return SAFE_FALLBACK, log
    by_id = {r["tool_call_id"]: r for r in results}
    verified = []
    states = []
    for call in calls:
        status, text, reason = validate_tool_result(call, by_id[call["id"]], query)
        log["checks"].append({"tool": call.get("name"), "status": status, "reason": reason})
        states.append(status)
        if status == "FAIL":
            log["status"] = "FAIL"
            return SAFE_FALLBACK, log
        verified.append(text)
    canonical = "\n\n".join(verified)
    log["warning_required"] = WARNING in canonical
    log["draft_warning_present"] = WARNING in draft if isinstance(draft, str) and log["warning_required"] else None
    # Не намагаємося доводити семантичну еквівалентність довільного переказу.
    if draft != canonical:
        if MAX_CORRECTIONS < 1 or not canonical.strip():
            log["status"] = "FAIL"
            return SAFE_FALLBACK, log
        log["corrections"] = 1
        draft = canonical
    log["warning_present"] = WARNING in draft if log["warning_required"] else None
    log["status"] = "INSUFFICIENT_DATA" if "INSUFFICIENT_DATA" in states else "PASS"
    return draft, log


SYSTEM_PROMPT = """
Ти — кулінарний AI-асистент OscarChef.
Відповідай українською.

ПОШУК РЕЦЕПТІВ

- Якщо користувач просить знайти рецепт або
  запропонувати страву, викликай recipe_search.

- Розпізнавай намір знайти страву, навіть якщо
  користувач лише описує бажану страву.

- Передавай усі обов'язкові інгредієнти
  списком required_ingredients. Для нового запиту не перенось інгредієнти
  або тип прийому їжі з попередніх завдань. Успадковуй їх лише при явному уточненні.

- Передавай meal_type лише тоді, коли тип
  прийому їжі зазначений користувачем.

- Враховуй gluten_free та dairy_free з поточного запиту і явно заявлених
  обмежень сесії. Одноразове «без молочного» не є постійним обмеженням.
  Якщо новий запит суперечить заявленому обмеженню, уточни, чи це тимчасова
  або постійна зміна. Не скасовуй обмеження мовчки.

- Оригінальний пошуковий текст інструмент
  отримує автоматично.

- Конкретні інгредієнти не є обов'язковими
  для пошуку страви.

УТОЧНЕННЯ ДАНИХ

- Якщо відомих параметрів достатньо для роботи
  інструмента, викликай його без додаткових
  запитань.

- Відсутність необов'язкових уподобань
  не є причиною відкладати пошук.

- Став уточнювальні запитання лише тоді,
  коли відсутні необхідні дані або існує
  невирішена суперечність.

ВИКОРИСТАННЯ ІНСТРУМЕНТІВ

- Для кулінарних конвертацій використовуй
  unit_converter.

- Для пошуку замінників використовуй
  substitution_finder.

- Не вигадуй рецепти, інгредієнти, пропорції,
  числа, джерела, параметри та результати
  перевірок.

- Передавай числові результати інструментів
  без змін.

- Не додавай числові співвідношення,
  яких інструмент явно не повернув.

- Обов'язково передавай користувачу застереження,
  отримані від інструментів.

- Якщо інструмент не дав результату,
  повідом про це. Не підміняй його результат
  власними знаннями.

КОНТЕКСТ І ПАМ'ЯТЬ

- Враховуй інформацію з попередніх повідомлень
  поточної сесії.

- Не вигадуй учасників сім'ї.

- Не стверджуй, що пам'ять постійна:
  контекст зберігається лише в межах сесії.

БЕЗПЕКА ТА ОБМЕЖЕННЯ

- Не гарантуй безпечність рецептів при алергії,
  целіакії чи дитячому харчуванні:
  поточна база навчальна.

- Якщо склад або харчове обмеження неможливо
  перевірити, повідом про це.

- За межами кулінарії пояснюй межі своєї ролі.
  Не вигадуй ціни.
"""
agent = create_agent(model=chat_model, tools=tools, system_prompt=SYSTEM_PROMPT) if RUN_LIVE else None

# v8.1: deterministic fallback for an unambiguous meal request after an explicit diet declaration.
def missed_meal_search_args(texts, calls, results):
    """Return arguments only for the narrow regression case; otherwise leave the agent alone."""
    if calls or results or len(texts) < 2 or not all(isinstance(t, str) for t in texts):
        return None
    q = texts[-1].strip().lower()
    match = re.fullmatch(r"знайди\s+(?:мені\s+)?рецепт\s+на\s+(сніданок|обід|вечерю|вечеря)[.!]?", q)
    if not match:
        return None
    # Only a directly preceding explicit session declaration is supported by this guard.
    previous = texts[-2].strip().lower().replace("’", "'")
    if not re.fullmatch(r"(?:запам'ятай,?\s+що\s+)?я\s+не\s+(?:їм|вживаю)\s+(?:глютен|молочні\s+продукти|молоко)[.!]?", previous):
        return None
    # Do not bypass clarification when safety-sensitive or unresolved conflicts appear in history.
    if any(re.search(r"\b(?:алергі\w*|целіак\w*|немовл\w*|дитин\w*|дитяч\w*|не\s+переношу)\b", t.lower()) for t in texts):
        return None
    if any(resolve_search_context(texts[:i], {})[1]["conflicts"] for i in range(2, len(texts) + 1)):
        return None
    proposed = {"meal_type": normalize(match.group(1))}
    effective, decision = resolve_search_context(texts, proposed)
    if decision["conflicts"] or not any(decision["session_diet"].values()):
        return None
    return proposed


def apply_tool_invocation_guard(texts, calls, results):
    """Execute the existing local search path once; record its origin, never fake an LLM tool call."""
    proposed = missed_meal_search_args(texts, calls, results)
    if proposed is None:
        return None
    from uuid import uuid4
    effective, decision = resolve_search_context(texts, proposed)
    call_id = "guard_" + uuid4().hex
    content = search_from_user_message(texts[-1], **effective)
    call = {"name": "recipe_search", "args": proposed, "id": call_id,
            "type": "programmatic_call", "origin": "tool_invocation_guard"}
    result = {"name": "recipe_search", "content": content, "tool_call_id": call_id,
              "status": "success", "origin": "tool_invocation_guard"}
    return call, result


def invoke_with_log(messages):
    start = time.perf_counter()
    before = len(messages)
    embedding_before = len(embedding_usage)
    result = agent.invoke({"messages": messages}, config={"recursion_limit": 12})
    new_messages = result["messages"][before:]
    calls = [call for m in new_messages for call in (getattr(m, "tool_calls", None) or [])]
    tool_results = [{"name": getattr(m, "name", None), "content": m.content,
                     "tool_call_id": getattr(m, "tool_call_id", None), "status": getattr(m, "status", None)}
                    for m in new_messages if getattr(m, "type", "") == "tool"]
    agent_tool_calls = list(calls)
    fallback = apply_tool_invocation_guard(user_texts(messages), calls, tool_results)
    if fallback is not None:
        call, tool_result = fallback
        calls.append(call)
        tool_results.append(tool_result)
    usage = [m.usage_metadata for m in new_messages if getattr(m, "usage_metadata", None)]
    log = {"tool_calls": calls, "tool_results": tool_results,
           "agent_tool_calls": agent_tool_calls,
           "invocation_guard": {"applied": fallback is not None,
                                "reason": "missing_recipe_search_after_diet_declaration" if fallback else None,
                                "extra_llm_calls": 0},
           "input_tokens": sum(u.get("input_tokens", 0) for u in usage) if usage else None,
           "output_tokens": sum(u.get("output_tokens", 0) for u in usage) if usage else None,
           "embedding_tokens": sum(embedding_usage[embedding_before:]),
           "latency_s": round(time.perf_counter() - start, 3)}
    raw_answer = result["messages"][-1].content
    query = next((m.get("content", "") if isinstance(m, dict) else m.content
                  for m in reversed(messages)
                  if (isinstance(m, dict) and m.get("role") == "user")
                  or getattr(m, "type", None) == "human"), "")
    # Validation checks the arguments actually applied by the adapter, not stale proposals.
    effective_calls = []
    context_resolutions = []
    for call in calls:
        if call.get("name") == "recipe_search":
            effective, decision = resolve_search_context(user_texts(messages), call["args"])
            effective_calls.append({**call, "args": effective})
            context_resolutions.append({"tool_call_id": call["id"], "proposed_args": call["args"],
                                        "effective_args": effective, **decision})
        else:
            effective_calls.append(call)
    log["context_resolutions"] = context_resolutions
    answer, validation = validate_response(raw_answer, effective_calls, tool_results, query)
    final_messages = list(result["messages"])
    if answer != raw_answer:
        final_messages[-1] = final_messages[-1].model_copy(update={"content": answer})
    log["raw_answer"] = raw_answer
    log["validation"] = validation
    log["latency_s"] = round(time.perf_counter() - start, 3)
    return final_messages, log

# 7.1. Оцінювання вартості API (за прийнятими в v3 тарифами)
INPUT_PRICE = 0.15
OUTPUT_PRICE = 0.60
EMBEDDING_PRICE = 0.02

def calculate_cost(row):
    fields = ("input_tokens", "output_tokens", "embedding_tokens")
    if any(row.get(k) is None for k in fields):
        return None
    return (row["input_tokens"] * INPUT_PRICE
            + row["output_tokens"] * OUTPUT_PRICE
            + row["embedding_tokens"] * EMBEDDING_PRICE) / 1_000_000

def summarize_cost(rows):
    measured = [r for r in rows if calculate_cost(r) is not None]
    count = len(measured)
    total = sum(calculate_cost(r) for r in measured)
    return {
        "attempted": len(rows), "measured": count,
        "input_tokens": sum(r["input_tokens"] for r in measured),
        "output_tokens": sum(r["output_tokens"] for r in measured),
        "embedding_tokens": sum(r["embedding_tokens"] for r in measured),
        "total_usd": total if count else None,
        "average_usd": total / count if count else None,
        "average_latency_s": sum(r["latency_s"] for r in measured) / count if count else None
    }


# Серіалізуємо виклики: v6 зберігає лічильники embeddings у процесі.
# Історія повідомлень передається окремо для кожної сесії Streamlit.
INVOKE_LOCK = RLock()
