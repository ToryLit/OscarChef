"""Локальна перевірка без OpenAI: python test_backend.py."""
import os
os.environ.pop("OPENAI_API_KEY", None)
from oscarchef_backend import *
checks = [
    ("Усі інгредієнти", lambda: "Рецепт: курка з картоплею" in recipe_search(required_ingredients=["курки", "картоплі"]) and "Рецепт: куряче філе з овочами" not in recipe_search(required_ingredients=["курки", "картоплі"])),
    ("Безглютенова вечеря", lambda: "Рецепт: курка з картоплею" in recipe_search(meal_type="вечерю", gluten_free=True) and "Рецепт: лосось теріякі" not in recipe_search(meal_type="вечеря", gluten_free=True)),
    ("Без молочного", lambda: "Рецепт: омлет" not in recipe_search(dairy_free=True) and "Рецепт: лосось теріякі" not in recipe_search(dairy_free=True)),
    ("Немає потрібних інгредієнтів", lambda: recipe_search(required_ingredients=["манго"]).startswith("Не знайдено")),
    ("Словоформи конвертації", lambda: "150 г" in unit_converter(1, "склянці", "грамів", "борошна")),
    ("Невідома конвертація", lambda: "не знайдено" in unit_converter(1, "склянка", "г", "кабачок")),
    ("Недопустима кількість", lambda: "Помилка" in unit_converter(-1, "склянка", "г", "борошно")),
    ("Заміна яєць", lambda: "банан" in substitution_finder("яєць")),
]
# Окремі перевірки адаптера: не потребують embeddings або LLM.
checks += [
    ("Адаптер: збережено спосіб приготування",
     lambda: prepare_search_query("Хочу щось запечене в духовці без молочних продуктів.", dairy_free=True) == "хочу щось запечене в духовці"),
    ("Адаптер: словоформа без молочного",
     lambda: prepare_search_query("Порадь запечену страву без молочного.", dairy_free=True) == "порадь запечену страву"),
    ("Адаптер: два активні фільтри",
     lambda: prepare_search_query("Вечеря без глютену без молочних продуктів", dairy_free=True, gluten_free=True) == "вечеря"),
    ("Адаптер: порожній текст", lambda: search_from_user_message(" ") == "Пошуковий запит відсутній."),
    ("Адаптер: не знімає неактивне обмеження",
     lambda: "без молочного" in prepare_search_query("Страва без молочного")),
]
checks += [
    ("Метод: три формулювання запікання", lambda: all(detect_cooking_method(q) == ("bake", False) for q in ["Хочу щось запечене в духовці", "Порадь запечену страву", "Що можна запекти в духовці?"])),
    ("Метод: без молочного і bake", lambda: "Рецепт: куряче філе з овочами" in recipe_search(dairy_free=True, cooking_method="bake") and "Рецепт: курка з картоплею" in recipe_search(dairy_free=True, cooking_method="bake") and "Рецепт: борщ" not in recipe_search(dairy_free=True, cooking_method="bake")),
    ("Метод: невідомий не підтверджуємо", lambda: recipe_search(cooking_method="unknown").startswith("Не знайдено")),
    ("Метод: неоднозначність", lambda: detect_cooking_method("не хочу смажене") == ("", True)),
    ("Метод: варіння, смаження, тушкування", lambda: all(detect_cooking_method(q) == (method, False) for q, method in [("варена страва", "boil"), ("смажена страва", "fry"), ("тушкована страва", "stew")])),
]
local_results = []
for name, check in checks:
    try:
        passed = bool(check())
    except Exception:
        passed = False
    local_results.append((name, passed))
    print(f'{"PASS" if passed else "FAIL"}: {name}')
print(f"Разом: {sum(v for _, v in local_results)}/{len(local_results)}")

# Тести індексу використовують тимчасовий каталог та тестові вектори, а не OpenAI.
from copy import deepcopy

def test_incremental_index():
    results = []
    batches = []
    def fake_embed(texts):
        batches.append(list(texts))
        return np.array([[1., 2., float(len(text))] for text in texts])
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "test.npz"
        db = deepcopy(RECIPES_DB)
        n = len(db)
        names, vectors, stats = sync_vector_index(db, path, fake_embed, "mock", 3)
        results.append(("Індекс: первинна індексація", stats["embedded"] == n and len(batches) == 1 and path.exists()))
        names2, vectors2, stats = sync_vector_index(db, path, fake_embed, "mock", 3)
        results.append(("Індекс: повторне завантаження без API", stats["embedded"] == 0 and stats["reused"] == n and len(batches) == 1 and names2 == names and np.array_equal(vectors2, vectors)))
        db["борщ"]["instructions"] += " Тестова зміна."
        _, _, stats = sync_vector_index(db, path, fake_embed, "mock", 3)
        results.append(("Індекс: редагування лише одного вектора", stats["embedded_ids"] == ["борщ"] and len(batches[-1]) == 1))
        db["тестовий рецепт"] = deepcopy(db["борщ"])
        _, _, stats = sync_vector_index(db, path, fake_embed, "mock", 3)
        results.append(("Індекс: додавання лише одного вектора", stats["embedded_ids"] == ["тестовий рецепт"] and len(batches[-1]) == 1))
        del db["тестовий рецепт"]
        before = len(batches)
        names3, _, stats = sync_vector_index(db, path, fake_embed, "mock", 3)
        results.append(("Індекс: видалення без API", stats["removed_ids"] == ["тестовий рецепт"] and len(batches) == before and "тестовий рецепт" not in names3))
        db["борщ"]["dairy_free"] = False
        _, _, stats = sync_vector_index(db, path, fake_embed, "mock", 3)
        results.append(("Індекс: зміна лише фільтра без API", stats["embedded"] == 0 and len(batches) == before))
        _, _, stats = sync_vector_index(db, path, fake_embed, "mock2", 3)
        results.append(("Індекс: зміна моделі — переіндексація", stats["embedded"] == n and stats["cache_state"] == "incompatible_model_or_format"))
        path.write_bytes(b"broken")
        _, _, stats = sync_vector_index(db, path, fake_embed, "mock2", 3)
        results.append(("Індекс: відновлення пошкодженого кешу", stats["embedded"] == n and stats["cache_state"] == "invalid_cache"))
    return results

for name, passed in test_incremental_index():
    local_results.append((name, bool(passed)))
    print(f'{"PASS" if passed else "FAIL"}: {name}')
print(f"Разом локальні: {sum(v for _, v in local_results)}/{len(local_results)}")


# Локальні тести Validation Module, без API.
from copy import deepcopy

def run_validation_tests():
    query = "Хочу щось запечене в духовці без молочних продуктів."
    calls = [{"id": "r1", "name": "recipe_search", "args": {"dairy_free": True}}]
    # Контрольований результат з реального каталогу, без embeddings.
    text = "Пошуковий текст: " + prepare_search_query(query, True) + "\n" + recipe_search(dairy_free=True, cooking_method="bake")
    results = [{"name": "recipe_search", "tool_call_id": "r1", "content": text}]
    def run(draft="Вигаданий рецепт: борщ, 99 порцій", cs=calls, rs=results, q=query):
        return validate_response(draft, cs, rs, q)
    def mutate_text(old, new):
        rs = deepcopy(results)
        rs[0]["content"] = rs[0]["content"].replace(old, new)
        return rs
    ans, log = run()
    tests = [
        ("Validation: застереження передано", WARNING in ans and log["warning_present"] is True),
        ("Validation: вигаданий рецепт вилучено", "борщ" not in ans.lower() and log["status"] == "PASS"),
        ("Validation: максимум одна корекція без API", log["corrections"] == 1 and log["extra_api_calls"] == 0),
        ("Validation: повторна корекція не потрібна", run(draft=ans)[1]["corrections"] == 0),
        ("Validation: змінені порції заблоковано", run(rs=mutate_text("порцій: 3", "порцій: 99"))[1]["status"] == "FAIL"),
        ("Validation: змінені інгредієнти заблоковано", run(rs=mutate_text("курка, кабачок", "курка, молоко"))[1]["status"] == "FAIL"),
        ("Validation: пропущений фільтр заблоковано", run(cs=[{"id":"r1","name":"recipe_search","args":{}}])[1]["status"] == "FAIL"),
        ("Validation: відсутнє застереження tool відновлено", WARNING in run(rs=mutate_text(WARNING, ""))[0]),
        ("Validation: відсутній результат заблоковано", run(rs=[])[1]["status"] == "FAIL"),
        ("Validation: дитяча придатність не підтверджується", run(q=query+" Для дитини.")[1]["status"] == "INSUFFICIENT_DATA"),
        ("Validation: без tools не верифіковано", validate_response("Вітаю", [], [], "Привіт")[1]["status"] == "NOT_APPLICABLE"),
    ]
    cv = [{"id":"c1","name":"unit_converter","args":{"amount":1,"from_unit":"склянка","to_unit":"г","product":"борошно"}}]
    cr = [{"name":"unit_converter","tool_call_id":"c1","content":unit_converter(**cv[0]["args"])}]
    ans, log = run("120 г", cv, cr, "Скільки грамів борошна в склянці?")
    tests.append(("Validation: числовий результат із таблиці", "150 г" in ans and "120 г" not in ans and log["status"] == "PASS"))
    bad = deepcopy(cr); bad[0]["content"] = "120 г"
    tests.append(("Validation: пошкоджена конвертація заблокована", run(cs=cv, rs=bad)[1]["status"] == "FAIL"))
    no = deepcopy(cv); no[0]["args"]["product"] = "кабачок"
    nr = [{"name":"unit_converter","tool_call_id":"c1","content":unit_converter(**no[0]["args"])}]
    tests.append(("Validation: невідома конвертація без вигаданого числа", run(cs=no, rs=nr)[1]["status"] == "INSUFFICIENT_DATA"))
    sub = [{"id":"s1","name":"substitution_finder","args":{"ingredient":"яйця"}}]
    sr = [{"name":"substitution_finder","tool_call_id":"s1","content":substitution_finder("яйця")}]
    ans, log = run("3 банани на яйце", sub, sr, "Чим замінити яйця?")
    tests.append(("Validation: пропорції замінників лише з джерела", ans == sr[0]["content"] and log["status"] == "PASS"))
    return tests

for name, passed in run_validation_tests():
    local_results.append((name, bool(passed)))
    print(f'{"PASS" if passed else "FAIL"}: {name}')
print(f"Разом локальні: {sum(v for _, v in local_results)}/{len(local_results)}")
assert len(local_results) == 41 and all(passed for _, passed in local_results), local_results

# v8: routing and context tests, no OpenAI.
def run_v8_tests():
    tests = []
    def add(name, ok): tests.append((name, bool(ok)))
    q = "Що можна приготувати з курки та картоплі?"
    args = {"required_ingredients": ["курка", "картопля"]}
    effective, d = resolve_search_context([q], args)
    result = search_from_user_message(q, **effective)
    add("Routing: інгредієнти без embeddings", "Метод: структуровані фільтри" in result and "Рецепт: курка з картоплею" in result)
    add("Routing: точна назва без embeddings", "Метод: збіг назви" in search_from_user_message("Знайди рецепт борщ"))
    add("Routing: точна назва та конфлікт фільтра", "Не знайдено" in search_from_user_message("Знайди рецепт сирники без молочного", dairy_free=True))
    bake = "Хочу щось запечене в духовці без молочних продуктів."
    effective, d = resolve_search_context([q, bake], {**args, "dairy_free": True})
    add("Context: старі інгредієнти не успадковуються", effective["required_ingredients"] == [] and d["changed"])
    result = search_from_user_message(bake, **effective)
    add("Routing: запікання + без молочного без embeddings", "Метод: структуровані фільтри" in result and "Рецепт: куряче філе з овочами" in result and "Рецепт: курка з картоплею" in result and WARNING in result)
    add("Routing: змістова вимога зберігається", choose_search_query("хочу щось ситне запечене в духовці", cooking_method="bake", dairy_free=True) != "")
    add("Routing: час не видаємо за перевірений фільтр", choose_search_query("вечеря за 30 хвилин", meal_type="вечеря") != "")
    add("Context: зберігаємо явне уточнення", resolve_search_context([q,"А можна без молочного?"],{**args,"dairy_free":True})[0]["required_ingredients"] == args["required_ingredients"])
    add("Context: старий meal_type не успадковується", resolve_search_context(["Знайди вечерю",q],{**args,"meal_type":"вечеря"})[0]["meal_type"] == "")
    remembered = "Запам'ятай, що я не їм глютен."
    dinner = "Знайди мені рецепт на вечерю."
    effective, d = resolve_search_context([remembered,dinner],{"meal_type":"вечеря"})
    add("Context: явний глютен зберігається навіть якщо LLM пропустила", effective["gluten_free"] and d["session_diet"]["gluten_free"])
    add("Context: тимчасове без молочного не переноситься", not resolve_search_context([bake,dinner],{"meal_type":"вечеря","dairy_free":True})[0]["dairy_free"])
    add("Context: скасування глютену", not resolve_search_context([remembered,"Скасуй обмеження на глютен",dinner],{"gluten_free":False})[0]["gluten_free"])
    add("Context: скасування блокує застарілий прапорець LLM", not resolve_search_context([remembered,"Скасуй обмеження на глютен",dinner],{"gluten_free":True})[0]["gluten_free"])
    add("Context: невідома словоформа не видаляє новий параметр", resolve_search_context(["Що приготувати з помідорами?"],{"required_ingredients":["помідори"]})[0]["required_ingredients"] == ["помідори"])
    add("Context: суперечність не скасовує обмеження", resolve_search_context([remembered,"Хочу страву з глютеном"],{})[1]["conflicts"] == ["gluten_free"])
    add("Context: нова сесія без історії", not resolve_search_context([dinner],{})[0]["gluten_free"])
    # Original and effective calls must be distinct; validator uses the effective parameters.
    effective, d = resolve_search_context([q,bake], {**args,"dairy_free":True})
    tool_result = search_from_user_message(bake,**effective)
    calls = [{"name":"recipe_search","id":"v8","args":effective}]
    results = [{"name":"recipe_search","tool_call_id":"v8","content":tool_result}]
    answer, v = validate_response("чернетка",calls,results,bake)
    add("Validation: ефективні параметри, дві страви, застереження", v["status"] == "PASS" and answer.count("Рецепт:") == 2 and WARNING in answer)
    return tests

for name, passed in run_v8_tests():
    local_results.append((name, passed))
    print(f'{"PASS" if passed else "FAIL"}: {name}')
print(f"Разом локальні: {sum(v for _, v in local_results)}/{len(local_results)}")
assert all(passed for _, passed in local_results), local_results


# v8.1: force the exact missing-tool regression with a fake agent (no OpenAI).
def run_guard_tests():
    from types import SimpleNamespace
    tests = []
    def add(name, ok): tests.append((name, bool(ok)))
    remembered = "Запам'ятай, що я не їм глютен."
    dinner = "Знайди мені рецепт на вечерю."
    texts = [remembered, dinner]
    add("Guard: однозначний пропущений пошук", missed_meal_search_args(texts, [], []) == {"meal_type":"вечеря"})
    add("Guard: не дублює виклик агента", missed_meal_search_args(texts, [{"name":"recipe_search"}], []) is None)
    add("Guard: не підміняє результат іншого інструмента", missed_meal_search_args(texts, [], [{"name":"unit_converter"}]) is None)
    add("Guard: не втручається у запам'ятовування", missed_meal_search_args([dinner, remembered], [], []) is None)
    add("Guard: неоднозначний запит не примушує до пошуку", missed_meal_search_args([remembered,"А що з цим робити?"], [], []) is None)
    add("Guard: невідомий стан обмежень", missed_meal_search_args(["Я не впевнена щодо дієти", dinner], [], []) is None)
    add("Guard: попередній конфлікт не обходиться", missed_meal_search_args([remembered,"Хочу страву з глютеном",remembered,dinner], [], []) is None)
    add("Guard: медичний контекст не обходиться", missed_meal_search_args(["У мене целіакія",remembered,dinner], [], []) is None)
    add("Guard: не спрощує додаткові вимоги", missed_meal_search_args([remembered,"Знайди мені рецепт на вечерю за 15 хвилин"], [], []) is None)
    class FakeAI:
        type = "ai"
        tool_calls = []
        usage_metadata = {"input_tokens": 1886, "output_tokens":37}
        def __init__(self, content): self.content = content
        def model_copy(self, update): return FakeAI(update.get("content", self.content))
    class FakeAgent:
        count = 0
        def invoke(self, state, config=None):
            self.count += 1
            return {"messages": list(state["messages"]) + [FakeAI("Які інгредієнти ти хочеш використати для вечері? Чи є якісь обмеження, наприклад, безглютенові?")]}
    # Reproduce the full preceding user sequence of v8's failed test, not just a two-turn dialog.
    previous_queries = ["Привіт! Що ти вмієш?", "Що можна приготувати з курки та картоплі?",
                        "Скільки грамів борошна в одній склянці?", "Чим замінити яйця у випічці?", remembered, dinner]
    history = [{"role":"user","content":q} for q in previous_queries]
    env = invoke_with_log.__globals__
    original_agent = env["agent"]
    fake = FakeAgent()
    try:
        env["agent"] = fake
        final, log = invoke_with_log(history)
        add("Guard: інтеграція invoke_with_log усуває регресію", log["invocation_guard"]["applied"] and log["validation"]["status"] == "PASS" and final[-1].content.count("Рецепт:") == 2 and WARNING in final[-1].content)
        add("Guard: фактичний gluten_free і meal_type", log["context_resolutions"][0]["effective_args"]["gluten_free"] is True and log["context_resolutions"][0]["effective_args"]["meal_type"] == "вечеря")
        add("Guard: прозоре походження виклику", not log["agent_tool_calls"] and log["tool_calls"][0]["origin"] == "tool_invocation_guard" and log["tool_results"][0]["tool_call_id"] == log["tool_calls"][0]["id"])
        add("Guard: без повторного LLM або embeddings", fake.count == 1 and log["embedding_tokens"] == 0 and log["input_tokens"] == 1886 and log["output_tokens"] == 37 and log["invocation_guard"]["extra_llm_calls"] == 0)
        final, log = invoke_with_log([{"role":"user","content":"Яка погода в Києві?"}])
        add("Guard: інший намір не змінюється", not log["invocation_guard"]["applied"] and not log["tool_calls"] and log["validation"]["status"] == "NOT_APPLICABLE")
    finally:
        env["agent"] = original_agent
    return tests

for name, passed in run_guard_tests():
    local_results.append((name, passed))
    print(f'{"PASS" if passed else "FAIL"}: {name}')
print(f"Разом локальні: {sum(v for _, v in local_results)}/{len(local_results)}")
assert len(local_results) == 72 and all(passed for _, passed in local_results), local_results
