import json
import chat_store
import memory_store
import recipe_store


def test_recipe_store_validation_and_idempotent_upsert(tmp_path, monkeypatch):
    db_file = tmp_path / "recipes.db"
    monkeypatch.setattr(recipe_store, "DB_PATH", str(db_file))

    seed_path = tmp_path / "seed.json"
    payload = {
        "recipes": [
            {
                "id": 1,
                "name": "蒜蓉生菜",
                "category": "素菜",
                "taste": ["蒜香", "清淡"],
                "difficulty": "简单",
                "time": "10分钟",
                "servings": 2,
                "main_ingredients": ["生菜", {"name": "大蒜", "amount": "3瓣"}],
                "seasonings": [{"name": "蚝油", "amount": "1勺"}],
                "steps": ["焯水", "淋汁"],
                "tags": ["快手"],
            },
            {
                "id": 2,
                "name": "非法分类菜",
                "category": "火星菜",
                "taste": ["咸鲜"],
                "difficulty": "简单",
                "time": "5分钟",
                "main_ingredients": ["土豆"],
                "steps": ["炒"],
            },
            {
                "id": 3,
                "name": "缺步骤菜",
                "category": "家常菜",
                "taste": ["咸鲜"],
                "difficulty": "简单",
                "time": "5分钟",
                "main_ingredients": ["土豆"],
                "steps": [],
            },
        ],
        "ingredient_categories": {"蔬菜": ["生菜"], "调料": ["大蒜", "蚝油"]},
    }
    seed_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    s1 = recipe_store.import_file(str(seed_path))
    assert s1["imported"] == 1
    assert s1["updated"] == 0
    assert s1["failed"] == 2

    # 重复导入幂等：计入 updated，不重复插行
    s2 = recipe_store.import_file(str(seed_path))
    assert s2["imported"] == 0
    assert s2["updated"] == 1

    recipes, categories = recipe_store.load_all()
    assert len(recipes) == 1
    assert recipes[0]["main_ingredients"] == [
        {"name": "生菜", "amount": ""},
        {"name": "大蒜", "amount": "3瓣"},
    ]
    assert "生菜" in categories["蔬菜"]
    assert recipe_store.stats()["recipes"] == 1


def test_chat_store_roundtrip_and_sanitize(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_store, "DB_PATH", str(tmp_path / "chat.db"))

    assert chat_store.sanitize_sid("abc-123_XYZ!!") == "abc-123_XYZ"
    assert chat_store.sanitize_sid("!!!") is None

    sid = chat_store.new_session_id()
    chat_store.append_message(sid, "user", "你好")
    chat_store.append_message(sid, "assistant", "你好呀", caption="1轮")
    assert chat_store.count_messages(sid) == 2

    msgs = chat_store.load_messages(sid)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["caption"] == "1轮"

    chat_store.clear_session(sid)
    assert chat_store.count_messages(sid) == 0


def test_memory_store_dedup_delete_and_prompt_format(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_store, "DB_PATH", str(tmp_path / "memory.db"))

    assert memory_store.add_memory("不吃香菜") is True
    assert memory_store.add_memory("不吃香菜") is False  # 去重
    assert memory_store.add_memory("只有空气炸锅") is True
    assert memory_store.add_memory("喜欢微辣") is True

    prompt_txt = memory_store.format_for_prompt(max_items=2)
    assert "另有 1 条较早记忆略" in prompt_txt

    # 模糊匹配删除
    assert memory_store.delete_memory("香菜") is True
    assert memory_store.count() == 2
    assert memory_store.delete_memory("不存在的偏好") is False
