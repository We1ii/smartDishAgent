import core


def _sample_recipes():
    return [
        {
            "name": "番茄炒蛋",
            "category": "家常菜",
            "taste": ["酸甜", "清淡"],
            "difficulty": "简单",
            "time": "15分钟",
            "servings": 2,
            "main_ingredients": [
                {"name": "番茄", "amount": "2个"},
                {"name": "鸡蛋", "amount": "3个"},
            ],
            "seasonings": [
                {"name": "盐", "amount": "适量"},
                {"name": "食用油", "amount": "2勺"},
            ],
            "steps": ["切番茄", "炒鸡蛋", "合炒"],
            "tags": ["快手"],
        },
        {
            "name": "青椒炒蛋",
            "category": "家常菜",
            "taste": ["咸鲜"],
            "difficulty": "简单",
            "time": "10分钟",
            "servings": 2,
            "main_ingredients": [
                {"name": "青椒", "amount": "2个"},
                {"name": "鸡蛋", "amount": "2个"},
            ],
            "seasonings": [
                {"name": "盐", "amount": "适量"},
            ],
            "steps": ["切青椒", "炒鸡蛋"],
            "tags": ["下饭"],
        },
        {
            "name": "麻婆豆腐",
            "category": "川菜",
            "taste": ["麻辣", "咸鲜"],
            "difficulty": "中等",
            "time": "20分钟",
            "servings": 2,
            "main_ingredients": [
                {"name": "豆腐", "amount": "1块"},
                {"name": "牛肉末", "amount": "100克"},
            ],
            "seasonings": [
                {"name": "豆瓣酱", "amount": "1.5勺"},
                {"name": "食用油", "amount": "1勺"},
            ],
            "steps": ["切豆腐", "炒肉末", "焖煮"],
            "tags": ["川菜"],
        },
    ]


def test_merge_amounts_various_units():
    assert core.merge_amounts(["2个", "1个"]) == "3个"
    assert core.merge_amounts(["1.5勺", "0.5勺"]) == "2勺"
    assert core.merge_amounts(["2个", "1个", "1根"]) == "3个、1根"
    assert core.merge_amounts(["适量", "适量"]) == "适量"
    assert core.merge_amounts(["", " 2个 ", None]) == "2个"
    assert core.merge_amounts([]) == ""


def test_find_matching_recipes_scoring_and_filters():
    recipes = _sample_recipes()

    # 命中两个食材的菜谱排在命中一个的前面
    res = core.find_matching_recipes(recipes, ingredients=["番茄", "鸡蛋"])
    assert [r["name"] for r in res] == ["番茄炒蛋", "青椒炒蛋"]

    # 口味与分类硬过滤
    spicy = core.find_matching_recipes(recipes, taste=["麻辣"], category="川菜", difficulty="中等")
    assert [r["name"] for r in spicy] == ["麻婆豆腐"]

    # 不满足难度硬过滤则淘汰
    assert core.find_matching_recipes(recipes, taste=["麻辣"], difficulty="简单") == []


def test_generate_shopping_list_merges_and_excludes_owned():
    recipes = _sample_recipes()
    selected = [recipes[0], recipes[1]]  # 番茄炒蛋 + 青椒炒蛋

    needed = core.generate_shopping_list(selected, owned_ingredients=["盐", "青椒"])
    assert "盐" not in needed
    assert "青椒" not in needed
    assert needed["鸡蛋"] == {"dishes": 2, "amount": "5个"}
    assert needed["番茄"] == {"dishes": 1, "amount": "2个"}
    assert needed["食用油"] == {"dishes": 1, "amount": "2勺"}
