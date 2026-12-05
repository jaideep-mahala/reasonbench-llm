import random, json
random.seed(42)

WORDS = """jump joy jungle jacket judge journey jelly project major enjoy jazz juice reject
rural carry mirror parrot river forest strawberry brother surprise terribleorange garden
market morning warrior rabbit around bright street travel heavy purple friend window
yellow silver green clever summer winter planet doctor teacher computer paper train
cherry robot ocean bridge candle pencil basket flower thunder mountain village kitchen
carpet rocket history simple banana monkey puzzle laptop camera pillow dragon turtle
blanket whisper journal pirate library energy ladder sunrise harvest circle record""".split()
random.shuffle(WORDS)
cut = int(len(WORDS) * 0.8)
TRAIN_W, TEST_W = WORDS[:cut], WORDS[cut:]   # test uses unseen words

def make(words, n):
    rows = []
    for _ in range(n):
        s = " ".join(random.choices(words, k=random.randint(4, 9)))
        letter = random.choice(["r"] * 4 + ["j"] * 3 + list("aeilnostm"))
        q = f"How many times does the letter '{letter}' appear in this sentence: \"{s}\"? Answer with only the number."
        rows.append({"q": q, "a": str(s.count(letter))})
    return rows

json.dump(make(TRAIN_W, 2000), open("train.json", "w"))
json.dump(make(TEST_W, 200), open("test.json", "w"))
print("done")
