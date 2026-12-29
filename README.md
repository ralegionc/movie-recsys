# Five film recommenders, judged by the same rules

"Because you watched..." Every site does it. This project builds five recommenders and compares them.

**The surprise: textbook matrix factorisation never beats simply recommending whatever is popular.** In the main test, it does no better than guessing. I could only see that because every model takes the same test.

## Why most comparisons aren't comparisons

Each model is usually tested against its own set of candidates, so the numbers can't go in one table. Here, every model ranks **the same films for the same people**.

The rules, decided once:

- **Split by time, not at random.** Each person's most recent film they liked is the question, the one before is for tuning. Predicting someone's past from their future is cheating, and every real recommender predicts forwards.
- **A rating of 4 or more counts as "liked".**
- **Each hidden film is mixed in with 100 others** that aren't among the person's training likes. The model has to rank the real one first.
- **Popular films are picked more often for those 100.** Otherwise a model could win just by spotting which film is famous. This makes the main test hard on purpose.

## The five, and the floor

| Model | Main test (NDCG@10) | Easier test: 100 films picked evenly |
|---|---|---|
| Guessing at random | 0.045 | 0.045 |
| Recommend whatever is popular | 0.0517 | 0.1553 |
| SVD, classic matrix factorisation | 0.0469 | 0.0967 |
| NMF, a cousin of it | 0.0519 | 0.0535 |
| By content: genres and year | 0.0931 | 0.0897 |
| Two-tower neural network | **0.2361** | **0.2184** |

**Read the top of that table before the bottom.** With only 565 people in the test, the first few scores can move by about 0.006 or 0.007 through luck alone. So in the main test, popularity, SVD and NMF can't be told apart from guessing, or from each other. In the easier test, popularity clearly beats both SVD and NMF. Only the content model and the two-tower network stand out in the main test.

Guessing and popularity are there as a floor. They stop a project from reporting a real-looking number for a model that learned nothing.

The score, **NDCG@10**, asks whether the right film is in the top ten and how near the top it is.

## How the winner works

The **two-tower** model has two halves. One turns a person into a list of numbers, the other does the same for a film. They're trained so that a person and a film they liked end up close together. Recommending is then just looking for the nearest films.

Its film half also reads genres and the year. That matters for the **cold start**: a film nobody has rated yet still gets a position from its description alone. For a brand new *person*, the service falls back to the content model.

## Try it yourself

```bash
git clone https://github.com/ralegionc/movie-recsys
cd movie-recsys
pip install -r requirements.txt
make pipeline
```

This downloads the MovieLens data, trains everything and prints the table. Then `make api` serves it, and you can ask for recommendations:

```bash
curl localhost:8000/recommend/3?k=10
```

## What it can't tell you

- **The dataset is small,** about 66,000 ratings. Matrix factorisation needs more to show what it can do, so the honest reading is that this data can't tell good from bad there, not that the method is bad.
- **The gap would narrow on a larger catalogue.**
- **The absolute numbers are inflated** by the 100 candidates. Ranking against the whole catalogue gives lower, and more comparable, values. Everyone faced the same candidates, so the models can be compared with each other.
- **It's one split and one training run,** so small differences mean nothing.
- **Treating 4 stars as "liked"** throws information away.

## Finding your way around the code

| File | What it does |
|---|---|
| `src/data/prepare.py` | Downloads and splits by time |
| `src/models/cf.py` | The two classic models |
| `src/models/content.py` | Genres and year |
| `src/models/two_tower.py` | The neural network |
| `src/eval/runner.py` | One candidate set for everybody |
| `src/benchmark.py` | The table and the floor check |

Start with `eval/runner.py`, because the rules are the part that makes the rest mean anything.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) explains both training losses and the serving setup.
