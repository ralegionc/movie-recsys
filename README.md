# Five film recommenders, judged by the same rules

"Because you watched..." Every site does it. This project builds five recommenders and compares them.

**The surprise: textbook matrix factorisation loses to simply recommending whatever is popular.** That result is the point of the project, and the only reason I could see it is that the comparison was set up properly first.

## Why most comparisons aren't comparisons

Each model is usually tested against its own set of candidates, so the numbers can't go in one table. Here, every model ranks **the same films for the same people**.

The rules, decided once:

- **Split by time, not at random.** Each person's most recent film they liked is the question, the one before is for tuning. Predicting someone's past from their future is cheating, and every real recommender predicts forwards.
- **A rating of 4 or more counts as "liked".**
- **Each hidden film is hidden among 100 films the person never saw.** The model has to rank the real one first.

## The five, and the floor

| Model | Score (NDCG@10) |
|---|---|
| Recommend whatever is popular | 0.0517 |
| SVD, classic matrix factorisation | 0.0469 |
| NMF, a cousin of it | 0.0519 |
| By content: genres and tags | 0.0931 |
| Two-tower neural network | **0.2361** |

**Read the top of that table before the bottom.** The popularity line is there as a floor. It's the check that stops a project from reporting a real-looking number for a model that learned nothing you couldn't get with "sort by number of ratings".

The score, **NDCG@10**, asks whether the right film is in the top ten and how near the top it is.

## How the winner works

The **two-tower** model has two halves. One turns a person into a list of numbers, the other does the same for a film. They're trained so that a person and a film they liked end up close together. Recommending is then just looking for the nearest films.

Its film half also reads genres, tags and the year. That matters for the **cold start**: a film nobody has rated yet still gets a position from its description alone. For a brand new *person*, the service falls back to the content model.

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
- **The absolute numbers are inflated** by the 100 candidates. Ranking against the whole catalogue gives lower, and more comparable, values. The order within the table is trustworthy because everyone faced the same candidates.
- **Treating 4 stars as "liked"** throws information away.

## Finding your way around the code

| File | What it does |
|---|---|
| `src/data/prepare.py` | Downloads and splits by time |
| `src/models/cf.py` | The two classic models |
| `src/models/content.py` | Genres and tags |
| `src/models/two_tower.py` | The neural network |
| `src/eval/runner.py` | One candidate set for everybody |
| `src/benchmark.py` | The table and the floor check |

Start with `eval/runner.py`, because the rules are the part that makes the rest mean anything.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) explains both training losses and the serving setup.
