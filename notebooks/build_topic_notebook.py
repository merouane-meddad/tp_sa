
"""Generate the Task 1 topic analysis notebook."""

from pathlib import Path
import nbformat as nbf


HERE = Path(__file__).resolve().parent

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


# ==================================================
# 1. Load scientific interpretations
# ==================================================

sections = {}

content = (
    HERE / "topic_interpretations.md"
).read_text(encoding="utf-8")

for chunk in content.split("## ")[1:]:

    key, text = chunk.split("\n", 1)

    sections[key.strip()] = text.strip()


# ==================================================
# 2. Introduction
# ==================================================

cells = [

    md(
        "# Topic-Based Sentiment Analysis\n\n"
        "## Task 1 — Extension\n\n"
        "**Research question:** Does topic discovery "
        "enrich our understanding of tweet polarity?\n\n"
        "LDA is an unsupervised topic modeling method. "
        "Polarity annotations are used only after "
        "topic discovery."
    ),

    md("## 1. Environment and imports"),

    code("""
from pathlib import Path
import sys
import pandas as pd

from IPython.display import display, Image

root = next(
    p for p in (
        Path.cwd().resolve(),
        *Path.cwd().resolve().parents
    )
    if (p / 'src' / 'tweet_sentiment').is_dir()
)

sys.path.insert(0, str(root / 'src'))

from tweet_sentiment.config import TABLES, FIGURES

from tweet_sentiment.topic_modeling import (
    TOPIC_STOP_WORDS_V1,
    TOPIC_STOP_WORDS_V2,
)

pd.set_option('display.max_colwidth', 160)

print('Additional V2 stop words:')

print(sorted(
    TOPIC_STOP_WORDS_V2 - TOPIC_STOP_WORDS_V1
))
"""),

    md(
        "## 2. Methodology\n\n"
        + sections["methodology"]
    ),

]


# ==================================================
# 3. LDA V1 and LDA V2 results
# ==================================================

for version in ("v1", "v2"):

    prefix = f"task1_topics_{version}"

    cells.extend([

        md(
            f"## Experiment — LDA {version.upper()}\n\n"
            "Inspect the keywords, polarity distribution "
            "and representative tweets before naming "
            "the discovered topics."
        ),

        md("### Topic keywords"),

        code(f"""
prefix = {prefix!r}

topics = pd.read_csv(
    TABLES / f'{{prefix}}_keywords.csv'
)

display(topics)
"""),

        md("### Sentiment distribution by topic"),

        code("""
stats = pd.read_csv(
    TABLES / f'{prefix}_sentiments.csv'
)

display(stats)
"""),

        code("""
display(
    Image(
        filename=str(
            FIGURES / f'{prefix}_sentiments.png'
        )
    )
)
"""),

        md("### Topic distribution"),

        code("""
display(
    Image(
        filename=str(
            FIGURES / f'{prefix}_distribution.png'
        )
    )
)
"""),

        md("### Representative tweets"),

        code("""
examples = pd.read_csv(
    TABLES / f'{prefix}_examples.csv'
)

display(
    examples
    .groupby('topic_id')
    .head(3)[
        [
            'topic_id',
            'polarity',
            'text',
            'topic_score',
        ]
    ]
)
"""),

        md("### Sentiment analysis observations"),

        code("""
for label in ('negative', 'neutral', 'positive'):

    row = stats.loc[stats[label].idxmax()]

    print(
        f'Highest {label} share: '
        f'topic {int(row.topic_id)} '
        f'({row[label]:.2f}%, '
        f'n={int(row.tweet_count)})'
    )
"""),

        md("### Topic quality diagnostics"),

        code("""
metrics = pd.read_csv(
    TABLES / f'{prefix}_metrics.csv'
)

display(metrics.T)
"""),

    ])


# ==================================================
# 4. Comparative evaluation
# ==================================================

cells.extend([

    md(
        "## Comparative evaluation — V1 vs V2\n\n"
        "We compare descriptive diagnostics to study "
        "the effect of Twitter-specific preprocessing."
    ),

    code("""
comparison = pd.read_csv(
    TABLES / 'task1_topics_comparison.csv'
).set_index('version')

display(comparison.T)
"""),

    code("""
display(
    Image(
        filename=str(
            FIGURES / 'task1_topics_comparison.png'
        )
    )
)
"""),

    code("""
delta = 100 * (
    comparison.loc['v2', 'topic_diversity']
    - comparison.loc['v1', 'topic_diversity']
)

print(
    f'Change in topic diversity: '
    f'{delta:+.2f} percentage points'
)
"""),

])


# ==================================================
# 5. Limitations and conclusion
# ==================================================

cells.extend([

    md(
        "## Limitations\n\n"
        + sections["limitations"]
    ),

    md(
        "## Conclusion\n\n"
        + sections["conclusion"]
    ),

])


# ==================================================
# 6. Save notebook
# ==================================================

notebook = nbf.v4.new_notebook(
    cells=cells,

    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
    },
)

output = HERE / "topic_analysis.ipynb"

nbf.write(notebook, output)

print(f"Notebook generated: {output}")
