# Reconstruction resources

Start with the [reconstruction command](../../docs/benchmark.md#reconstruct-the-evaluation-suites). The Python code reads the pinned archives locally. The JavaScript helper invokes the SQL completion routine distributed in the [SQuALL release](https://github.com/tzshi/squall/tree/ee6dda91eacafd5ee800eb3fdc5d3a6575dc47e7/eval) without starting its web server. The source archive, parser and evaluator stay local.

## How semantic choices are recorded

The study selected particular replacements during benchmark construction. For replay we matched them to a stable set of abbreviations, terms and templates. A cell's selector records the chosen family and zero-based index. This is a retrospective encoding of the selected wording. It does not infer the intended meaning from an unseen table.

- `abbreviation` indexes the sorted output of [the abbreviation function](../../src/tqa_experiments/semantic_replay.py) on that cell.
- Other families index arrays in [semantic_rules.json](../config/semantic_rules.json). Plain strings are fixed alternatives. Slots insert local words, splitting on punctuation and camel-case boundaries. For example, `{0:title} {1:upper:1}{2:upper:1}` turns “example high school” into “Example HS”. A negative width takes the final characters of a word. The renderer accepts a fixed set of case operations and never executes a template as code.
- `short`, `convention`, `geographic` and `reword` cover initials, conventional short forms, codes and phrase transformations. `vocabulary` contains short alternatives. `public`, `attribute` and `compound` use curated names, facts and word forms. `phrase` contains 42 manually selected expressions and templates. Some alternatives are specific to the original context.
- The hash for each question and seed is calculated from the original ordered change records. The reconstruction command checks the reconstructed changes against those hashes. Generating candidate lists again could select different wording.

## Lexical sources and notices

| Family | Source |
| --- | --- |
| `wordnet` | [Princeton WordNet 3.0](https://wordnet.princeton.edu/license-and-commercial-use), copyright 2006 Princeton University. See the [full notice and disclaimer](WordNet-LICENSE.txt). The seven entries use synsets n09901143, n02958343, n08723006, n03925226, s01277426, n10020890 and n14198019 in array order. |
| `moby` | Grady Ward, [Moby Thesaurus II](https://www.gutenberg.org/ebooks/3202), public domain in the US. Ten terms were checked in either direction and cased for the study. |
| Geographic forms | Country and subdivision codes checked against [pycountry 24.6.1](https://pypi.org/project/pycountry/24.6.1/). Other conventions include [sports codes](https://www.olympedia.org/countries/SUI) and [colloquial names](https://www.collinsdictionary.com/dictionary/english/oz). |

Examples of public references used to check labels and attributes include [IATA](https://www.iata.org/en/publications/directories/code-search/?airline.search=CX), [Occidental College](https://www.oxy.edu/about-oxy), [Motor Sport](https://www.motorsportmagazine.com/database/drivers/al-unser/), [New Zealand Cricket](https://www.nzc.nz/plunket-shield-team-news-is-in/), [Wikisimpsons](https://simpsonswiki.com/wiki/Sideshow_Bob), [Berklee](https://www.berklee.edu/career-pathways/concertmaster), [Baseball Almanac](https://www.baseball-almanac.com/dictionary-term.php?term=catcher), [Orphanet](https://www.orpha.net/en/disease/detail/274), [NORD](https://rarediseases.org/rare-diseases/glanzmann-thrombasthenia/), [Royal Museums Greenwich](https://www.rmg.co.uk/collections/objects/rmgc-object-66488) and [Inventaris Onroerend Erfgoed](https://inventaris.onroerenderfgoed.be/erfgoedobjecten/84577/teksten). These references do not supply the study's per-cell choices.

The upstream datasets retain their [individual terms](../../docs/benchmark.md#datasets). A vocabulary entry or code does not grant rights to redistribute tables or reconstructed logs.
