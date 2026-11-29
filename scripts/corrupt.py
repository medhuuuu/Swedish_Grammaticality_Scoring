"""Step 3b: turn clean Swedish texts into graded good/poor pairs by adding realistic grammar errors.

Run from the repo root (after scripts/build_clean_pool.py):
    pip install spacy
    pip install <sv_core_news_lg wheel, see README>
    python scripts/corrupt.py

How it works:
1. Parse every clean text with spaCy (POS, morphology, lemma, dependencies). Parses are cached.
2. Mine an inflection lexicon from the parses: for each (lemma, POS), which word forms occur
   with which features. This lets us swap "boken" for "bok" or "förstår" for "förstå".
3. For each text, list every error we could add (12 error types, modelled on the toy data),
   pick 1–3 of them, and write a good copy (score 0.95) and a corrupted copy.
4. The corrupted copy's score follows the toy data: severity of each error type
   (mean toy score for one error of that type), lowered further for 2 or 3 errors.

Writes data/own/synthetic.jsonl and data/own/synthetic_report.md.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 0

# Share of each error type among poor toy examples (results/data_analysis.md) and the
# mean toy score of a text with exactly one error of that type ("severity").
ERROR_TYPES = {
    #  type                 weight  severity
    "verb_form":            (21, 0.36),
    "agreement":            (17, 0.42),
    "word_order":           (15, 0.35),
    "definiteness":         (13, 0.39),
    "gender":               (13, 0.40),
    "pronoun":              (11, 0.44),
    "preposition":          (9, 0.44),
    "adverb_placement":     (8, 0.37),
    "compound_split":       (6, 0.45),
    "plural_form":          (5, 0.39),
    "missing_extra_word":   (3, 0.34),
    "adjective_form":       (1, 0.45),
}
# Toy data: 77% of poor texts have 1 error, 20% have 2, 3% have 3.
N_ERRORS = {1: 0.77, 2: 0.20, 3: 0.03}
# Toy mean score: 1 error 0.39, 2 errors 0.23, 3 errors 0.09 → multiply severity by these.
N_ERRORS_FACTOR = {1: 1.0, 2: 0.58, 3: 0.23}
GOOD_SCORE = 0.95

POSSESSIVES = [("min", "mitt", "mina"), ("din", "ditt", "dina"), ("sin", "sitt", "sina"),
               ("vår", "vårt", "våra"), ("er", "ert", "era")]
DEMONSTRATIVES = [("den", "det", "de"), ("denna", "detta", "dessa")]
PRONOUN_CASE = {"jag": "mig", "du": "dig", "han": "honom", "hon": "henne", "vi": "oss", "de": "dem"}
PRONOUN_CASE.update({v: k for k, v in list(PRONOUN_CASE.items())})
PREPOSITIONS = {"på": ["i", "för", "om"], "i": ["på", "till"], "för": ["på", "till", "av"],
                "av": ["från", "för", "med"], "till": ["för", "på"], "om": ["på", "för"],
                "med": ["av", "till"], "från": ["av"], "över": ["om"], "vid": ["på"], "efter": ["på"]}
MOVABLE_ADVERBS = {"inte", "aldrig", "alltid", "ofta", "redan", "också", "bara", "nog", "snart",
                   "fortfarande", "verkligen", "egentligen", "gärna", "sällan", "ju"}
MODALS = {"måste", "ska", "skulle", "kan", "kunde", "vill", "ville", "bör", "borde", "får"}
SUBORDINATE_DEPS = {"advcl", "ccomp", "acl", "acl:relcl", "acl:cleft", "csubj"}


@dataclass
class Edit:
    start: int  # first token index replaced
    end: int    # one past the last token index replaced
    text: str   # replacement text ("" deletes the tokens)
    type: str
    desc: str


def feats(token):
    return token.morph.to_dict()


def match_case(original, new):
    return new[0].upper() + new[1:] if original[:1].isupper() and new else new


def is_finite_verb(t):
    return t.pos_ in ("VERB", "AUX") and feats(t).get("VerbForm") == "Fin"


def in_subordinate_clause(verb):
    if verb.dep_ in ("aux", "aux:pass", "cop"):  # "som kom att ...": the clause is decided by the main verb
        verb = verb.head
    return (verb.dep_ in SUBORDINATE_DEPS or any(c.dep_ == "mark" for c in verb.children)
            or (verb.dep_ != "ROOT" and any(c.lower_ == "som" for c in verb.children)))


class Lexicon:
    """Word forms seen in the parsed pool, keyed by (lemma, POS), with their features."""

    def __init__(self, min_count=2):
        self.forms = defaultdict(Counter)   # (lemma, pos) -> Counter[(form, morph)]
        self.words = Counter()              # lowercase word frequencies, for compound splits
        self.nouns = Counter()              # lowercase forms seen as NOUN
        self.capitalised = Counter()        # lowercase forms seen capitalised mid-sentence (names)
        self.min_count = min_count

    def add(self, doc):
        for t in doc:
            if t.is_alpha:
                self.words[t.lower_] += 1
                if t.pos_ == "NOUN":
                    self.nouns[t.lower_] += 1
                if t.i > 0 and t.text[0].isupper():
                    self.capitalised[t.lower_] += 1
            if t.pos_ in ("NOUN", "VERB", "AUX", "ADJ") and t.is_alpha:
                self.forms[(t.lemma_.lower(), t.pos_)][(t.lower_, str(t.morph))] += 1

    def alternatives(self, token, differ, same=(), keep=lambda f: True):
        """Other forms of the token's lemma that differ in one of `differ`, agree on `same`,
        and pass `keep(features)`."""
        mine = feats(token)
        out = set()
        for (form, morph), n in self.forms.get((token.lemma_.lower(), token.pos_), {}).items():
            if n < self.min_count or form == token.lower_:
                continue
            f = dict(kv.split("=", 1) for kv in morph.split("|")) if morph else {}
            if (any(f.get(k) != mine.get(k) for k in differ) and all(f.get(k) == mine.get(k) for k in same)
                    and keep(f)):
                out.add(form)
        return sorted(out)


# ---------------------------------------------------------------- error generators
# Each takes (doc, lexicon, rng) and returns every Edit it could make in that text.

def verb_form(doc, lex, rng):
    edits = []
    for t in doc:
        vf = feats(t).get("VerbForm")
        if t.pos_ not in ("VERB", "AUX") or vf not in ("Fin", "Inf", "Sup") or not t.is_alpha:
            continue
        # Only change VerbForm (förstår -> förstå, har gått -> har gick). A tense change alone
        # (har -> hade) usually gives another grammatical sentence, so it is not an error.
        # In subordinate and relative clauses Swedish may drop 'har' ("som han pratat med"),
        # so a bare supine there is grammatical: never produce one.
        if vf == "Sup" and not any(c.lemma_ == "ha" for c in t.children if c.dep_ == "aux"):
            continue  # bare supine ("att han aldrig kunnat"): har is dropped, any finite form is fine too
        sub = in_subordinate_clause(t)
        alts = lex.alternatives(t, differ=("VerbForm",), same=("Voice",),
                                keep=lambda f: not (sub and f.get("VerbForm") == "Sup"))
        if not alts:  # fallback for -ar verbs: talar <-> tala
            if vf == "Fin" and t.lower_.endswith("ar"):
                alts = [t.lower_[:-1]]
            elif vf == "Inf" and t.lower_.endswith("a"):
                alts = [t.lower_ + "r"]
        if alts:
            new = match_case(t.text, rng.choice(alts))
            edits.append(Edit(t.i, t.i + 1, new, "verb_form", f"wrong verb form ('{t.text}' -> '{new}')"))
    return edits


def agreement(doc, lex, rng):
    edits = []
    for t in doc:
        if t.pos_ == "ADJ" and t.is_alpha:
            alts = lex.alternatives(t, differ=("Gender", "Number", "Definite"), same=("Degree",))
            if alts:
                new = match_case(t.text, rng.choice(alts))
                edits.append(Edit(t.i, t.i + 1, new, "agreement", f"adjective agreement ('{t.text}' -> '{new}')"))
        if feats(t).get("Poss") == "Yes":  # min/mina: number agreement with the noun
            for group in POSSESSIVES:
                if t.lower_ in (group[0], group[2]):
                    new = match_case(t.text, group[2] if t.lower_ == group[0] else group[0])
                    edits.append(Edit(t.i, t.i + 1, new, "agreement",
                                      f"possessive agreement ('{t.text}' -> '{new}')"))
    return edits


def word_order(doc, lex, rng):
    """V2: 'Igår köpte jag' -> 'Igår jag köpte'; 'Varför svarar du' -> 'Varför du svarar'."""
    edits = []
    for v in doc:
        if not is_finite_verb(v) or v.i == 0 or in_subordinate_clause(v):
            continue
        for s in v.children:
            if s.dep_ == "nsubj" and s.left_edge.i == v.i + 1 and s.right_edge.i - s.left_edge.i < 3:
                subj = doc[s.left_edge.i: s.right_edge.i + 1].text
                edits.append(Edit(v.i, s.right_edge.i + 1, f"{subj} {v.text}", "word_order",
                                  f"V2 violation ('{v.text} {subj}' -> '{subj} {v.text}')"))
    return edits


def adverb_placement(doc, lex, rng):
    """Main clause: 'förstår inte' -> 'inte förstår'. Subordinate: 'att jag inte mådde' -> 'att jag mådde inte'."""
    edits = []
    for a in doc:
        if a.lower_ not in MOVABLE_ADVERBS:
            continue
        if a.i >= 2 and is_finite_verb(doc[a.i - 1]) and not in_subordinate_clause(doc[a.i - 1]):
            v = doc[a.i - 1]
            edits.append(Edit(v.i, a.i + 1, f"{a.text} {v.text}", "adverb_placement",
                              f"adverb/negation placement ('{v.text} {a.text}' -> '{a.text} {v.text}')"))
        if a.i >= 1 and a.i + 1 < len(doc) and is_finite_verb(doc[a.i + 1]) and in_subordinate_clause(doc[a.i + 1]):
            v = doc[a.i + 1]
            edits.append(Edit(a.i, v.i + 1, f"{v.text} {a.text}", "adverb_placement",
                              f"adverb/negation placement in subordinate clause ('{a.text} {v.text}' -> '{v.text} {a.text}')"))
    return edits


def definiteness(doc, lex, rng):
    """Only swaps that are clearly wrong:
    definite -> indefinite after a definite word ('den nya butiken' -> 'den nya butik') or for a
    bare singular ('Boken ligger' -> 'Bok ligger'); indefinite -> definite after en/ett or a
    possessive ('en bil' -> 'en bilen', 'min bil' -> 'min bilen')."""
    edits = []
    for t in doc:
        f = feats(t)
        if t.pos_ != "NOUN" or not t.is_alpha or "Definite" not in f:
            continue
        dets = [c for c in t.children if c.dep_ in ("det", "amod", "nmod:poss")]
        if f["Definite"] == "Def":
            after_definite = any(feats(c).get("Definite") == "Def" and c.dep_ in ("det", "amod") for c in dets)
            bare_singular = not dets and f.get("Number") == "Sing"
            ok = after_definite or bare_singular
        else:
            ok = any(c.lower_ in ("en", "ett") or feats(c).get("Poss") == "Yes" for c in dets)
        if not ok:
            continue
        alts = lex.alternatives(t, differ=("Definite",), same=("Number", "Case"))
        if alts:
            new = match_case(t.text, rng.choice(alts))
            edits.append(Edit(t.i, t.i + 1, new, "definiteness",
                              f"wrong definite/indefinite form ('{t.text}' -> '{new}')"))
    return edits


def gender(doc, lex, rng):
    edits = []
    for t in doc:
        new = None
        if t.lower_ in ("en", "ett") and t.pos_ == "DET":
            new = "ett" if t.lower_ == "en" else "en"
        elif feats(t).get("Poss") == "Yes" or t.pos_ == "DET":
            for group in POSSESSIVES + DEMONSTRATIVES:
                if t.lower_ in group[:2] and (feats(t).get("Poss") == "Yes" or group in DEMONSTRATIVES):
                    new = group[1] if t.lower_ == group[0] else group[0]
        if new:
            new = match_case(t.text, new)
            edits.append(Edit(t.i, t.i + 1, new, "gender", f"wrong grammatical gender ('{t.text}' -> '{new}')"))
    return edits


def pronoun(doc, lex, rng):
    edits = []
    for t in doc:
        if len(t.text) > 1 and t.text.isupper():  # "Filip VI", "DE" are not pronouns
            continue
        if t.pos_ == "PRON" and t.lower_ in PRONOUN_CASE:
            new = match_case(t.text, PRONOUN_CASE[t.lower_])
            edits.append(Edit(t.i, t.i + 1, new, "pronoun", f"wrong pronoun case ('{t.text}' -> '{new}')"))
        elif t.lower_ in ("sin", "sitt", "sina") and feats(t).get("Poss") == "Yes":
            new = "deras" if t.lower_ == "sina" or feats(t.head).get("Number") == "Plur" else rng.choice(["hans", "hennes"])
            edits.append(Edit(t.i, t.i + 1, new, "pronoun", f"wrong possessive, reflexive needed ('{t.text}' -> '{new}')"))
    return edits


def preposition(doc, lex, rng):
    edits = []
    for t in doc:
        if t.pos_ == "ADP" and t.lower_ in PREPOSITIONS:
            new = match_case(t.text, rng.choice(PREPOSITIONS[t.lower_]))
            edits.append(Edit(t.i, t.i + 1, new, "preposition", f"wrong preposition ('{t.text}' -> '{new}')"))
    return edits


BAD_TAILS = {"ning", "ningen", "ningar", "else", "skap", "ande", "ende", "erna", "arna", "orna",
             "heten", "inna", "isk", "iska", "liga", "ligt"}


def compound_split(doc, lex, rng, min_freq=3):
    """'vinterjacka' -> 'vinter jacka', 'bröllopsfest' -> 'bröllops fest' (both parts are real words)."""
    edits = []
    for t in doc:
        w = t.lower_
        if t.pos_ != "NOUN" or not t.is_alpha or len(w) < 8:
            continue
        if t.text[0].isupper() and (t.i > 0 or lex.capitalised[w] > 0):  # a name ("Österrike", "Vattenfall")
            continue
        best = None
        for i in range(4, len(w) - 3):  # both parts at least 4 letters: no "union ens", "för ändring"
            head, tail = w[:i], w[i:]
            if tail in BAD_TAILS:
                continue
            # Linking -s only after a noun: "bröllops fest" yes, "unders ökning" no.
            head_ok = lex.words[head] >= min_freq or (head.endswith("s") and lex.nouns[head[:-1]] >= min_freq)
            if head_ok and lex.words[tail] >= min_freq:
                score = min(lex.words[head] or lex.words[head[:-1]], lex.words[tail])
                if best is None or score > best[0]:
                    best = (score, i)
        if best:
            i = best[1]
            new = f"{t.text[:i]} {t.text[i:]}"
            edits.append(Edit(t.i, t.i + 1, new, "compound_split",
                              f"compound written as two words ('{t.text}' -> '{new}')"))
    return edits


def plural_form(doc, lex, rng):
    """Over-regularised plural: 'skolor' -> 'skolar', 'katter' -> 'kattar', 'barn' -> 'barner'."""
    edits = []
    for t in doc:
        f = feats(t)
        if t.pos_ != "NOUN" or not t.is_alpha or f.get("Number") != "Plur" or f.get("Definite") != "Ind":
            continue
        w = t.text
        if w.endswith(("or", "ar", "er")):
            new = w[:-2] + rng.choice([e for e in ("ar", "er", "or") if not w.endswith(e)])
        elif w.lower() == t.lemma_.lower() and f.get("Gender") == "Neut":
            new = w + "er"
        else:
            continue
        if lex.words[new.lower()] == 0:  # only keep forms that are not real words
            edits.append(Edit(t.i, t.i + 1, new, "plural_form", f"wrong plural form ('{w}' -> '{new}')"))
    return edits


def missing_extra_word(doc, lex, rng):
    edits = []
    # 'Det snöar.' -> 'Snöar.'
    if len(doc) > 2 and doc[0].lower_ == "det" and doc[0].dep_ in ("expl", "nsubj") and is_finite_verb(doc[1]):
        edits.append(Edit(0, 1, "", "missing_extra_word", "missing formal subject ('Det' removed)"))
    # 'måste jobba' -> 'måste att jobba'
    for t in doc[:-1]:
        nxt = doc[t.i + 1]
        if t.lower_ in MODALS and nxt.pos_ == "VERB" and feats(nxt).get("VerbForm") == "Inf":
            edits.append(Edit(t.i, t.i + 1, f"{t.text} att", "missing_extra_word",
                              f"superfluous 'att' after modal ('{t.text} {nxt.text}' -> '{t.text} att {nxt.text}')"))
    return edits


def adjective_form(doc, lex, rng):
    """'kortare' -> 'mer kort', 'störst' stays (irregular forms are skipped)."""
    edits = []
    for t in doc:
        degree = feats(t).get("Degree")
        if t.pos_ != "ADJ" or not t.is_alpha:
            continue
        if degree == "Cmp" and t.lower_.endswith("are") and t.lemma_.lower() != t.lower_:
            new = match_case(t.text, f"mer {t.lemma_.lower()}")
        elif degree == "Sup" and t.lower_.endswith("ast") and t.lemma_.lower() != t.lower_:
            new = match_case(t.text, f"mest {t.lemma_.lower()}")
        else:
            continue
        edits.append(Edit(t.i, t.i + 1, new, "adjective_form", f"comparison form ('{t.text}' -> '{new}')"))
    return edits


GENERATORS = {name: globals()[name] for name in ERROR_TYPES}


# ---------------------------------------------------------------- putting it together

def apply_edits(doc, edits):
    words = [t.text for t in doc]
    spaces = [t.whitespace_ for t in doc]
    for e in sorted(edits, key=lambda e: e.start, reverse=True):
        words[e.start:e.end] = [e.text] if e.text else []
        spaces[e.start:e.end] = [spaces[e.end - 1]] if e.text else []
    text = "".join(w + s for w, s in zip(words, spaces)).strip()
    return text[:1].upper() + text[1:]


def choose_edits(candidates, n_errors, rng, weight):
    """Pick n_errors edits of different types, with no overlapping tokens.
    `weight` is the toy share of a type divided by how often it can be applied, so that rare
    types (V2, adverb placement) end up about as frequent as in the toy data."""
    chosen, used = [], set()
    types = [t for t in candidates if candidates[t]]
    while types and len(chosen) < n_errors:
        weights = [weight[t] for t in types]
        t = rng.choices(types, weights)[0]
        types.remove(t)
        options = [e for e in candidates[t] if not used & set(range(e.start, e.end))]
        if options:
            e = rng.choice(options)
            chosen.append(e)
            used |= set(range(e.start, e.end))
    return chosen


def score_for(edits):
    k = len(edits)
    severity = sum(ERROR_TYPES[e.type][1] for e in edits) / k
    return round(round(severity * N_ERRORS_FACTOR[k] / 0.05) * 0.05, 2)


def parsed_docs(pool_path, cache_path, model, batch_size, reparse):
    import spacy
    from spacy.tokens import DocBin
    nlp = spacy.load(model, exclude=["ner"])
    rows = [json.loads(line) for line in open(pool_path, encoding="utf-8")]
    if reparse or not cache_path.exists():
        print(f"Parsing {len(rows)} texts with {model} (cached to {cache_path}) ...")
        db = DocBin()
        for i, doc in enumerate(nlp.pipe((r["text"] for r in rows), batch_size=batch_size)):
            db.add(doc)
            if (i + 1) % 10_000 == 0:
                print(f"  {i + 1}")
        db.to_disk(cache_path)
    db = DocBin().from_disk(cache_path)
    assert len(db) == len(rows), "parse cache does not match the pool; rerun with --reparse"
    return rows, lambda: db.get_docs(nlp.vocab)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", default=ROOT / "data" / "own" / "clean_pool.jsonl", type=Path)
    ap.add_argument("--out", default=ROOT / "data" / "own" / "synthetic.jsonl", type=Path)
    ap.add_argument("--model", default="sv_core_news_lg")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--reparse", action="store_true", help="ignore the cached parses")
    args = ap.parse_args()
    rng = random.Random(SEED)

    cache = args.pool.with_name(f"{args.pool.stem}.{args.model}.spacy")
    rows, docs = parsed_docs(args.pool, cache, args.model, args.batch_size, args.reparse)

    lex = Lexicon()
    for doc in docs():
        lex.add(doc)
    print(f"Lexicon: {len(lex.forms)} lemmas, {len(lex.words)} word types")

    # Pass 1: how often can each error type be applied at all?
    probe_rng = random.Random(SEED + 1)
    possible, n_docs = Counter(), 0
    for doc in docs():
        n_docs += 1
        for name, gen in GENERATORS.items():
            possible[name] += bool(gen(doc, lex, probe_rng))
    weight = {name: ERROR_TYPES[name][0] / max(possible[name] / n_docs, 0.01) for name in ERROR_TYPES}

    out, skipped = [], Counter()
    available, used_types, n_hist = Counter(), Counter(), Counter()
    examples = defaultdict(list)
    for group, (row, doc) in enumerate(zip(rows, docs())):
        if not any(t.pos_ in ("VERB", "AUX") for t in doc):
            skipped["no_verb"] += 1
            continue
        candidates = {name: gen(doc, lex, rng) for name, gen in GENERATORS.items()}
        for name, c in candidates.items():
            available[name] += bool(c)
        n_errors = rng.choices(list(N_ERRORS), list(N_ERRORS.values()))[0]
        edits = choose_edits(candidates, n_errors, rng, weight)
        if not edits:
            skipped["no_possible_error"] += 1
            continue
        poor_text = apply_edits(doc, edits)
        if poor_text == row["text"]:
            skipped["unchanged"] += 1
            continue
        n_hist[len(edits)] += 1
        for e in edits:
            used_types[e.type] += 1
            if len(edits) == 1 and len(examples[e.type]) < 3:
                examples[e.type].append((row["text"], poor_text))
        base = {"group": group, "source": row["source"]}
        out.append({"text": row["text"], "score": GOOD_SCORE, "label": "good", "error": None,
                    "error_types": [], "n_errors": 0, **base})
        out.append({"text": poor_text, "score": score_for(edits), "label": "poor",
                    "error": "; ".join(e.desc for e in edits),
                    "error_types": [e.type for e in edits], "n_errors": len(edits), **base})

    for i, r in enumerate(out):
        r["id"] = i
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps({"id": r.pop("id"), **r}, ensure_ascii=False) + "\n")

    # Report: what was generated, compared with the toy data's error mix.
    n_poor = len(out) // 2
    total_types = sum(used_types.values())
    toy_total = sum(w for w, _ in ERROR_TYPES.values())
    lines = ["# Synthetic data report", "",
             f"{len(out)} texts = {n_poor} good/poor pairs from {len(rows)} clean texts. "
             f"Skipped: {dict(skipped)}. Model: {args.model}. Seed: {SEED}.", "",
             "| error type | could apply to | used | share | toy share |", "|---|---|---|---|---|"]
    for name, (w, _) in ERROR_TYPES.items():
        lines.append(f"| {name} | {available[name] / max(1, len(rows)):.0%} of texts | {used_types[name]} "
                     f"| {used_types[name] / max(1, total_types):.0%} | {w / toy_total:.0%} |")
    lines += ["", "Errors per poor text: " + ", ".join(f"{k}: {v}" for k, v in sorted(n_hist.items())), "",
              "Poor scores: " + ", ".join(f"{s} ×{n}" for s, n in sorted(Counter(
                  r["score"] for r in out if r["label"] == "poor").items())), "", "## Examples", ""]
    for name in ERROR_TYPES:
        for good, poor in examples[name]:
            lines += [f"- **{name}**: {good}", f"  → {poor}"]
    report = "\n".join(lines)
    args.out.with_name("synthetic_report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
