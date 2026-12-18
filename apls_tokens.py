"""Hide or restore the APLS words in the *interview1_with_*.csv files.

The APLS Terms of Use do not allow sharing files from which readers could rebuild
substantial portions of the transcripts, so the public copies of these CSVs carry an
anonymous key (word_id, e.g. CB01_00042) instead of the token column. The key-to-word
map is kept in a private file that is never committed.

    python apls_tokens.py anonymize [--key PATH]   # token -> word_id, writes the key file
    python apls_tokens.py restore   [--key PATH]   # word_id -> token (needs the key file)

The key file lives outside the repository by default (../apls_word_key.csv). Contact the
authors for a copy. Run `restore` before using the notebooks or scripts, and do not
commit the restored files.

word_id is the row number in *_golden_manual.csv. The other files were written by pandas,
which dropped the few rows with an empty token and turned "TRUE" into "true", so their
rows are aligned to the golden file and the key keeps both spellings (token, token_preds).
"""
import argparse
import csv
import difflib
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_KEY = os.path.join(os.path.dirname(HERE), "apls_word_key.csv")
INTERVIEWS = ["CB01", "HD20"]


def read(path):
    raw = open(path, "rb").read()
    term = "\r\n" if b"\r\n" in raw else "\n"
    final_newline = raw.endswith(term.encode())
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows, term, final_newline


def write(path, rows, term, final_newline):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, lineterminator=term).writerows(rows)
    if not final_newline:  # keep the original file's ending
        with open(path, "rb+") as fh:
            fh.seek(-len(term), os.SEEK_END)
            fh.truncate()


def files_for(iv):
    gold = os.path.join(HERE, f"{iv}interview1_with_golden_manual.csv")
    others = sorted(f for f in glob.glob(os.path.join(HERE, f"{iv}interview1_with_*.csv")) if f != gold)
    return gold, others


def align(gold_rows, rows):
    """Map each data row of `rows` to a golden row index; stop if they don't line up."""
    norm = lambda r: (r[0], r[1], r[2].lower())
    G, D = [norm(r) for r in gold_rows], [norm(r) for r in rows]
    mapping = [None] * len(D)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, G, D, autojunk=False).get_opcodes():
        if op == "equal":
            mapping[j1:j2] = range(i1, i2)
        elif op == "delete" and all(gold_rows[i][2] == "" for i in range(i1, i2)):
            continue  # empty-token rows that pandas dropped
        else:
            sys.exit(f"rows do not line up with the golden file near golden row {i1}: {op} "
                     f"{gold_rows[i1:i2][:3]} vs {rows[j1:j2][:3]}")
    return mapping


def anonymize(key_path):
    key = []
    for iv in INTERVIEWS:
        gold, others = files_for(iv)
        g_rows, g_term, g_end = read(gold)
        if g_rows[0][2] != "token":
            sys.exit(f"{os.path.basename(gold)} has no token column (already anonymized?)")
        ids = [f"{iv}_{i:05d}" for i in range(len(g_rows) - 1)]
        tokens = [r[2] for r in g_rows[1:]]
        tokens_preds = list(tokens)
        for path in others:
            rows, term, end = read(path)
            if rows[0][2] != "token":
                sys.exit(f"{os.path.basename(path)} has no token column (already anonymized?)")
            mapping = align(g_rows[1:], rows[1:])
            for r, gi in zip(rows[1:], mapping):
                tokens_preds[gi] = r[2]
                r[2] = ids[gi]
            rows[0][2] = "word_id"
            write(path, rows, term, end)
            print("anonymized", os.path.basename(path))
        for r, wid in zip(g_rows[1:], ids):
            r[2] = wid
        g_rows[0][2] = "word_id"
        write(gold, g_rows, g_term, g_end)
        print("anonymized", os.path.basename(gold))
        key += zip(ids, tokens, tokens_preds)
    with open(key_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["word_id", "token", "token_preds"])
        w.writerows(key)
    print(f"wrote the private key file {key_path} ({len(key)} words). Do not commit or share it publicly.")


def restore(key_path):
    if not os.path.exists(key_path):
        sys.exit(f"key file not found: {key_path} (contact the authors for a copy)")
    with open(key_path, newline="", encoding="utf-8") as fh:
        key = {r["word_id"]: r for r in csv.DictReader(fh)}
    for iv in INTERVIEWS:
        gold, others = files_for(iv)
        for path in [gold] + others:
            rows, term, end = read(path)
            if rows[0][2] != "word_id":
                print("skipped (already has tokens)", os.path.basename(path))
                continue
            col = "token" if path == gold else "token_preds"
            for r in rows[1:]:
                r[2] = key[r[2]][col]
            rows[0][2] = "token"
            write(path, rows, term, end)
            print("restored", os.path.basename(path))
    print("The restored files contain the APLS words. Do not commit them.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["anonymize", "restore"])
    ap.add_argument("--key", default=DEFAULT_KEY, help=f"key file (default {DEFAULT_KEY})")
    a = ap.parse_args()
    anonymize(a.key) if a.action == "anonymize" else restore(a.key)
