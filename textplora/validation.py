"""Compare the labels of Textplora with manual coding (no interface code here)"""

import math
from collections import Counter
from pathlib import Path
from .reports import html_table, report_html
from .text import read_tables
from .i18n import tr

CLASSES = ("POSITIVE", "NEUTRAL", "NEGATIVE")

LABEL_NAMES = {"positive": "POSITIVE", "positif": "POSITIVE", "pos": "POSITIVE",
               "neutral": "NEUTRAL", "netral": "NEUTRAL", "neu": "NEUTRAL",
               "negative": "NEGATIVE", "negatif": "NEGATIVE", "neg": "NEGATIVE"}

REQUIRED_COLUMNS = ("sentence", "label_app", "label_manual")

MAX_LISTED_ERRORS = 100


def normalize_label(value):
    """POSITIVE, NEUTRAL, NEGATIVE, or None when the value is not a known label name"""
    return LABEL_NAMES.get(str(value).strip().strip("'‘’\"").strip().lower())

def load_coded_file(path):
    """Read an exported sentence table whose 'label_manual' column has been filled in.
    Returns {"name", "units", "empty", "invalid", "settings"}. A unit is a dict with
    sentence, pred (label_app) and gold (label_manual). The score column is not used: spreadsheet
    programs with a decimal comma often change its values when the file is saved."""
    tables = read_tables(path)
    if not tables:
        raise ValueError(tr("The file is empty"))
    frame = None
    for candidate in tables.values():  # the first sheet that has the required columns
        header = [" ".join(str(v).split()).lower() for v in candidate.iloc[0]]
        if all(name in header for name in REQUIRED_COLUMNS):
            frame, names = candidate, header
            break
    if frame is None:
        raise ValueError(tr("No table with the columns: ") + ", ".join(REQUIRED_COLUMNS)
                         + tr(".\nUse a sentence table exported from the Sentiment tab "
                           "(Export CSV) after filling in 'label_manual'."))
    column = {name: names.index(name) for name in names if name}  # first column of each name
    rows = frame.iloc[1:].values.tolist()

    def cell(row, name):
        return str(row[column[name]]).strip() if name in column else ""

    units, empty, invalid = [], 0, []
    for number, row in enumerate(rows, 2):  # 2 = first data row in a spreadsheet
        sentence = " ".join(cell(row, "sentence").split())
        if not sentence:
            continue
        manual = cell(row, "label_manual")
        if not manual:
            empty += 1
            continue
        gold, pred = normalize_label(manual), normalize_label(cell(row, "label_app"))
        if gold is None or pred is None:
            invalid.append((number, manual if gold is None else cell(row, "label_app")))
            continue
        units.append({"sentence": sentence, "pred": pred, "gold": gold})
    first = rows[0] if rows else []
    settings = {key: cell(first, key) for key in ("mode", "app_version", "rules_setting", "rules", "neutral_threshold")
                if key in column and cell(first, key)}
    return {"name": Path(path).name, "units": units, "empty": empty, "invalid": invalid, "settings": settings}

def wilson_interval(correct, total, z=1.96):
    if not total:
        return None
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)

def kappa_name(kappa):
    """Landis & Koch (1977) wording; a convention, not a test"""
    if kappa is None:
        return "-"
    for limit, name in ((0.0, tr("poor")), (0.2, tr("slight")), (0.4, tr("fair")), (0.6, tr("moderate")), (0.8, tr("substantial"))):
        if kappa <= limit:
            return name
    return tr("almost perfect")

def agreement_kappa(first, second):
    """Cohen's kappa between two label lists of equal length (None when it is undefined)"""
    total = len(first)
    if not total:
        return None
    observed = sum(a == b for a, b in zip(first, second)) / total
    count_a, count_b = Counter(first), Counter(second)
    expected = sum(count_a[c] * count_b[c] for c in CLASSES) / total ** 2
    return None if expected >= 1 else (observed - expected) / (1 - expected)

def compute_metrics(gold, pred):
    """Accuracy, per-class precision/recall/F1, macro-F1, kappa and the confusion matrix
    (rows: manual label, columns: label from the app). A value is None when it is undefined."""
    total = len(gold)
    pairs = Counter(zip(gold, pred))
    matrix = [[pairs[(g, p)] for p in CLASSES] for g in CLASSES]
    correct = sum(matrix[i][i] for i in range(3))
    per_class = []
    for i, name in enumerate(CLASSES):
        support = sum(matrix[i])
        predicted = sum(matrix[r][i] for r in range(3))
        precision = matrix[i][i] / predicted if predicted else None
        recall = matrix[i][i] / support if support else None
        if precision is not None and recall is not None and precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0 if support or predicted else None
        per_class.append({"label": name, "precision": precision, "recall": recall, "f1": f1,
                          "support": support, "predicted": predicted})
    scored = [c["f1"] for c in per_class if c["support"] and c["f1"] is not None]
    return {"total": total, "correct": correct,
            "accuracy": correct / total if total else None,
            "interval": wilson_interval(correct, total),
            "macro_f1": sum(scored) / len(scored) if scored else None,
            "kappa": agreement_kappa(gold, pred),
            "matrix": matrix, "classes": per_class}

def mcnemar_exact(only_first, only_second):
    """Two-sided exact p value for paired correct/incorrect results (binomial, p = 0.5)"""
    n = only_first + only_second
    if n == 0:
        return 1.0
    low = min(only_first, only_second)
    tail = sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n
    return min(1.0, 2 * tail)

def pair_files(first, second):
    """Units found in both files (same sentence, matched in order of appearance) whose manual
    labels agree. Returns (rows, only in first, only in second, with different manual label)."""
    def keyed(units):
        seen, out = Counter(), {}
        for unit in units:
            seen[unit["sentence"]] += 1
            out[(unit["sentence"], seen[unit["sentence"]])] = unit
        return out

    a, b = keyed(first["units"]), keyed(second["units"])
    rows, conflicts = [], 0
    for key, unit in a.items():
        other = b.get(key)
        if other is None:
            continue
        if unit["gold"] != other["gold"]:
            conflicts += 1
            continue
        rows.append({"sentence": unit["sentence"], "gold": unit["gold"],
                     "pred_a": unit["pred"], "pred_b": other["pred"]})
    return rows, len(a) - len(rows) - conflicts, len(b) - len(rows) - conflicts, conflicts

def percent(value):
    return "-" if value is None else f"{100 * value:.1f}%"

def number(value):
    return "-" if value is None else f"{value:.3f}"

def describe_source(coded):
    """Rows for the report: where the labels came from, as recorded in the exported file"""
    settings = coded["settings"]
    rows = [(tr("File"), coded["name"]),
            ("Mode", settings.get("mode", "not recorded in the file")),
            (tr("Exported by"), f"Textplora {settings['app_version']}" if "app_version" in settings else tr("not recorded"))]
    if "neutral_threshold" in settings:
        rows.append((tr("Neutral threshold"), settings["neutral_threshold"]))
    if "rules_setting" in settings:
        rows.append((tr("InSet rules"), settings["rules_setting"]))
        rows.append((tr("InSet parameters"), settings.get("rules", "")))
    rows.append((tr("Units used"), len(coded["units"])))
    rows.append((tr("Units left out: 'label_manual' empty"), coded["empty"]))
    if coded["invalid"]:
        shown = "; ".join(f"row {n}: '{v}'" for n, v in coded["invalid"][:10])
        rows.append((tr("Units left out: label not recognised"), f"{len(coded['invalid'])} ({shown})"))
    return rows

def metric_sections(title, metrics):
    low, high = metrics["interval"] or (None, None)
    overall = [(tr("Units compared"), metrics["total"]),
               (tr("Accuracy"), tr('{0} ({1} of {2})').format(percent(metrics['accuracy']), metrics['correct'], metrics['total'])),
               (tr("95% confidence interval of accuracy (Wilson)"), tr('{0} to {1}').format(percent(low), percent(high))),
               ("Macro-F1", number(metrics["macro_f1"])),
               (tr("Cohen's kappa (manual vs. app)"), f"{number(metrics['kappa'])} ({kappa_name(metrics['kappa'])})")]
    per_class = [(c["label"].title(), c["support"], c["predicted"], number(c["precision"]),
                  number(c["recall"]), number(c["f1"])) for c in metrics["classes"]]
    matrix = [(tr('Manual: {0}').format(name.title()), *row, sum(row)) for name, row in zip(CLASSES, metrics["matrix"])]
    head = ["", *[tr('App: {0}').format(c.title()) for c in CLASSES], tr("Total")]
    return [(tr('{0}: overall').format(title), html_table([tr("Measure"), tr("Value")], overall)),
            (tr('{0}: per class').format(title), html_table(
                [tr("Class"), tr("In manual coding"), tr("Given by app"), tr("Precision"), tr("Recall"), "F1"], per_class)),
            (tr('{0}: confusion matrix').format(title), html_table(head, matrix))]

def error_rows(rows):
    """Units where the app disagrees with the manual label"""
    return [(sentence, gold.title(), pred.title()) for sentence, gold, pred in rows]

def single_report(coded, info):
    units = coded["units"]
    gold, pred = [u["gold"] for u in units], [u["pred"] for u in units]
    metrics = compute_metrics(gold, pred)
    sections = metric_sections(tr("Validation"), metrics)
    wrong = [(u["sentence"], u["gold"], u["pred"]) for u in units if u["gold"] != u["pred"]]
    if wrong:
        note = "" if len(wrong) <= MAX_LISTED_ERRORS else tr('<p>First {0} of {1}.</p>').format(MAX_LISTED_ERRORS, len(wrong))
        sections.append((tr("Units where the app differs from the manual label"),
                         html_table([tr("Sentence"), tr("Manual"), tr("App")], error_rows(wrong[:MAX_LISTED_ERRORS])) + note))
    columns = ["no", "sentence", "label_manual", "label_app", "correct"]
    data = [(n, u["sentence"], u["gold"], u["pred"], "yes" if u["gold"] == u["pred"] else "no")
            for n, u in enumerate(units, 1)]
    info = dict(info)
    info.update(describe_source(coded))
    return finish_report(info, sections, coded["settings"]), columns, data

def paired_report(first, second, info):
    rows, only_a, only_b, conflicts = pair_files(first, second)
    if not rows:
        raise ValueError(tr("The two files have no sentence in common with the same manual label."))
    gold = [r["gold"] for r in rows]
    pred_a, pred_b = [r["pred_a"] for r in rows], [r["pred_b"] for r in rows]
    metrics_a, metrics_b = compute_metrics(gold, pred_a), compute_metrics(gold, pred_b)
    right_a = [r["gold"] == r["pred_a"] for r in rows]
    right_b = [r["gold"] == r["pred_b"] for r in rows]
    both = sum(a and b for a, b in zip(right_a, right_b))
    only_first = sum(a and not b for a, b in zip(right_a, right_b))
    only_second = sum(b and not a for a, b in zip(right_a, right_b))
    neither = len(rows) - both - only_first - only_second

    info = dict(info)
    info[tr("Sentences compared")] = len(rows)
    info[tr("Left out: only in one file")] = tr('{0} in file A, {1} in file B').format(only_a, only_b)
    info[tr("Left out: different manual labels in the two files")] = conflicts
    for tag, coded in (("A", first), ("B", second)):
        for label, value in describe_source(coded):
            info[tr("File {0}: {1}").format(tag, label)] = value

    def side(tag, metrics):
        return [(tr("Accuracy"), percent(metrics["accuracy"])), ("Macro-F1", number(metrics["macro_f1"])),
                (tr("Cohen's kappa"), number(metrics["kappa"]))] + [
                (tr('F1 {0}').format(c['label'].title()), number(c["f1"])) for c in metrics["classes"]]

    table = [(a[0], a[1], b[1]) for a, b in zip(side("A", metrics_a), side("B", metrics_b))]
    sections = [(tr("Side by side"), html_table([tr("Measure"), tr("File A"), tr("File B")], table)),
                (tr("Agreement between the two files"), html_table([tr("Measure"), tr("Value")], [
                    (tr("Same label in both files"), percent(sum(a == b for a, b in zip(pred_a, pred_b)) / len(rows))),
                    (tr("Cohen's kappa between the two files"), number(agreement_kappa(pred_a, pred_b))),
                    (tr("Both match the manual label"), both),
                    (tr("Only file A matches"), only_first),
                    (tr("Only file B matches"), only_second),
                    (tr("Neither matches"), neither),
                    (tr("McNemar exact test, two-sided p"), f"{mcnemar_exact(only_first, only_second):.4f}")]))]
    sections += metric_sections(tr("File A"), metrics_a) + metric_sections(tr("File B"), metrics_b)
    columns = ["no", "sentence", "label_manual", "label_a", "label_b", "a_correct", "b_correct"]
    data = [(n, r["sentence"], r["gold"], r["pred_a"], r["pred_b"],
             "yes" if r["gold"] == r["pred_a"] else "no", "yes" if r["gold"] == r["pred_b"] else "no")
            for n, r in enumerate(rows, 1)]
    method_extra = (tr("The McNemar test compares the two files on the sentences where exactly one of them "
                    "matches the manual label; it says whether the difference in accuracy is larger than chance "
                    "on this sample, not which file is better in general."))
    settings = dict(first["settings"])
    return finish_report(info, sections, settings, method_extra), columns, data

def finish_report(info, sections, settings, method_extra=""):
    method = (tr("Each unit has one label from the app ('label_app') and one from manual coding ('label_manual'). "
              "Accuracy is the share of equal labels. Precision, recall and F1 are computed per class; macro-F1 "
              "is the unweighted mean of the F1 of the classes that occur in the manual coding. Cohen's kappa "
              "corrects the agreement for chance. Confidence intervals use the Wilson method. Wording for kappa "
              "follows Landis and Koch (1977), a convention and not a test. ") + method_extra)
    limits = [tr("The manual labels are one person's judgement. They are a reference, not the truth: "
              "report who coded, with which guideline, and how consistent the coding was "
              "(for example by coding part of the sample again later)."),
              tr("The results describe the sentences in this sample. They apply to other text only if the "
              "sample resembles it."),
              tr("With a small sample the confidence interval is wide: compare it with the accuracy before "
              "drawing conclusions."),
              tr("Do not adjust settings (such as the InSet rules) until the numbers look good on this sample "
              "and then report them as accuracy. Check changed settings on a separate sample.")]
    if settings.get("rules_setting", "").lower().startswith("modified"):
        limits.append(tr("The InSet rules in the file were changed from their defaults."))
    return report_html(tr("Validation against manual coding"), info, sections, method, limits)
