"""Python 3 port of the official VQA answer normalization and accuracy
(GT-Vision-Lab/VQA, PythonEvaluationTools/vqaEvaluation/vqaEval.py).
Tables below were extracted verbatim from that file. Logic is ported line by line.

Copyright (c) 2014, Aishwarya Agrawal. All rights reserved.
Redistribution and use in source and binary forms, with or without modification, are permitted
provided that the following conditions are met: 1. Redistributions of source code must retain the
above copyright notice, this list of conditions and the following disclaimer. 2. Redistributions in
binary form must reproduce the above copyright notice, this list of conditions and the following
disclaimer in the documentation and/or other materials provided with the distribution.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED
WARRANTIES ... ARE DISCLAIMED. (Full FreeBSD-style license: https://github.com/GT-Vision-Lab/VQA)
"""
import re

CONTRACTIONS = {"'ow'sat": "'ow's'at",
 "'ows'at": "'ow's'at",
 "I'dve": "I'd've",
 "Id've": "I'd've",
 'Im': "I'm",
 'Ive': "I've",
 'aint': "ain't",
 'arent': "aren't",
 'cant': "can't",
 "couldn'tve": "couldn't've",
 'couldnt': "couldn't",
 "couldnt've": "couldn't've",
 'couldve': "could've",
 'didnt': "didn't",
 'doesnt': "doesn't",
 'dont': "don't",
 "hadn'tve": "hadn't've",
 'hadnt': "hadn't",
 "hadnt've": "hadn't've",
 'hasnt': "hasn't",
 'havent': "haven't",
 "he'dve": "he'd've",
 'hed': "he'd",
 "hed've": "he'd've",
 'hes': "he's",
 'howd': "how'd",
 'howll': "how'll",
 'hows': "how's",
 'isnt': "isn't",
 "it'dve": "it'd've",
 'itd': "it'd",
 "itd've": "it'd've",
 'itll': "it'll",
 "let's": "let's",
 'maam': "ma'am",
 "mightn'tve": "mightn't've",
 'mightnt': "mightn't",
 "mightnt've": "mightn't've",
 'mightve': "might've",
 'mustnt': "mustn't",
 'mustve': "must've",
 'neednt': "needn't",
 'notve': "not've",
 'oclock': "o'clock",
 'oughtnt': "oughtn't",
 "ow's'at": "'ow's'at",
 'shant': "shan't",
 "she'dve": "she'd've",
 "she's": "she's",
 "shed've": "she'd've",
 "shouldn'tve": "shouldn't've",
 'shouldnt': "shouldn't",
 "shouldnt've": "shouldn't've",
 'shouldve': "should've",
 "somebody'd": 'somebodyd',
 "somebody'dve": "somebody'd've",
 "somebodyd've": "somebody'd've",
 'somebodyll': "somebody'll",
 'somebodys': "somebody's",
 "someone'dve": "someone'd've",
 'someoned': "someone'd",
 "someoned've": "someone'd've",
 'someonell': "someone'll",
 'someones': "someone's",
 "something'dve": "something'd've",
 'somethingd': "something'd",
 "somethingd've": "something'd've",
 'somethingll': "something'll",
 'thats': "that's",
 "there'dve": "there'd've",
 'thered': "there'd",
 "thered've": "there'd've",
 'therere': "there're",
 'theres': "there's",
 "they'dve": "they'd've",
 'theyd': "they'd",
 "theyd've": "they'd've",
 'theyll': "they'll",
 'theyre': "they're",
 'theyve': "they've",
 'twas': "'twas",
 'wasnt': "wasn't",
 "we'dve": "we'd've",
 "wed've": "we'd've",
 'werent': "weren't",
 'weve': "we've",
 'whatll': "what'll",
 'whatre': "what're",
 'whats': "what's",
 'whatve': "what've",
 'whens': "when's",
 'whered': "where'd",
 'wheres': "where's",
 'whereve': "where've",
 "who'dve": "who'd've",
 'whod': "who'd",
 "whod've": "who'd've",
 'wholl': "who'll",
 'whos': "who's",
 'whove': "who've",
 'whyll': "why'll",
 'whyre': "why're",
 'whys': "why's",
 'wont': "won't",
 "wouldn'tve": "wouldn't've",
 'wouldnt': "wouldn't",
 "wouldnt've": "wouldn't've",
 'wouldve': "would've",
 "y'all'dve": "y'all'd've",
 "y'alld've": "y'all'd've",
 "y'allll": "y'all'll",
 'yall': "y'all",
 "yall'd've": "y'all'd've",
 "yall'll": "y'all'll",
 "you'dve": "you'd've",
 'youd': "you'd",
 "youd've": "you'd've",
 'youll': "you'll",
 'youre': "you're",
 'youve': "you've"}
MANUAL_MAP = {'eight': '8',
 'five': '5',
 'four': '4',
 'nine': '9',
 'none': '0',
 'one': '1',
 'seven': '7',
 'six': '6',
 'ten': '10',
 'three': '3',
 'two': '2',
 'zero': '0'}
ARTICLES = ['a', 'an', 'the']
PUNCT = [';', '/', '[', ']', '"', '{', '}', '(', ')', '=', '+', '\\', '_', '-', '>', '<', '@', '`', ',', '?', '!']

PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")  # (sic) as in the official script
COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")


def process_punctuation(in_text):
    out_text = in_text
    for p in PUNCT:
        if (p + " " in in_text or " " + p in in_text) or (re.search(COMMA_STRIP, in_text) is not None):
            out_text = out_text.replace(p, "")
        else:
            out_text = out_text.replace(p, " ")
    out_text = PERIOD_STRIP.sub("", out_text, re.UNICODE)  # (sic) re.UNICODE passed as count, as in official
    return out_text


def process_digit_article(in_text):
    out = []
    for word in in_text.lower().split():
        word = MANUAL_MAP.setdefault(word, word)
        if word not in ARTICLES:
            out.append(word)
    for i, word in enumerate(out):
        if word in CONTRACTIONS:
            out[i] = CONTRACTIONS[word]
    return " ".join(out)


def _clean(s):
    return s.replace("\n", " ").replace("\t", " ").strip()


def vqa_accuracy(pred, gt_answers):
    """Official VQA accuracy: mean over the 10 leave-one-out subsets of min(1, #matches/3).
    Normalization is applied only when the human answers disagree, exactly as in vqaEval.py."""
    gts = [_clean(a) for a in gt_answers]
    res = _clean(pred)
    if len(set(gts)) > 1:
        gts = [process_digit_article(process_punctuation(a)) for a in gts]
        res = process_digit_article(process_punctuation(res))
    accs = []
    for i in range(len(gts)):
        others = gts[:i] + gts[i + 1:]
        accs.append(min(1.0, sum(1 for a in others if a == res) / 3))
    return sum(accs) / len(accs)

