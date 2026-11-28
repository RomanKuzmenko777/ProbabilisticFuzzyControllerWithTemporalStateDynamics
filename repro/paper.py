"""Extract the article's published numeric targets without using simulation data."""
import re
import xml.etree.ElementTree as ET
import zipfile

from repro.storage import ROOT


def paragraphs():
    with zipfile.ZipFile(ROOT / 'paper/article.docx') as z:
        doc = ET.fromstring(z.read('word/document.xml'))
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    result = [''.join(t.text or '' for t in p.findall('.//w:t', ns)).strip()
              for p in doc.findall('.//w:body//w:p', ns)]
    return [p for p in result if p]


def numbers(text):
    text = text.replace('\u2212', '-').replace('\u2013', '-')
    return [float(x.replace(',', '.')) for x in re.findall(r'[-+]?\d+(?:[,.]\d+)?', text)]


def extract():
    p = paragraphs()
    t4 = next(i for i, x in enumerate(p) if x.startswith('Таблиця 4.'))
    t5 = next(i for i, x in enumerate(p) if x.startswith('Таблиця 5.'))
    t6 = next(i for i, x in enumerate(p) if x.startswith('Таблиця 6.'))
    result = {'table4': {'A': [], 'B': []}, 'table5': [], 'table6': {'A': [], 'B': []}}
    block = None
    for i in range(t4 + 1, t5):
        if p[i].startswith('А. '):
            block = 'A'
        elif p[i].startswith('Б. '):
            block = 'B'
        if block and p[i].startswith('Мамдані,') and len(numbers(p[i + 1])) == 3:
            result['table4'][block].append({'comparator': p[i], 'iae': numbers(p[i + 1]),
                'tv': numbers(p[i + 2]), 'both_better': numbers(p[i + 3]), 'competitor_band': numbers(p[i + 4])})
    methods = ('full_dynamic_v1_play_reset', 'type1_mamdani_reset', 'it2_mamdani_reset')
    i = next(i for i in range(t5 + 1, t6) if p[i] == '1')
    for case in range(1, 13):
        if p[i] != str(case):
            raise ValueError('Unexpected article Table 5 structure')
        for method, cell in zip(methods, p[i + 1:i + 4]):
            vals = numbers(cell)
            if len(vals) != 3:
                raise ValueError('Invalid article Table 5 cell')
            result['table5'].append({'case_id': 'MAMD%02d' % case, 'method': method,
                                     'iae': vals[0], 'tv': vals[1], 'tail': int(vals[2])})
        i += 4
    block = None
    for i in range(t6 + 1, len(p) - 2):
        if p[i].startswith('А. Часова'):
            block = 'A'
        elif p[i].startswith('Б. Часова'):
            block = 'B'
        if block and p[i].startswith(('Скидання:', 'Динаміка:', 'Готовність:')):
            iae, tv = numbers(p[i + 1]), numbers(p[i + 2])
            if len(iae) == len(tv) == 3:
                result['table6'][block].append({'contrast': p[i], 'iae': iae, 'tv': tv})
        if len(result['table6']['A']) == len(result['table6']['B']) == 4:
            break
    if [len(result['table4'][b]) for b in ('A', 'B')] != [2, 2] or [len(result['table6'][b]) for b in ('A', 'B')] != [4, 4]:
        raise ValueError('Expected article comparison/ablation blocks were not found')
    return result
