"""Keep P1's manual grocery inputs, workbook and episode scores in sync."""
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from agentbenchmark.grocery_rules import score
from configs.p1.reference import score_revised as reference


@pytest.mark.parametrize('values, expected', [
    ([0, 0, 0], 0), ([0, 0, 1], 5), ([0., 0., 2.], 10),
    ([1., 0., 2.], 16), ([1., .0075, 2.], 16.05), ([1., .5, 2.], 19),
    ([1., 1., 2.], 22), ([1., 2., 2.], 28), ([5., 10., 2.], 100),
])
def test_grocery_manual_scores(values, expected):
    # Integer-valued floats are valid measurements in JSON and spreadsheet inputs.
    assert reference.score_observations(7, values) == expected


@pytest.mark.parametrize('values', [
    [1, 0, 1], [1, 2.001, 2], [.5, 0, 2], [0, 0, 1.5], [6, 0, 2],
    [0, 0, False], [1, float('nan'), 2], [1, -1, 2],
])
def test_grocery_invalid_measurements(values):
    with pytest.raises(ValueError):
        reference.score_observations(7, values)


def test_grocery_episode_matches_sheet_inputs():
    card = score(dict(hand_opened=True, usable_open_s=.5, picked_up=['can', 'eggs'],
                      entered=['can', 'eggs'], retained_fraction={'can': .625, 'eggs': 1},
                      lift_fraction={'can': .5, 'eggs': 1}, egg_broken=True))
    assert card['sheet_inputs'] == {'B47': 1, 'B48': .75, 'B49': 2}
    values = [card['sheet_inputs'][key] for key in ('B47', 'B48', 'B49')]
    assert reference.score_observations(7, values) == card['total'] == 20.5


def test_grocery_workbook():
    path = Path(__file__).resolve().parents[1] / 'examples/scoring.xlsx'
    with ZipFile(path) as book:
        sheets = ElementTree.fromstring(book.read('xl/workbook.xml')).findall('.//{*}sheet')
        assert [sheet.get('name') for sheet in sheets] == ['Scores', 'Inputs']
        scores = ElementTree.fromstring(book.read('xl/worksheets/sheet1.xml'))
        inputs = ElementTree.fromstring(book.read('xl/worksheets/sheet2.xml'))
    cells = {cell.get('r'): cell for cell in inputs.findall('.//{*}c')}
    assert [cells[f'A{i}'].findtext('{*}v') for i in range(47, 50)] == [
        'Intact items entered (E)', 'Retention and lift (R)', 'Opening stage (S)']
    assert all(not cells[f'B{i}'].findtext('{*}v') for i in range(47, 50))
    formula = cells['B50'].findtext('{*}f').replace(' ', '')
    assert 'ROUND(5*B49+6*(B47+B48),2)' in formula
    assert 'B48<=2*B47' in formula and 'OR(B47=0,B49=2)' in formula
    assert 'Inputs!B50' in scores.findtext(".//{*}c[@r='D15']/{*}f")
