"""Export reported and recomputed CSV tables to a single editable workbook."""
from pathlib import Path
import csv
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]


def convert(value):
    try:
        number = float(value)
        return int(number) if number.is_integer() else number
    except ValueError:
        return value


def main():
    book = Workbook()
    book.remove(book.active)
    index = book.create_sheet('Index')
    index.append(['Sheet', 'CSV source', 'Value provenance'])
    for category in ['reported', 'recomputed']:
        for path in sorted((ROOT / 'results' / category).glob('*.csv')):
            name = f'{category[:3]}_{path.stem}'[:31]
            sheet = book.create_sheet(name)
            with path.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.reader(stream))
            for i, row in enumerate(rows):
                sheet.append(row if i == 0 else [convert(v) for v in row])
            sheet.freeze_panes = 'A2'
            sheet.auto_filter.ref = sheet.dimensions
            index.append([name, str(path.relative_to(ROOT)), category])
    for sheet in book:
        for cell in sheet[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='333333')
        for col in sheet.columns:
            width = min(65, max(12, max(len(str(c.value or '')) for c in col) + 2))
            sheet.column_dimensions[get_column_letter(col[0].column)].width = width
    target = ROOT / 'results/experiment_results.xlsx'
    book.save(target)
    print(target)


if __name__ == '__main__':
    main()
