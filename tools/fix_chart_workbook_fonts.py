"""Fill an omitted default font in Artifact Tool's generated chart workbooks.

Values, formulas and chart relationships are preserved. Add source lineage to an
unused row in each new workbook; chart ranges do not include that row.
"""
import io
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
ET.register_namespace('x', NS)
def q(name):
    return '{' + NS + '}' + name

source, destination = map(Path, sys.argv[1:3])
with zipfile.ZipFile(source) as src, zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as dst:
    for entry in src.infolist():
        data = src.read(entry.filename)
        if '/embeddings/' in entry.filename and entry.filename.endswith('.xlsx'):
            output = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(data)) as book, zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as fixed:
                for part in book.infolist():
                    value = book.read(part.filename)
                    if part.filename == 'xl/styles.xml':
                        xml = ET.fromstring(value)
                        for font in xml.findall(q('fonts') + '/' + q('font')):
                            if font.find(q('name')) is None:
                                ET.SubElement(font, q('name'), {'val': 'Arial'})
                        value = ET.tostring(xml, encoding='utf-8', xml_declaration=True)
                    if part.filename == 'xl/worksheets/sheet1.xml':
                        xml = ET.fromstring(value)
                        row = ET.SubElement(xml.find(q('sheetData')), q('row'), {'r': '7'})
                        cell = ET.SubElement(row, q('c'), {'r': 'A7', 't': 'inlineStr'})
                        text = ET.SubElement(ET.SubElement(cell, q('is')), q('t'))
                        text.text = ('Source: results/mid2_all/summary.md; official phase shares.'
                                     if entry.filename.endswith('/package.xlsx') else
                                     'Source: results/mpc_final_3x200/specplan_eval.json; audited in docs/generated/metrics.json.')
                        value = ET.tostring(xml, encoding='utf-8', xml_declaration=True)
                    fixed.writestr(part, value)
            data = output.getvalue()
        dst.writestr(entry, data)
