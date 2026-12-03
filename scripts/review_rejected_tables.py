"""Generate page-level visual evidence for rejected candidates, without changing chunks."""
import argparse
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pymupdf
from PIL import Image, ImageDraw
from src.ingestion.pdf_parser import parse_pdf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pdf', type=Path, required=True)
    ap.add_argument('--page', type=int, required=True, help='Physical PDF page, starting at 1')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, diagnostics, _ = parse_pdf(args.pdf, [args.page])
    candidates = [d for d in diagnostics if d['kind'] == 'rejected_degenerate_table']
    with pymupdf.open(args.pdf) as doc:
        page = doc[args.page-1]
        page.get_pixmap(matrix=pymupdf.Matrix(1.8, 1.8)).save(str(args.out / 'original.png'))
    picture = Image.open(args.out / 'original.png').convert('RGB')
    draw = ImageDraw.Draw(picture)
    for i, item in enumerate(candidates, 1):
        x0,y0,x1,y1 = [v*1.8 for v in item['bbox']]
        draw.rectangle((x0,y0,x1,y1), outline='red', width=4)
        draw.text((x0+3, max(0,y0-15)), f'C{i}', fill='red')
        picture.crop((max(0,int(x0)-5),max(0,int(y0)-5),min(picture.width,int(x1)+6),min(picture.height,int(y1)+6))).save(args.out / f'candidate_{i}.png')
        item['review_label'] = f'C{i}'
    picture.save(args.out / 'annotated.png')
    (args.out / 'candidates.json').write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding='utf-8')
    labels = {'fewer_than_two_rows':'只识别到一行', 'fewer_than_two_columns':'只识别到一列', 'no_rows':'未提取到行', 'empty_content':'内容为空'}
    parts = ['<!doctype html><meta charset="utf-8"><title>被过滤表格候选复核</title>',
             '<style>body{font:16px sans-serif;max-width:1100px;margin:30px auto}img{max-width:100%;border:1px solid #ccc}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f5f5;padding:16px}section{margin:32px 0}</style>',
             f'<h1>PDF文件第 {args.page} 页：被过滤候选复核</h1>',
             f'<p>{html.escape(args.pdf.name)}；红框编号与下方候选对应。未修改PDF、分块或复核状态。</p>',
             '<p>请判断：有效表格 / 普通正文或装饰区域 / 表格结构提取失败。截图是原始证据，提取行列不一定正确。</p>',
             '<img src="annotated.png" alt="原页标框">']
    for i, item in enumerate(candidates, 1):
        reasons = '、'.join(labels[r] for r in item['rejection_reasons'])
        parts.extend([f'<section><h2>C{i}：{reasons}</h2>',
                      f'<p>程序识别：{item["row_count"]} 行 × {item["column_count"]} 列；坐标 {item["bbox"]}</p>',
                      f'<img src="candidate_{i}.png" alt="候选区域截图">',
                      '<h3>提取内容（原始二维数组）</h3><pre>'+html.escape(json.dumps(item['rows'],ensure_ascii=False,indent=2))+'</pre></section>'])
    (args.out / 'review.html').write_text('\n'.join(parts), encoding='utf-8')
    print(json.dumps({'page':args.page,'rejected_candidates':len(candidates),'report':str(args.out/'review.html')},ensure_ascii=False))


if __name__ == '__main__':
    main()
