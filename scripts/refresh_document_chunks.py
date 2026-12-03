"""Refresh one document with rule-first visual fallback, then rebuild aggregates."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.corpus_ingestion import dump, process_document
from src.ingestion.export_budget import finalize_document
from scripts.process_all_pdfs import merge_jsonl


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--reparse', action='store_true', help='Reparse only this source PDF before refreshing chunks')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--hybrid',action='store_true',dest='hybrid',help='Rule-first visual fallback (default)')
    mode.add_argument('--rules-only',action='store_false',dest='hybrid',help='Disable visual fallback')
    ap.set_defaults(hybrid=True)
    ap.add_argument('--table-backend',choices=['native','ragflow'],default='native',help='Visual assembly backend; ragflow is experimental')
    args = ap.parse_args()
    if not args.hybrid and args.table_backend!='native':
        ap.error('--table-backend ragflow cannot be combined with --rules-only')
    data = ROOT / 'data'
    report = json.loads((data / 'processing_report.json').read_text(encoding='utf-8'))
    if report.get('running'):
        raise RuntimeError('Wait for the active batch to finish')
    matches = [r for r in report['finished'] if r['sha256'] == args.sha256]
    if len(matches) != 1:
        raise ValueError('Expected exactly one document in the current report')
    status = matches[0]
    model_dir=None
    if args.hybrid:
        from src.ingestion.deepdoc_visual import REVISION
        model_dir=data/'models/deepdoc'/REVISION
    # Let the configuration signature decide cache reuse, including mode,
    # backend, model hashes and parser versions. --reparse forces a fresh run.
    status = process_document({'path': str(data/'raw_pdfs'/status['source_file']), 'data': str(data),
                               'tokenizer': str(data/'tokenizers/bge-large-zh-v1.5/tokenizer.json'), 'force': args.reparse,
                               'visual_model_dir':str(model_dir) if model_dir else None,
                               'table_backend':args.table_backend})
    updated = finalize_document(data, status, force=True)
    report['finished'] = [updated if r['sha256'] == args.sha256 else r for r in report['finished']]
    docs = {r['sha256']: r for r in report['finished']}
    report['total_chunks'] = merge_jsonl([data / 'chunks' / f'{h}.jsonl' for h in sorted(docs)], data / 'chunks/all_chunks.jsonl', 'chunk_id')
    report['parents'] = merge_jsonl([data / 'chunks/parents' / f'{h}.jsonl' for h in sorted(docs)], data / 'chunks/parents.jsonl', 'parent_id')
    report['over_embedding_budget'] = sum(r['over_embedding_budget'] for r in docs.values())
    dump(data / 'processing_report.json', report)
    config_path = data / 'chunks/chunking_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    config['export_versions_by_doc'] = {r['doc_id']: r.get('export_version') for r in docs.values()}
    config['export_version'] = 'per-document; see export_versions_by_doc'
    dump(config_path, config)
    print(json.dumps({'updated_file': updated['source_file'], 'document_chunks': updated['chunks'],
                      'corpus_chunks': report['total_chunks'], 'parents': report['parents']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
