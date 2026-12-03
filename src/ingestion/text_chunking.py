"""Token windows over cleaned text; keep original PDF text and provenance."""
import hashlib
from pathlib import Path

from tokenizers import Tokenizer


def load_tokenizer(path):
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def chunk_body(pages, tokenizer, chunk_size=512, overlap=100):
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    chunks, runs = [], []
    # Only contiguous selected pages of the same document can share a run.
    for page in sorted(pages, key=lambda p: p["pdf_page"]):
        if (not runs or page["pdf_page"] != runs[-1][-1]["pdf_page"]+1
                or page["doc_id"] != runs[-1][-1]["doc_id"]):
            runs.append([])
        runs[-1].append(page)
    for run_index, run in enumerate(runs):
        text, spans = "", []
        for page in run:
            for block in sorted(page["body"], key=lambda b: b["order_index"]):
                if not block["content"].strip() or block.get('consumed_by_table'):
                    continue
                if text:
                    text += "\n"
                start = len(text)
                text += block["content"]
                spans.append({"block": block, "start": start, "end": len(text)})
        encoded = tokenizer.encode(text, add_special_tokens=False)
        total, start, previous_end = len(encoded.ids), 0, None
        while start < total:
            end = min(start+chunk_size, total)
            # Re-tokenizing a substring beginning at a WordPiece continuation
            # can change its token count. Check real returned content as well.
            while True:
                char_start = encoded.offsets[start][0]
                char_end = encoded.offsets[end-1][1]
                content = text[char_start:char_end]
                actual_count = len(tokenizer.encode(content, add_special_tokens=False).ids)
                if actual_count <= chunk_size or end == start+1:
                    break
                end -= 1
            sources = []
            for span in spans:
                a, b = max(char_start, span["start"]), min(char_end, span["end"])
                if a < b:
                    block = span["block"]
                    sources.append({"block_id": block["block_id"], "doc_id": block["doc_id"],
                                    "doc_name": block["doc_name"], "page": block["page"],
                                    "bbox": block["bbox"], "block_char_start": a-span["start"],
                                    "block_char_end": b-span["start"],
                                    "chunk_char_start": a-char_start, "chunk_char_end": b-char_start})
            doc_id = run[0]["doc_id"]
            chunks.append({"chunk_id": f"{doc_id}:text_s{chunk_size}_o{overlap}_r{run_index}_{start}_{end}",
                           "doc_id": doc_id, "doc_name": sources[0]["doc_name"], "chunk_type": "text",
                           "content": content, "token_count": actual_count,
                           "token_count_with_special_tokens": len(tokenizer.encode(content, add_special_tokens=True).ids),
                           "window_token_count": end-start, "token_ids": encoded.ids[start:end],
                           "run_index": run_index, "token_start": start, "token_end": end,
                           "run_token_count": total, "char_start": char_start, "char_end": char_end,
                           "overlap_with_previous": previous_end-start if previous_end is not None else 0,
                           "source_pages": sorted({s["page"] for s in sources}),
                           "source_block_ids": [s["block_id"] for s in sources], "sources": sources,
                           "over_budget": actual_count > chunk_size})
            if actual_count > chunk_size:
                raise ValueError("Single source token exceeds requested re-encoded content budget")
            if end == total:
                break
            if end-start <= overlap:
                raise ValueError("Cannot preserve overlap while making forward progress")
            previous_end, start = end, end-overlap
    return chunks


def tokenizer_metadata(path):
    import tokenizers
    path = Path(path)
    return {"model": "BAAI/bge-large-zh-v1.5" if path.parent.name == "bge-large-zh-v1.5" else "custom",
            "file": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tokenizers_version": tokenizers.__version__, "add_special_tokens": False,
            "truncation": False, "overlap_basis": "token positions in the contiguous source-text run"}
