"""Link page-level text/table blocks without changing their content or size."""


def link_page_blocks(pages, doc_id):
    """Top-to-bottom, then left-to-right; suitable for current single-column sample.

    Links are page-local. Missing pages and page boundaries are never implicitly
    bridged. doc_id should be a full source-file digest to namespace all IDs.
    """
    flat = []
    seen_pages = set()
    for page in sorted(pages, key=lambda p: p["pdf_page"]):
        number = page["pdf_page"]
        if number in seen_pages:
            raise ValueError(f"Duplicate page: {number}")
        seen_pages.add(number)
        blocks = sorted(page["body"] + page["tables"],
                        key=lambda b: (b["bbox"][1], b["bbox"][0], b["bbox"][3], b["chunk_type"]))
        text_index = 0
        for order, block in enumerate(blocks):
            if block["page"] != number:
                raise ValueError("Block page differs from parent page")
            if block["chunk_type"] == "text":
                text_index += 1
                local = f"p{number:03}_text_{text_index:03}"
            else:
                local = block.get("local_block_id", block["block_id"])
            block.update(doc_id=doc_id, local_block_id=local,
                         block_id=f"{doc_id}:{local}", order_index=order,
                         link_scope="page")
        for i, block in enumerate(blocks):
            block["previous_block_id"] = blocks[i-1]["block_id"] if i else None
            block["next_block_id"] = blocks[i+1]["block_id"] if i+1 < len(blocks) else None
        page["doc_id"] = doc_id
        page["blocks"] = blocks
        flat.extend(blocks)
    ids = [b["block_id"] for b in flat]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate block IDs")
    return flat
