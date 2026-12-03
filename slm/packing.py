"""Pack complete token spans, with an optional exact block for a script ending."""


def packed_blocks(documents, length):
    buffer = []
    for doc in documents:
        ids = doc['ids']
        tail = None
        if doc.get('align_tail'):
            if len(ids) < length:
                raise ValueError('Aligned script ending is shorter than a full block')
            ids, tail = ids[:-length], ids[-length:]
        buffer.extend(ids)
        while len(buffer) >= length:
            yield buffer[:length]
            buffer = buffer[length:]
        if tail is not None:
            yield tail
    if len(buffer) > 1:
        yield buffer
