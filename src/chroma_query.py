import chromadb
col = chromadb.PersistentClient(path='storage/chroma_db').get_collection('email_summaries')
items = col.get(include=['embeddings', 'metadatas'])
for doc_id, vec in zip(items['ids'], items['embeddings']):
    print('ID:', doc_id, '| Length:', len(vec), '| First 5:', vec[:5])
