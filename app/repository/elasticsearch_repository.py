from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from app.core.config import settings

ES_URL = settings.ES_URL
ES_USERNAME = settings.ES_USERNAME
ES_PASSWORD = settings.ES_PASSWORD

class ElasticsearchRepository:
    def __init__(self):
        self.es = Elasticsearch(
        ES_URL,
        basic_auth=(ES_USERNAME, ES_PASSWORD),
        request_timeout=30,
    )

    def insert_one_doc(self,index_name:str,documents:list[dict]):
        if not self.es.ping():
            raise RuntimeError("Elasticsearch 连接失败")

        actions = []

        for doc in documents:
            actions.append({
                "_op_type": "index",
                "_index": index_name,
                "_id": doc["fa_chunk_hash"],
                "_source": {
                    "title": doc["title"],
                    "content": doc["content"],
                }
            })

        success_count, errors = bulk(self.es, actions)

