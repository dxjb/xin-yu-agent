
from elasticsearch import  AsyncElasticsearch
from elasticsearch.helpers import async_bulk

from app.core.config import settings

ES_URL = settings.ES_URL
ES_USERNAME = settings.ES_USERNAME
ES_PASSWORD = settings.ES_PASSWORD

class ElasticsearchRepository:
    def __init__(self):
        self.es = AsyncElasticsearch(
        ES_URL,
        basic_auth=(ES_USERNAME, ES_PASSWORD),
        request_timeout=30,
    )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.es.close()

    async def insert_docs(self,index_name:str,tasks:list):
        if not await self.es.ping():
            raise RuntimeError("Elasticsearch 连接失败")

        actions = []

        for hash,task in tasks.items():
            actions.append({
                "_op_type": "index",
                "_index": index_name,
                "_id": hash,
                "_source": {
                    "title": task["document"]["title"],
                    "content": task["document"]["content"],
                }
            })

        return await async_bulk(
            self.es,
            actions,
            raise_on_error=False,
        )

    async def search_by_bm25(
            self,
            index_name: str,
            query: str,
            top_n: int = 10,
    ) -> dict:
        response =await self.es.search(
            index=index_name,
            body={
                "size": top_n,
                "_source": False,
                "query": {
                    "multi_match": {
                        "query": query,
                        "fields": [
                            "title^3",
                            "content"
                        ],
                        "type": "best_fields"
                    }
                }
            }
        )

        results = dict()

        for rank, hit in enumerate(response["hits"]["hits"], start=1):
            results[hit["_id"]] = {
                "rank": rank,
                "bm25_score": hit["_score"],
            }

        return results
