from elasticsearch import Elasticsearch

ES_URL = "http://localhost:9200"
ES_USERNAME = "elastic"
ES_PASSWORD = "elastic123456"

INDEX_NAME = "rag_fa_chunk_v1"
ALIAS_NAME = "rag_fa_chunk_current"

RECREATE = True


def get_es_client() -> Elasticsearch:
    return Elasticsearch(
        ES_URL,
        basic_auth=(ES_USERNAME, ES_PASSWORD),
        request_timeout=30,
    )


def remove_alias_if_exists(es: Elasticsearch):
    if not es.indices.exists_alias(name=ALIAS_NAME):
        return

    alias_info = es.indices.get_alias(name=ALIAS_NAME)

    actions = []
    for index_name in alias_info.keys():
        actions.append({
            "remove": {
                "index": index_name,
                "alias": ALIAS_NAME,
            }
        })

    if actions:
        es.indices.update_aliases(body={"actions": actions})


def create_index():
    es = get_es_client()

    if not es.ping():
        raise RuntimeError("Elasticsearch 连接失败")

    if es.indices.exists(index=INDEX_NAME):
        if RECREATE:
            print(f"删除旧索引：{INDEX_NAME}")
            es.indices.delete(index=INDEX_NAME)
        else:
            print(f"索引已存在：{INDEX_NAME}")
            return

    body = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "analyzer": {
                    "zh_analyzer": {
                        "type": "smartcn"
                    }
                }
            }
        },
        "mappings": {
            "dynamic": "strict",
            "properties": {
                "title": {
                    "type": "text",
                    "analyzer": "zh_analyzer",
                    "search_analyzer": "zh_analyzer"
                },
                "content": {
                    "type": "text",
                    "analyzer": "zh_analyzer",
                    "search_analyzer": "zh_analyzer"
                }
            }
        }
    }

    print(f"创建索引：{INDEX_NAME}")
    es.indices.create(index=INDEX_NAME, body=body)

    remove_alias_if_exists(es)

    print(f"绑定别名：{ALIAS_NAME} -> {INDEX_NAME}")
    es.indices.put_alias(index=INDEX_NAME, name=ALIAS_NAME)

    print("父段 BM25 最小索引创建完成")


if __name__ == "__main__":
    create_index()