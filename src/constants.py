"""Global constants."""

# ChromaDB
COLLECTION_NAME = "baijiu_wiki"


import os
CHROMA_DIR = os.environ.get("BAIJIU_CHROMA_DIR", "chroma_db")


GRAPH_FILE = "link_graph.gml"
META_FILE = "page_meta.pkl"
SYNONYM_FILE = "synonyms.yaml"


WIKI_DIR = "10.wiki"
RAW_DIR = "00.raw"


LIGHT_TYPES = {"concept", "entity", "overview", "comparison", "concept-site", "diagnostic"}
HEAVY_TYPES = {"source-summary"}
SKIP_TYPES = {"design-doc"}
SKIP_DIRS = {"QA系统"}
STRIP_SECTIONS = {"被引用", "来源"}




DIAGNOSTIC_TRIGGERS = [
    "超标", "异常", "出问题", "不正常", "偏高", "偏低",
    "怎么办", "怎么解决", "排查", "原因是什么", "是什么原因",
    "为什么会", "如何处理", "如何解决", "怎么处理", "不合格",
    "故障", "出错", "报错", "不达标", "达不到",
    
    "啥原因", "是啥原因", "咋回事", "咋处理", "咋排查", "咋解决",
    "会咋样", "啥情况", "咋了", "啥问题", "是咋回事",
    "根因", "主要根因", "多半是啥", "一般是啥", "会是啥", "啥表现", "啥现象",
    "会有啥", "有啥现象", "有啥表现",
]
